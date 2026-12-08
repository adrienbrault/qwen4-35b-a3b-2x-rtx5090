#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Quantize routed-expert layers of the BF16 release (Qwen/Qwen4-35B-A3B) into FP8 W8A8 expert shards in the format of
the FP8 layers of primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8 (compressed-tensors "float-quantized": FP8 E4M3 weights
with one FP32 scale per output channel, dynamic per-token FP8 activations), the FP8 layers 15-24 of release r15
(scripts/build-fp8-experts.sh). Data-free and weight-only: no activations, no calibration set.

    python3 -I tools/quant_fp8_experts.py --out <dir> --layers 15-24 [--jobs 4]
        (--repo Qwen/Qwen4-35B-A3B --revision <40-hex sha> --index <its model.safetensors.index.json> | --local <dir>)
    python3 -I tools/quant_fp8_experts.py --sums <shard.safetensors>   per-tensor sha256 (JSON), to compare two shards

Source: model.language_model.layers.<L>.mlp.experts.gate_up_proj BF16 [256, 1024, 2048] ([expert, out, in]; rows
0-511 gate, 512-1023 up) and .down_proj BF16 [256, 2048, 512]. Per expert and projection, row by row (the min-max
observer, symmetric, strategy channel): scale = fp32(amax(|row|)) * fp32(1 / 448) in fp32 (an all-zero row gets fp32
eps); weight = the E4M3 code nearest fp32(w) / scale (ties to even, clamped to +-448, the sign bit kept, so a negative
value that rounds to zero is -0, 0x80, as torch's cast to float8_e4m3fn gives). Tensors per expert:
<proj>.weight F8_E4M3 [out, in] and <proj>.weight_scale F32 [out, 1], named as in the mixed checkpoint. Every step is
an exact fp32 or float64 operation on each element (a maximum, a product, a quotient, a nearest-value search), with no
sum whose order could vary, so the shards' bytes do not depend on the CPU or the NumPy build.
Reads the BF16 layer as tools/quant_nvfp4_experts.py does (nvfp4_shards.Source, curl range requests, retried and
length-checked); a failed read fails that layer, which is then not written. A finished layer leaves .done/<file>.json
and is skipped on a rerun; SHA256SUMS and report.json list every finished layer. Needs numpy only.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvfp4_shards as C  # noqa: E402
import quant_nvfp4_experts as Q  # noqa: E402

f32 = np.float32
N_EXP = C.N_EXP  # the tests shrink it (and Q.N_EXP)
EPS = np.finfo(f32).eps
PROJ = C.PROJ


def e4m3_codes(q):
    """E4M3 codes (uint8) of fp32 values already clamped to [-448, 448]: nearest, ties to even, the sign bit copied."""
    code, _, _ = C.e4m3_round(np.abs(q))
    return np.where(np.signbit(q), code | 0x80, code).astype(np.uint8)


def quant_rows(w):
    """fp32 [out, in] -> (E4M3 codes [out, in], fp32 scales [out, 1], relative RMS error)."""
    amax = np.abs(w).max(axis=1, keepdims=True).astype(f32)
    s = (amax * f32(1.0 / 448.0)).astype(f32)  # times fp32(1/448), not / 448: the mixed checkpoint's scales, ulp for ulp
    s = np.where(s > 0, s, f32(EPS)).astype(f32)
    q = np.clip((w / s).astype(f32), f32(-448.0), f32(448.0))
    codes = e4m3_codes(q)
    dq = C.E4M3[codes & 0x7F] * np.where(codes >> 7, -1.0, 1.0) * s.astype(np.float64)
    err = float(np.sqrt(((dq - w) ** 2).sum() / max((w.astype(np.float64) ** 2).sum(), 1e-300)))
    return codes, s, err


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(f32)


def quantize_layer(L, gu, dn, jobs):
    def work(e):
        w = bf16_to_f32(gu[e])
        out, errs = [], {}
        for p, m in (("gate_proj", w[:512]), ("up_proj", w[512:]), ("down_proj", bf16_to_f32(dn[e]))):
            codes, s, err = quant_rows(m)
            pre = f"{C.expert_prefix(L, e)}{p}."
            out += [(pre + "weight", "F8_E4M3", list(codes.shape), codes.tobytes()),
                    (pre + "weight_scale", "F32", list(s.shape), s.astype("<f4").tobytes())]
            errs[p] = err
        return out, errs
    tensors, acc = [], {p: [] for p in PROJ}
    with cf.ThreadPoolExecutor(jobs) as ex:
        for t, errs in ex.map(work, range(N_EXP)):
            tensors += t
            for p, v in errs.items():
                acc[p].append(v)
    return sorted(tensors, key=lambda t: t[0]), {p: {"rel_err": float(np.mean(v)), "rel_err_max": float(np.max(v))}
                                                  for p, v in acc.items()}


def sums(path):
    t = C.read_st(path)
    return {k: [dt, shape, hashlib.sha256(b).hexdigest()] for k, (dt, shape, b) in sorted(t.items())}


def run(a):
    tag = (f"{a.repo}@{a.revision}" if a.repo else f"local:{os.path.abspath(a.local)}") + "+fp8-channel"
    src = C.Source(a)
    dd = os.path.join(a.out, ".done")
    os.makedirs(dd, exist_ok=True)
    layers = sorted({i for part in a.layers.split(",") for i in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)})
    failed = []
    for L in layers:
        fn = f"experts-layer{L:02d}.safetensors"
        path, done = os.path.join(a.out, fn), os.path.join(dd, fn + ".json")
        if os.path.exists(done) and os.path.exists(path) and os.path.getsize(path) == json.load(open(done))["bytes"]:
            print(f"layer {L}: done, skipped", flush=True)
            continue
        t0 = time.time()
        try:
            raw, nreq = Q.fetch(src, L, a.jobs)
        except OSError as ex:
            print(f"layer {L}: FAILED, not written: {ex}", flush=True)
            failed.append(L)
            continue
        t1 = time.time()
        tensors, st = quantize_layer(L, raw["gate_up_proj"], raw["down_proj"], a.jobs)
        del raw
        sha, size = C.write_st(path + ".tmp", tensors)
        os.replace(path + ".tmp", path)
        rec = {"layer": L, "file": fn, "sha256": sha, "bytes": size, "source": tag, "requests": nreq,
               "fetch_s": round(t1 - t0, 1), "quant_s": round(time.time() - t1, 1), **st}
        with open(done + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(done + ".tmp", done)
        print(json.dumps(rec), flush=True)
    rs = [json.load(open(os.path.join(dd, f))) for f in sorted(os.listdir(dd)) if f.endswith(".safetensors.json")]
    json.dump({"source": tag, "format": "fp8-e4m3 channel scales (float-quantized)", "layers": rs},
              open(os.path.join(a.out, "report.json"), "w"), indent=1)
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        f.writelines(f"{r['sha256']}  {r['file']}\n" for r in rs)
    print(f"{len(rs)} layers in {a.out} ({tag})" + (f"; FAILED layers {failed} (rerun to resume)" if failed else ""))
    return 1 if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sums")
    ap.add_argument("--out")
    ap.add_argument("--repo")
    ap.add_argument("--revision")
    ap.add_argument("--index")
    ap.add_argument("--local")
    ap.add_argument("--layers")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if a.sums:
        json.dump(sums(a.sums), sys.stdout)
        return 0
    if not (a.out and a.layers) or bool(a.local) == bool(a.repo):
        ap.error("--out, --layers and one of --repo/--local are required")
    if a.repo and not (a.index and re.fullmatch(r"[0-9a-f]{40}", a.revision or "")):
        ap.error("--repo needs --index and a pinned 40-hex --revision")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
