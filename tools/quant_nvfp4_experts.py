#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Quantize the routed experts of the BF16 release (Qwen/Qwen4-35B-A3B) into NVFP4A16 expert shards with the tensor
names, dtypes and shapes of primitive-ai/Qwen4-35B-A3B-NVFP4A16's experts-layerNN.safetensors (tools/nvfp4_shards.py),
the routed experts of release r14 (scripts/build-experts.sh). Data-free and weight-only: no activations, no calibration
set.

    python3 -I tools/quant_nvfp4_experts.py --out <dir> --method 46|rtn [--mse-steps 11] [--layers 0-39] [--jobs 4]
        (--repo Qwen/Qwen4-35B-A3B --revision <40-hex sha> --index <its model.safetensors.index.json> | --local <dir>)

Source: model.language_model.layers.<L>.mlp.experts.gate_up_proj BF16 [256, 1024, 2048] ([expert, out, in]; rows
0-511 gate, 512-1023 up) and .down_proj BF16 [256, 2048, 512]. Per expert and projection, blocks of 16 along `in`:
  s2 = fp32(amax / (6 * 448)), for gate and up the amax of both together (vLLM runs the fused w13 on one global scale);
  weight_global_scale = fp32(1 / s2). Block scale x = fp32(block_amax / fp32(6 * s2)) * alpha, clamped to 448, rounded
  to the nearest E4M3 (ties to even; a nonzero block whose scale rounds to 0 gets the smallest subnormal, counted as
  underflowed). Element = E2M1 nearest of fp32(w / fp32(E4M3 * s2)), ties toward zero, sign bit when < 0; the low
  nibble holds the even element.
  rtn: alpha = 1 (min-max).  46: alpha in [1] + (mse-steps - 1) points over 0.75..0.975 + [1.125, 1.25, 1.375, 1.5]
  ([1, 1.5] with --mse-steps 1: Four-Over-Six alone); the lowest block squared error wins, the earlier candidate on a
  tie. The candidate set is the one of hxyulin's siphon-engine script scripts/qwen4_eval/quantize_qwen4_custom.py
  (THIRD_PARTY.md), which gives gate and up a global scale each; here they share one. A chosen block scale whose
  unclamped value exceeds 464 (where the clamp changes the E4M3 code) is counted as saturated; only the 4-side
  candidates (alpha > 1) can saturate.
The block error is a float32 sum of 16 squared differences in numpy. Another CPU or numpy build may add them in another
order, which can resolve a near-tie between two candidates the other way and change a shard's bytes.
Reads: nvfp4_shards.Source (curl range requests, retried and length-checked) in 64 MiB chunks, one layer's experts
(1.5 GiB of BF16) at a time; a failed read fails that layer, which is then not written. A finished layer leaves
.done/<file>.json, so a rerun skips it. SHA256SUMS and report.json list every finished layer. Needs numpy only.
"""
import argparse, concurrent.futures as cf, json, math, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvfp4_shards as C  # noqa: E402

f32 = np.float32
PROJ, N_LAYERS = C.PROJ, C.N_LAYERS
N_EXP = C.N_EXP  # the tests shrink it
SRC = {"gate_up_proj": [1024, 2048], "down_proj": [2048, 512]}
VAL = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], f32)
# E2M1 index of |n| (fp32): the number of midpoints m with n > m (ties toward zero). Midpoints have <= 2 mantissa bits,
# so n > m <=> (bits(n) - 1) >> 21 >= bits(m) >> 21; bits(0) - 1 wraps to the last entry, which is 0.
_MID = np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5], f32).view(np.uint32) >> 21
LUT = (np.arange(2048, dtype=np.uint32)[:, None] >= _MID).sum(1).astype(np.uint8)
LUT[2047] = 0
SAT, UNDER = 464.0, 2.0 ** -10  # x > SAT: clamping to 448 changed the code; x <= UNDER: E4M3 rounds it to 0


def alphas_of(method, steps):
    if method == "rtn":
        return [1.0]
    if steps <= 1:
        return [1.0, 1.5]
    return [1.0] + [0.75 + i * (0.25 / (steps - 1)) for i in range(steps - 1)] + [1.125, 1.25, 1.375, 1.5]


def s2_of(amax):
    """fp32 amax / 2688 per expert (an all-zero tensor gets amax 1, so the global stays finite)."""
    return np.where(amax > 0, amax, 1).astype(f32) / f32(2688)


def nibbles(b, se):
    """b fp32 blocks [..., 16], se fp32 dequant scales [..., 1] -> (E2M1 index, negative) per element."""
    n = b / se
    return LUT[(np.abs(n).view(np.uint32) - np.uint32(1)) >> np.uint32(21)], n < 0


def pack(nib):
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8)


def quant(w, s2, alphas):
    """w fp32 [n, rows, cols], s2 fp32 [n] -> (packed U8 [n, rows, cols/2], E4M3 codes [n, rows, cols/16], block
    squared error, unclamped block scale x, block amax, chosen candidate index), all per block but packed."""
    b = w.reshape(w.shape[0], w.shape[1], -1, 16)
    s2b = s2[:, None, None]
    bam = np.abs(b).max(-1)
    base = bam / (f32(6) * s2b)
    best = None
    for k, a in enumerate(alphas):
        x = base * f32(a)
        sc = np.maximum(C.e4m3_round(np.minimum(x, f32(448)))[0], 1).astype(np.uint8)
        se = (C.E4M3[sc].astype(f32) * s2b)[..., None]
        idx, neg = nibbles(b, se)
        q = VAL[idx]
        np.negative(q, out=q, where=neg)
        q *= se
        q -= b
        q *= q
        e = q.sum(-1)
        nib = idx | (neg.view(np.uint8) << 3)
        if best is None:
            best = [e, x, sc, nib, np.zeros(e.shape, np.uint8)]
            continue
        t = e < best[0]
        for i, v in enumerate((e, x, sc)):
            np.copyto(best[i], v, where=t)
        np.copyto(best[3], nib, where=t[..., None])
        best[4][t] = k
    e, x, sc, nib, ak = best
    return pack(nib.reshape(w.shape)), sc, e, x, bam, ak


def quantize_layer(L, gu, dn, alphas, jobs, chunk=8):
    """gu, dn: BF16 bits (uint16) [E, 1024, 2048], [E, 2048, 512] -> (sorted (name, dtype, shape, bytes), stats)."""
    def work(e0):
        g = (gu[e0:e0 + chunk].astype(np.uint32) << 16).view(f32)
        d = (dn[e0:e0 + chunk].astype(np.uint32) << 16).view(f32)
        if not (np.isfinite(g).all() and np.isfinite(d).all()):
            raise ValueError(f"layer {L} experts {e0}+: non-finite BF16 weight")
        ws = {"gate_proj": np.ascontiguousarray(g[:, :512]), "up_proj": np.ascontiguousarray(g[:, 512:]), "down_proj": d}
        am = {p: np.abs(w).max((1, 2)) for p, w in ws.items()}
        s2 = {"down_proj": s2_of(am["down_proj"])}
        s2["gate_proj"] = s2["up_proj"] = s2_of(np.maximum(am["gate_proj"], am["up_proj"]))
        res, st = {}, {}
        for p, w in ws.items():
            pk, sc, e, x, bam, ak = quant(w, s2[p], alphas)
            ssw = (w.astype(np.float64) ** 2).sum((1, 2))
            se = e.astype(np.float64).sum((1, 2))
            res[p] = (pk, sc, f32(1) / s2[p])
            st[p] = {"sse": se.sum(), "ssw": ssw.sum(), "rel_err_max": float(np.sqrt(se / np.maximum(ssw, 1e-300)).max()),
                     "saturated": int((x > SAT).sum()), "underflowed": int(((x <= UNDER) & (bam > 0)).sum()),
                     "blocks": e.size, "alpha_gt1": int(np.isin(ak, [i for i, a in enumerate(alphas) if a > 1]).sum()),
                     "alpha_lt1": int(np.isin(ak, [i for i, a in enumerate(alphas) if a < 1]).sum())}
        hi, lo = np.maximum(am["gate_proj"], am["up_proj"]), np.minimum(am["gate_proj"], am["up_proj"])
        return e0, res, st, hi / np.maximum(lo, 1e-30)
    tensors, acc, ratios = [], {}, []
    with cf.ThreadPoolExecutor(jobs) as ex:
        for e0, res, st, ratio in ex.map(work, range(0, gu.shape[0], chunk)):
            for i in range(len(ratio)):
                r = {p: tuple(v[i] for v in res[p]) for p in PROJ}
                assert r["gate_proj"][2] == r["up_proj"][2]
                tensors += C.ct_tensors(L, e0 + i, r)
            for p in PROJ:
                a = acc.setdefault(p, dict.fromkeys(st[p], 0))
                for k, v in st[p].items():
                    a[k] = max(a[k], v) if k == "rel_err_max" else a[k] + v
            ratios += list(ratio)
    stats = {p: {"rel_err": math.sqrt(a["sse"] / a["ssw"]), "rel_err_max": a["rel_err_max"], "saturated": a["saturated"],
                 "underflowed": a["underflowed"], "alpha_gt1": a["alpha_gt1"] / a["blocks"],
                 "alpha_lt1": a["alpha_lt1"] / a["blocks"]} for p, a in acc.items()}
    stats.update(gate_up_ratio_max=float(max(ratios)), gate_up_ratio_mean=float(np.mean(ratios)))
    return sorted(tensors, key=lambda t: t[0]), stats


def fetch(src, L, jobs, chunk=64 << 20):
    """The layer's two fused BF16 tensors as uint16 arrays; raises OSError if a read fails after the retries."""
    bufs, parts, shapes = {}, [], {}
    for t, shape in SRC.items():
        n = f"model.language_model.layers.{L}.mlp.experts.{t}"
        if n not in src.wm:
            sys.exit(f"ABORT: the source index has no {n}")
        base, h = src.header(src.wm[n])
        m = h[n]
        if m["dtype"] != "BF16" or m["shape"] != [N_EXP] + shape:
            sys.exit(f"ABORT: {n} is {m['dtype']} {m['shape']}, not BF16 {[N_EXP] + shape}")
        a, b = base + m["data_offsets"][0], base + m["data_offsets"][1]
        bufs[t], shapes[t] = bytearray(b - a), [N_EXP] + shape
        parts += [(t, src.wm[n], a, o, min(o + chunk, b)) for o in range(a, b, chunk)]

    def get(pt):
        t, shard, a, o, e = pt
        bufs[t][o - a:e - a] = src.raw(shard, o, e)
    with cf.ThreadPoolExecutor(jobs) as ex:
        list(ex.map(get, parts))
    return {t: np.frombuffer(bufs[t], "<u2").reshape(shapes[t]) for t in SRC}, len(parts)


def run(a):
    tag = (f"{a.repo}@{a.revision}" if a.repo else f"local:{os.path.abspath(a.local)}") + \
        ("+rtn" if a.method == "rtn" else f"+46-mse{a.mse_steps}")
    src, alphas = C.Source(a), alphas_of(a.method, a.mse_steps)
    dd = os.path.join(a.out, ".done")
    os.makedirs(dd, exist_ok=True)

    def recs():
        return [json.load(open(os.path.join(dd, f))) for f in sorted(os.listdir(dd)) if f.endswith(".safetensors.json")]
    other = {str(r.get("source")) for r in recs()} - {tag}
    if other:
        sys.exit(f"ABORT: {a.out} holds layers of {sorted(other)}, not {tag}: use another --out")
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
            raw, nreq = fetch(src, L, a.jobs)
        except OSError as ex:
            print(f"layer {L}: FAILED, not written: {ex}", flush=True)
            failed.append(L)
            continue
        t1 = time.time()
        tensors, st = quantize_layer(L, raw["gate_up_proj"], raw["down_proj"], alphas, a.jobs)
        del raw
        sha, size = C.write_st(path + ".tmp", tensors)
        os.replace(path + ".tmp", path)
        rec = {"layer": L, "file": fn, "sha256": sha, "bytes": size, "source": tag, "requests": nreq,
               "fetch_s": round(t1 - t0, 1), "quant_s": round(time.time() - t1, 1),
               "saturated": sum(st[p]["saturated"] for p in PROJ), "underflowed": sum(st[p]["underflowed"] for p in PROJ), **st}
        with open(done + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(done + ".tmp", done)
        print(json.dumps(rec), flush=True)
    rs = recs()
    json.dump({"source": tag, "method": a.method, "mse_steps": a.mse_steps if a.method == "46" else None,
               "alphas": alphas, "layers": rs}, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        f.writelines(f"{r['sha256']}  {r['file']}\n" for r in rs)
    errs = {p: max((r[p]["rel_err"] for r in rs), default=0) for p in PROJ}
    print(f"{len(rs)}/{N_LAYERS} layers in {a.out} ({tag}); max rel. err " + " ".join(f"{p} {v:.4f}" for p, v in errs.items())
          + f"; saturated {sum(r['saturated'] for r in rs)}, underflowed {sum(r['underflowed'] for r in rs)}"
          + (f"; FAILED layers {failed} (rerun to resume)" if failed else ""))
    return 1 if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--repo")
    ap.add_argument("--revision")
    ap.add_argument("--index")
    ap.add_argument("--local")
    ap.add_argument("--method", choices=("rtn", "46"))
    ap.add_argument("--mse-steps", type=int, default=11)
    ap.add_argument("--layers", default=f"0-{N_LAYERS - 1}")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if not (a.out and a.method) or bool(a.local) == bool(a.repo):
        ap.error("--out, --method and one of --repo/--local are required")
    if a.repo and not (a.index and re.fullmatch(r"[0-9a-f]{40}", a.revision or "")):
        ap.error("--repo needs --index and a pinned 40-hex --revision")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
