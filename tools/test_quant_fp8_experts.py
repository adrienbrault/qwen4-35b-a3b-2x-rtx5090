#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tests for quant_fp8_experts.py on fakes (no network): edge rows, the output file set and tensor layout, resume, and
--sums.

    python3 -I tools/test_quant_fp8_experts.py
"""
import contextlib, io, json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvfp4_shards as C  # noqa: E402
import quant_nvfp4_experts as Q  # noqa: E402
import quant_fp8_experts as F  # noqa: E402

f32 = np.float32
N_FAKE = 2


def to_bf16(a):
    b = np.asarray(a, f32).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def fake_ckpt(d, layers=(0, 1), seed=0):
    """BF16 release layout with N_FAKE experts, one shard per layer; expert 0's gate row 3 is all zero."""
    rng, wm = np.random.default_rng(seed), {}
    for L in layers:
        gu = rng.standard_normal((N_FAKE, 1024, 2048)).astype(f32) * 0.02
        dn = rng.standard_normal((N_FAKE, 2048, 512)).astype(f32) * 0.02
        gu[0, 3] = 0
        shard = f"model-{L:05d}.safetensors"
        t = [(f"model.language_model.layers.{L}.mlp.experts.{n}", "BF16", list(a.shape), to_bf16(a).tobytes())
             for n, a in (("gate_up_proj", gu), ("down_proj", dn))]
        C.write_st(os.path.join(d, shard), t)
        wm.update({n: shard for n, *_ in t})
    json.dump({"weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))


def run(*args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = F.main(list(args))
    return rc, out.getvalue()


def test_rows():
    w = np.zeros((5, 16), f32)
    w[0] = np.linspace(-1, 1, 16, dtype=f32)  # amax 1: scale fp32(1/448), the extremes map to +-448 (code 0x7E)
    w[1] = 0                                  # all-zero row: scale eps, every code 0
    w[2, 0], w[2, 1] = 448.0, -1e-30          # a negative value that rounds to zero keeps its sign bit: 0x80
    w[3, 0], w[3, 1] = 448.0, 17.0            # 17 lies halfway between 16 and 18: ties to even, 16 (code 0x58)
    w[4] = -0.5
    codes, s, err = F.quant_rows(w)
    assert s.shape == (5, 1) and s.dtype == f32
    assert s[0, 0] == f32(1) * f32(1.0 / 448.0) and s[1, 0] == np.finfo(f32).eps and s[2, 0] == f32(448) * f32(1 / 448)
    assert codes[0, 0] == 0xFE and codes[0, -1] == 0x7E and (codes[1] == 0).all()
    assert codes[2, 1] == 0x80 and codes[3, 1] == 0x58 and C.E4M3[0x58] == 16
    assert (codes[4] == 0xFE).all()
    dq = C.E4M3[codes & 0x7F] * np.where(codes >> 7, -1.0, 1.0) * s.astype(np.float64)
    assert np.isfinite(dq).all() and np.abs(dq - w).max() <= 0.0625 * np.abs(w).max(axis=1).max()
    assert 0 < err < 0.05


def test_pipeline_resume_and_sums():
    F.N_EXP = Q.N_EXP = N_FAKE
    with tempfile.TemporaryDirectory() as t:
        src, out = os.path.join(t, "src"), os.path.join(t, "out")
        os.makedirs(src)
        fake_ckpt(src)
        rc, log = run("--local", src, "--out", out, "--layers", "0-1", "--jobs", "2")
        assert rc == 0, log
        assert sorted(os.listdir(out)) == [".done", "SHA256SUMS", "experts-layer00.safetensors",
                                           "experts-layer01.safetensors", "report.json"]
        rep = json.load(open(os.path.join(out, "report.json")))
        assert [r["layer"] for r in rep["layers"]] == [0, 1] and rep["source"].endswith("+fp8-channel")
        for L in (0, 1):
            st = C.read_st(os.path.join(out, f"experts-layer{L:02d}.safetensors"))
            shapes = {"gate_proj": [512, 2048], "up_proj": [512, 2048], "down_proj": [2048, 512]}
            want = {f"{C.expert_prefix(L, e)}{p}.{k}": v for e in range(N_FAKE) for p, sh in shapes.items()
                    for k, v in (("weight", ("F8_E4M3", sh)), ("weight_scale", ("F32", [sh[0], 1])))}
            assert {k: (d, s) for k, (d, s, _) in st.items()} == want
            gu = (np.frombuffer(C.read_st(os.path.join(src, f"model-{L:05d}.safetensors"))[
                f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"][2], "<u2").astype(np.uint32) << 16).view(f32)
            up = gu.reshape(N_FAKE, 1024, 2048)[1, 512:]
            sc = np.frombuffer(st[f"{C.expert_prefix(L, 1)}up_proj.weight_scale"][2], "<f4").reshape(512, 1)
            assert (sc == (np.abs(up).max(axis=1, keepdims=True) * f32(1 / 448))).all()
            if L == 0:
                assert np.frombuffer(st[f"{C.expert_prefix(0, 0)}gate_proj.weight_scale"][2], "<f4")[3] == np.finfo(f32).eps
        sums = open(os.path.join(out, "SHA256SUMS")).read()
        rc, log = run("--local", src, "--out", out, "--layers", "0-1")
        assert rc == 0 and log.count("done, skipped") == 2 and open(os.path.join(out, "SHA256SUMS")).read() == sums
        with contextlib.redirect_stdout(io.StringIO()) as o:
            assert F.main(["--sums", os.path.join(out, "experts-layer00.safetensors")]) == 0
        js = json.loads(o.getvalue())
        assert len(js) == N_FAKE * 6 and all(len(v) == 3 and len(v[2]) == 64 for v in js.values())


def main():
    tests = [test_rows, test_pipeline_resume_and_sums]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} pass")


if __name__ == "__main__":
    main()
