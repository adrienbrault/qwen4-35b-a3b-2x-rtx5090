#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fault tests for quant_nvfp4_experts.py on fakes (no network): edge blocks, the output file set, resume after an
interrupted run, a method change on the same --out, and short/failed range reads through nvfp4_shards' curl reader.

    python3 -I tools/test_quant_nvfp4_experts.py
"""
import contextlib, hashlib, io, json, os, sys, tempfile, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvfp4_shards as C  # noqa: E402
import quant_nvfp4_experts as Q  # noqa: E402

f32 = np.float32
N_FAKE = 2
REV = "0123456789abcdef0123456789abcdef01234567"


def to_bf16(a):
    b = np.asarray(a, f32).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def fake_ckpt(d, layers=(0, 1), seed=0):
    """BF16 release layout with N_FAKE experts: one shard per layer, plus an all-zero and a tiny block in expert 0's gate
    and an outlier in expert 1's up (gate/up amax ratio ~8)."""
    rng, wm = np.random.default_rng(seed), {}
    for L in layers:
        gu = rng.standard_normal((N_FAKE, 1024, 2048)).astype(f32) * 0.02
        dn = rng.standard_normal((N_FAKE, 2048, 512)).astype(f32) * 0.02
        gu[0, 3, 32:48] = 0
        gu[0, 5, 64:80] = 1e-30
        gu[1, 700, 100] = 0.6
        shard = f"model-{L:05d}.safetensors"
        t = [(f"model.language_model.layers.{L}.mlp.experts.{n}", "BF16", list(a.shape), to_bf16(a).tobytes())
             for n, a in (("gate_up_proj", gu), ("down_proj", dn))]
        C.write_st(os.path.join(d, shard), t)
        wm.update({n: shard for n, *_ in t})
    json.dump({"weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))


def bf16_of(d, L):
    st = C.read_st(os.path.join(d, f"model-{L:05d}.safetensors"))
    get = lambda n: (np.frombuffer(st[f"model.language_model.layers.{L}.mlp.experts.{n}"][2], "<u2").astype(np.uint32) << 16).view(f32)
    return get("gate_up_proj").reshape(N_FAKE, 1024, 2048), get("down_proj").reshape(N_FAKE, 2048, 512)


def run(*args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = Q.main(list(args))
    return rc, out.getvalue()


def test_edge_blocks():
    s2 = np.array([2.0 ** -12], f32)  # tensor amax 2688 * s2 = 0.65625
    w = np.zeros((1, 6, 16), f32)
    w[0, 0] = 0.65625                 # the tensor amax: x = 448 exactly, not saturated
    w[0, 1] = 0                       # all-zero block
    w[0, 2] = 1e-30                   # tiny next to the global: the scale rounds to 0, lifted to the smallest subnormal
    w[0, 3] = 1344 * 2.0 ** -12       # 3 on a 448 grid ...
    w[0, 3, 0] = 1860 * 2.0 ** -12    # ... with amax 1860: only the clamped alpha 1.5 candidate (x = 465) reaches 448
    w[0, 4, ::2], w[0, 4, 1::2] = 0.3, -0.3
    w[0, 5] = -0.0
    for m in ("rtn", "46"):
        pk, sc, e, x, bam, ak = Q.quant(w, s2, Q.alphas_of(m, 11))
        dq = C.dequant(pk[0], sc[0], s2[0])
        assert np.isfinite(dq).all() and np.isfinite(C.E4M3[sc]).all() and (sc >= 1).all() and (sc <= 0x7E).all()
        assert (dq[1] == 0).all() and (pk[0, 1] == 0).all() and (pk[0, 5] == 0).all()
        assert int(((x <= Q.UNDER) & (bam > 0)).sum()) == 1 and sc[0, 2, 0] == 1 and (np.abs(dq[2]) <= 1e-29).all()
        assert sc[0, 0, 0] == 0x7E and x[0, 0, 0] == 448
        assert np.allclose(e.ravel(), ((dq - w[0]) ** 2).sum(1), rtol=1e-5, atol=1e-30)
    assert ak[0, 3, 0] == len(Q.alphas_of("46", 11)) - 1 and x[0, 3, 0] > Q.SAT and sc[0, 3, 0] == 0x7E, (ak, x)
    assert int((x > Q.SAT).sum()) == 1  # counted as saturated
    # a block whose amax is huge next to the global (s2 100x too small): clamped to 448, elements clipped to +-6, counted
    pk, sc, e, x, bam, ak = Q.quant(w[:, :1] * 100, s2, [1.0])
    assert sc.max() == 0x7E and (x > Q.SAT).sum() == 1 and np.isfinite(C.dequant(pk[0], sc[0], s2[0])).all()
    # an all-zero tensor keeps a finite global
    g = f32(1) / Q.s2_of(np.zeros(1, f32))
    assert np.isfinite(g).all() and abs(g[0] / 2688 - 1) < 1e-6
    pk, sc, *_ = Q.quant(np.zeros((1, 2, 32), f32), Q.s2_of(np.zeros(1, f32)), Q.alphas_of("46", 11))
    assert (pk == 0).all() and (sc == 1).all()


def test_alphas():
    a = Q.alphas_of("46", 11)
    assert a[0] == 1.0 and len(a) == 15 and abs(a[1] - 0.75) < 1e-12 and abs(a[10] - 0.975) < 1e-12 and a[-4:] == [1.125, 1.25, 1.375, 1.5]
    assert Q.alphas_of("46", 1) == [1.0, 1.5] and Q.alphas_of("rtn", 11) == [1.0]


def check_out(out, src, layers, tag):
    sums = dict(reversed(l.split("  ")) for l in open(os.path.join(out, "SHA256SUMS")).read().splitlines())
    rep = json.load(open(os.path.join(out, "report.json")))
    assert rep["source"] == tag and [r["layer"] for r in rep["layers"]] == list(layers), rep["source"]
    for L in layers:
        fn = f"experts-layer{L:02d}.safetensors"
        path = os.path.join(out, fn)
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sums[fn]
        st = C.read_st(path)
        want = {f"{C.expert_prefix(L, e)}{p}.{k}": v for e in range(N_FAKE) for p in C.PROJ for k, v in C.spec(p).items()}
        assert sorted(st) == sorted(want) and all([st[n][0], st[n][1]] == list(want[n]) for n in want)
        gu, dn = bf16_of(src, L)
        for e in range(N_FAKE):
            t = lambda p, k: st[f"{C.expert_prefix(L, e)}{p}.{k}"][2]
            g = {p: np.frombuffer(t(p, "weight_global_scale"), "<f4")[0] for p in C.PROJ}
            assert g["gate_proj"] == g["up_proj"] == f32(1) / (f32(np.abs(gu[e]).max()) / f32(2688))
            assert g["down_proj"] == f32(1) / (f32(np.abs(dn[e]).max()) / f32(2688))
            for p, w in (("gate_proj", gu[e, :512]), ("up_proj", gu[e, 512:]), ("down_proj", dn[e])):
                sc = np.frombuffer(t(p, "weight_scale"), np.uint8)
                assert np.isfinite(C.E4M3[sc]).all() and sc.min() >= 1
                dq = C.dequant(np.frombuffer(t(p, "weight_packed"), np.uint8).reshape(C.OURS[p][0]), sc.reshape(C.OURS[p][1]), 1 / np.float64(g[p]))
                err = np.sqrt(((dq - w) ** 2).sum() / (w.astype(np.float64) ** 2).sum())
                assert err < 0.1, (L, e, p, err)
                assert abs(err - rep["layers"][layers.index(L)][p]["rel_err"]) < 0.02


def test_pipeline_resume_and_method_guard():
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "src"), os.path.join(d, "out")
        os.makedirs(src)
        fake_ckpt(src)
        rc, log = run("--local", src, "--out", out, "--method", "46", "--mse-steps", "3", "--layers", "0-1", "--jobs", "2")
        tag = f"local:{os.path.abspath(src)}+46-mse3"
        assert rc == 0, log
        check_out(out, src, [0, 1], tag)
        rec = json.load(open(os.path.join(out, ".done", "experts-layer00.safetensors.json")))
        assert rec["gate_proj"]["underflowed"] == 1 and rec["gate_up_ratio_max"] > 5, rec
        # chunking does not reorder experts
        gu, dn = (np.frombuffer(C.read_st(os.path.join(src, "model-00000.safetensors"))[f"model.language_model.layers.0.mlp.experts.{n}"][2], "<u2").reshape(N_FAKE, *s)
                  for n, s in Q.SRC.items())
        assert Q.quantize_layer(0, gu, dn, [1.0], 2, chunk=1)[0] == Q.quantize_layer(0, gu, dn, [1.0], 1, chunk=2)[0]
        before = {f: open(os.path.join(out, f), "rb").read() for f in os.listdir(out) if f.startswith("experts-")}
        real = Q.quantize_layer
        Q.quantize_layer = lambda *a, **k: (_ for _ in ()).throw(AssertionError("finished layer requantized"))
        try:
            rc, log = run("--local", src, "--out", out, "--method", "46", "--mse-steps", "3", "--layers", "0-1")
        finally:
            Q.quantize_layer = real
        assert rc == 0 and log.count("done, skipped") == 2, log
        assert before == {f: open(os.path.join(out, f), "rb").read() for f in before}
        for args in (("--method", "rtn"), ("--method", "46", "--mse-steps", "11")):
            try:
                run("--local", src, "--out", out, *args, "--layers", "0-1")
                raise AssertionError("method change on the same --out accepted")
            except SystemExit as ex:
                assert "ABORT" in str(ex) and tag in str(ex) or "holds layers" in str(ex), ex
        assert before == {f: open(os.path.join(out, f), "rb").read() for f in before}
        # a shard without its .done (crash between the two) and a truncated shard are both redone
        os.remove(os.path.join(out, ".done", "experts-layer01.safetensors.json"))
        with open(os.path.join(out, "experts-layer00.safetensors"), "r+b") as f:
            f.truncate(1000)
        rc, log = run("--local", src, "--out", out, "--method", "46", "--mse-steps", "3", "--layers", "0-1")
        assert rc == 0 and "done, skipped" not in log
        assert before == {f: open(os.path.join(out, f), "rb").read() for f in before}  # deterministic
        check_out(out, src, [0, 1], tag)


def test_interrupted_run():
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "src"), os.path.join(d, "out")
        os.makedirs(src)
        fake_ckpt(src)
        real, calls = Q.quantize_layer, []

        def boom(L, *a, **k):
            calls.append(L)
            if L == 1:
                raise KeyboardInterrupt
            return real(L, *a, **k)
        Q.quantize_layer = boom
        try:
            run("--local", src, "--out", out, "--method", "rtn", "--layers", "0-1")
            raise AssertionError("no interrupt")
        except KeyboardInterrupt:
            pass
        assert sorted(os.listdir(os.path.join(out, ".done"))) == ["experts-layer00.safetensors.json"]
        assert not os.path.exists(os.path.join(out, "experts-layer01.safetensors"))
        calls.clear()
        try:
            Q.quantize_layer = lambda L, *a, **k: (calls.append(L), real(L, *a, **k))[1]
            rc, log = run("--local", src, "--out", out, "--method", "rtn", "--layers", "0-1")
        finally:
            Q.quantize_layer = real
        assert rc == 0 and calls == [1], (calls, log)
        check_out(out, src, [0, 1], f"local:{os.path.abspath(src)}+rtn")


def fake_curl(src, fail):
    """subprocess.run stand-in for curl -r a-b <url>: serves src/<shard>; fail(shard, a, n) -> bytes to drop (None: all)."""
    n = {"calls": 0}

    def fake(cmd, capture_output=True):
        n["calls"] += 1
        a, b = map(int, cmd[cmd.index("-r") + 1].split("-"))
        shard = cmd[-1].rsplit("/", 1)[1]
        assert f"/resolve/{REV}/" in cmd[-1]
        with open(os.path.join(src, shard), "rb") as f:
            f.seek(a)
            data = f.read(b - a + 1)
        drop = fail(shard, a, n["calls"])
        if drop is None:
            return types.SimpleNamespace(returncode=22, stdout=b"")
        return types.SimpleNamespace(returncode=0 if not drop else 18, stdout=data[:len(data) - drop])
    return fake, n


def test_range_reads():
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "src"), os.path.join(d, "out")
        os.makedirs(src)
        fake_ckpt(src)
        args = ("--repo", "Qwen/Qwen4-35B-A3B", "--revision", REV, "--index", os.path.join(src, "model.safetensors.index.json"),
                "--out", out, "--method", "rtn", "--layers", "0-1")
        seen = set()

        def flaky(shard, a, call):  # every data read of layer 0 comes back short once, then whole; layer 1 always fails
            if shard.endswith("00001.safetensors"):
                return None
            if a in (0, 8):
                return 0  # header reads
            if (shard, a) not in seen:
                seen.add((shard, a))
                return 7
            return 0
        real = C.subprocess.run
        C.subprocess.run, n = fake_curl(src, flaky)
        try:
            rc, log = run(*args)
        finally:
            C.subprocess.run = real
        assert rc == 1 and "layer 1: FAILED, not written" in log and len(seen) == 2, (rc, log, seen)
        assert sorted(os.listdir(os.path.join(out, ".done"))) == ["experts-layer00.safetensors.json"]
        assert sorted(f for f in os.listdir(out) if f.startswith("experts-")) == ["experts-layer00.safetensors"]
        rep = json.load(open(os.path.join(out, "report.json")))
        assert [r["layer"] for r in rep["layers"]] == [0] and open(os.path.join(out, "SHA256SUMS")).read().count("\n") == 1
        C.subprocess.run, n = fake_curl(src, lambda *a: 0)
        try:
            rc, log = run(*args)
        finally:
            C.subprocess.run = real
        assert rc == 0 and "layer 0: done, skipped" in log, log
        check_out(out, src, [0, 1], f"Qwen/Qwen4-35B-A3B@{REV}+rtn")


def main():
    Q.N_EXP = N_FAKE
    bad = []
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            fn()
            print("ok  ", name)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAIL", name, repr(ex))
            bad.append(name)
    print("TESTS", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
