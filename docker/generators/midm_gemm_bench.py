#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Can Qwen4-35B-A3B's BF16 dense linears run faster at the speculative-verify widths M = 32, 40, 80 on an RTX 5090?

Runs inside the served vLLM image on ONE otherwise idle GPU, synthetic tensors only. At c4 / c8 / c16 the target
verifies 4x8 / 8x5 / 16x5 rows. Qwen4's decode-GEMM router (models/qwen4_exp/nvidia/low_latency_gemm.py) and vLLM's
skinny plans stop at 16 rows (skinny_gemm.py refuses M > 16), so above that every dense BF16 linear runs F.linear,
where cuBLAS picks SM80 cutlass kernels (round-5 Kineto: 1.95 / 2.17 / 3.14 ms per step). Per (N, K, M) this times,
against F.linear (the baseline):

  torch   F.linear under preferred_blas_library cublaslt / cublas, with fp32 split-K reduction forced, and the swapped
          problem mm(W, x.T).T                                                              [existing: env / flag]
  fi      flashinfer.mm_bf16 backends the device reports as supported (vLLM routes only N <= 128 to cudnn)  [existing]
  bi      vLLM's batch-invariant persistent Triton matmul                                    [existing, one config]
  router  ll_bf16_gemm's dot-product path, which it picks for K < 2048 (only with --with-dotprod)        [existing]
  skinny  vLLM's CuTe skinny GEMM (CUDA-core FMA, M unrolled) past its 16-row guard, M <= 48   [existing kernel]
  ll      vLLM's CuTe clustered split-K MMA (cute_dsl/_ll_bf16_splitk.py): 16-row M tiles, so any M; sweeps the
          router's (split_k, num_stages) and the constructor's (tile_n, tile_k)                  [existing kernel]
  lt      cuBLASLt through ctypes on the libcublasLt torch loaded: heuristic top-N, then forced split-K  [new code]
  triton  a tl.dot split-K kernel defined here: fp32 accumulate, serial last-CTA or two-pass reduce   [new code]

Method (as skinny_plan_bench.py): each timed call cycles the weight through a pool of copies totalling >= 260 MiB
(2.7x the 96 MB L2), so every call streams its weight from DRAM; triton.testing.do_bench_cudagraph times the pool
loop and the time is divided by the pool size. Each config is warmed and checked against an fp32 reference (max |err|
/ max |ref| < 2e-2), then timed, then re-checked from a CUDA-graph replay into a NaN-filled output; a config failing
either check is invalid and never picked. Per (N, K, M) the baseline, the winner, the best existing-kernel variant
and the best variant without PDL are re-timed in alternation for the BEST line.

Output: one JSON line per measurement (and per CuTe compile); `BEST {...}` per (N, K, M); `MIDM_VERDICT {...}`:
projected saving per target decode step = sum over shapes of (baseline - best) x launches per step, for each M.

    python3 -I midm_gemm_bench.py [--budget-s 900] [--quick] [--shapes hot|all|6144x2048,...] [--m 32,40,80]
"""
import argparse
import ctypes
import ctypes.util
import gc
import json
import math
import os
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.testing import do_bench_cudagraph

os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "0")  # vLLM logs INFO to stdout: keep it out of the JSON stream

TOL = 2e-2
POOL_BYTES = 260 << 20   # 2.7x the 96 MiB L2: a replayed weight cannot stay L2-resident
MAX_POOL = 2048          # tiny weights: bounds the launches per captured pass (32x2048 still reaches 268 MB)
SUSPECT_BPS = 3.0e12     # 1.5x the card's DRAM peak: only a broken capture (or an L2-resident pool) reads faster
LT_WS_BYTES = 32 << 20
SKINNY_MAX_M = 48        # the skinny kernel does M*N*K CUDA-core FMAs; past ~48 rows they outlast the DRAM read

# (N, K) per rank at TP2 -> (launches per target forward, an int or {M: n}; role). Checked against the image's
# models/qwen4_exp/nvidia/{model,hyperconnection,qsa}.py, the 2026-12-06 boot log's plan queries and the round-5 c1
# trace, where the skinny-GEMM grid is N / outputs_per_block at M=8: (6144) x30, (2048) x40, (5248) x10, (128) x40,
# (16) x30, (512) x80 = 512x2048 + 2048x256; cuBLAS (8, 64) x81 = 8192x256; hc_down_silu (1, 33, 6) x80.
HOT = {
    (6144, 2048): (30, "GDN in_proj_qkvz (qkv + z merged)"),
    (2048, 2048): (40, "GDN out_proj x30 + QSA o_proj x10"),
    (8192, 256): (81, "HC input_mix_weight_up: 2 per layer + final mixer (F.linear on SM120 at every M)"),
    (272, 8192): ({80: 80}, "HC down + block inject (merged, padded); M <= 48 runs the fused hc_down_silu instead"),
    (5248, 2048): (10, "QSA q/gate/k/v + indexer q/k (merged)"),
    (512, 2048): (40, "shared-expert gate_up"),
    (2048, 256): (40, "shared-expert down"),
    (256, 2048): (40, "MoE router gate"),
    (32, 2048): (30, "GDN in_proj_ba (merged; aux stream, overlaps in_proj_qkvz)"),
    (1, 2048): (40, "shared-expert gate (N=1; launch count from the code, not seen in the trace)"),
}
# Measured only when named (--shapes NxK or all): not in the verified per-step count.
EXTRA = {
    (4096, 2048): (0, "in the brief as gdn_in_qkv/attn_q x40; merged into 6144x2048 / 5248x2048 in this build"),
    (10240, 2048): (0, "PLE kv_proj (hc_hidden + hidden); PLE layer count not in the repo"),
    (256, 8192): (1, "final HC mixer input_mix_weight_down"),
    (1280, 2048): (0, "queried at boot after the target shapes: DFlash2 drafter?"),
    (2048, 1024): (0, "queried at boot after the target shapes: DFlash2 drafter?"),
    (2048, 3072): (0, "queried at boot after the target shapes: DFlash2 drafter?"),
    (2048, 10240): (0, "queried at boot after the target shapes: DFlash2 drafter?"),
}
# Round-5 Kineto (serve-kit-targets/results/2026-12-06/qwen4-profile/PROFILE.md): dense BF16 GEMM wall, step, ms.
PROFILE = {32: (1.951, 8.73), 40: (2.166, 9.98), 80: (3.142, 13.16)}
FAMILIES = ("torch", "fi", "bi", "router", "skinny", "ll", "lt", "triton")
EXISTING = {"torch", "fi", "bi", "router", "skinny", "ll"}   # kernels already in the image
WEIGHT = {"triton": 2}                                       # trials per round-robin turn
FI_BACKENDS = ("cudnn", "cutlass", "tgv")
# ll_bf16.dispatch on SM120 (no tuned table): _DEFAULT_SPLITK_CONFIG (6, 4), _compile_splitk's tile_n 16, tile_k 256.
LL_ROUTER_DEFAULT = (6, 4, 16, 256)


# Run-wide settings, filled in main().
G = SimpleNamespace(dev=None, sms=170, l2=96 << 20, smem=101376, pdl=True, cc=120, blas="?", quick=False,
                    with_dotprod=False, cute_err="", lt=None, lt_err="", t0=0.0, deadline=0.0)


class FatalCuda(RuntimeError):
    pass


def emit(obj, tag=""):
    print((tag + " " if tag else "") + json.dumps(obj, separators=(",", ":")), flush=True)


_progress = {"t": time.time(), "what": "start"}


def tick(what):
    _progress.update(t=time.time(), what=what)


def start_watchdog(limit_s, on_fatal):
    """A hung kernel blocks the main thread in a CUDA sync: report what ran, print the verdict so far, exit."""
    def run():
        while True:
            time.sleep(5)
            if time.time() - _progress["t"] > limit_s:
                print(f"FATAL watchdog: no progress for {limit_s:.0f}s during {_progress['what']}", flush=True)
                on_fatal()
                os._exit(3)
    threading.Thread(target=run, daemon=True).start()


def cuda_alive():
    try:
        torch.cuda.synchronize()
        return torch.ones(1, device=G.dev).add_(1).item() == 2.0
    except Exception:
        return False


def num(v):
    return float(f"{v:.3e}") if math.isfinite(v) else "nonfinite"


def rel_err(y, ref):
    e = ((y.float() - ref).abs().max() / ref.abs().max()).item()
    return e if math.isfinite(e) else math.inf


def cdiv(a, b):
    return -(-a // b)


def p2(v):
    return 1 << max(0, (v - 1).bit_length())


def bench(fn, pool, rep):
    """Microseconds per GEMM, the weight cycling through `pool` (cold in L2 on every call)."""
    def run():
        for w in pool:
            fn(w)
    try:
        ms = do_bench_cudagraph(run, rep=rep, return_mode="median")
    except TypeError:  # Triton without return_mode
        ms = do_bench_cudagraph(run, rep=rep)
    return ms * 1e3 / len(pool)


def graph_err(fn, w, ref):
    """Error of one graph replay into a NaN-filled output: catches kernels that the capture did not record."""
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = fn(w)
    y.fill_(float("nan"))  # wipes anything the capture ran eagerly
    g.replay()
    torch.cuda.synchronize()
    e = rel_err(y, ref)
    del g
    return e


@dataclass
class Cand:
    family: str
    variant: str
    config: dict
    fn: object = None       # w -> y
    pdl: bool = False       # launched with PDL: back to back in the pool, it prefetches under its predecessor
    nopdl: object = None    # () -> fn of the same kernel without PDL, for the conservative re-time
    key: tuple = ()
    skip: str = ""


@dataclass
class Res:
    cand: Cand
    us: float


_skipped = set()


class Pair:
    def __init__(self, N, K, M, launches, role):
        self.N, self.K, self.M, self.launches, self.role = N, K, M, launches, role
        w = (torch.randn(N, K, device=G.dev) / K ** 0.5).to(torch.bfloat16)
        n = min(MAX_POOL, max(1, cdiv(POOL_BYTES, N * K * 2)))
        self.buf = w.expand(n, N, K).contiguous()  # identical copies: one reference serves every pool entry
        self.pool = list(self.buf.unbind(0))
        self.x = torch.randn(M, K, device=G.dev).to(torch.bfloat16)
        self.ref = (self.x.double() @ w.double().T).float()  # fp64: immune to a TF32 flag set by vLLM's import
        self.out = torch.empty(M, N, device=G.dev, dtype=torch.bfloat16)
        self.part = torch.empty(16 * M * N, device=G.dev, dtype=torch.float32)          # split-K partials, <= 16
        self.lock = torch.zeros(cdiv(M, 16) * cdiv(N, 64), device=G.dev, dtype=torch.int32)  # serial split-K
        self.results, self.tried, self.baseline, self.warm_s = [], 0, None, 0.0
        self.row = {"N": N, "K": K, "M": M, "launches": launches, "pool": n}
        if n * N * K * 2 < 2 * G.l2:
            self.row["l2_resident"] = True

    def measure(self, c, rep):
        row = {**self.row, "family": c.family, "variant": c.variant, "config": c.config}
        if c.skip:
            if (c.variant, c.skip) not in _skipped:
                _skipped.add((c.variant, c.skip))
                emit({**row, "skipped": c.skip})
            return None
        self.tried += 1
        tick(f"{c.variant} {c.config} N={self.N} K={self.K} M={self.M}")
        try:
            self.out.fill_(float("nan"))  # a kernel that writes nothing must not inherit a previous result
            t = time.time()
            y = c.fn(self.pool[0])
            torch.cuda.synchronize()
            self.warm_s += time.time() - t  # first call = Triton compile / library JIT, credited back to the slice
            row["err"] = num(err := rel_err(y, self.ref))
            if not err < TOL:
                emit({**row, "valid": False})
                return None
            us = bench(c.fn, self.pool, rep)
            row.update(median_us=round(us, 2), GBps=round(self.N * self.K * 2 / us / 1e3, 1))
            row["graph_err"] = num(gerr := graph_err(c.fn, self.pool[-1], self.ref))
            if not gerr < TOL:
                emit({**row, "valid": False})
                return None
            if "l2_resident" not in self.row and self.N * self.K * 2 / (us * 1e-6) > SUSPECT_BPS:
                emit({**row, "valid": False, "suspect": "reads faster than DRAM allows"})
                return None
            emit({**row, "valid": True})
            r = Res(c, us)
            self.results.append(r)
            return r
        except Exception as ex:  # unsupported config or shape: recorded, not fatal unless the context is gone
            emit({**row, "error": f"{type(ex).__name__}: {ex}"[:300]})
            if not cuda_alive():
                raise FatalCuda(row.get("variant", "?"))
            return None


# ---------------------------------------------------------------------------------------------------------- torch
def _with_blas(lib, f):
    def g(w):
        prev = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library(lib)
        try:
            return f(w)
        finally:
            torch.backends.cuda.preferred_blas_library(prev)
    return g


def _fp32_reduce(f):
    def g(w):
        m = torch.backends.cuda.matmul
        prev = m.allow_bf16_reduced_precision_reduction
        m.allow_bf16_reduced_precision_reduction = False  # sets cuBLAS's DISALLOW_REDUCED_PRECISION_REDUCTION
        try:
            return f(w)
        finally:
            m.allow_bf16_reduced_precision_reduction = prev
    return g


def fam_torch(p):
    x = p.x
    lin = lambda w: F.linear(x, w)  # noqa: E731
    yield Cand("torch", "torch_cublaslt", {"blas": "cublaslt"}, _with_blas("cublaslt", lin))
    yield Cand("torch", "torch_cublas", {"blas": "cublas"}, _with_blas("cublas", lin))
    yield Cand("torch", "torch_fp32_reduce", {"allow_bf16_reduced_precision_reduction": False}, _fp32_reduce(lin))
    # (N x K)(K x M) is a different cuBLAS problem (m and n swap), so the heuristic may pick another kernel.
    yield Cand("torch", "torch_mm_swapped", {"op": "mm(W, x.T).T.contiguous()"},
               lambda w: torch.mm(w, x.t()).t().contiguous())


# ----------------------------------------------------------------------------------------------------- flashinfer
def fam_fi(p):
    try:
        from flashinfer import mm_bf16
    except Exception as ex:
        yield Cand("fi", "fi", {}, skip=f"flashinfer import: {type(ex).__name__}: {ex}"[:200])
        return
    supported = getattr(mm_bf16, "is_backend_supported", None)
    for be in FI_BACKENDS:
        if supported is not None:
            try:
                ok = bool(supported(be, G.cc))
            except Exception:
                ok = None
            if ok is False:
                yield Cand("fi", "fi_" + be, {"backend": be}, skip=f"mm_bf16.is_backend_supported({be!r}, {G.cc}) "
                                                                     "is False")
                continue
        # vLLM's cuda_flashinfer_bf16_gemm passes the weight as W.T and pdl = is_arch_support_pdl() (True here).
        for pdl in dict.fromkeys((G.pdl, False)):
            yield Cand("fi", "fi_" + be, {"backend": be, "pdl": pdl},
                       lambda w, be=be, pdl=pdl: mm_bf16(p.x, w.t(), bias=None, pdl=pdl, out_dtype=torch.bfloat16,
                                                         backend=be), pdl=pdl)


# ---------------------------------------------------------------------------------------- vLLM's shipped Triton/ll
def fam_bi(p):
    try:
        from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    except Exception as ex:
        yield Cand("bi", "vllm_batch_invariant", {}, skip=f"import: {type(ex).__name__}: {ex}"[:200])
        return
    yield Cand("bi", "vllm_batch_invariant", {"kernel": "matmul_persistent"},
               lambda w: linear_batch_invariant(p.x, w))


def fam_router(p):
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm, ll_bf16_gemm_kernel
        key = ll_bf16_gemm_kernel.dispatch(M=p.M, K=p.K, N=p.N, output_dtype=torch.bfloat16)
    except Exception as ex:
        yield Cand("router", "ll_dotprod", {}, skip=f"ll_bf16: {type(ex).__name__}: {ex}"[:200])
        return
    if key.backend != "dotprod":
        return  # its split-K pick is ll_splitk's router_default config
    if not G.with_dotprod:
        yield Cand("router", "ll_dotprod", {}, skip="ll_bf16 sends K < 2048 to the CUDA-core dot-product kernel: one "
                   "CTA per output column re-reads all of A (N*M*K*2 B of L2 traffic per call) and the compile unrolls "
                   "M; --with-dotprod runs it")
        return
    yield Cand("router", "ll_dotprod", {"bs": key.bs}, lambda w: ll_bf16_gemm(p.x, w, torch.bfloat16))


# ------------------------------------------------------------------------------------------- vLLM's CuTe kernels
_CUTE = {}


def _cu_stream():
    from cuda.bindings.driver import CUstream
    return CUstream(torch.cuda.current_stream().cuda_stream)  # the capture stream inside a graph


def _ll_compile(sk, ns, tn, tk, pdl):
    """As ll_bf16.LLBf16Gemm._compile_splitk (shape-dynamic M, N, K), with tile_n / tile_k / PDL exposed."""
    import cutlass.cute as cute
    from cutlass import BFloat16
    from vllm.model_executor.kernels.linear.cute_dsl._ll_bf16_splitk import LLBf16SplitK
    from vllm.model_executor.kernels.linear.cute_dsl._ll_router_common import make_fake_gemm_tensors
    a, b, c = make_fake_gemm_tensors(M=cute.sym_int(), K=cute.sym_int(), N=cute.sym_int(), a_dtype=torch.bfloat16,
                                     b_dtype=torch.bfloat16, divisibility=8, output_dtype=torch.bfloat16)
    gemm = LLBf16SplitK(out_dtype=BFloat16, tile_n=tn, tile_k=tk, num_stages=ns, num_dma_warps=4, split_k=sk,
                        use_pdl=pdl)
    return cute.compile(gemm, a, b, c, _cu_stream(), options="--enable-tvm-ffi")


def _skinny_compile(M, bs, opb, ku, vw, regs, pdl):
    """As skinny_gemm.ShapeDynamicSkinnyGemm._compile, for num_rows past its 16-row guard, K dynamic (one compile
    serves K = 256 / 2048 / 8192) and the -maxrregcount exposed (64 as shipped spills at 32+ rows)."""
    import cutlass
    import cutlass.cute as cute
    from quack.compile_utils import make_fake_tensor
    from vllm.model_executor.kernels.linear.cute_dsl._skinny_gemm import CuteSkinnyGemm
    et = cutlass.BFloat16
    n, k = cute.sym_int(divisibility=opb), cute.sym_int(divisibility=bs * vw)
    a = make_fake_tensor(et, (M, k), divisibility=vw)
    b = make_fake_tensor(et, (n, k), divisibility=vw)
    c = make_fake_tensor(et, (M, n), divisibility=1)
    r = make_fake_tensor(et, (M, n), divisibility=1)
    kern = CuteSkinnyGemm(element_type=et, num_rows=M, block_size=bs, outputs_per_block=opb, vector_width=vw,
                          k_unroll=ku, has_residual=False, use_pdl=pdl, static_k=None)
    return cute.compile(kern, a, b, r, c, _cu_stream(),
                        options=f"--enable-tvm-ffi --ptxas-options -maxrregcount={regs}")


def cute_kernel(kind, cfg, pdl, compile_ok=True):
    key = (kind, cfg, pdl)
    if key not in _CUTE and compile_ok:
        tick(f"compile {kind} {cfg} pdl={pdl}")
        t = time.time()
        row = {"phase": "compile", "variant": kind, "config": list(cfg), "pdl": pdl}
        try:
            _CUTE[key] = (_ll_compile if kind == "ll" else _skinny_compile)(*cfg, pdl)
            emit({**row, "compile_s": round(time.time() - t, 1)})
        except Exception as ex:
            _CUTE[key] = None
            emit({**row, "error": f"{type(ex).__name__}: {ex}"[:300]})
            if not cuda_alive():
                raise FatalCuda(f"compile {kind} {cfg}")
    return _CUTE.get(key)


def ll_smem(sk, ns, tn, tk):
    # staged A (16 rows) + B tiles, mbarriers, per-MMA-warp reduction, split-K partials (LLBf16SplitK.kernel)
    return ns * (16 + tn) * tk * 2 + ns * 16 + 4 * 16 * tn * 4 + sk * 16 * tn * 4 + 1024


def ll_grid():
    if G.quick:
        g = [LL_ROUTER_DEFAULT, (8, 4, 16, 256), (4, 2, 32, 256), (1, 4, 16, 256), (2, 4, 16, 128)]
    else:
        g = [LL_ROUTER_DEFAULT]
        g += [(sk, ns, tn, 256) for tn in (16, 32) for sk in (2, 4, 6, 8) for ns in (2, 4)]
        g += [(1, 2, 16, 256), (1, 4, 16, 256)]                       # K = 256 has one 256-wide K tile
        g += [(sk, ns, 16, 128) for sk in (1, 2, 4) for ns in (2, 4)]
        g += [(2, 4, 16, 64), (4, 4, 16, 64)]
    return [c for c in dict.fromkeys(g) if ll_smem(*c) <= G.smem]


def skinny_grid():
    # (block_size, outputs_per_block, k_unroll, vector_width, maxrregcount); bs * vw = 256 divides every K here
    g = [(64, 1, 2, 4, 128), (128, 2, 1, 2, 128), (64, 1, 2, 4, 64)]
    return g[:1] if G.quick else g


def fam_ll(p):
    if G.cute_err:
        yield Cand("ll", "ll_splitk", {}, skip=G.cute_err)
        return
    for cfg in ll_grid():
        sk, ns, tn, tk = cfg
        # Split-K CTA z owns K tiles z, z+sk, ...: with sk > K/tk a CTA owns none, yet its producer primes a stage
        # nobody consumes and producer_tail never returns (a hang, not an error).
        if p.K % tk or sk > p.K // tk:
            continue
        k = cute_kernel("ll", cfg, G.pdl, compile_ok=False)  # compiled in the precompile phase or not at all
        if k is None:
            continue
        conf = {"split_k": sk, "num_stages": ns, "tile_n": tn, "tile_k": tk, "pdl": G.pdl}
        if cfg == LL_ROUTER_DEFAULT:
            conf["router_default"] = True
        yield Cand("ll", "ll_splitk", conf, _ll_fn(k, p), pdl=G.pdl, key=cfg,
                   nopdl=lambda cfg=cfg: _ll_fn(cute_kernel("ll", cfg, False), p))


def _ll_fn(k, p):
    if k is None:
        return None
    x, out = p.x, p.out

    def f(w):
        k(x, w, out, _cu_stream(), 1.0)
        return out
    return f


def fam_skinny(p):
    if G.cute_err:
        yield Cand("skinny", "skinny_unguarded", {}, skip=G.cute_err)
        return
    if p.M > SKINNY_MAX_M:
        yield Cand("skinny", "skinny_unguarded", {}, skip=f"M > {SKINNY_MAX_M}: M*N*K CUDA-core FMAs outlast the "
                   "weight's DRAM read")
        return
    for cfg in skinny_grid():
        bs, opb, ku, vw, regs = cfg
        if p.K % (bs * vw) or p.N % opb:
            continue
        full = (p.M, *cfg)
        k = cute_kernel("skinny", full, G.pdl, compile_ok=False)
        if k is None:
            continue
        conf = {"block_size": bs, "outputs_per_block": opb, "k_unroll": ku, "vector_width": vw,
                "maxrregcount": regs, "pdl": G.pdl}
        yield Cand("skinny", "skinny_unguarded", conf, _skinny_fn(k, p), pdl=G.pdl, key=full,
                   nopdl=lambda full=full: _skinny_fn(cute_kernel("skinny", full, False), p))


def _skinny_fn(k, p):
    if k is None:
        return None
    x, out = p.x, p.out

    def f(w):
        k(x, w, out, out, _cu_stream())  # residual argument = output when there is no residual (skinny_gemm.py)
        return out
    return f


# ---------------------------------------------------------------------------------------------- cuBLASLt (ctypes)
class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heur(ctypes.Structure):
    _fields_ = [("algo", _Algo), ("workspaceSize", ctypes.c_size_t), ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float), ("reserved", ctypes.c_int * 4)]


class Lt:
    """cuBLASLt on the libcublasLt torch already loaded: the algo choice torch does not expose."""
    COMPUTE_32F, R_32F, R_16BF = 68, 0, 14
    DESC_TRANSA, DESC_TRANSB, PREF_MAX_WORKSPACE = 3, 4, 1
    CFG_SPLITK, CFG_REDUCTION = 2, 3
    CFG = {"id": 0, "tile": 1, "splitk": 2, "reduction": 3, "swizzle": 4, "custom": 5, "stages": 6}

    def __init__(self):
        path = None
        with open("/proc/self/maps") as f:  # the copy torch loaded (wheel path), not whatever ld.so would find
            for line in f:
                parts = line.split(maxsplit=5)
                if len(parts) == 6 and "/libcublasLt.so" in parts[5]:
                    path = parts[5].strip()
                    break
        L = self.L = ctypes.CDLL(path or ctypes.util.find_library("cublasLt"))
        vp, sz, P = ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER
        sig = {
            "cublasLtCreate": [P(vp)],
            "cublasLtMatmulDescCreate": [P(vp), ctypes.c_int, ctypes.c_int],
            "cublasLtMatmulDescSetAttribute": [vp, ctypes.c_int, vp, sz],
            "cublasLtMatrixLayoutCreate": [P(vp), ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64],
            "cublasLtMatmulPreferenceCreate": [P(vp)],
            "cublasLtMatmulPreferenceSetAttribute": [vp, ctypes.c_int, vp, sz],
            "cublasLtMatmulAlgoGetHeuristic": [vp, vp, vp, vp, vp, vp, vp, ctypes.c_int, P(_Heur), P(ctypes.c_int)],
            "cublasLtMatmulAlgoCheck": [vp, vp, vp, vp, vp, vp, P(_Algo), P(_Heur)],
            "cublasLtMatmulAlgoConfigGetAttribute": [P(_Algo), ctypes.c_int, vp, sz, P(sz)],
            "cublasLtMatmulAlgoConfigSetAttribute": [P(_Algo), ctypes.c_int, vp, sz],
            "cublasLtMatmul": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, P(_Algo), vp, sz, vp],
        }
        for name, args in sig.items():
            getattr(L, name).argtypes, getattr(L, name).restype = args, ctypes.c_int
        self.h, self.pref = vp(), vp()
        self._ck(L.cublasLtCreate(ctypes.byref(self.h)), "Create")
        self._ck(L.cublasLtMatmulPreferenceCreate(ctypes.byref(self.pref)), "PreferenceCreate")
        ws = ctypes.c_uint64(LT_WS_BYTES)
        self._ck(L.cublasLtMatmulPreferenceSetAttribute(self.pref, self.PREF_MAX_WORKSPACE, ctypes.addressof(ws), 8),
                 "PreferenceSetAttribute")
        self.ws = torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=G.dev)
        self.one, self.zero = ctypes.c_float(1.0), ctypes.c_float(0.0)  # host scalars, read at launch/capture
        self.problems = {}

    @staticmethod
    def _ck(st, what):
        if st:
            raise RuntimeError(f"cublasLt{what} status {st}")

    def problem(self, M, N, K):
        """Row-major Y = X W^T as column-major Y^T (N x M) = op_T(W as K x N) @ X^T (K x M): torch's own TN call."""
        if (M, N, K) not in self.problems:
            L, vp = self.L, ctypes.c_void_p
            desc = vp()
            self._ck(L.cublasLtMatmulDescCreate(ctypes.byref(desc), self.COMPUTE_32F, self.R_32F), "MatmulDescCreate")
            for attr, op in ((self.DESC_TRANSA, 1), (self.DESC_TRANSB, 0)):
                v = ctypes.c_int32(op)
                self._ck(L.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.addressof(v), 4), "MatmulDescSetAttribute")
            lay = []
            for rows, cols, ld in ((K, N, K), (K, M, K), (N, M, N)):
                h = vp()
                self._ck(L.cublasLtMatrixLayoutCreate(ctypes.byref(h), self.R_16BF, rows, cols, ld), "LayoutCreate")
                lay.append(h)
            self.problems[(M, N, K)] = (desc, *lay)
        return self.problems[(M, N, K)]

    def heuristics(self, prob, n):
        desc, a, b, c = prob
        res, cnt = (_Heur * n)(), ctypes.c_int(0)
        self._ck(self.L.cublasLtMatmulAlgoGetHeuristic(self.h, desc, a, b, c, c, self.pref, n, res, ctypes.byref(cnt)),
                 "MatmulAlgoGetHeuristic")
        return [(_Algo.from_buffer_copy(res[i].algo), res[i].wavesCount) for i in range(cnt.value) if res[i].state == 0]

    def force(self, prob, algo, splitk, scheme):
        """The same algo with splitK / reduction scheme set; None if cuBLASLt rejects it or it needs more workspace."""
        desc, a, b, c = prob
        a2 = _Algo.from_buffer_copy(algo)
        for attr, val in ((self.CFG_SPLITK, splitk), (self.CFG_REDUCTION, scheme)):
            v = ctypes.c_uint32(val)
            if self.L.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(a2), attr, ctypes.addressof(v), 4):
                return None
        r = _Heur()
        if self.L.cublasLtMatmulAlgoCheck(self.h, desc, a, b, c, c, ctypes.byref(a2), ctypes.byref(r)):
            return None
        return a2 if r.workspaceSize <= LT_WS_BYTES else None

    def describe(self, algo):
        out = {}
        for name, attr in self.CFG.items():
            v, n = ctypes.c_uint32(0), ctypes.c_size_t(0)
            if not self.L.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), attr, ctypes.addressof(v), 4,
                                                               ctypes.byref(n)):
                out[name] = v.value
        return out

    def fn(self, prob, algo, x, out):
        L, h, (desc, a, b, c) = self.L, self.h, prob
        alpha, beta, ws = ctypes.addressof(self.one), ctypes.addressof(self.zero), self.ws.data_ptr()

        def f(w):
            self._ck(L.cublasLtMatmul(h, desc, alpha, w.data_ptr(), a, x.data_ptr(), b, beta, out.data_ptr(), c,
                                      out.data_ptr(), c, ctypes.byref(algo), ws, LT_WS_BYTES,
                                      torch.cuda.current_stream().cuda_stream), "Matmul")
            return out
        return f


def fam_lt(p):
    if G.lt is None and not G.lt_err:
        try:
            G.lt = Lt()
        except Exception as ex:
            G.lt_err = f"cuBLASLt via ctypes: {type(ex).__name__}: {ex}"[:200]
    if G.lt is None:
        yield Cand("lt", "cublaslt_algo", {}, skip=G.lt_err)
        return
    lt, seen = G.lt, set()
    prob = lt.problem(p.M, p.N, p.K)
    heur = lt.heuristics(prob, 8 if G.quick else 16)

    def cand(algo, extra):
        if bytes(algo) in seen:  # the opaque algo struct is the config: equal bytes, same kernel
            return None
        seen.add(bytes(algo))
        return Cand("lt", "cublaslt_algo", {**lt.describe(algo), **extra}, lt.fn(prob, algo, p.x, p.out))

    for i, (algo, waves) in enumerate(heur):
        if c := cand(algo, {"rank": i, "waves": round(waves, 2)}):
            yield c
    if G.quick:
        return
    # Heuristic picks with split-K forced: 2 = fp32 partials in the workspace + a reduce kernel, 1 = in place.
    for algo, _ in heur[:2]:
        for sk in (2, 4, 8, 16):
            for scheme in (2, 1):
                a2 = lt.force(prob, algo, sk, scheme)
                if a2 is not None and (c := cand(a2, {"forced": True})):
                    yield c


# --------------------------------------------------------------------------------------------- Triton fallback
@triton.jit
def _splitk_mm(X, W, Y, P, LOCK, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr, SERIAL: tl.constexpr):
    """Y[M, N] = X[M, K] @ W[N, K]^T in bf16, fp32 accumulate. Program (m, n, k-split) with m fastest, so the CTAs
    that share a weight tile run back to back and the extra M tiles read it from L2."""
    pid_m, pid_n, pid_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k_len = K // SPLIT_K  # the host guarantees K % (SPLIT_K * BK) == 0: no K masks, full-width loads
    rk = pid_k * k_len + tl.arange(0, BK)
    xp = X + rm[:, None] * K + rk[None, :]
    wp = W + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, k_len, BK):
        a = tl.load(xp, mask=rm[:, None] < M, other=0.0)
        b = tl.load(wp, mask=rn[:, None] < N, other=0.0, eviction_policy="evict_first")  # read once per call
        acc = tl.dot(a, tl.trans(b), acc)
        xp += BK
        wp += BK
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    offs = rm[:, None] * N + rn[None, :]
    if SPLIT_K == 1:
        tl.store(Y + offs, acc.to(tl.bfloat16), mask=mask)
    else:
        tl.store(P + pid_k * M * N + offs, acc, mask=mask)
        if SERIAL:
            # One launch, no atomics on data: the last CTA of the tile (counter) sums the partials in split order,
            # so the result is deterministic, then re-arms the counter for the next launch or graph replay.
            tl.debug_barrier()
            tile = pid_m * tl.num_programs(1) + pid_n
            seen = tl.atomic_add(LOCK + tile, 1, sem="acq_rel", scope="gpu")
            if seen == SPLIT_K - 1:
                tot = tl.zeros((BM, BN), dtype=tl.float32)
                for s in tl.static_range(SPLIT_K):
                    tot += tl.load(P + s * M * N + offs, mask=mask, other=0.0, cache_modifier=".cg")
                tl.store(Y + offs, tot.to(tl.bfloat16), mask=mask)
                tl.atomic_xchg(LOCK + tile, 0)


@triton.jit
def _splitk_reduce(P, Y, MN, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * MN + offs, mask=mask, other=0.0)
    tl.store(Y + offs, acc.to(tl.bfloat16), mask=mask)


def tri_smem(BM, BN, BK, ns):
    return ns * (BM + BN) * BK * 2  # Triton's own matmul pruning estimate


def tri_cand(p, cfg):
    BM, BN, BK, SK, mode, nw, ns = cfg
    M, N, K = p.M, p.N, p.K
    grid = (cdiv(M, BM), cdiv(N, BN), SK)
    x, out, part, lock, serial = p.x, p.out, p.part, p.lock, mode == "serial"
    lock.zero_()  # a counter left armed by an earlier failure would make the wrong CTA reduce

    def f(w):
        _splitk_mm[grid](x, w, out, part, lock, M, N, K, BM=BM, BN=BN, BK=BK, SPLIT_K=SK, SERIAL=serial,
                         num_warps=nw, num_stages=ns)
        if mode == "twopass":
            _splitk_reduce[(cdiv(M * N, 1024),)](part, out, M * N, SPLIT_K=SK, BLOCK=1024, num_warps=4)
        return out
    conf = {"BM": BM, "BN": BN, "BK": BK, "SPLIT_K": SK, "reduce": mode, "num_warps": nw, "num_stages": ns}
    return Cand("triton", "triton_splitk", conf, f, key=cfg)


def fam_triton(p):
    # tl.arange needs power-of-two extents: BLOCK_M 48 / 80 / 96 become one 64 / 128 tile with masked rows, or
    # 2-3 half-size tiles whose extra weight reads hit L2.
    M, N, K = p.M, p.N, p.K
    top = max(16, p2(M))
    stage_a = []
    for BM in ([top] if G.quick else sorted({top, max(16, top // 2)})):
        for BN in (64, 128):
            for BK in ((128,) if G.quick else (64, 128)):
                for SK in (1, 2, 4, 8, 16):
                    if K % (SK * BK):
                        continue
                    nw = 8 if BM * BN >= 8192 else 4
                    ns = next((s for s in (3, 2) if tri_smem(BM, BN, BK, s) <= G.smem), None)
                    if ns is None:
                        continue
                    ctas = cdiv(M, BM) * cdiv(N, BN) * SK
                    # Most promising first (about two CTAs per SM to stream the weight), in case the slice ends.
                    prio = abs(math.log2(ctas / (2 * G.sms)))
                    stage_a.append((prio, (BM, BN, BK, SK, "serial" if SK > 1 else "direct", nw, ns)))
    done = set()
    for _, cfg in sorted(stage_a):
        done.add(cfg)
        yield tri_cand(p, cfg)
    if G.quick:
        return
    # Refine the three fastest: warps / stages, and the two-pass reduce in place of the serial one.
    best = sorted((r for r in p.results if r.cand.family == "triton"), key=lambda r: r.us)[:3]
    for r in best:
        BM, BN, BK, SK, mode, nw0, ns0 = r.cand.key
        alts = [(BM, BN, BK, SK, mode, nw, ns) for nw, ns in ((4, 2), (4, 3), (4, 4), (8, 2), (8, 3), (8, 4))
                if tri_smem(BM, BN, BK, ns) <= G.smem]
        if SK > 1:
            alts.append((BM, BN, BK, SK, "twopass", nw0, ns0))
        for cfg in alts:
            if cfg not in done:
                done.add(cfg)
                yield tri_cand(p, cfg)


FAMILY_GENS = {"torch": fam_torch, "fi": fam_fi, "bi": fam_bi, "router": fam_router, "skinny": fam_skinny,
               "ll": fam_ll, "lt": fam_lt, "triton": fam_triton}


# ------------------------------------------------------------------------------------------------------ driver
def run_pair(p, families, stop, rep):
    """Baseline, then round-robin over the families until `stop` (plus the pair's first-call compile time, so the
    shape that pays the Triton compiles at a new M is not cut short): a short slice still samples every family."""
    base = Cand("torch", "baseline", {"op": "F.linear", "blas": G.blas}, lambda w: F.linear(p.x, w))
    p.baseline = p.measure(base, rep)
    if p.baseline is None:
        return False
    queue = [[f, FAMILY_GENS[f](p)] for f in families]
    while queue:
        for entry in list(queue):
            fam, gen = entry
            for _ in range(WEIGHT.get(fam, 1)):
                if time.time() >= min(stop + p.warm_s, G.deadline):
                    p.truncated = True
                    return True
                try:
                    c = next(gen)
                except StopIteration:
                    queue.remove(entry)
                    break
                except FatalCuda:
                    raise
                except Exception as ex:  # a family's setup failed for this shape
                    emit({**p.row, "family": fam, "error": f"generator: {type(ex).__name__}: {ex}"[:300]})
                    queue.remove(entry)
                    break
                p.measure(c, rep)
    p.truncated = False
    return True


def confirm(p, rounds, rep):
    """Re-time baseline, winner, best existing kernel, best without PDL (and the winner's no-PDL twin) in
    alternation; returns the summary used by BEST and the verdict."""
    rs = p.results
    best = min(rs, key=lambda r: r.us)
    existing = min((r for r in rs if r.cand.family in EXISTING), key=lambda r: r.us)
    nopdl = min((r for r in rs if not r.cand.pdl), key=lambda r: r.us)
    twin = None
    if best.cand.pdl and best.cand.nopdl is not None:
        fn = best.cand.nopdl()
        if fn is not None:
            c = best.cand
            twin = p.measure(Cand(c.family, c.variant + "_nopdl", {**c.config, "pdl": False}, fn, key=c.key), rep)
    entries = []
    for r in (p.baseline, best, existing, nopdl, twin):
        if r is not None and all(r is not e for e in entries):
            entries.append(r)
    times = {id(r): [] for r in entries}
    for _ in range(rounds):
        for r in entries:
            tick(f"confirm {r.cand.variant} N={p.N} K={p.K} M={p.M}")
            times[id(r)].append(bench(r.cand.fn, p.pool, rep))
    t = {id(r): statistics.median(times[id(r)]) for r in entries}
    us = lambda r: t[id(r)]  # noqa: E731
    desc = lambda r: {"variant": r.cand.variant, "family": r.cand.family, "config": r.cand.config,  # noqa: E731
                      "us": round(us(r), 2)}
    base_us = us(p.baseline)
    best_r = min(entries, key=us)
    nopdl_us = min(us(r) for r in (nopdl, twin) if r is not None)
    summary = {"base": base_us, "best": min(base_us, us(best_r)), "existing": min(base_us, us(existing)),
               "nopdl": min(base_us, nopdl_us)}
    emit({"N": p.N, "K": p.K, "M": p.M, "launches": p.launches, "role": p.role, "pool": len(p.pool),
          "baseline_us": round(base_us, 2), "best": desc(best_r), "best_existing": desc(existing),
          "best_nopdl_us": round(nopdl_us, 2), "speedup": round(base_us / us(best_r), 3),
          "saving_us_per_step": round(max(0.0, base_us - us(best_r)) * p.launches, 1),
          "tried": p.tried, "valid": len(rs), "truncated": p.truncated}, "BEST")
    return summary


def verdict(plan, summary):
    out = {}
    for M in sorted({m for _, _, m, _, _ in plan}):
        rows = [(N, K, L) for N, K, m, L, _ in plan if m == M and L > 0]
        done = [(N, K, L, summary[(N, K, M)]) for N, K, L in rows if (N, K, M) in summary]

        def tot(key):
            return round(sum(L * s[key] for _, _, L, s in done) / 1e3, 3)

        def save(key):
            return round(sum(L * max(0.0, s["base"] - s[key]) for _, _, L, s in done) / 1e3, 3)
        d = {"baseline_ms": tot("base"), "best_ms": tot("best"), "saving_ms": save("best"),
             "saving_existing_ms": save("existing"), "saving_nopdl_ms": save("nopdl"),
             "by_shape_us": {f"{N}x{K}": round(L * max(0.0, s["base"] - s["best"]), 1) for N, K, L, s in done},
             "missing": [f"{N}x{K}" for N, K, L in rows if (N, K, M) not in summary]}
        if M in PROFILE:
            dense, step = PROFILE[M]
            d.update(profile_dense_ms=dense, profile_step_ms=step,
                     saving_pct_of_step=round(100 * d["saving_ms"] / step, 1))
        out[f"M{M}"] = d
    out["elapsed_s"] = round(time.time() - G.t0)
    emit(out, "MIDM_VERDICT")


def select_shapes(spec):
    if spec in ("hot", "all"):
        table = {**HOT, **(EXTRA if spec == "all" else {})}
        return [(N, K, L, role, spec == "all") for (N, K), (L, role) in table.items()]
    shapes = []
    for s in spec.split(","):
        N, K = (int(v) for v in s.lower().split("x"))
        L, role = {**HOT, **EXTRA}.get((N, K), (0, "user shape"))
        shapes.append((N, K, L, role, True))  # named shapes run even with no launches counted
    return shapes


def main():
    ap = argparse.ArgumentParser(description="Mid-M BF16 GEMM microbench for Qwen4-35B-A3B on SM120")
    ap.add_argument("--budget-s", type=float, default=900, help="wall-clock cap; BEST and the verdict still print")
    ap.add_argument("--quick", action="store_true", help="small sweeps, short timings")
    ap.add_argument("--shapes", default="hot", help="hot (default), all (adds unverified extras) or NxK,NxK,...")
    ap.add_argument("--m", default="32,40,80")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rep-ms", type=float, default=None, help="do_bench_cudagraph rep while sweeping")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--with-dotprod", action="store_true", help="also run ll_bf16's dot-product path where it picks it")
    ap.add_argument("--watchdog-s", type=float, default=600)
    a = ap.parse_args()
    G.t0 = time.time()
    G.deadline = G.t0 + a.budget_s
    G.quick, G.with_dotprod = a.quick, a.with_dotprod
    G.dev = torch.device(a.device if not a.device.isdigit() else f"cuda:{a.device}")
    torch.cuda.set_device(G.dev)
    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(G.dev)
    cap = torch.cuda.get_device_capability(G.dev)
    G.sms, G.cc = props.multi_processor_count, cap[0] * 10 + cap[1]
    G.l2 = getattr(props, "L2_cache_size", G.l2)
    G.smem = getattr(props, "shared_memory_per_block_optin", G.smem)
    G.pdl = cap[0] >= 9  # vLLM's is_arch_support_pdl
    G.blas = getattr(torch.backends.cuda.preferred_blas_library(), "name", "?")
    rep = a.rep_ms or (5 if a.quick else 10)
    confirm_rep, rounds = (15, 2) if a.quick else (40, 3)
    families = [f for f in a.families.split(",") if f in FAMILY_GENS]
    Ms = [int(m) for m in a.m.split(",")]

    try:
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
        import quack.compile_utils  # noqa: F401
        from cuda.bindings.driver import CUstream  # noqa: F401
        from vllm.model_executor.kernels.linear.cute_dsl import _ll_bf16_splitk, _skinny_gemm  # noqa: F401
    except Exception as ex:
        G.cute_err = f"CuTe DSL unavailable: {type(ex).__name__}: {ex}"[:200]

    free, total = torch.cuda.mem_get_info(G.dev)
    versions = {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda}
    for mod in ("flashinfer", "cutlass", "vllm"):
        try:
            versions[mod] = getattr(__import__(mod), "__version__", "?")
        except Exception:
            versions[mod] = None
    emit({"device": torch.cuda.get_device_name(G.dev), "capability": list(cap), "sms": G.sms, "l2_MiB": G.l2 >> 20,
          "smem_optin": G.smem, "mem_used_GiB": round((total - free) / 2**30, 1), "versions": versions,
          "blas_default": G.blas, "TORCH_BLAS_PREFER_CUBLASLT": os.environ.get("TORCH_BLAS_PREFER_CUBLASLT"),
          "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
          "pdl": G.pdl, "cute": G.cute_err or "ok", "budget_s": a.budget_s, "quick": a.quick, "rep_ms": rep,
          "families": families, "pool_MiB": POOL_BYTES >> 20, "tol": TOL}, "HEADER")
    if cap != (12, 0):
        print(f"WARN capability {cap}: the shape table and the verdict's profile numbers are for an RTX 5090 (12, 0)",
              flush=True)
    if total - free > 2 << 30:
        print(f"WARN {(total - free) / 2**30:.1f} GiB already in use on this GPU: timings assume an idle card",
              flush=True)

    plan = []
    for N, K, L, role, named in select_shapes(a.shapes):
        for M in Ms:
            n = L.get(M, 0) if isinstance(L, dict) else L
            if n or named:
                plan.append((N, K, M, n, role))
    summary = {}
    start_watchdog(a.watchdog_s, lambda: verdict(plan, summary))

    try:
        # CuTe compiles are shape-independent (M is fixed only for skinny): pay them once, capped at 35 % of the budget.
        if not G.cute_err:
            until = G.t0 + 0.35 * a.budget_s
            units = []
            if "ll" in families:
                units += [("ll", cfg) for cfg in ll_grid()]
            if "skinny" in families:
                units += [("skinny", (M, *cfg)) for M in sorted(set(Ms)) if M <= SKINNY_MAX_M for cfg in skinny_grid()]
            for kind, cfg in units:
                if time.time() > until:
                    emit({"phase": "compile", "variant": kind, "config": list(cfg), "skipped": "compile budget"})
                    continue
                cute_kernel(kind, cfg, G.pdl)

        for i, (N, K, M, L, role) in enumerate(plan):
            now = time.time()
            if now >= G.deadline:
                emit({"N": N, "K": K, "M": M, "launches": L, "role": role, "skipped": "budget"}, "BEST")
                continue
            # Fair share of what is left, minus the confirm re-times.
            stop = now + (G.deadline - now) / (len(plan) - i) - (2.0 if a.quick else 4.0)
            tick(f"setup N={N} K={K} M={M}")
            p = Pair(N, K, M, L, role)
            if run_pair(p, families, stop, rep):
                summary[(N, K, M)] = confirm(p, rounds, confirm_rep)
            else:
                emit({"N": N, "K": K, "M": M, "launches": L, "role": role, "skipped": "baseline failed"}, "BEST")
            del p
            gc.collect()  # result closures reference the pair: free its 272 MB pool before the next one
            torch.cuda.empty_cache()
    except FatalCuda as ex:
        print(f"FATAL CUDA context lost after {ex}; verdict covers the shapes finished so far", flush=True)
        verdict(plan, summary)
        sys.exit(2)
    verdict(plan, summary)
    print("DONE", f"{time.time() - G.t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
