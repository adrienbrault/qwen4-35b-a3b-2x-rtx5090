#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Route Qwen4's BF16 linears at the speculative-verify widths (24-80 rows) to vLLM's CuTe split-K GEMM or,
where flan's microbench found it faster, to the bench's own Triton split-K kernel.

    python3 -I make_llgemm_midm_overlay.py <flan overlay/low_latency_gemm.py (make_llgemm_overlay.py's output)> <out.py>

Why: Qwen4's decode-GEMM router (models/qwen4_exp/nvidia/low_latency_gemm.py, `_qwen4_exp_low_latency_gemm`) sends a
planned (N, K) to the CuTe skinny GEMM only up to 16 rows; above that it runs F.linear, where cuBLAS picks SM80
cutlass tiles. With DFlash2 drafting 7 tokens for 1-4 requests and 4 for 5-16
(`num_speculative_tokens_per_batch_size [[1,4,7],[5,16,4]]`), the target verifies 4x8 = 32, 8x5 = 40 and 16x5 = 80
rows at 4, 8 and 16 running requests; all three are CUDA-graph capture sizes (the 2026-12-06 qwen4-profile boot log:
FULL graphs at 8/16/24/32 and 5..80 step 5). tools/midm_gemm_bench.py (RTX 5090, cold weights, PDL on, every config
checked against an fp64 reference and re-checked from a graph replay; qwen4-bench/bench-gpu1.log, BEST lines) found
the image's own clustered split-K kernel (model_executor/kernels/linear/cute_dsl/_ll_bf16_splitk.py) faster than
cuBLAS per launch at these (N, K, M), listed in MIDM below.

Reach: the router only sees layers whose quant_method `enable_qwen4_exp_low_latency_gemm` swapped, i.e. shapes in
QWEN4_EXP_SM120_GEMM_PLANS. On SM120 that includes the MoE router gate (GateLinear runs its tier-7 fallback,
ReplicatedLinear.forward -> quant_method.apply, because its specialised tiers need SM90/SM100 and out_dtype stays
None), the shared-expert gate_up, GDN in_proj_ba (on the aux stream, overlapped with in_proj_qkvz) and the GDN
out_proj / QSA o_proj; for the Triton routes also GDN in_proj_qkvz (MergedColumnParallelLinear, main stream) and the
QSA q/gate/k/v + indexer q/k GEMM (Qwen4ExpQSAQKVIndexerLinear, a MergedColumnParallelLinear; fused when LoRA is off
and the model is unquantized), both LinearBase.forward -> quant_method.apply. The shared-expert down projection
(2048, 256) is not in that table: it stays on vLLM's generic hook (layers/utils.py cuda_unquantized_gemm ->
torch.ops.vllm.cuda_skinny_unquantized_gemm, flan's skinny_gemm_plans.py for M = 1/2/4/8, F.linear above), which this
overlay does not touch. The generator asserts both.

The overlay adds QWEN4_EXP_SM120_MIDM_GEMM_PLANS {(N, K): {M: (split_k, num_stages, tile_n, tile_k)}} and, after the
skinny plan misses, dispatches an exact (N, K, M) match on compute capability (12, 0) to the split-K kernel; every
other (N, K, M) still runs F.linear, the skinny plans are untouched. The kernels are compiled at boot through the
CuTe-DSL warmup registry (model_executor/warmup/cutedsl_warmup.py), as ShapeDynamicSkinnyGemm.request_warmup_configs
does for the skinny configs; the dispatch never compiles (a missing kernel logs a warning and runs F.linear).
Numerics: MMA accumulation, the per-warp and the cross-CTA (DSMEM) split-K reductions are all fp32, with one bf16
rounding at the store, as cuBLAS's bf16 GEMM with fp32 accumulation; only the summation order changes.

Triton routes: QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS {(N, K): {M: (BM, BN, BK, SPLIT_K, num_warps, num_stages)}}, the
(N, K, M) in TRITON below, where the bench's triton_splitk variant beat what runs there today (cuBLAS: none of them is
on the split-K kernel) by >= 5 % per launch. Dispatch: skinny plan -> split-K table -> Triton table -> F.linear; an
(N, K, M) is in at most one of the two mid-M tables (asserted). The kernels are midm_gemm_bench.py's _splitk_mm and
_splitk_reduce, copied verbatim from that file at generation time (renamed _flan_*), launched as its tri_cand does for
the 'direct' (SPLIT_K 1) and 'twopass' reduces, never 'serial'. Numerics: tl.dot accumulates in fp32; SPLIT_K 1
rounds each tile to bf16 once at its store; 'twopass' stores fp32 partials in a per-call buffer and a second kernel
sums them in fp32, in split order (deterministic), and rounds to bf16 once: the split-K kernel's class. Triton never
compiles under CUDA-graph capture: the same CuTe-DSL warmup provider launches every routed (N, K, M) once on zero
tensors of that exact shape through the serving launcher (same M, N, K ints, constexprs, launch options, dtypes; all
pointers 16-byte aligned, which the dispatch requires of x and the weight and fresh allocations are), so the cache
key serving computes is the one warmup compiled and loaded; the dispatch only launches a route the warmup recorded
(else a warning and F.linear).

FLAN_LLGEMM_MIDM=0 gives exactly the input's dispatch (no extra compile); unset or 1 turns it on; anything else fails
the boot. FLAN_LLGEMM_MIDM_TRITON=0 drops only the Triton routes (no Triton warmup either): exactly the dispatch of
the split-K-only overlay; unset or 1 keeps them (when FLAN_LLGEMM_MIDM is on); anything else fails the boot. Each edit
is asserted against the input text.
"""
import ast
import re
import sys
from pathlib import Path

MARK = "# flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py)"
SKINNY_MAX_M = 16  # skinny_gemm.py refuses more rows
SM120_SMEM = 101376  # dynamic shared memory per block on the RTX 5090

# (N, K) per TP2 rank -> (role, launches per target forward, {M: ((split_k, num_stages, tile_n, tile_k), cuBLAS us,
# split-K us)}), per launch from bench-gpu1.log's BEST lines (best in-image kernel = ll_splitk).
MIDM = {
    (2048, 2048): ("GDN out_proj x30 + QSA o_proj x10", 40, {
        32: ((1, 4, 16, 128), 7.37, 6.63),
    }),
    (512, 2048): ("shared-expert gate_up", 40, {
        32: ((2, 4, 16, 128), 4.97, 2.87),
        40: ((1, 4, 16, 256), 4.99, 3.40),
        80: ((2, 2, 32, 256), 5.46, 4.41),
    }),
    (256, 2048): ("MoE router gate (GateLinear tier 7 on SM120)", 40, {
        32: ((2, 4, 16, 256), 3.79, 2.36),
        40: ((2, 4, 16, 256), 4.73, 2.52),
        80: ((2, 4, 16, 128), 4.76, 3.01),
    }),
    (32, 2048): ("GDN in_proj_ba (aux stream, overlaps in_proj_qkvz)", 30, {
        32: ((2, 4, 16, 256), 4.01, 2.27),
        40: ((2, 4, 16, 256), 2.77, 2.27),
        80: ((2, 4, 16, 256), 4.11, 2.30),
    }),
}
# (N, K) -> (role, launches per target forward, {M: ((BM, BN, BK, SPLIT_K, reduce, num_warps, num_stages), cuBLAS us,
# Triton us, note)}): the bench's triton_splitk config tuple (tri_cand's cfg) and per-launch times. From
# bench-gpu1.log's BEST lines (re-timed in alternation with the baseline) where Triton was the winner; where it was
# not, both times are bench-gpu1.jsonl sweep medians of the same run (the note says so). Left out: (2048, 2048) M=32,
# Triton 6.24 us vs 6.63 us on the routed split-K kernel (-5.9 %): moving it would change the FLAN_LLGEMM_MIDM_TRITON=0
# dispatch; (5248, 2048) M=80, Triton 15.01 us vs cuBLAS 15.27 us (sweep, -1.7 %).
TRITON = {
    (2048, 2048): ("GDN out_proj x30 + QSA o_proj x10", 40, {
        40: ((32, 64, 128, 2, "twopass", 4, 3), 11.71, 7.33, ""),
        80: ((64, 64, 64, 2, "twopass", 4, 3), 12.84, 9.08,
             "sweep medians; a cuBLASLt algo was faster still (8.98 us), out of reach from Python"),
    }),
    (6144, 2048): ("GDN in_proj_qkvz (main stream; in_proj_ba overlaps it on the aux stream)", 30, {
        32: ((32, 64, 64, 1, "direct", 4, 4), 16.75, 15.24, ""),
        40: ((64, 64, 64, 1, "direct", 4, 4), 16.83, 15.61, ""),
        80: ((64, 64, 64, 4, "twopass", 4, 3), 24.82, 22.02, ""),
    }),
    (5248, 2048): ("QSA q/gate/k/v + indexer q/k (merged)", 10, {
        32: ((16, 64, 128, 1, "direct", 4, 3), 14.01, 13.11, ""),
        40: ((32, 64, 128, 1, "direct", 8, 3), 15.84, 13.54, ""),
    }),
}
# 2026-12-07: the verify widths between those rows, as run by the served schedule (CUDA-graph capture sizes 24 and
# 25..75 step 5: 3 requests x 8 rows, 5-15 requests x 5 rows), from serve-kit-targets/results/2026-12-07/
# qwen4-gemm-widths/round1 (BEST lines and sweep medians, picked by tools/midm_pick.py into midm-pick.txt there:
# >= 5 % per launch against cuBLAS, the split-K kernel on a tie within 3 %). FLAN_LLGEMM_MIDM_WIDTHS=0 drops them.
MIDM_WIDTHS = {
    (512, 2048): ('shared-expert gate_up', 40, {
        24: ((2, 4, 16, 128), 5.16, 2.98),
        25: ((2, 4, 16, 128), 5.17, 2.97),
        30: ((2, 4, 16, 128), 5.18, 3.00),
        35: ((1, 4, 16, 256), 5.21, 3.54),
        45: ((1, 4, 16, 256), 5.21, 3.76),
        50: ((1, 4, 16, 256), 5.21, 4.03),
        55: ((1, 4, 16, 256), 5.02, 3.88),
        60: ((1, 4, 16, 256), 5.02, 3.95),
        65: ((2, 2, 32, 256), 5.47, 4.30),
        70: ((2, 2, 32, 256), 5.47, 4.34),
        75: ((2, 2, 32, 256), 5.48, 4.37),
    }),
    (256, 2048): ('MoE router gate (GateLinear tier 7 on SM120)', 40, {
        24: ((2, 4, 16, 256), 3.86, 2.42),
        25: ((2, 4, 16, 256), 3.87, 2.42),
        30: ((2, 4, 16, 256), 3.93, 2.42),
        35: ((2, 4, 16, 256), 4.92, 2.62),
        45: ((2, 4, 16, 256), 4.92, 2.67),
        50: ((2, 4, 16, 128), 3.89, 2.81),
        55: ((2, 4, 16, 128), 3.77, 2.70),
        60: ((2, 4, 16, 128), 3.77, 2.72),
        65: ((2, 4, 16, 128), 4.73, 2.89),
        70: ((2, 4, 16, 128), 4.73, 2.94),
        75: ((2, 4, 16, 128), 4.74, 2.97),
    }),
    (32, 2048): ('GDN in_proj_ba (aux stream, overlaps in_proj_qkvz)', 30, {
        24: ((2, 4, 16, 256), 3.55, 2.36),
        25: ((2, 4, 16, 256), 3.55, 2.36),
        30: ((2, 4, 16, 256), 3.57, 2.36),
        35: ((2, 4, 16, 128), 2.89, 2.38),
        45: ((2, 4, 16, 256), 2.89, 2.39),
        50: ((2, 4, 16, 256), 3.79, 2.39),
        55: ((2, 4, 16, 256), 3.62, 2.28),
        60: ((2, 4, 16, 256), 3.61, 2.28),
        65: ((2, 4, 16, 256), 3.64, 2.29),
        70: ((2, 4, 16, 256), 3.64, 2.29),
        75: ((2, 4, 16, 256), 3.64, 2.30),
    }),
}
TRITON_WIDTHS = {
    (2048, 2048): ('GDN out_proj x30 + QSA o_proj x10', 40, {
        24: ((16, 64, 128, 1, 'direct', 4, 4), 7.78, 6.61, ''),
        25: ((16, 64, 128, 1, 'direct', 4, 4), 7.79, 6.61, ''),
        30: ((16, 64, 128, 1, 'direct', 4, 4), 7.79, 6.60, ''),
        35: ((32, 64, 128, 2, 'twopass', 4, 3), 12.17, 7.76, ''),
        45: ((32, 64, 128, 2, 'twopass', 4, 3), 8.77, 7.83, ''),
        50: ((32, 64, 128, 2, 'twopass', 4, 3), 8.83, 7.85, ''),
        55: ((32, 64, 128, 2, 'twopass', 4, 3), 8.24, 7.42, ''),
        60: ((32, 64, 128, 2, 'twopass', 4, 3), 8.24, 7.48, ''),
        65: ((64, 64, 64, 2, 'twopass', 4, 3), 12.73, 9.01, 'sweep medians'),
        70: ((64, 64, 64, 2, 'twopass', 4, 3), 12.76, 9.05, 'sweep medians'),
        75: ((64, 64, 64, 2, 'twopass', 4, 3), 12.81, 9.06, 'sweep medians'),
    }),
    (6144, 2048): ('GDN in_proj_qkvz (main stream; in_proj_ba overlaps it on the aux stream)', 30, {
        24: ((32, 64, 64, 1, 'direct', 4, 4), 17.50, 16.02, ''),
        25: ((32, 64, 64, 1, 'direct', 4, 4), 17.34, 16.07, ''),
        30: ((32, 64, 64, 1, 'direct', 4, 3), 17.50, 16.06, ''),
        35: ((64, 64, 64, 1, 'direct', 4, 4), 24.30, 16.65, ''),
        45: ((64, 64, 64, 1, 'direct', 4, 4), 17.89, 16.64, ''),
        50: ((64, 64, 64, 1, 'direct', 4, 4), 17.86, 16.66, ''),
        55: ((64, 64, 64, 1, 'direct', 4, 4), 16.87, 15.57, ''),
        60: ((64, 64, 64, 1, 'direct', 4, 4), 17.20, 15.55, ''),
        65: ((64, 64, 64, 2, 'twopass', 4, 3), 24.91, 21.14, ''),
        70: ((64, 64, 64, 2, 'twopass', 4, 3), 24.89, 21.17, ''),
        75: ((64, 64, 64, 2, 'twopass', 4, 3), 24.90, 21.36, ''),
    }),
    (5248, 2048): ('QSA q/gate/k/v + indexer q/k (merged)', 10, {
        24: ((16, 64, 64, 1, 'direct', 4, 4), 14.76, 13.93, ''),
        25: ((16, 64, 64, 1, 'direct', 4, 4), 14.83, 13.94, ''),
        30: ((16, 64, 64, 1, 'direct', 4, 4), 14.85, 13.93, ''),
        35: ((32, 64, 64, 1, 'direct', 4, 4), 16.68, 14.35, ''),
        45: ((32, 64, 128, 1, 'direct', 8, 3), 17.22, 14.40, ''),
        50: ((32, 64, 64, 1, 'direct', 4, 4), 17.28, 14.43, ''),
        55: ((32, 64, 64, 1, 'direct', 8, 4), 16.48, 13.69, ''),
        60: ((32, 64, 128, 1, 'direct', 8, 3), 16.65, 13.72, ''),
        65: ((64, 64, 128, 1, 'direct', 4, 3), 15.51, 14.73, 'sweep medians'),
    }),
}
FIRST_ROWS = (32, 40, 80)  # the rows before MIDM_WIDTHS / TRITON_WIDTHS, kept under FLAN_LLGEMM_MIDM_WIDTHS=0
for _table, _extra in ((MIDM, MIDM_WIDTHS), (TRITON, TRITON_WIDTHS)):
    for _shape, (_role, _launches, _plan) in _extra.items():
        assert not set(_plan) & set(FIRST_ROWS), f"{_shape}: a width table repeats a first row"
        if _shape in _table:
            assert _table[_shape][1] == _launches, _shape
            _table[_shape][2].update(_plan)
        else:
            _table[_shape] = (_role, _launches, dict(_plan))
# Measured faster but never routed through _qwen4_exp_low_latency_gemm (see the docstring).
UNREACHABLE = {(2048, 256): "shared-expert down, x40: M=32 cuBLAS 2.64 us -> 2.17 us split-K (1, 2, 16, 128), "
                            "2.08 us Triton; M=40 cuBLAS 2.62 us -> 2.40 us Triton"}
BENCH = Path(__file__).with_name("midm_gemm_bench.py")
TRITON_KERNELS = ("_splitk_mm", "_splitk_reduce")


def check_config(n, k, m, cfg):
    """The kernel's own limits (LLBf16SplitK): a violation hangs, drops K blocks or fails to launch."""
    sk, ns, tn, tk = cfg
    assert m > SKINNY_MAX_M, f"{(n, k, m)}: the skinny plans own M <= {SKINNY_MAX_M}"
    assert k % tk == 0, f"{(n, k)}: K not a multiple of tile_k {tk}"
    assert 1 <= sk <= k // tk, f"{(n, k)}: split_k {sk} > K tiles {k // tk} (a CTA without K tiles hangs)"
    assert (tk // 16) % 4 == 0, f"tile_k {tk}: k-blocks must split evenly over the 4 MMA warps"
    assert tn % 8 == 0 and (16 * tn) % 128 == 0, f"tile_n {tn}: epilogue needs 16 * tile_n over 128 threads"
    smem = ns * (16 + tn) * tk * 2 + ns * 16 + 4 * 16 * tn * 4 + sk * 16 * tn * 4 + 1024
    assert smem <= SM120_SMEM, f"{cfg}: {smem} B of shared memory"


def check_triton_config(n, k, m, cfg):
    """_splitk_mm's launch contract (tri_cand): a violation reads past K or leaves output tiles unwritten."""
    bm, bn, bk, sk, mode, nw, ns = cfg
    assert m > SKINNY_MAX_M, f"{(n, k, m)}: the skinny plans own M <= {SKINNY_MAX_M}"
    assert mode == ("direct" if sk == 1 else "twopass"), f"{cfg}: only 'direct' (SPLIT_K 1) and 'twopass' are routed"
    assert k % (sk * bk) == 0, f"{(n, k)}: K not a multiple of SPLIT_K * BK (the kernel has no K masks)"
    assert all(v >= 16 and v & (v - 1) == 0 for v in (bm, bn, bk)), f"{cfg}: tl.arange / tl.dot tiles"
    assert nw in (4, 8) and ns in (2, 3, 4), f"{cfg}: outside the bench's sweep"
    smem = ns * (bm + bn) * bk * 2  # the bench's tri_smem estimate
    assert smem <= SM120_SMEM, f"{cfg}: {smem} B of shared memory"


def triton_kernels_text():
    """midm_gemm_bench.py's two @triton.jit kernels as that file has them, renamed _flan_*: the text it timed."""
    src = BENCH.read_text()
    lines = src.splitlines(keepends=True)
    defs = {node.name: node for node in ast.parse(src).body if isinstance(node, ast.FunctionDef)}
    out = []
    for name in TRITON_KERNELS:
        node = defs[name]
        assert [ast.unparse(d) for d in node.decorator_list] == ["triton.jit"], f"{name}: not a plain @triton.jit"
        text = "".join(lines[node.decorator_list[0].lineno - 1:node.end_lineno])
        assert text.count(f"def {name}(") == 1, f"{name}: defined or named more than once"
        out.append(text.replace(f"def {name}(", f"def _flan{name}(", 1))
    return "\n\n".join(out).rstrip("\n")


def sm120_plan_shapes(s):
    start = s.index("QWEN4_EXP_SM120_GEMM_PLANS: dict[")
    block = s[start:s.index("\n}\n", start)]
    return {(int(a), int(b)) for a, b in re.findall(r"^    \((\d+), (\d+)\): \{$", block, re.M)}


def table_text():
    lines = ["QWEN4_EXP_SM120_MIDM_GEMM_PLANS: dict[tuple[int, int], dict[int, _FlanLLSplitK]] = {"]
    for (n, k), (role, launches, plan) in MIDM.items():
        lines += [f"    # {role}, x{launches} per target forward.", f"    ({n}, {k}): {{"]
        for m, ((sk, ns, tn, tk), cublas, ll) in sorted(plan.items()):
            lines.append(f"        {m}: _FlanLLSplitK(split_k={sk}, num_stages={ns}, tile_n={tn}, tile_k={tk}),"
                         f"  # cuBLAS {cublas:.2f} us -> {ll:.2f} us")
        lines.append("    },")
    return "\n".join(lines + ["}"])


def triton_table_text():
    lines = ["QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS: dict[tuple[int, int], dict[int, _FlanTritonSplitK]] = {"]
    for (n, k), (role, launches, plan) in TRITON.items():
        lines += [f"    # {role}, x{launches} per target forward.", f"    ({n}, {k}): {{"]
        for m, ((bm, bn, bk, sk, _, nw, ns), cublas, tri, note) in sorted(plan.items()):
            if note:
                lines.append(f"        # M={m}: {note}.")
            lines.append(f"        {m}: _FlanTritonSplitK(BM={bm}, BN={bn}, BK={bk}, SPLIT_K={sk}, num_warps={nw}, "
                         f"num_stages={ns}),  # cuBLAS {cublas:.2f} -> {tri:.2f} us")
        lines.append("    },")
    return "\n".join(lines + ["}"])


BLOCK = '''\
# flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py): speculative-verify widths past the skinny GEMM's
# 16 rows (4x8 = 32, 8x5 = 40, 16x5 = 80 at 4, 8 and 16 requests) run vLLM's CuTe clustered split-K MMA kernel
# (cute_dsl/_ll_bf16_splitk.py: fp32 accumulation and split-K reduction, one bf16 rounding) instead of cuBLAS, on
# SM120 only and at exactly the listed (N, K, M); everything else keeps the dispatch above. Configs and per-launch
# times: tools/midm_gemm_bench.py on an RTX 5090, serve-kit-targets/results/2026-12-06/qwen4-bench/bench-gpu1.log.
# Where that bench's own Triton tl.dot split-K kernel beat cuBLAS by >= 5 %, the (N, K, M) runs it instead
# (QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS; an (N, K, M) is in one of the two tables at most): fp32 accumulation, fp32
# partials summed in split order by a second kernel, one bf16 rounding. Dispatch: split-K table, Triton table, F.linear.
# FLAN_LLGEMM_MIDM=0: the previous dispatch exactly (no extra compile); unset or 1: on.
# FLAN_LLGEMM_MIDM_TRITON=0: the split-K table alone (no Triton warmup); unset or 1: both tables.
# FLAN_LLGEMM_MIDM_WIDTHS=0: only the 32 / 40 / 80-row entries (the dispatch before the 2026-12-07 widths, and
# no warmup for the others); unset or 1: every listed width.
import os
from functools import lru_cache, partial
from typing import NamedTuple

from vllm.model_executor.kernels.linear.cute_dsl._ll_router_common import (
    current_cuda_stream,
    cute_context,
    make_fake_gemm_tensors,
    use_pdl,
)
from vllm.triton_utils import tl, triton


class _FlanLLSplitK(NamedTuple):
    split_k: int
    num_stages: int
    tile_n: int
    tile_k: int


@TABLE@

_FLAN_MIDM_PLANS_BY_CAPABILITY: dict[tuple[int, int], dict[tuple[int, int], dict[int, _FlanLLSplitK]]] = {
    (12, 0): QWEN4_EXP_SM120_MIDM_GEMM_PLANS,
}
_FLAN_MIDM_COMPILED: dict[_FlanLLSplitK, object] = {}


# _splitk_mm and _splitk_reduce from flan/qwen4-35b/tools/midm_gemm_bench.py (its triton_splitk variant), copied
# verbatim by the generator; only the names gain the _flan prefix.
@KERNELS@


class _FlanTritonSplitK(NamedTuple):
    """midm_gemm_bench.py's triton_splitk config. SPLIT_K 1 is its 'direct' reduce (each tile rounded to bf16 once
    at its store); SPLIT_K > 1 its 'twopass' reduce (fp32 partials, summed in split order by _flan_splitk_reduce)."""

    BM: int
    BN: int
    BK: int
    SPLIT_K: int
    num_warps: int
    num_stages: int


_FlanTritonRoute = tuple[int, int, int, _FlanTritonSplitK]  # (N, K, M, config)

@TRITON_TABLE@

_FLAN_MIDM_TRITON_PLANS_BY_CAPABILITY: dict[tuple[int, int], dict[tuple[int, int], dict[int, _FlanTritonSplitK]]] = {
    (12, 0): QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS,
}
_FLAN_MIDM_TRITON_WARMED: set[_FlanTritonRoute] = set()


def _flan_midm_widths(plans: dict) -> dict:
    """FLAN_LLGEMM_MIDM_WIDTHS=0 keeps only the first rows (@FIRST_ROWS@) of a table."""
    flag = os.environ.get("FLAN_LLGEMM_MIDM_WIDTHS", "1")
    if flag not in ("0", "1"):
        raise ValueError(f"FLAN_LLGEMM_MIDM_WIDTHS must be 0 or 1, not {flag!r}")
    if flag == "1":
        return plans
    kept = {shape: {m: c for m, c in plan.items() if m in @FIRST_ROWS@} for shape, plan in plans.items()}
    return {shape: plan for shape, plan in kept.items() if plan}


@lru_cache(maxsize=1)
def _flan_midm_plans() -> dict[tuple[int, int], dict[int, _FlanLLSplitK]]:
    flag = os.environ.get("FLAN_LLGEMM_MIDM", "1")
    if flag not in ("0", "1"):
        raise ValueError(f"FLAN_LLGEMM_MIDM must be 0 or 1, not {flag!r}")
    if flag == "0":
        return {}
    return _flan_midm_widths(_FLAN_MIDM_PLANS_BY_CAPABILITY.get(current_platform.get_device_capability(), {}))


@lru_cache(maxsize=1)
def _flan_midm_triton_plans() -> dict[tuple[int, int], dict[int, _FlanTritonSplitK]]:
    flag = os.environ.get("FLAN_LLGEMM_MIDM_TRITON", "1")
    if flag not in ("0", "1"):
        raise ValueError(f"FLAN_LLGEMM_MIDM_TRITON must be 0 or 1, not {flag!r}")
    # FLAN_LLGEMM_MIDM=0 (or a GPU without the split-K table) turns these routes off with the rest.
    if flag == "0" or not _flan_midm_plans():
        return {}
    return _flan_midm_widths(_FLAN_MIDM_TRITON_PLANS_BY_CAPABILITY.get(current_platform.get_device_capability(), {}))


def _flan_midm_compile(config: _FlanLLSplitK) -> None:
    """As ll_bf16.LLBf16Gemm._compile_splitk (shape-dynamic M, N, K; PDL as the platform allows) with bf16 output
    and tile_n / tile_k exposed: the invocation tools/midm_gemm_bench.py validated on SM120."""
    if config in _FLAN_MIDM_COMPILED:
        return
    cute, _ = cute_context()
    from cutlass import BFloat16

    from vllm.model_executor.kernels.linear.cute_dsl._ll_bf16_splitk import LLBf16SplitK

    a, b, c = make_fake_gemm_tensors(
        M=cute.sym_int(),
        K=cute.sym_int(),
        N=cute.sym_int(),
        a_dtype=torch.bfloat16,
        b_dtype=torch.bfloat16,
        divisibility=8,
        output_dtype=torch.bfloat16,
    )
    gemm = LLBf16SplitK(
        out_dtype=BFloat16,
        tile_n=config.tile_n,
        tile_k=config.tile_k,
        num_stages=config.num_stages,
        num_dma_warps=4,
        split_k=config.split_k,
        use_pdl=use_pdl(),
    )
    _FLAN_MIDM_COMPILED[config] = cute.compile(
        gemm, a, b, c, current_cuda_stream(), options="--enable-tvm-ffi"
    )


def _flan_triton_splitk(x: torch.Tensor, weight: torch.Tensor, config: _FlanTritonSplitK) -> torch.Tensor:
    """x @ weight.T as midm_gemm_bench.py's tri_cand launches it, reduce 'direct' (SPLIT_K 1) or 'twopass' (fp32
    partials in a buffer of this call, so concurrent streams share nothing), never 'serial'. The warmup runs this same
    function: its launches carry the argument kinds, constexprs and launch options serving's do."""
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    # SPLIT_K 1 never reads P and SERIAL=False never reads LOCK: they get a tensor of this call, unread.
    part = out if config.SPLIT_K == 1 else torch.empty(config.SPLIT_K * m * n, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(m, config.BM), triton.cdiv(n, config.BN), config.SPLIT_K)
    _flan_splitk_mm[grid](
        x, weight, out, part, part, m, n, k, BM=config.BM, BN=config.BN, BK=config.BK, SPLIT_K=config.SPLIT_K,
        SERIAL=False, num_warps=config.num_warps, num_stages=config.num_stages,
    )
    if config.SPLIT_K > 1:
        _flan_splitk_reduce[(triton.cdiv(m * n, 1024),)](
            part, out, m * n, SPLIT_K=config.SPLIT_K, BLOCK=1024, num_warps=4
        )
    return out


def _flan_midm_triton_warm(n: int, k: int, m: int, config: _FlanTritonSplitK) -> None:
    """One launch at the routed (N, K, M) on zero tensors, before CUDA-graph capture: Triton compiles and loads both
    kernels for the specialisation serving computes (same M, N, K ints, constexprs, launch options and dtypes; every
    pointer 16-byte aligned, as fresh allocations are and _flan_midm_layout_ok requires of x and the weight)."""
    route = (n, k, m, config)
    if route in _FLAN_MIDM_TRITON_WARMED:
        return
    x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
    weight = torch.zeros((n, k), dtype=torch.bfloat16, device="cuda")
    _flan_triton_splitk(x, weight, config)
    _FLAN_MIDM_TRITON_WARMED.add(route)


class _FlanMidmWarmup:
    """CuTe-DSL warmup provider (model_executor/warmup/cutedsl_warmup.py), as ShapeDynamicSkinnyGemm's: the
    configs compile, and the Triton routes run once, in kernel_warmup, before CUDA-graph capture."""

    def __init__(self) -> None:
        self._configs: set[_FlanLLSplitK] = set()
        self._triton_routes: set[_FlanTritonRoute] = set()
        self._registered = False

    def request(self, configs: set[_FlanLLSplitK], triton_routes: set[_FlanTritonRoute]) -> None:
        self._configs.update(configs)
        self._triton_routes.update(triton_routes)
        if self._registered:
            return
        from vllm.model_executor.warmup.cutedsl_warmup import (
            register_cutedsl_warmup_provider,
        )

        register_cutedsl_warmup_provider(self)
        self._registered = True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        return tuple(
            CuTeDSLCompileUnit(
                name="flan ll_bf16 split-K GEMM (verify widths)",
                key=("flan-ll-bf16-splitk-midm", config),
                compile=partial(_flan_midm_compile, config),
            )
            for config in sorted(self._configs)
        ) + tuple(
            CuTeDSLCompileUnit(
                name="flan Triton split-K GEMM (verify widths)",
                key=("flan-triton-splitk-midm", route),
                compile=partial(_flan_midm_triton_warm, *route),
            )
            for route in sorted(self._triton_routes)
        )


_FLAN_MIDM_WARMUP = _FlanMidmWarmup()  # module-level: the warmup registry holds providers weakly


def _flan_midm_layout_ok(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Both mid-M kernels: 2-D row-major bf16 operands on one GPU, 16-byte aligned bases."""
    return (
        not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and _is_packed_row_major(weight)
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


def _flan_midm_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """A listed (N, K, M) on the split-K kernel; None (the caller tries the Triton table) for anything else."""
    plan = _flan_midm_plans().get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if config is None:
        return None
    shape = (weight.shape[0], weight.shape[1], x.shape[0])
    kernel = _FLAN_MIDM_COMPILED.get(config)
    if kernel is None:
        # Never compile here (this runs under CUDA-graph capture): the warmup provider compiles every routed config.
        _flan_logger.warning_once(
            "flan midm: (%d, %d) M=%d: split-K %s not compiled yet, F.linear for this call", *shape, str(config)
        )
        return None
    if not _flan_midm_layout_ok(x, weight):
        _flan_logger.warning_once("flan midm: (%d, %d) M=%d: input layout unsupported, F.linear", *shape)
        return None
    _flan_logger.info_once("flan midm: (%d, %d) M=%d on ll_bf16 split-K %s", *shape, str(config))
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    kernel(x, weight, out, current_cuda_stream(), 1.0)
    return out


def _flan_midm_triton_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """A listed (N, K, M) on the Triton split-K kernel; None (the caller runs F.linear) for anything else."""
    plan = _flan_midm_triton_plans().get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if config is None:
        return None
    shape = (weight.shape[0], weight.shape[1], x.shape[0])
    if (*shape, config) not in _FLAN_MIDM_TRITON_WARMED:
        # Never JIT here (this runs under CUDA-graph capture): the warmup provider ran every routed (N, K, M) once.
        _flan_logger.warning_once(
            "flan midm: (%d, %d) M=%d: Triton split-K %s not warmed up, F.linear for this call", *shape, str(config)
        )
        return None
    if not _flan_midm_layout_ok(x, weight):
        _flan_logger.warning_once("flan midm: (%d, %d) M=%d: input layout unsupported, F.linear", *shape)
        return None
    _flan_logger.info_once("flan midm: (%d, %d) M=%d on Triton split-K %s", *shape, str(config))
    return _flan_triton_splitk(x, weight, config)


'''

EDITS = [
    (
        "def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n",
        None,  # BLOCK + this line, filled in main()
    ),
    (
        "        return shape_dynamic_skinny_gemm(x, weight, config)\n"
        "    return torch.nn.functional.linear(x, weight)\n",
        "        return shape_dynamic_skinny_gemm(x, weight, config)\n"
        f"    {MARK}: listed verify widths, CuTe then Triton split-K.\n"
        "    out = _flan_midm_gemm(x, weight)\n"
        "    if out is None:\n"
        "        out = _flan_midm_triton_gemm(x, weight)\n"
        "    if out is not None:\n"
        "        return out\n"
        "    return torch.nn.functional.linear(x, weight)\n",
    ),
    (
        "    warmup_configs: set[SkinnyGemmConfig] = set()\n",
        "    warmup_configs: set[SkinnyGemmConfig] = set()\n"
        f"    midm_configs: set[_FlanLLSplitK] = set()  {MARK}\n"
        f"    midm_triton: set[_FlanTritonRoute] = set()  {MARK}\n",
    ),
    (
        "        warmup_configs.update(plan.values())\n",
        "        warmup_configs.update(plan.values())\n"
        f"        {MARK}: split-K configs, Triton routes.\n"
        "        midm_plan = _flan_midm_plans().get((weight.shape[0], weight.shape[1]))\n"
        "        if midm_plan:\n"
        "            midm_configs.update(midm_plan.values())\n"
        "            _flan_logger.info_once(\n"
        "                \"flan qwen4 midm split-K plan (%d, %d) rows %s\", weight.shape[0], weight.shape[1],\n"
        "                str(sorted(midm_plan)))\n"
        "        triton_plan = _flan_midm_triton_plans().get((weight.shape[0], weight.shape[1]))\n"
        "        if triton_plan:\n"
        "            midm_triton.update((weight.shape[0], weight.shape[1], m, c) for m, c in triton_plan.items())\n"
        "            _flan_logger.info_once(\n"
        "                \"flan qwen4 midm Triton split-K plan (%d, %d) rows %s\", weight.shape[0], weight.shape[1],\n"
        "                str(sorted(triton_plan)))\n",
    ),
    (
        "    if warmup_configs:\n"
        "        shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)\n",
        "    if warmup_configs:\n"
        "        shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)\n"
        f"    if midm_configs or midm_triton:  {MARK}\n"
        "        _FLAN_MIDM_WARMUP.request(midm_configs, midm_triton)\n",
    ),
]


def block_text():
    text = BLOCK
    text = text.replace("@FIRST_ROWS@", repr(FIRST_ROWS))  # in the widths filter's docstring and body
    for mark, fill in (("@TABLE@", table_text()), ("@TRITON_TABLE@", triton_table_text()),
                       ("@KERNELS@", triton_kernels_text())):  # the kernels last: their text is not scanned again
        assert text.count(mark) == 1, mark
        text = text.replace(mark, fill)
    return text


def main():
    src, out = sys.argv[1:3]
    s = open(src).read()
    assert "make_llgemm_overlay.py" in s, "expected flan's low_latency_gemm.py overlay (make_llgemm_overlay.py)"
    assert "    (12, 0): QWEN4_EXP_SM120_GEMM_PLANS,  # flan overlay\n" in s, "input does not register the SM120 table"
    assert "make_llgemm_midm_overlay.py" not in s, "already patched"
    planned = sm120_plan_shapes(s)
    for shape, (_, _, plan) in MIDM.items():
        assert shape in planned, f"{shape} is not in QWEN4_EXP_SM120_GEMM_PLANS: enable() would not route it here"
        for m, (cfg, _, _) in plan.items():
            check_config(*shape, m, cfg)
    for shape, (_, _, plan) in TRITON.items():
        assert shape in planned, f"{shape} is not in QWEN4_EXP_SM120_GEMM_PLANS: enable() would not route it here"
        for m, (cfg, _, _, _) in plan.items():
            check_triton_config(*shape, m, cfg)
    both = ({(*shape, m) for shape, (_, _, plan) in MIDM.items() for m in plan}
            & {(*shape, m) for shape, (_, _, plan) in TRITON.items() for m in plan})
    assert not both, f"(N, K, M) in both mid-M tables: {sorted(both)}"
    for shape in UNREACHABLE:
        assert shape not in planned, f"{shape} is now routed by the SM120 table: move it into MIDM or TRITON"
    edits = [(old, new if new is not None else block_text() + old) for old, new in EDITS]
    for old, new in edits:
        assert s.count(old) == 1, f"input changed: {old[:70]!r}"
        s = s.replace(old, new)
    open(out, "w").write(s)
    total = {}
    widths = sorted({m for _, _, plan in (*MIDM.values(), *TRITON.values()) for m in plan})
    for m in widths:
        rows = [(launches * (c - ll), shape) for shape, (_, launches, plan) in MIDM.items()
                for mm, (_, c, ll) in plan.items() if mm == m]
        total[m] = sum(us for us, _ in rows)
        print(f"M={m}: {len(rows)} shapes, projected {total[m]:.1f} us per target forward "
              f"({sum(us for us, shape in rows if shape != (32, 2048)):.1f} us without the aux-stream in_proj_ba)")
    for m in widths:
        rows = [(launches * (c - tri), shape) for shape, (_, launches, plan) in TRITON.items()
                for mm, (_, c, tri, _) in plan.items() if mm == m]
        saved = sum(us for us, _ in rows)
        print(f"Triton M={m}: {len(rows)} shapes, projected {saved:.1f} us per target forward ("
              + ", ".join(f"{n}x{k} {us:.1f}" for us, (n, k) in rows)
              + f"); with the split-K routes {total[m] + saved:.1f} us")


if __name__ == "__main__":
    main()
