#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's overlay of Qwen4's fused hyper-connection down-projection + SiLU dispatch with an SM120 split-K table.

    python3 -I make_hc_table_overlay.py <upstream models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py> <out.py>

Why: `HcDownSiluGemm.dispatch` picks (split_k, stages, tile_n) for the fused MMA kernel from `_SM100F_TUNED_SPLITK`,
"tuned on SM100f for Qwen3.8-Flash-Next (K=10240, N=324)". On flan's RTX 5090s (SM120) Qwen4 runs it 80 times per
target forward with K=8192 and 260 computed columns (the merged input_mix_weight_down_block_inject), 605 us of a
6.15 ms c1 step (round-5 profile). tools/hc_down_bench.py (cold weights, CUDA-graph replay, every config checked
against an fp32 reference; 2026-12-06, qwen4-bench/bench-gpu0.jsonl) found, per launch:
    rows   upstream config -> us      flan config -> us
     8     (6, 5, 8)   7.03           (4, 2, 8)   4.52
    16     (6, 5, 8)   7.34           (4, 2, 8)   4.53
    32     (6, 5, 16) 10.06           (4, 2, 8)   6.14
    40     (6, 4, 16) 13.56           (3, 2, 8)   6.93
    48     (6, 4, 16) 13.92           (3, 2, 8)   7.59
i.e. 201 / 313 / 531 us per step at 8 / 32 / 40 rows (the verify widths at 1, 4 and 8 running requests). Above 48 rows
the engine's unfused path (cuBLAS + hc_silu) stays faster than any fused config, as upstream already does. The same
kernel and epilogue rounding run; only the split-K partition of the fp32 accumulation changes.

The overlay adds `_FLAN_SM120_TUNED_SPLITK` and makes dispatch use it on compute capability 12.x, unless
FLAN_HC_SM120_TABLE=0 (upstream table, for an A/B on the same overlay). Warmup compiles whatever dispatch returns, so
the CUDA-graph capture sizes get the new kernels at boot. Each edit is asserted against the upstream text.
"""
import sys

EDITS = [
    (
        "# FMA: (backend, M, K, threadblock_size); MMA: (backend, split_k, stages, tile_n).\n",
        "# flan overlay (flan/qwen4-35b/tools/make_hc_table_overlay.py): split-K configs measured on the RTX 5090 (SM120)\n"
        "# for Qwen4-35B-A3B's merged down+inject weight (K=8192, 260 computed columns), tools/hc_down_bench.py.\n"
        "_FLAN_SM120_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {\n"
        "    **{m: (4, 2, 8) for m in range(5, 33)},\n"
        "    **{m: (3, 2, 8) for m in range(33, MAX_FUSED_M + 1)},\n"
        "}\n"
        "\n"
        "\n"
        "@lru_cache(maxsize=1)\n"
        "def _flan_splitk_table() -> dict[int, tuple[int, int, int]]:\n"
        "    import os\n"
        "\n"
        "    capability = current_platform.get_device_capability()\n"
        "    if (\n"
        "        capability is not None\n"
        "        and capability.major == 12\n"
        "        and os.environ.get(\"FLAN_HC_SM120_TABLE\", \"1\") != \"0\"\n"
        "    ):\n"
        "        return _FLAN_SM120_TUNED_SPLITK\n"
        "    return _SM100F_TUNED_SPLITK\n"
        "\n"
        "\n"
        "# FMA: (backend, M, K, threadblock_size); MMA: (backend, split_k, stages, tile_n).\n",
    ),
    (
        "        return (\"mma\", *_SM100F_TUNED_SPLITK[m])\n",
        "        return (\"mma\", *_flan_splitk_table()[m])  # flan overlay: SM120 table\n",
    ),
]


def main():
    src, out = sys.argv[1:3]
    s = open(src).read()
    assert "make_hc_table_overlay.py" not in s, "already patched"
    for old, new in EDITS:
        assert s.count(old) == 1, f"upstream changed: {old[:70]!r}"
        s = s.replace(old, new)
    open(out, "w").write(s)


if __name__ == "__main__":
    main()
