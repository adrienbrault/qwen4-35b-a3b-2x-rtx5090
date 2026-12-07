#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the skinny-drafter overlay: SM120 skinny-GEMM plans for the DFlash2 drafter's BF16 linears, default off.

    python3 -I make_skinny_drafter_overlay.py <image vllm tree> <bench.log> [...] [--out <out dir>, default ./skinny-drafter]

The drafter's qkv_proj (1280, 2048), o_proj (2048, 1024), down_proj (2048, 3072) and fc (2048, 10240) have no skinny
plan on r9 (the boot's "flan skinny plan query ... miss" lines), so cuBLAS runs them at 8 and 16 rows with a 16x16-tiled
kernel at about half the DRAM rate. vLLM's own skinny path (mark at load, custom op, exact-M plan lookup, F.linear on any
miss) takes them once a plan exists. Two generated files:

  skinny_gemm_plans.py  the served table (overlay/skinny_gemm_plans.py, hash-pinned) plus SM120_DRAFTER_SKINNY_GEMM_PLANS, merged
                        into the SM120 table only when FLAN_SKINNY_DRAFTER=1 (unset or 0: the served table exactly;
                        any other value fails the import, so the boot fails).
  kernel_warmup.py      the image's file (hash-pinned) with the skinny warmup also walking worker.get_draft_model() when
                        the flag is on, as the deep-GEMM warmup in the same function already does. Without it the new
                        configs (static_k 1024 / 3072 / 10240) would compile on first call, under CUDA-graph capture.

The plans come from skinny_plan_bench.py PLAN lines (its .log output), later files replacing earlier ones per shape;
only the four drafter shapes are read, and none may already have a served plan. The PLAN lines r10 was generated from
are in bench/results/, qwen4-skinny-drafter (bench-gpu0.log, bench-gpu1.log); docker/overlay/r10/ holds the two files. The drafter's rows are exact per
request count (FULL graphs per count), and its tokens are drafts: the target verifies them, so a route changes the
acceptance rate at most, never the emitted tokens.
"""
import argparse
import hashlib
import re
from pathlib import Path

REPO_Q = Path(__file__).resolve().parents[1]
SERVED_PLANS = REPO_Q / "overlay/skinny_gemm_plans.py"
SERVED_PLANS_SHA = "d6e23f2200dbc578b65748c6fd7fcb4b25b81712a730b96125ce631778948d2e"  # overlay/SHA256SUMS (r4)
WARMUP = "model_executor/warmup/kernel_warmup.py"
WARMUP_SHA = "ec8573e0901ef9c54429fc8f0123ab3cc21506cf235caafd5e99d32c9bb571c5"  # the base image's (no stage replaces it)
DRAFTER = {
    (1280, 2048): "drafter qkv_proj (5 per draft step)",
    (2048, 1024): "drafter o_proj (5 per draft step)",
    (2048, 3072): "drafter down_proj (5 per draft step)",
    (2048, 10240): "drafter fc on the context rows (1 per draft step)",
}


def pinned(path, sha):
    b = Path(path).read_bytes()
    got = hashlib.sha256(b).hexdigest()
    assert got == sha, f"{path}: sha256 {got} != pinned {sha}: input changed, re-pin after review"
    return b.decode()


def once(s, old, new):
    assert s.count(old) == 1, f"anchor not found exactly once: {old[:80]!r}"
    return s.replace(old, new, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vllm")
    ap.add_argument("bench", nargs="+")
    ap.add_argument("--out", default="skinny-drafter")
    a = ap.parse_args()
    plans_src = pinned(SERVED_PLANS, SERVED_PLANS_SHA)
    warm_src = pinned(Path(a.vllm) / WARMUP, WARMUP_SHA)

    plans = {}
    for path in a.bench:
        for line in open(path):
            m = re.match(r"PLAN \((\d+), (\d+)\): (\{.*\}),\s*$", line)
            if m and (int(m[1]), int(m[2])) in DRAFTER:
                plans[(int(m[1]), int(m[2]))] = m[3]
    assert plans, "no PLAN line for a drafter shape in the bench files"
    sm120 = plans_src[plans_src.index("SM120_SKINNY_GEMM_PLANS: dict["):plans_src.index("SKINNY_GEMM_PLANS_BY_CAPABILITY")]
    for (n, k), body in plans.items():
        assert f"    ({n}, {k}): {{" not in sm120, f"({n}, {k}) already has a served SM120 plan"
        pairs = re.findall(r"(\d+): SkinnyGemmConfig\(num_rows=(\d+),", body)
        assert pairs and all(m == r for m, r in pairs), f"({n}, {k}): plan key != num_rows: {pairs}"
        assert {int(m) for m, _ in pairs} <= {8, 16}, f"({n}, {k}): rows {pairs} outside the drafter's 8/16"
        assert body.count(f"static_k={k})") == len(pairs), f"({n}, {k}): static_k must be K"

    block = ["", "# flan overlay (skinny-drafter, flan/qwen4-35b/tools/make_skinny_drafter_overlay.py): the DFlash2 drafter's",
             "# BF16 linears at its 8 and 16 rows (1-2 requests), from skinny_plan_bench.py on the r8 image; merged into",
             "# the SM120 table only with FLAN_SKINNY_DRAFTER=1.",
             "SM120_DRAFTER_SKINNY_GEMM_PLANS: dict[tuple[int, int], SkinnyGemmPlan] = {"]
    for (n, k), body in sorted(plans.items()):
        block += [f"    # {DRAFTER[(n, k)]}.", f"    ({n}, {k}): {body},"]
    block += ["}",
              '_flan_skinny_drafter = os.environ.get("FLAN_SKINNY_DRAFTER", "0")',
              'if _flan_skinny_drafter not in ("0", "1"):',
              '    raise ValueError(f"FLAN_SKINNY_DRAFTER={_flan_skinny_drafter!r}: expected 0 or 1")',
              'FLAN_SKINNY_DRAFTER = _flan_skinny_drafter == "1"',
              "if FLAN_SKINNY_DRAFTER:",
              "    assert not SM120_DRAFTER_SKINNY_GEMM_PLANS.keys() & SM120_SKINNY_GEMM_PLANS.keys()",
              "    SM120_SKINNY_GEMM_PLANS.update(SM120_DRAFTER_SKINNY_GEMM_PLANS)",
              "", ""]
    anchor = "SKINNY_GEMM_PLANS_BY_CAPABILITY: dict["
    out_plans = once(plans_src, anchor, "\n".join(block) + anchor)
    out_plans = once(out_plans, "from vllm.platforms import current_platform\n",
                     "import os\n\nfrom vllm.platforms import current_platform\n")

    old = ("        _warmup_skinny_gemm(worker.get_model())\n"
           "        cutedsl_warmup()\n")
    new = ("        _warmup_skinny_gemm(worker.get_model())\n"
           "        # flan overlay (skinny-drafter): the drafter is outside the target's module tree; with its own skinny\n"
           "        # plans (FLAN_SKINNY_DRAFTER=1) walk it too, as the deep-GEMM warmup below does, so its configs\n"
           "        # compile here and never under capture.\n"
           "        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (\n"
           "            FLAN_SKINNY_DRAFTER,\n"
           "        )\n"
           "\n"
           "        if FLAN_SKINNY_DRAFTER and worker.get_draft_model() is not None:\n"
           "            _warmup_skinny_gemm(worker.get_draft_model())\n"
           "        cutedsl_warmup()\n")
    out_warm = once(warm_src, old, new)
    assert warm_src.count("worker.get_draft_model()") >= 1, "the image's warmup no longer reaches the drafter"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "skinny_gemm_plans.py").write_text(out_plans)
    (out / "kernel_warmup.py").write_text(out_warm)
    sums = [f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {p}" for f, p in (
        ("skinny_gemm_plans.py", "model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py"),
        ("kernel_warmup.py", WARMUP))]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    for (n, k), body in sorted(plans.items()):
        print(f"({n}, {k}): rows {sorted(int(r) for r in re.findall(r'num_rows=(\d+)', body))}")
    print(f"{len(plans)} of {len(DRAFTER)} drafter shapes planned; wrote {out}")


if __name__ == "__main__":
    main()
