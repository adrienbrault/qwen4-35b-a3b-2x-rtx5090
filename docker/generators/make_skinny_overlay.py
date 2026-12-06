#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the flan overlay of vLLM's skinny_gemm_plans.py: the image's file plus an SM120 table.

    python3 -I make_skinny_overlay.py <upstream skinny_gemm_plans.py> <out.py> <boot.log> <bench.jsonl> [...]

<boot.log> is a boot of an arm that mounted a logging overlay: its "flan skinny plan query (N, K)" lines name every
BF16 linear shape the engine asks a plan for, and only those shapes enter the table. The bench files are
skinny_plan_bench.py outputs; their PLAN lines are read in order, so a later file's plan for a shape replaces an
earlier one. The overlay keeps the query logging, so every boot records which shapes hit.
"""
import re, sys

LABELS = {
    (6144, 2048): "Gated DeltaNet in_proj_qkvz (merged)",
    (5248, 2048): "QSA q/gate, k, v and indexer q/k (merged)",
    (2048, 2048): "Gated DeltaNet out_proj, QSA o_proj",
    (512, 2048): "shared-expert gate/up (merged)",
    (2048, 256): "shared-expert down",
    (256, 2048): "queried at boot (256 x hidden)",
    (8192, 256): "hyper-connection input_mix_weight_up",
    (256, 8192): "hyper-connection input_mix_weight_down",
    (272, 8192): "hyper-connection down + block inject (merged, padded to 16)",
    (32, 2048): "Gated DeltaNet in_proj_ba (merged)",
    (1024, 2048): "queried at boot (1024 x hidden)",
}


def main():
    upstream, out, boot_log, *benches = sys.argv[1:]
    served = {(int(n), int(k)) for n, k in re.findall(r"flan skinny plan query \((\d+), (\d+)\)", open(boot_log).read())}
    assert served, "no plan queries in the boot log: was the logging overlay mounted?"
    plans = {}
    for path in benches:
        for line in open(path):
            m = re.match(r"PLAN \((\d+), (\d+)\): (\{.*\}),\s*$", line)
            if m and (int(m[1]), int(m[2])) in served:
                plans[(int(m[1]), int(m[2]))] = m[3]
    s = open(upstream).read()
    block = ["# RTX 5090 (SM120), measured on Qwen4-35B-A3B local shapes at TP=2 (flan, 2026-12-05,",
             "# flan/qwen4-35b/tools/skinny_plan_bench.py: weights cycled through a 256 MiB pool so every call reads them",
             "# from DRAM; kept where the skinny GEMM beats cuBLAS by more than 5% under CUDA graph replay).",
             "SM120_SKINNY_GEMM_PLANS: dict[tuple[int, int], SkinnyGemmPlan] = {"]
    for (n, k), body in sorted(plans.items()):
        block += [f"    # {LABELS.get((n, k), 'queried at boot')}.", f"    ({n}, {k}): {body},"]
    block.append("}\n\n")
    anchor = "SKINNY_GEMM_PLANS_BY_CAPABILITY: dict["
    reg = "    (12, 1): SM121_SKINNY_GEMM_PLANS,\n"
    imp = "from vllm.platforms import current_platform\n"
    ret = "    return plans.get((n, k))\n"
    for needle in (anchor, reg, imp, ret):
        assert s.count(needle) == 1, f"upstream changed: {needle!r}"
    s = s.replace('"""Measured skinny GEMM plans',
                  '"""flan overlay (flan/qwen4-35b/overlay, 2026-12-05): upstream file + an SM120 table.\n\n'
                  'Measured skinny GEMM plans', 1)
    s = s.replace(imp, imp + "from vllm.logger import init_logger\n\nlogger = init_logger(__name__)\n"
                  "_flan_logged: set[tuple[int, int]] = set()\n", 1)
    s = s.replace(anchor, "\n".join(block) + anchor)
    s = s.replace(reg, reg + "    (12, 0): SM120_SKINNY_GEMM_PLANS,\n")
    s = s.replace(ret, "    plan = plans.get((n, k))\n"
                  "    if (n, k) not in _flan_logged:  # flan overlay: name every eligible BF16 linear shape once\n"
                  "        _flan_logged.add((n, k))\n"
                  "        logger.info(\"flan skinny plan query (%d, %d): %s\", n, k, \"hit\" if plan else \"miss\")\n"
                  "    return plan\n")
    open(out, "w").write(s)
    print(f"{len(plans)} planned of {len(served)} served shapes; no plan: {sorted(served - set(plans))}")


if __name__ == "__main__":
    main()
