#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the flan overlay of vLLM's Qwen4 decode-GEMM table (models/qwen4_exp/nvidia/low_latency_gemm.py) with SM120.

    python3 -I make_llgemm_overlay.py <upstream low_latency_gemm.py> <pr71869.diff> <out.py> <bench.jsonl> [...]

Qwen4 routes its BF16 linears and its LM head through its own skinny-GEMM table, keyed by device capability; the
image has no (12, 0) entry, so on flan every one of them runs cuBLAS's SM80 wmma kernels. vLLM PR #71869 (open,
2026-12-05, measured on an RTX PRO 6000, also SM120) adds that entry, including the GDN `ba` projection (32, 2048),
the MoE router gate and the TP2 LM head (124160, 2048). This keeps the PR's table and lays over it the configs
flan's own cold-L2 microbench (tools/skinny_plan_bench.py) found more than 5 % faster than cuBLAS, for the shapes the
PR plans: a flan measurement replaces the PR's config at the same token count and adds token counts the PR lacks
(our MTP drafts 3 tokens, so verify steps run 4, 8, 12 or 16 rows where the PR's K=2 ran 3, 6 or 12). Shapes the PR
does not plan (the hyper-connection projections) stay on the generic skinny overlay (make_skinny_overlay.py), which
this table does not touch. The PR's TP1 lm_head padding is left out: at TP2 the head is (124160, 2048), which the PR
found free of cuBLAS cliffs. Each planned shape is logged once at boot.
"""
import json, re, sys

DICT_START = "+QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {"


def pr_table(diff):
    """The PR's QWEN4_EXP_SM120_GEMM_PLANS as {(N, K): {M: config source}} plus its comment per shape."""
    lines = diff.splitlines()
    i = lines.index(DICT_START) + 1
    table, notes, shape, note = {}, {}, None, ""
    while lines[i] != "+}":
        line = lines[i][1:]
        if m := re.match(r"\s+# (.*)", line):
            note = m[1]
        elif m := re.match(r"\s+\((\d+), (\d+)\): \{", line):
            shape = (int(m[1]), int(m[2]))
            table[shape], notes[shape] = {}, note
        elif m := re.match(r"\s+(\d+): (SkinnyGemmConfig\(.*\)),", line):
            table[shape][int(m[1])] = m[2]
        i += 1
    return table, notes


def flan_wins(paths):
    wins = {}
    for path in paths:
        for line in open(path):
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            if d.get("variant") == "skinny_best" and d["speedup_vs_cublas"] > 1.05:
                wins.setdefault((d["N"], d["K"]), {})[d["M"]] = (d["config"], d["speedup_vs_cublas"])
    return wins


def main():
    upstream, diff, out, *benches = sys.argv[1:]
    table, notes = pr_table(open(diff).read())
    wins = flan_wins(benches)
    body = ["# flan overlay (flan/qwen4-35b/tools/make_llgemm_overlay.py, 2026-12-05): SM120 table of vLLM PR #71869",
            "# (RTX PRO 6000), with flan's RTX 5090 cold-L2 microbench configs replacing or adding token counts where",
            "# the skinny GEMM beat cuBLAS by more than 5 % (tools/skinny_plan_bench.py; marked 'flan').",
            "QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {"]
    changed = 0
    for shape in table:
        plan = {m: (cfg, "PR #71869") for m, cfg in table[shape].items()}
        for m, (cfg, speedup) in wins.get(shape, {}).items():
            plan[m] = (cfg, f"flan {speedup:.2f}x cuBLAS")
            changed += 1
        body += [f"    # {notes[shape]}", f"    {shape}: {{"]
        body += [f"        {m}: {cfg},  # {src}" for m, (cfg, src) in sorted(plan.items())]
        body.append("    },")
    body.append("}\n\n")
    s = open(upstream).read()
    anchor = "QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict["
    reg = "    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,\n"
    log_at = "        warmup_configs.update(plan.values())\n"
    imp = "from vllm.platforms import current_platform\n"
    for needle in (anchor, reg, log_at, imp):
        assert s.count(needle) == 1, f"upstream changed: {needle!r}"
    assert "(12, 0)" not in s, "upstream already registers SM120: drop the overlay"
    s = s.replace(anchor, "\n".join(body) + anchor)
    s = s.replace(reg, reg + "    (12, 0): QWEN4_EXP_SM120_GEMM_PLANS,  # flan overlay\n")
    s = s.replace(imp, imp + "from vllm.logger import init_logger\n\n_flan_logger = init_logger(__name__)\n")
    s = s.replace(log_at, log_at + "        _flan_logger.info_once(  # flan overlay: name every planned shape once\n"
                  "            \"flan qwen4 low-latency plan (%d, %d) rows %s\", weight.shape[0], weight.shape[1],\n"
                  "            str(sorted(plan)))\n")
    open(out, "w").write(s)
    print(f"{len(table)} shapes from PR #71869, {changed} token counts from the flan microbench")


if __name__ == "__main__":
    main()
