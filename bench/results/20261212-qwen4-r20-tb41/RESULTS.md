# Terminal-Bench 4.1 (`terminal-bench@4.1.0`) on served r20 Swift-Qwen4

Measured on 2026-12-12 UTC with Harbor running Claude Code (`--effort max`, `max_output_tokens=64000`, `auto_compact_window=400000`) against the served r20 checkpoint (`AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24@ecb71bed`) on two RTX 5090s (512K context, NVFP4 KV, sampled DFlash2). Raw task breakdown: [summary.json](summary.json).

## Summary

| Denominator | Passed | Score | Notes |
| --- | ---: | ---: | --- |
| Completed tasks (61) | 12 | **19.7%** | 12 passed, 48 zero-reward (including 1 `OutputTokenExceededError`), 1 harness `RuntimeError` |
| Non-GPU tasks (63) | 12 | **19.0%** | Includes 2 long-running tasks stopped early (`ctr-optimization`, `layout-config-recreation`) |
| Full dataset (66) | 12 | **18.2%** | Includes 3 excluded H100 GPU tasks (`fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, `math-eval-grader`) |

Published BF16 Qwen4-35B-A3B reference at highest reasoning effort (Artificial Analysis): **21.2%** (`14 / 66`).

## Passed tasks (12)

- `coq-block-bound`
- `intrastat-meldung`
- `layout-config-recreation2`
- `mp-checkpoint-consolidation`
- `mvcc-lsm-compaction`
- `protein-autointerp-disulfide`
- `risk-scorer-replay`
- `shadow-relay`
- `sound-change-cascade`
- `telecom-entity-resolution`
- `vpp-loss-divergence`
- `wdm-design`

## Exceptions and exclusions

- **Harness / agent errors:** `cumulative-layout-shift` (`RuntimeError`), `photonic-waveguide-routing` (`OutputTokenExceededError`, counted in zero-reward)
- **Stopped early (2):** `ctr-optimization`, `layout-config-recreation`
- **Excluded H100 GPU tasks (3):** `fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, `math-eval-grader`
