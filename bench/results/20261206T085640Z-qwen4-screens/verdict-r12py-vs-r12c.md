# Verdict: MORE

verdict: r12c (3 blocks) against r12py (3 blocks), seed 20261205, class numerics, one boot per arm (r12c 20261207T224712Z-r12c, r12py 20261207T230522Z-r12py; boot floors at their 95 % bound; paired blocks up to 19 min apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | -6.76 | 33.51 | 3/12 | decode tok/s | +1.19 | -8.21 | -0.66 | 1/0 | base:bunched_frames,base:merged_outputs,base:skipped_frames,candidate:bunched_frames,candidate:merged_outputs,candidate:skipped_frames |
| prose@c1 | undecided | undecided | +14.07 | 20.15 | 3/12 | decode tok/s | +0.68 | +13.75 | -0.54 | 2/1 | base:bunched_frames,base:merged_outputs,base:skipped_frames,candidate:bunched_frames,candidate:merged_outputs,candidate:skipped_frames |
| code@c4-32k | undecided | undecided | +0.82 | 14.28 | 3/12 | decode tok/s | +0.36 | +1.39 | -0.00 | 0/0 | - |
| code@c8-32k | undecided | undecided | -0.10 | 9.06 | 3/12 | decode tok/s | -0.69 | +0.21 | -0.28 | 0/0 | - |
| prose@c8 | undecided | undecided | +1.77 | 11.79 | 3/12 | decode tok/s | +0.30 | +0.27 | -0.40 | 0/1 | candidate:merged_outputs |
| code@c16-32k | undecided | undecided | -0.42 | 5.87 | 3/12 | decode tok/s | +0.20 | -1.32 | -0.01 | 0/0 | - |
| prose@c16 | undecided | undecided | +1.01 | 7.60 | 3/12 | decode tok/s | +0.36 | -0.03 | -0.33 | 0/1 | base:merged_outputs,candidate:merged_outputs |

Why:

- code@c1: undecided after 3 pairs (-6.76 % ±33.51 %)
- prose@c1: undecided after 3 pairs (+14.07 % ±20.15 %)
- code@c4-32k: undecided after 3 pairs (+0.82 % ±14.28 %)
- code@c8-32k: undecided after 3 pairs (-0.10 % ±9.06 %)
- prose@c8: undecided after 3 pairs (+1.77 % ±11.79 %)
- code@c16-32k: undecided after 3 pairs (-0.42 % ±5.87 %)
- prose@c16: undecided after 3 pairs (+1.01 % ±7.60 %)

Next: block 3: measure r12py, then r12c.

Warnings:

- prose@c8: the candidate's frames carry merged_outputs, the base's do not

Notes:

- code@c1: skipped_frames within chance: double gaps 3.86 % of the r12py's one-stream steps against 4.29 % of the r12c's, averaged over 3 block pairs, not credibly more in the flagged arm; step time kept, no PASS refused
- prose@c1: skipped_frames within chance: double gaps 3.52 % of the r12py's one-stream steps against 3.47 % of the r12c's, averaged over 3 block pairs, not credibly more in the flagged arm; step time kept, no PASS refused

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
