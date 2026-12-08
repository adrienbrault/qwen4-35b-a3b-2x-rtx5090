# Verdict: MORE

verdict: q14 (3 blocks) against p10 (3 blocks), seed 20261205, class numerics, one boot per arm (q14 20261208T084002Z-q14, p10 20261208T105624Z-p10; boot floors at their 95 % bound; paired blocks up to 2.3 h apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | -2.45 | 20.56 | 3/12 | decode tok/s | -3.60 | +1.15 | -0.49 | 0/0 | candidate:skipped_frames |
| prose@c1 | undecided | undecided | -7.75 | 16.12 | 3/12 | decode tok/s | -3.04 | -4.74 | -0.04 | 1/0 | base:skipped_frames |
| code@c4-32k | undecided | undecided | -8.79 | 12.52 | 3/12 | decode tok/s | -4.40 | -2.23 | -0.01 | 4/0 | base:merged_outputs,base:skipped_frames |
| code@c8-32k | undecided | undecided | -4.77 | 13.48 | 3/12 | decode tok/s | -4.62 | -0.57 | -0.16 | 0/0 | - |
| prose@c8 | undecided | undecided | -7.21 | 12.92 | 3/12 | decode tok/s | -5.11 | -1.30 | -0.11 | 0/0 | - |
| code@c16-32k | undecided | undecided | -3.32 | 5.63 | 3/12 | decode tok/s | -3.19 | -0.11 | -0.23 | 0/7 | candidate:bunched_frames |
| prose@c16 | undecided | undecided | -3.82 | 10.14 | 3/12 | decode tok/s | -5.10 | +1.03 | -0.26 | 0/0 | base:merged_outputs,candidate:merged_outputs |

Why:

- code@c1: undecided after 3 pairs (-2.45 % ±20.56 %)
- prose@c1: undecided after 3 pairs (-7.75 % ±16.12 %)
- code@c4-32k: undecided after 3 pairs (-8.79 % ±12.52 %)
- code@c8-32k: undecided after 3 pairs (-4.77 % ±13.48 %)
- prose@c8: undecided after 3 pairs (-7.21 % ±12.92 %)
- code@c16-32k: undecided after 3 pairs (-3.32 % ±5.63 %)
- prose@c16: undecided after 3 pairs (-3.82 % ±10.14 %)

Next: block 3: measure p10, then q14.

Warnings:

- code@c16-32k: the candidate's frames carry bunched_frames, the base's do not

Notes:

- code@c1: skipped_frames within chance: double gaps 0.69 % of the p10's one-stream steps against 0.27 % of the q14's, averaged over 3 block pairs, not credibly more in the flagged arm; step time kept, no PASS refused
- code@c4-32k: skipped_frames within chance: double gaps 0.39 % of the p10's one-stream steps against 0.62 % of the q14's, averaged over 3 block pairs, not credibly more in the flagged arm; step time kept, no PASS refused

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
