# Verdict: MORE

verdict: r9s (3 blocks) against sdr (3 blocks), seed 20261205, class numerics, one boot per arm (r9s 20261207T031715Z-r9s, sdr 20261207T033943Z-sdr; boot floors at their 95 % bound; paired blocks up to 23 min apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | +0.05 | 28.70 | 3/12 | decode tok/s | +1.46 | -1.38 | -0.66 | 0/0 | - |
| prose@c1 | undecided | undecided | +14.61 | 44.83 | 3/12 | decode tok/s | +0.64 | +13.98 | -0.03 | 0/0 | candidate:merged_outputs,candidate:skipped_frames |
| code@c4-32k | undecided | undecided | +1.15 | 16.37 | 3/12 | decode tok/s | -0.66 | +1.69 | -0.12 | 0/0 | - |
| code@c8-32k | undecided | undecided | -0.85 | 8.74 | 3/12 | decode tok/s | -0.70 | +0.12 | -0.63 | 0/0 | - |
| prose@c8 | undecided | undecided | -0.04 | 16.26 | 3/12 | decode tok/s | -0.66 | +0.35 | -0.07 | 0/0 | - |
| code@c16-32k | undecided | undecided | -0.94 | 4.65 | 3/12 | decode tok/s | -0.31 | -1.32 | -0.67 | 0/0 | - |
| prose@c16 | undecided | undecided | -6.75 | 19.24 | 3/12 | decode tok/s | -0.27 | -3.16 | -0.62 | 0/0 | - |

Why:

- code@c1: undecided after 3 pairs (+0.05 % ±28.70 %)
- prose@c1: undecided after 3 pairs (+14.61 % ±44.83 %)
- code@c4-32k: undecided after 3 pairs (+1.15 % ±16.37 %)
- code@c8-32k: undecided after 3 pairs (-0.85 % ±8.74 %)
- prose@c8: undecided after 3 pairs (-0.04 % ±16.26 %)
- code@c16-32k: undecided after 3 pairs (-0.94 % ±4.65 %)
- prose@c16: undecided after 3 pairs (-6.75 % ±19.24 %)

Next: block 3: measure sdr, then r9s.

Warnings:

- prose@c1: the candidate's frames carry merged_outputs, the base's do not

Notes:

- prose@c1: skipped_frames within chance: double gaps 0.53 % of the sdr's one-stream steps against 0.00 % of the r9s's, averaged over 3 block pairs, not credibly more in the flagged arm; step time kept, no PASS refused

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
