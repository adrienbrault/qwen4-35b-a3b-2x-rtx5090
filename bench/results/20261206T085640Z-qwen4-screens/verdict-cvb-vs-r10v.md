# Verdict: MORE

verdict: r10v (3 blocks) against cvb (3 blocks), seed 20261205, class numerics, one boot per arm (r10v 20261207T074530Z-r10v, cvb 20261207T080826Z-cvb; boot floors at their 95 % bound; paired blocks up to 23 min apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | -1.54 | 14.41 | 3/12 | decode tok/s | +0.37 | -2.00 | -0.07 | 1/0 | - |
| prose@c1 | undecided | undecided | -12.00 | 80.01 | 3/12 | decode tok/s | +0.10 | -12.23 | -0.40 | 0/0 | - |
| code@c4-32k | undecided | undecided | +1.26 | 25.22 | 3/12 | decode tok/s | +0.31 | +1.33 | -0.66 | 0/0 | base:bunched_frames,base:merged_outputs |
| code@c8-32k | undecided | undecided | -2.30 | 5.98 | 3/12 | decode tok/s | +0.12 | -1.74 | -0.00 | 1/1 | base:merged_outputs |
| prose@c8 | undecided | undecided | -3.47 | 27.07 | 3/12 | decode tok/s | -0.03 | -2.66 | -0.33 | 0/0 | - |
| code@c16-32k | undecided | undecided | +0.11 | 7.91 | 3/12 | decode tok/s | +0.24 | -0.50 | -0.59 | 0/0 | - |
| prose@c16 | undecided | undecided | +3.94 | 13.31 | 3/12 | decode tok/s | +0.05 | +1.16 | -0.67 | 0/0 | - |

Why:

- code@c1: undecided after 3 pairs (-1.54 % ±14.41 %)
- prose@c1: undecided after 3 pairs (-12.00 % ±80.01 %)
- code@c4-32k: undecided after 3 pairs (+1.26 % ±25.22 %)
- code@c8-32k: undecided after 3 pairs (-2.30 % ±5.98 %)
- prose@c8: undecided after 3 pairs (-3.47 % ±27.07 %)
- code@c16-32k: undecided after 3 pairs (+0.11 % ±7.91 %)
- prose@c16: undecided after 3 pairs (+3.94 % ±13.31 %)

Next: block 3: measure cvb, then r10v.

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
