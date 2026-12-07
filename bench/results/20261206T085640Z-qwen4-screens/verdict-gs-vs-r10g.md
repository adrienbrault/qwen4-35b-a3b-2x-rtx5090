# Verdict: MORE

verdict: r10g (3 blocks) against gs (3 blocks), seed 20261205, class numerics, one boot per arm (r10g 20261207T084232Z-r10g, gs 20261207T090509Z-gs; boot floors at their 95 % bound; paired blocks up to 23 min apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | -3.29 | 6.59 | 3/12 | decode tok/s | -0.76 | -2.52 | -0.38 | 0/0 | - |
| prose@c1 | undecided | undecided | +7.51 | 62.00 | 3/12 | decode tok/s | -1.15 | +8.77 | -0.17 | 0/0 | - |
| code@c4-32k | undecided | undecided | +1.24 | 6.47 | 3/12 | decode tok/s | +2.13 | +0.42 | -0.15 | 0/0 | - |
| code@c8-32k | undecided | undecided | -0.11 | 10.63 | 3/12 | decode tok/s | +0.03 | -0.64 | -0.19 | 0/0 | - |
| prose@c8 | undecided | undecided | -2.74 | 33.48 | 3/12 | decode tok/s | +0.49 | -1.69 | -0.44 | 0/0 | - |
| code@c16-32k | undecided | undecided | +0.59 | 5.61 | 3/12 | decode tok/s | +0.21 | +0.57 | -0.66 | 0/0 | - |
| prose@c16 | flat | flat | +4.05 | 6.32 | 3/12 | decode tok/s | -0.04 | +1.64 | -0.00 | 0/0 | - |

Why:

- code@c1: undecided after 3 pairs (-3.29 % ±6.59 %)
- prose@c1: undecided after 3 pairs (+7.51 % ±62.00 %)
- code@c4-32k: undecided after 3 pairs (+1.24 % ±6.47 %)
- code@c8-32k: undecided after 3 pairs (-0.11 % ±10.63 %)
- prose@c8: undecided after 3 pairs (-2.74 % ±33.48 %)
- code@c16-32k: undecided after 3 pairs (+0.59 % ±5.61 %)

Next: block 3: measure gs, then r10g.

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
