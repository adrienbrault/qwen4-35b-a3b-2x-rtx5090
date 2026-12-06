# Verdict: MORE

verdict: cand (2 blocks) against s7 (2 blocks), seed 20261205, class numerics, one boot per arm (cand 20261206T162332Z-cand, s7 20261206T165839Z-s7; boot floors at their 95 % bound; paired blocks up to 35 min apart); 2 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | pending | pending | — | — | 2/12 | decode tok/s | -1.06 | +0.39 | — | 0/0 | - |
| prose@c1 | pending | pending | — | — | 2/12 | decode tok/s | -1.17 | -0.57 | — | 0/0 | - |
| code@c4-32k | pending | pending | — | — | 2/12 | decode tok/s | -0.90 | -2.36 | — | 0/0 | - |
| code@c8-32k | pending | pending | — | — | 2/12 | decode tok/s | +1.39 | +1.17 | — | 0/0 | - |
| prose@c8 | pending | pending | — | — | 2/12 | decode tok/s | +1.14 | +2.66 | — | 0/0 | - |
| code@c16-32k | pending | pending | — | — | 2/12 | decode tok/s | +2.20 | -0.36 | — | 0/0 | - |
| prose@c16 | pending | pending | — | — | 2/12 | decode tok/s | +1.56 | +5.54 | — | 0/1 | - |

Why:

- code@c1: 2 pairs, the first look comes at 3
- prose@c1: 2 pairs, the first look comes at 3
- code@c4-32k: 2 pairs, the first look comes at 3
- code@c8-32k: 2 pairs, the first look comes at 3
- prose@c8: 2 pairs, the first look comes at 3
- code@c16-32k: 2 pairs, the first look comes at 3
- prose@c16: 2 pairs, the first look comes at 3

Next: block 2: measure cand, then s7.

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
