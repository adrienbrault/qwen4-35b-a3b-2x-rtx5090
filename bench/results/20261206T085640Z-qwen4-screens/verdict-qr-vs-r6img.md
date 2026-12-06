# Verdict: MORE

verdict: r6img (2 blocks) against qr (2 blocks), seed 20261205, class numerics, one boot per arm (r6img 20261206T131733Z-r6img, qr 20261206T164041Z-qr; boot floors at their 95 % bound; paired blocks up to 3.3 h apart); 2 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | pending | pending | — | — | 2/12 | decode tok/s | +0.25 | -2.28 | — | 0/0 | - |
| prose@c1 | pending | pending | — | — | 2/12 | decode tok/s | +0.50 | -10.90 | — | 0/0 | - |
| code@c4-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.09 | +0.32 | — | 0/0 | candidate:bunched_frames,candidate:merged_outputs |
| code@c8-32k | pending | pending | — | — | 2/12 | decode tok/s | +1.06 | -2.26 | — | 0/0 | base:bunched_frames,base:merged_outputs |
| prose@c8 | pending | pending | — | — | 2/12 | decode tok/s | +0.91 | +4.64 | — | 0/0 | - |
| code@c16-32k | pending | pending | — | — | 2/12 | decode tok/s | +1.88 | +1.59 | — | 0/0 | - |
| prose@c16 | pending | pending | — | — | 2/12 | decode tok/s | +1.98 | -0.50 | — | 0/0 | - |

Why:

- code@c1: 2 pairs, the first look comes at 3
- prose@c1: 2 pairs, the first look comes at 3
- code@c4-32k: 2 pairs, the first look comes at 3
- code@c8-32k: 2 pairs, the first look comes at 3
- prose@c8: 2 pairs, the first look comes at 3
- code@c16-32k: 2 pairs, the first look comes at 3
- prose@c16: 2 pairs, the first look comes at 3

Next: block 2: measure r6img, then qr.

Warnings:

- code@c4-32k: the candidate's frames carry bunched_frames, merged_outputs, the base's do not

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
