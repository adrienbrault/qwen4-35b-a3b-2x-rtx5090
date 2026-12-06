# Verdict: MORE

verdict: hgw (2 blocks) against r5 (2 blocks), seed 20261205, class numerics, one boot per arm (hgw 20261206T112015Z-hgw, r5 20261206T115545Z-r5; boot floors at their 95 % bound; paired blocks up to 41 min apart); 2 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)  
image: hgw sha256:f61542722ca981abed7a79a705e5ef81bbc45507c1afd52addbe8d813e5f0348, r5 sha256:94a0fbec8d1e9bfd1b352d71cd093d20c5eccf2fdc1355ba14f234086eefeb02

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | pending | pending | — | — | 2/12 | decode tok/s | +0.24 | -1.71 | — | 0/0 | - |
| prose@c1 | pending | pending | — | — | 2/12 | decode tok/s | +0.41 | -0.45 | — | 0/1 | - |
| code@c4-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.63 | +0.81 | — | 0/0 | - |
| code@c8-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.26 | +2.61 | — | 0/0 | candidate:bunched_frames,candidate:merged_outputs |
| prose@c8 | pending | pending | — | — | 2/12 | decode tok/s | +0.34 | +0.79 | — | 0/0 | - |
| code@c16-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.03 | -1.77 | — | 0/0 | - |
| prose@c16 | pending | pending | — | — | 2/12 | decode tok/s | +0.21 | +3.40 | — | 0/0 | - |

Why:

- code@c1: 2 pairs, the first look comes at 3
- prose@c1: 2 pairs, the first look comes at 3
- code@c4-32k: 2 pairs, the first look comes at 3
- code@c8-32k: 2 pairs, the first look comes at 3
- prose@c8: 2 pairs, the first look comes at 3
- code@c16-32k: 2 pairs, the first look comes at 3
- prose@c16: 2 pairs, the first look comes at 3

Next: block 2: measure hgw, then r5.

Warnings:

- code@c8-32k: the candidate's frames carry bunched_frames, merged_outputs, the base's do not

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
