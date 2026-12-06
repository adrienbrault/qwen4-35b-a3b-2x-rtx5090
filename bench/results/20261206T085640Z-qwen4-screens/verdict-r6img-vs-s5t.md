# Verdict: MORE

verdict: s5t (2 blocks) against r6img (2 blocks), seed 20261205, class numerics, one boot per arm (s5t 20261206T125930Z-s5t, r6img 20261206T131733Z-r6img; boot floors at their 95 % bound; paired blocks up to 23 min apart); 2 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)  
image: s5t sha256:94a0fbec8d1e9bfd1b352d71cd093d20c5eccf2fdc1355ba14f234086eefeb02, r6img sha256:3cb6cd0d6a445453ab14c0999c12b46f71ca7e8a732940382be5674dbeb6a0e4

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | pending | pending | — | — | 2/12 | decode tok/s | -1.25 | +0.12 | — | 0/0 | - |
| prose@c1 | pending | pending | — | — | 2/12 | decode tok/s | -1.38 | +6.71 | — | 0/0 | - |
| code@c4-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.19 | +1.03 | — | 0/0 | - |
| code@c8-32k | pending | pending | — | — | 2/12 | decode tok/s | -0.78 | +2.54 | — | 0/0 | candidate:bunched_frames,candidate:merged_outputs |
| prose@c8 | pending | pending | — | — | 2/12 | decode tok/s | -1.12 | -1.61 | — | 0/0 | - |
| code@c16-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.17 | +0.33 | — | 0/0 | - |
| prose@c16 | pending | pending | — | — | 2/12 | decode tok/s | -0.16 | +1.34 | — | 0/0 | base:merged_outputs |

Why:

- code@c1: 2 pairs, the first look comes at 3
- prose@c1: 2 pairs, the first look comes at 3
- code@c4-32k: 2 pairs, the first look comes at 3
- code@c8-32k: 2 pairs, the first look comes at 3
- prose@c8: 2 pairs, the first look comes at 3
- code@c16-32k: 2 pairs, the first look comes at 3
- prose@c16: 2 pairs, the first look comes at 3

Next: block 2: measure s5t, then r6img.

Warnings:

- code@c8-32k: the candidate's frames carry bunched_frames, merged_outputs, the base's do not

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
