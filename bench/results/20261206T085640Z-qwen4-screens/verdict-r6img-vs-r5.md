# Verdict: MORE

verdict: r5 (2 blocks) against r6img (2 blocks), seed 20261205, class numerics, one boot per arm (r5 20261206T115545Z-r5, r6img 20261206T131733Z-r6img; boot floors at their 95 % bound; paired blocks up to 1.4 h apart); 2 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)  
image: r5 sha256:94a0fbec8d1e9bfd1b352d71cd093d20c5eccf2fdc1355ba14f234086eefeb02, r6img sha256:3cb6cd0d6a445453ab14c0999c12b46f71ca7e8a732940382be5674dbeb6a0e4

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | pending | pending | — | — | 2/12 | decode tok/s | +2.90 | +0.33 | — | 0/0 | - |
| prose@c1 | pending | pending | — | — | 2/12 | decode tok/s | +2.50 | +11.23 | — | 1/0 | - |
| code@c4-32k | pending | pending | — | — | 2/12 | decode tok/s | +6.22 | -3.99 | — | 0/0 | - |
| code@c8-32k | pending | pending | — | — | 2/12 | decode tok/s | +6.71 | +0.04 | — | 0/0 | base:bunched_frames,base:merged_outputs,candidate:bunched_frames,candidate:merged_outputs |
| prose@c8 | pending | pending | — | — | 2/12 | decode tok/s | +5.70 | -1.43 | — | 0/0 | - |
| code@c16-32k | pending | pending | — | — | 2/12 | decode tok/s | +6.02 | -0.33 | — | 0/0 | - |
| prose@c16 | pending | pending | — | — | 2/12 | decode tok/s | +5.52 | -0.76 | — | 0/0 | - |

Why:

- code@c1: 2 pairs, the first look comes at 3
- prose@c1: 2 pairs, the first look comes at 3
- code@c4-32k: 2 pairs, the first look comes at 3
- code@c8-32k: 2 pairs, the first look comes at 3
- prose@c8: 2 pairs, the first look comes at 3
- code@c16-32k: 2 pairs, the first look comes at 3
- prose@c16: 2 pairs, the first look comes at 3

Next: block 2: measure r5, then r6img.

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
