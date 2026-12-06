# Verdict: MORE

verdict: r7img (3 blocks) against r8img (3 blocks), seed 20261205, class numerics, one boot per arm (r7img 20261206T192409Z-r7img, r8img 20261206T194730Z-r8img; boot floors at their 95 % bound; paired blocks up to 23 min apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)  
image: r7img sha256:32686201a92f7f71bcb0e4d51c634d12fd6840194711f4ebeb0995010ef9e7ad, r8img sha256:e5e167b5b8abb82dd9976d17e8eec3f3d14c5774cd0b97fb0943e821d2400e0e

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | +5.45 | 25.47 | 3/12 | decode tok/s | -0.97 | +6.40 | -0.51 | 0/0 | - |
| prose@c1 | undecided | undecided | +11.66 | 93.82 | 3/12 | decode tok/s | -1.13 | +12.92 | -0.20 | 1/2 | candidate:merged_outputs |
| code@c4-32k | undecided | undecided | -1.04 | 13.25 | 3/12 | decode tok/s | -0.84 | -0.27 | -0.44 | 0/0 | - |
| code@c8-32k | flat | flat | +2.14 | 5.37 | 3/12 | decode tok/s | +1.04 | +3.06 | -0.02 | 0/0 | candidate:bunched_frames,candidate:merged_outputs |
| prose@c8 | undecided | undecided | +3.70 | 13.24 | 3/12 | decode tok/s | +2.00 | +0.82 | -0.59 | 0/0 | - |
| code@c16-32k | flat | flat | +5.33 | 8.91 | 3/12 | decode tok/s | +4.67 | +1.54 | -0.60 | 0/0 | - |
| prose@c16 | undecided | undecided | +5.18 | 15.91 | 3/12 | decode tok/s | +4.77 | +1.82 | -0.04 | 0/0 | - |

Why:

- code@c1: undecided after 3 pairs (+5.45 % ±25.47 %)
- prose@c1: undecided after 3 pairs (+11.66 % ±93.82 %)
- code@c4-32k: undecided after 3 pairs (-1.04 % ±13.25 %)
- prose@c8: undecided after 3 pairs (+3.70 % ±13.24 %)
- prose@c16: undecided after 3 pairs (+5.18 % ±15.91 %)

Next: block 3: measure r8img, then r7img.

Warnings:

- prose@c1: the candidate's frames carry merged_outputs, the base's do not
- code@c8-32k: the candidate's frames carry bunched_frames, merged_outputs, the base's do not

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
