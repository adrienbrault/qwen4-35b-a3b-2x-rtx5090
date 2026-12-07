# Verdict: MORE

verdict: r11s (3 blocks) against nosk (3 blocks), seed 20261205, class numerics, one boot per arm (r11s 20261207T103410Z-r11s, nosk 20261207T105338Z-nosk; boot floors at their 95 % bound; paired blocks up to 20 min apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | -2.22 | 12.26 | 3/12 | decode tok/s | +0.17 | -2.38 | -0.52 | 0/0 | - |
| prose@c1 | undecided | undecided | +5.95 | 70.87 | 3/12 | decode tok/s | -0.24 | +6.25 | -0.09 | 0/0 | - |
| code@c4-32k | undecided | undecided | -0.46 | 9.30 | 3/12 | decode tok/s | -0.33 | -0.46 | -0.38 | 0/0 | - |
| code@c8-32k | undecided | undecided | -1.56 | 17.54 | 3/12 | decode tok/s | -0.03 | +1.34 | -0.65 | 0/0 | base:bunched_frames,base:merged_outputs,candidate:bunched_frames,candidate:merged_outputs |
| prose@c8 | undecided | undecided | -3.75 | 25.58 | 3/12 | decode tok/s | -0.13 | -1.27 | -0.63 | 0/0 | - |
| code@c16-32k | undecided | undecided | -0.59 | 7.47 | 3/12 | decode tok/s | -0.62 | +0.69 | -0.37 | 0/0 | base:merged_outputs,candidate:bunched_frames,candidate:merged_outputs |
| prose@c16 | undecided | undecided | +0.81 | 15.53 | 3/12 | decode tok/s | -0.25 | +0.10 | -0.09 | 1/0 | - |

Why:

- code@c1: undecided after 3 pairs (-2.22 % ±12.26 %)
- prose@c1: undecided after 3 pairs (+5.95 % ±70.87 %)
- code@c4-32k: undecided after 3 pairs (-0.46 % ±9.30 %)
- code@c8-32k: undecided after 3 pairs (-1.56 % ±17.54 %)
- prose@c8: undecided after 3 pairs (-3.75 % ±25.58 %)
- code@c16-32k: undecided after 3 pairs (-0.59 % ±7.47 %)
- prose@c16: undecided after 3 pairs (+0.81 % ±15.53 %)

Next: block 3: measure nosk, then r11s.

Warnings:

- code@c16-32k: the candidate's frames carry bunched_frames, the base's do not

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
