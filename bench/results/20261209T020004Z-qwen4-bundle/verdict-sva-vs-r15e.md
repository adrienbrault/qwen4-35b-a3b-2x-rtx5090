# Verdict: MORE

verdict: r15e (4 blocks) against sva (4 blocks), seed 20261205, class numerics, one boot per arm (r15e 20261209T010008Z-r15e, sva 20261209T012730Z-sva; boot floors at their 95 % bound; paired blocks up to 27 min apart); 4 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | +3.65 | 17.58 | 4/12 | decode tok/s | +3.16 | +0.73 | -0.52 | 0/3 | - |
| prose@c1 | undecided | undecided | -2.52 | 25.81 | 4/12 | decode tok/s | +3.22 | -5.88 | -0.72 | 3/0 | base:merged_outputs,candidate:merged_outputs |
| code@c4-32k | flat | flat | +3.11 | 6.19 | 3/12 | decode tok/s | +1.56 | +0.12 | +0.13 | 0/1 | candidate:merged_outputs |
| code@c8-32k | flat | flat | +1.71 | 5.08 | 4/12 | decode tok/s | +0.78 | +0.73 | -0.59 | 2/2 | candidate:merged_outputs |
| prose@c8 | undecided | undecided | +1.62 | 9.15 | 4/12 | decode tok/s | +1.34 | +0.62 | +0.11 | 0/0 | base:merged_outputs,base:skipped_frames,candidate:merged_outputs |
| code@c16-32k | undecided | undecided | -0.12 | 5.12 | 4/12 | decode tok/s | -0.05 | -0.26 | -0.40 | 0/0 | - |
| prose@c16 | undecided | undecided | -0.57 | 6.63 | 4/12 | decode tok/s | +0.05 | +0.19 | -0.26 | 0/0 | base:merged_outputs,candidate:merged_outputs |

Why:

- code@c1: undecided after 4 pairs (+3.65 % ±17.58 %)
- prose@c1: undecided after 4 pairs (-2.52 % ±25.81 %)
- prose@c8: undecided after 4 pairs (+1.62 % ±9.15 %)
- code@c16-32k: undecided after 4 pairs (-0.12 % ±5.12 %)
- prose@c16: undecided after 4 pairs (-0.57 % ±6.63 %)

Next: block 4: measure r15e, then sva.

Warnings:

- code@c4-32k: the candidate's frames carry merged_outputs, the base's do not
- code@c8-32k: the candidate's frames carry merged_outputs, the base's do not
- refuses a PASS: code@c1: the candidate stalled 3 times against the base's 0 over 4 pairs, beyond chance (one engine stall counts once per step clock, at most 1 times)

Notes:

- prose@c8: skipped_frames within chance: double gaps 0.27 % of the sva's one-stream steps against 0.72 % of the r15e's, averaged over 4 block pairs, not credibly more in the flagged arm; step time kept, no PASS refused

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
