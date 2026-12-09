# Verdict: MORE

verdict: r15e (4 blocks) against svb (4 blocks), seed 20261205, class numerics, one boot per arm (r15e 20261209T010008Z-r15e, svb 20261209T015443Z-svb; boot floors at their 95 % bound; paired blocks up to 54 min apart); 4 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | undecided | undecided | +3.88 | 18.19 | 4/12 | decode tok/s | +3.07 | +0.83 | -0.44 | 0/0 | - |
| prose@c1 | undecided | undecided | +0.97 | 12.87 | 4/12 | decode tok/s | +3.00 | -1.88 | -0.43 | 3/3 | base:merged_outputs,candidate:merged_outputs |
| code@c4-32k | undecided | undecided | +0.35 | 14.01 | 4/12 | decode tok/s | +1.88 | -1.28 | -0.36 | 0/0 | - |
| code@c8-32k | flat | undecided | +3.54 | 7.14 | 3/12 | decode tok/s | +1.65 | +1.60 | -0.47 | 2/0 | - |
| prose@c8 | undecided | undecided | +0.97 | 7.07 | 4/12 | decode tok/s | +2.26 | -1.27 | -0.28 | 0/0 | base:merged_outputs,base:skipped_frames |
| code@c16-32k | undecided | undecided | +1.16 | 5.36 | 4/12 | decode tok/s | +2.01 | -1.09 | -0.62 | 0/0 | - |
| prose@c16 | undecided | undecided | +1.94 | 8.02 | 4/12 | decode tok/s | +1.62 | -0.08 | +0.14 | 0/0 | base:merged_outputs,candidate:merged_outputs |

Why:

- code@c1: undecided after 4 pairs (+3.88 % ±18.19 %)
- prose@c1: undecided after 4 pairs (+0.97 % ±12.87 %)
- code@c4-32k: undecided after 4 pairs (+0.35 % ±14.01 %)
- prose@c8: undecided after 4 pairs (+0.97 % ±7.07 %)
- code@c16-32k: undecided after 4 pairs (+1.16 % ±5.36 %)
- prose@c16: undecided after 4 pairs (+1.94 % ±8.02 %)

Next: block 4: measure r15e, then svb.

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
