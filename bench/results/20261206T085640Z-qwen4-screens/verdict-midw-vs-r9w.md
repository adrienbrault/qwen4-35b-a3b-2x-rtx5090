# Verdict: MORE

verdict: r9w (3 blocks) against midw (3 blocks), seed 20261205, class numerics, one boot per arm (r9w 20261207T021529Z-r9w, midw 20261207T023149Z-midw; boot floors at their 95 % bound; paired blocks up to 17 min apart); 3 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| prose@c3 | undecided | undecided | +4.02 | 73.30 | 3/12 | decode tok/s | +3.46 | +0.02 | -0.47 | 1/0 | - |
| prose@c6 | undecided | undecided | +6.08 | 33.76 | 3/12 | decode tok/s | +2.65 | +2.18 | -0.55 | 0/0 | - |
| code@c6-32k | undecided | undecided | +4.18 | 10.16 | 3/12 | decode tok/s | +2.89 | +4.22 | -0.59 | 0/0 | candidate:bunched_frames,candidate:merged_outputs |
| prose@c12 | undecided | undecided | +1.00 | 18.40 | 3/12 | decode tok/s | +1.75 | +1.40 | -0.21 | 0/0 | - |
| code@c12-32k | flat | flat | +2.63 | 6.62 | 3/12 | decode tok/s | +1.78 | +0.97 | -0.10 | 0/0 | - |
| prose@c14 | undecided | undecided | +5.43 | 23.86 | 3/12 | decode tok/s | +4.76 | -0.73 | -0.49 | 0/0 | - |

Why:

- prose@c3: undecided after 3 pairs (+4.02 % ±73.30 %)
- prose@c6: undecided after 3 pairs (+6.08 % ±33.76 %)
- code@c6-32k: undecided after 3 pairs (+4.18 % ±10.16 %)
- prose@c12: undecided after 3 pairs (+1.00 % ±18.40 %)
- prose@c14: undecided after 3 pairs (+5.43 % ±23.86 %)

Next: block 3: measure midw, then r9w.

Warnings:

- code@c6-32k: the candidate's frames carry bunched_frames, merged_outputs, the base's do not

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
