# Verdict: MORE

verdict: p74 (2 blocks) against lq4 (2 blocks), seed 20261205, class numerics, one boot per arm (p74 20261206T084745Z-p74, lq4 20261206T091002Z-lq4; boot floors at their 95 % bound; paired blocks up to 24 min apart); 2 pairs, looks 3 to 12  
rule: regression guard, margin 4.00 % (bench.verdict.guard)

| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | Lag-1 | Stalls base/candidate | Flags |
|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|
| code@c1 | pending | pending | — | — | 2/12 | decode tok/s | +3.49 | +2.81 | — | 1/0 | base:skipped_frames |
| prose@c1 | pending | pending | — | — | 2/12 | decode tok/s | +2.11 | +6.68 | — | 0/0 | - |
| code@c4-32k | pending | pending | — | — | 2/12 | decode tok/s | +1.14 | -2.68 | — | 0/0 | - |
| code@c8-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.12 | +7.77 | — | 0/0 | candidate:bunched_frames,candidate:merged_outputs |
| prose@c8 | pending | pending | — | — | 2/12 | decode tok/s | +1.00 | -3.45 | — | 0/0 | - |
| code@c16-32k | pending | pending | — | — | 2/12 | decode tok/s | +0.38 | +2.29 | — | 0/0 | candidate:bunched_frames,candidate:merged_outputs |
| prose@c16 | pending | pending | — | — | 2/12 | decode tok/s | +0.33 | -1.25 | — | 0/0 | - |

Why:

- code@c1: 2 pairs, the first look comes at 3
- prose@c1: 2 pairs, the first look comes at 3
- code@c4-32k: 2 pairs, the first look comes at 3
- code@c8-32k: 2 pairs, the first look comes at 3
- prose@c8: 2 pairs, the first look comes at 3
- code@c16-32k: 2 pairs, the first look comes at 3
- prose@c16: 2 pairs, the first look comes at 3

Next: block 2: measure p74, then lq4.

Warnings:

- code@c8-32k: the candidate's frames carry bunched_frames, merged_outputs, the base's do not
- code@c16-32k: the candidate's frames carry bunched_frames, merged_outputs, the base's do not

Notes:

- code@c1: skipped_frames within chance: double gaps 0.05 % of the lq4's one-stream steps against 0.78 % of the p74's, averaged over 2 block pairs, not credibly more in the flagged arm; step time kept, no PASS refused

d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past flat), pending before the first look; all pairs: the look on every pair so far; step and tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of tokens per step (per-stream decode is their quotient); lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.
