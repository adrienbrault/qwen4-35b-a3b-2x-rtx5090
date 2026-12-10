# sparse-q overlay (image 2926befc only)

Rendered by `flan/qwen4-35b/tools/make_sparse_q_overlay.py` from the Gate 0 extraction of image
`sha256:2926befc5e73365794ea20cd7288942fc8ba09117b001264ca2ec9b0c43d6ed1` (label `main-168833ef85`). Do not edit
these files by hand: change the generator and re-render. `SHA256SUMS` lists the 8 mounted files; `IMAGE.sha256` lists
the 26 image files the generator checked (run `sha256sum -c` on it from the image's `dist-packages` directory).

## What it does

Sampled DFlash2 proposals with an exact verifier ("lever 3", `flan/qwen4-35b/rebase-main/SAMPLED-PROPOSALS-PORT.md`,
as changed by `flan/serve-kit-targets/results/2026-12-10/qwen4-sparse-q/DESIGN-REVIEW-PORT.md` section 1):

- The DFlash2 walk samples each draft from `q = softmax(top-m(selector row) / T_q)`, `T_q` = the speculator's own
  per-request temperature (`tau * T`, at least 0.01; 0 for greedy requests, which keep the image's argmax walk bit for
  bit). Each realized row (16 fp32 scores, 16 candidate ids) is stored at `(req_state * 7 + step) * 16`, independent
  of qrows' K = 4/7 swap.
- The image's own `rejection_sample` reads that row (`SPARSE_Q` constexpr): `log q(draft)` in the ratio test and `q`
  in the residual `(p - q)+`; `T_q == 0` keeps today's one-hot `q`, per row. `u`, the Gumbel draw, the bonus token,
  `-1` placeholders, the insert, processors, min_p, penalties, logprobs, cand-sample and batch sharding are unchanged
  image code, so mixed greedy/sampled batches and requests that skip a step need no fallback.
- One top-m/q helper (`flan_sparse_q_logits`: rank on the raw scores by (-score, index), keep rank < m, then divide by
  `T_q`) is used by both the walk and the verifier; both read the same `temperature` tensor and `draft_top_m`.
- `speculator.draft_logits` stays `None`: no dense cache, and the cand / qrows `draft_logits` guards keep passing.

## Switch (default off)

In the starter's DFlash2 speculative config: `"draft_sample_method":"sparse","draft_temperature_scale":0.5,
"draft_top_m":8` (arm `flan/day0/qwen4-35b-sq`). Without those fields every patched path takes the image's branch
(arm `flan/day0/qwen4-35b-sq0`: mounted, inert; its boot log says `flan sparse-q: overlay mounted, inert`). The first
boot of either arm recompiles the image's `_rejection_kernel` / `_resample_kernel` (their source changed), once per
Triton cache. Rollback: drop the three fields (or the mounts) and restart; no image change.

Refused at config validation: method other than `dflash`, `rejection_sample_method` other than `standard`, adaptive
verification, `draft_top_m` without `sparse`. Refused at init: any speculator without `supports_sparse_draft_q`
(only DFlash2 has it). Refused at model load: watermarking, block/fly/synthetic rejection, `use_fp64_gumbel`, trace
replay, prefill context parallelism, data parallelism, `FLAN_DFLASH_QROWS_CHECK`. DFlash2 also accepts `draft_temperature_scale` again
(the image's DFlash option set had dropped it).

min_p: the build brief's deviation (refuse sparse on min_p requests instead of adding min_p to cand's plan) is moot in
this design: cand's `_plan` is untouched and min_p requests are verified like any other sampled request (the review
shows min_p is exact on cand's rebuilt row).

## Boot log lines

- `flan sparse-q: on: draft_sample_method sparse, tau 0.5 ..., draft_top_m 8 of 16 candidates; q rows [16, 7, 16] ...`
- `flan sparse-q: the rejection sampler verifies sampled drafts against the walk's q ...`
- `flan sparse-q: qrows on with sparse q: K + 1 query rows at 5-16 requests; q rows keep the fixed stride 7`
- every `FLAN_SPARSE_Q_LOG_EVERY` (default 1000) propose steps: drafts verified with sparse q / one-hot at `T_q` 0
  (expected 0) / q misses (expected 0), shadow mismatches, TP-rank draft equality; the counters as of that step (one
  host sync per line).

## Image behaviour kept on purpose

- RNG: `u` (the image's `tl_rand32`), the walk's Gumbel draw (`gumbel_noised_argmax` with `IS_DRAFTING=True`: the
  2**30 draft salt and the step-mixed seed) and the residual draw (`gumbel_block_argmax`) are the image's functions,
  called unchanged.
- An all -inf residual (zero residual mass, unreachable in exact arithmetic) draws token 0, as the image's dense path
  does; the shared kernel gets no fallback.
- cand's verify-mode rerun (`cand_exchange.py:356`) calls the same rejection sampler, so it also verifies against the
  sparse q; its drafts are counted again in the counter line.
- The walk's padding rows (request state -1) write nothing, as in the image's walk; a request that skips a step keeps
  its q rows and its `temperature` entry until it is proposed again.

## Debug

`FLAN_SPARSE_Q_SHADOW=1`: reruns the image's dense `HAS_DRAFT_LOGITS` verifier on a scattered copy of the same q
(about 111 MB, allocated at model load) and counts num_sampled / final-token mismatches (fp32 near-ties only), and
all-gathers each step's drafts to count rows equal across TP ranks. Gate 3 runs with it on; the screen with it off.
