# Qwen4-35B-A3B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2-nvfp4kv, measured 2026-12-08](docs/img/recipe-card-cfcdb644.png)

<!-- sonde-llm:card:end -->

Serving configuration, vLLM image overlay, launch scripts and raw measurements for Qwen4-35B-A3B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to sixteen concurrent coding agents from one desktop box with 64 GB of host RAM and two 32 GB GPUs (`2 × 32,607 MiB`). Two-way tensor parallelism shares one model copy across both cards to maximize the NVFP4 KV pool, prefix caching reuses growing agent histories, chunked prefill keeps decode responsive beside cold prompts, and RadixArk's DFlash2 drafter accelerates generation while the target model verifies every token.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [`primitive-ai/Qwen4-35B-A3B-NVFP4A16`](https://huggingface.co/primitive-ai/Qwen4-35B-A3B-NVFP4A16) (revision `038c3e15`: NVFP4 W4A16 routed experts, FP8 n-gram embedding table, BF16 elsewhere; text and image inputs; Apache-2.0).
  - Its 40 routed-expert shards re-quantized from the BF16 release, [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (revision `e45bb952`, Apache-2.0), with Four-Over-Six block scales: same format and tensor shapes, built locally by [`scripts/build-experts.sh`](scripts/build-experts.sh) ([quantizer](tools/quant_nvfp4_experts.py)).
  - Paired with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (revision `cb9d9b21`, downloaded from source rather than redistributed).
- **Engine** ([Docker build](docker/README.md) · [Switches](docs/CONFIGURATION.md))
  - `vllm/vllm-openai:qwen4` (`sha256:63a160da…`, TP2) with 33 overlay files and one all-reduce tactic table across nine stages; image `r13` (`sha256:a2a0276c…`) adds SM120 GEMM tables, split-K verify GEMMs at every verify width, split-KV drafter window attention, skinny-GEMM drafter linears, candidate-exchange sampling, Gated DeltaNet state replay with one speculative state slot per request, a Gated DeltaNet conv tile sized by batch, a fixed all-reduce tactic table, a MoE w13 GEMM without stream-K and reasoning-effort aliases in the Qwen4 renderer. Served release `r14` runs that image with NVFP4 KV on vLLM's Python frontend, on the checkpoint with re-quantized experts.
- **Window and KV pool** ([Boot log][boot-log] · [Gate report][gate-txt])
  - `262,144` tokens per request (`245,760` client window plus `16,384` output margin), across `16` concurrent slots sharing `3,253,048` NVFP4 KV tokens (`12.41×` the full window).
  - The pool is `24.2 %` larger than `r10`'s `2,620,023`: since `r11` each running request reserves one speculative Gated DeltaNet state block per layer group instead of seven. This boot extended the KV cache to `1,849` blocks (`12.34 GiB`) per GPU, one more than the `r13` boot (`3,251,289` tokens), a difference also seen between boots of one configuration ([image-cap boots][imgcap]).
  - `12.94 GiB` weights, `0.76 GiB` CUDA graphs and `16.6 GiB` available for the KV cache per GPU; minimum free VRAM during a 256K cold prefill was `1,941 MiB` (2026-12-08).
- **Enabled features** ([Served configuration](#served-configuration))
  - DFlash2 speculative decoding (`7` drafts at 1–4 requests, `4` at 5–16), Gated DeltaNet state replay with one speculative state slot per request, prefix caching with `cached_tokens` in usage, chunked prefill, vision inputs (up to 64 images per prompt, preprocessed by vLLM's Python frontend), reasoning (`reasoning_content`, efforts `low`/`high`/`xhigh`, with `minimal`/`medium`/`max` mapped onto them), and automatic tool calls.

## Numbers

Measured on December 8, 2026 UTC (`07:18 UTC`) on the qualify boot of release `r14` (`07:15 UTC`): image `r13` (`sha256:a2a0276c…`) with NVFP4 KV on vLLM's Python frontend, on the checkpoint with re-quantized experts, at stock GPU power limits (`575 W` / `600 W`) and temperature zero. Per-stream decode is the median output rate from first to last token; aggregate decode is summed over the concurrent overlap window (never per-stream rate multiplied by concurrency). [Qualify receipt][qualify-json] · [Full table][qualify-txt] · [Gate report][gate-txt]

The fresh-prompt cells draw only writing and reasoning prompts (16 built-in prompts of the benchmark harness, sonde-llm at commit `0eb5501`), as the runs of `r13`, `r12` and the `14:42 UTC` run of `r11` did; earlier receipts mixed in coding and extraction prompts, on which the drafter lands more tokens per step, so their floor cells read higher ([progression](#progression-across-served-configurations)): a workload change, not a regression. Against the `r13` run, median engine steps differ by `−0.7` to `+0.8 %` in the seven decode cells and by `−2.3` to `+0.2 %` in the single-request depth cells, unpaired ([both runs](bench/README.md#release-r14)).

Qualify cells also move from boot to boot with the greedy text the drafter sees, which `r14`'s weights change; the engine step is the steadier signal. Cached code at one stream is one request: it reads `856.0` against `r13`'s `657.9 tok/s` at `4.53` against `3.48` tokens per step, with a `5.29` against `5.30 ms` step.

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 256K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-08 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65K cached code prompts per stream, 2,048 forced output tokens. [Full table][qualify-txt]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 505.3 | 494.4 | 472.1 | 0.10 / 0.10 | 5.14 | 2.54 |
| Fresh prompts | 4 | 40 | 331.2 | 1,344.2 | 1,253.2 | 0.12 / 0.40 | 7.18 | 2.63 |
| Fresh prompts | 8 | 40 | 267.0 | 2,088.0 | 1,855.8 | 0.13 / 0.74 | 8.04 | 2.45 |
| Fresh prompts | 16 | 40 | 178.5 | 2,939.3 | 2,470.8 | 0.14 / 1.46 | 11.01 | 2.46 |
| Fresh + 1 long stream | 16 | 45 | 199.6 | 3,185.2 | 2,563.5 | 0.19 / 1.41 | 11.31 | 2.64 |
| Cached code (`65K`) | 1 | 1 | 856.0 | 856.0 | 823.1 | 0.10 / 0.10 | 5.29 | 4.53 |
| Cached code (`65K`) | 16 | 16 | 296.7 | 4,717.2 | 4,252.3 | 0.34 / 0.56 | 11.35 | 3.36 |

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-08 UTC)</summary>

One prompt grown in doubling steps, each step a prefix of the next, so each step prefills only the tokens appended to the cached prefix; the prefill rate is appended tokens over time to first token. Each step's request then decodes 256 tokens of prose analysis, one stream, one request per step ([method](bench/README.md#what-qualify-measures)). [Full table][qualify-txt]

| Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,164 | 0 | 4,164 | 0.18 | 22,908 | 602.6 | 5.13 | 3.08 |
| 8,264 | 2,240 | 6,024 | 0.27 | 22,769 | 633.3 | 5.16 | 3.24 |
| 16,458 | 6,720 | 9,738 | 0.43 | 22,653 | 497.8 | 5.13 | 2.54 |
| 32,891 | 15,680 | 17,211 | 0.77 | 22,509 | 537.6 | 5.09 | 2.72 |
| 65,709 | 31,360 | 34,349 | 1.52 | 22,535 | 605.0 | 5.18 | 3.12 |
| 131,480 | 64,960 | 66,520 | 3.02 | 22,043 | 546.0 | 5.24 | 2.84 |
| 256,737 | 129,920 | 126,817 | 6.11 | 20,767 | 489.1 | 5.25 | 2.56 |

From 4K to 256K tokens of context the appended prefill holds `20,767–22,908 tok/s` and the decode step stays between `5.09` and `5.25 ms`; the decode rate follows the tokens per step, which depend on the text the drafter sees. Each step is a single request.

A `257,530`-token prompt with nothing cached reached its first token in `11.8 s` (`21,898 tok/s`, [Gate report][gate-txt]).

</details>

- **Python frontend against the Rust frontend (2026-12-07 UTC)** ([Verdict][verdict-r12py] · [image-cap run][imgcap] · [screen method](bench/README.md#paired-screens))
  - `r12` on vLLM's Python frontend against `r12` on the Rust frontend, three alternating pairs: engine steps `0.69 %` longer to `1.19 %` shorter on the seven screened shapes, all `undecided`; median time to first token `0.099–0.102 s` against `0.094–0.096 s` at one stream with 2K context, `0.43–0.45 s` against `0.41–0.52 s` at 16 streams with 32K each.
  - 16 screenshots of 1280x800 with no other requests: first token after `1.52 s` cold and `0.08 s` resent on the Python frontend, `34.7` and `44.6 s` cold and `17.1` and `18.8 s` resent on two Rust-frontend boots, whose frontend process spent `45` and `64` CPU seconds on each cold step.
- **Images and reasoning efforts (2026-12-08 UTC)** ([image probe][images-r14] · [Gate report][gate-txt] · [efforts on `r12`][efforts-r12py])
  - 1, 16, 32 and 64 screenshots of 1280x800 answered correctly, first token after `0.12`, `1.49`, `2.97` and `5.98 s` cold and `0.06–0.12 s` resent; available host memory dropped by at most `0.94 GiB`.
  - On the Python frontend the checkpoint's encoder accepts `low`, `high`, `xhigh` and `off`, and `minimal`, `medium` and `max` returned 400 on `r12` (2026-12-07). The `r13` renderer maps them onto `low`, `high` and `xhigh`; the gate found each alias rendering the same prompt as its target.
- **Quality** ([decode agreement](bench/README.md#decode_agreepy) · [two-turn probe](bench/README.md#two_turn_probepy) · [r14 probes](bench/README.md#release-r14))
  - `r14` changes the routed experts' weights, not the kernels: five of its six identity prompts gave other greedy token IDs than on `r13` (2026-12-08 UTC, [identity][identity-r14]).
  - KL against BF16, measured on the `r12` image with the `r14` checkpoint (2026-12-08 UTC; `r13` and `r14` run `r12`'s kernels; [frozen corpus][kl-bf16-txt] · [BF16-sampled corpus][kl-bf16-sampled-txt] · [method](bench/README.md#kl-against-bf16-on-the-r14-checkpoint)): mean KL `0.0202` nats and top-1 agreement `94.12 %` on serve-kit's frozen corpus (1,718 positions; code `0.0094`, structured `0.0133`, math `0.0223`, prose `0.0467`), and `0.0455` nats and `94.64 %` on 23,482 tokens the BF16 model sampled at temperature 1 with thinking on and off (tool calls `0.0170` to `0.0180`, math `0.0121` to `0.0148`, code `0.0230` to `0.0354`, chat `0.0912` to `0.1054`). The published checkpoint measured `0.0205` nats and `95.46 %`, and `0.0475` nats and `94.56 %` (`r12`, 2026-12-07: [frozen][kl-r12-txt] · [sampled][kl-r12-sampled-txt]). The reference is `Qwen/Qwen4-35B-A3B` in BF16 (revision `849378c8`) on the same upstream vLLM image at tensor parallel 4, eager; two repeat records of it were bit-identical on both corpora (floor `0`).
  - Decode agreement at 16 streams (decoded tokens that prefill also ranks first): `94.41` and `94.32 %` on `r14`, `94.26` and `94.48 %` on `r13`; logprob gap between decode and prefill `0.094` and `0.088` against `0.093` and `0.089` (2026-12-08 UTC).
  - Known answers `72/72` (`r13`: `70/72`, both misses a bold `**Canberra**` at four streams); counting to 2,500 exact in 12 streams and in 16 churning streams; turn 2 of the two-turn probe gave the same tokens with and without turn 1 cached in `16/16` streams. Qualify's determinism check (two greedy runs) gave identical token IDs (2026-12-08 UTC).
- **Long context, prefix reuse and prefill contention (2026-12-08 UTC)** ([Gate report][gate-txt])
  - Cold `257,530`-token prefill reached first token in `11.8 s` (`21,898 tok/s`); resent, it reached first token in `0.23 s` with `255,360` tokens served from the prefix cache, and a `257,534`-token prompt recalled a needle at `10 %` depth.
  - With that long stream decoding among 16 concurrent streams, aggregate decode held `4,593 tok/s` against `4,980 tok/s` for 16 short streams alone (`r13`: `4,903` against `5,001`, one run each).
  - While a `32,791`-token cold prompt prefilled in `1.9 s` (`2,048`-token chunks), the longest inter-token gap across 15 concurrent decoding streams was `99 ms`.
- **Verification gate (2026-12-08 UTC)** ([Gate report][gate-txt])
  - Full strict gate passed `86 / 86` (`0` fail, `0` warn) on the `07:15 UTC` qualify boot: vision history (33 screenshots) and screenshot ingestion, prefix cache, efforts (`low`/`high`/`xhigh` and the aliases `minimal`/`medium`/`max`), reasoning history, tool calls, 16-agent replay, mid-stream cancellation, long-context concurrency, and GPU/host health.
  - The gate ran at sonde-llm `0eb5501`, whose screenshot-ingestion check allows 512 completion tokens for its one-word answer instead of 64; at 64, `r14` failed that check on 2 of 3 runs and `r13` on none ([confirm runs][ingest-len]).

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with NVIDIA Container Toolkit, `huggingface_hub`, and Python 3 with NumPy and curl for the expert build. The first boot compiles kernels into `CACHE_ROOT` (up to 30 min; `VLLM_ENGINE_READY_TIMEOUT_S=1800`); subsequent warm boots reuse the cache.

```sh
cp scripts/host.env.example scripts/host.env   # set BASE_MODEL_DIR, MODEL_DIR, DRAFT_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh && scripts/fetch-dflash2.sh   # downloads pinned revisions (SHA-256 verified)
scripts/build-experts.sh                       # r14 experts from BF16: reads ~60 GiB, writes 17 GiB, checks SHA256SUMS
docker build --target r13 -t qwen4-35b-a3b-dflash2:r13 docker/
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f qwen4-35b-a3b
```

`scripts/build-experts.sh` quantizes the experts in about 40 minutes (the measured build, four threads) and stops if a shard differs from the measured build's sums: NumPy's float32 sums can resolve a near-tie between block scales differently on another CPU, and the build has not been repeated on another machine. `MODEL_DIR=$BASE_MODEL_DIR` serves `r13`.

**Agent clients must send each assistant turn's `reasoning_content` back in conversation history.** The chat template renders prior reasoning on every earlier assistant turn (including tool turns); dropping it breaks prefix-cache reuse from the first altered turn onward ([Gate report][gate-txt]). `reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`; `minimal`, `medium` and `max` render as `low`, `high` and `xhigh`.

## How the configuration fits and scales

- **Routed experts quantized from BF16 with Four-Over-Six block scales (`r14`)**
  - Each 16-value block of an NVFP4 expert weight carries one E4M3 scale, which min-max sets so that the block's largest value maps to 6, the largest E2M1 value, up to the scale's own E4M3 rounding. The quantizer tries 15 scales per block (min-max, ten smaller ones that clip the largest values, and four larger ones, Four-Over-Six, that put the largest value between 5.3 and 4 on a finer part of the grid) and keeps the one with the lowest squared weight error; it is data-free, and gate and up share one global scale as vLLM's fused w13 GEMM needs ([quantizer](tools/quant_nvfp4_experts.py) · [credits](THIRD_PARTY.md)).
  - Mean KL to BF16 went from `0.0205` to `0.0202` nats on the frozen corpus (top-1 `95.46` to `94.12 %`) and from `0.0475` to `0.0455` on the BF16-sampled corpus, both measured on the `r12` image (2026-12-07 and 2026-12-08: [published][kl-r12-sampled-txt] · [r14][kl-bf16-sampled-txt]); relative RMS weight error `0.0823–0.0826` on every layer and projection ([quantizer report][convert-report]).
  - Same tensor names, dtypes, shapes and kernels: a KV pool within one block of `r13`'s, and engine steps within `−0.7` to `+0.8 %` of the `r13` run in the decode cells and `−2.3` to `+0.2 %` in the depth cells (one run each, [r14 qualify][qualify-r14]). On the gate's one-word question about 16 screenshots the model reasons longer: median `64.5` against `52.5` completion tokens over 20 samples, every answer correct (`r13`: 18 of 20) ([ingest runs][ingest-len]).
- **vLLM's Python frontend, 64 images per prompt and reasoning-effort aliases (`r13`)**
  - Coding agents resend every screenshot in their history on every turn. With 16 screenshots of 1280x800 the Qwen4 recipe's Rust frontend took `35–45 s` to the first token cold and `17–19 s` on an identical resend, the time spent in the frontend's own process; the Python frontend took `1.5 s` and `0.08 s`, with engine steps within `0.7 %` longer to `1.2 %` shorter in a three-pair screen ([verdict][verdict-r12py] · [image-cap run][imgcap]).
  - The image cap rises from 16 to 64 (`--limit-mm-per-prompt`) at no KV cost: vLLM profiles the encoder cache with one image of the maximum size (`16,384` tokens, `0.06 GiB`) whatever the cap. One 1280x800 screenshot takes about 1,000 prompt tokens: 64 of them made a 65,664-token prompt ([image probe][images-r13]).
  - The checkpoint's encoder accepts `low`, `high`, `xhigh` and `off`, and on the Python frontend `minimal`, `medium` and `max` reached it and returned 400. The `r13` renderer maps them onto `low`, `high` and `xhigh` (`FLAN_QWEN4_EFFORT_ALIASES=1`, [image stages](docker/README.md#stages)).
- **The MoE w13 GEMM without stream-K (`r12`)**
  - The image's SM120 heuristic splits the K dimension of the Humming w13 GEMM (the experts' gate and up projections) across CTAs, rounds each slice to bf16 and adds the slices in bf16 in global memory, with unordered atomics above three slices. `r12` runs every w13 tuning entry without stream-K (`FLAN_HUMMING_W13_NO_STREAM_K=1`), so each output is rounded once from the fp32 accumulator, the same on every run; w2 keeps its heuristic ([image stages](docker/README.md#stages)).
  - Steps `0.17 %` shorter to `0.62 %` longer on the seven screened shapes, all `undecided` after three pairs against `r11` ([verdict][verdict-nosk]), with the same KV pool.
- **One speculative Gated DeltaNet state slot per request and the conv tile by batch size (`r11`)**
  - Under prefix caching vLLM reserves, per running request and Gated DeltaNet layer group, one speculative state block per drafted token (seven). `r11` reserves one, which holds the running state and a log of the drafted tokens' update terms, and rebuilds the accepted state from the log with `r8`'s replay kernel at every request count ([image stages](docker/README.md#stages)).
  - Raises the KV pool from `2,620,023` to `3,253,048` tokens (`+24.2 %`) from the same `1,849` blocks per GPU, for steps `0.8–1.2 %` longer at one stream and `2.1 %` shorter at 4 streams in a three-pair screen against `r10` ([verdict][verdict-gs]): a trade of one-stream speed for KV capacity.
  - The Gated DeltaNet conv update picks its channel tile by batch size (32 channels per program at 1–2 requests, 64 at 4, 128 at 16, the image's 256 elsewhere) with bit-identical output, `0.05–0.37 %` shorter steps on six of seven shapes ([verdict][verdict-cvb]).
- **Split-K at every verify width, drafter skinny GEMMs and a pinned all-reduce table (`r10`)**
  - Verify GEMMs at 24 to 75 rows (3 to 15 running requests) run the CuTe or Triton split-K config that took at least `5 %` less time per launch than cuBLAS in the microbenchmark, beside the 32/40/80-row tables of `r5`–`r6`; the drafter's four BF16 linears run SM120 skinny-GEMM plans at 8 and 16 rows (1–2 requests), compiled at boot ([microbenchmarks](bench/README.md#verify-width-and-drafter-gemm-microbenchmarks)).
  - The PCIe IPC all-reduce loads one tactic table, the one the served `r9` configuration's first boot wrote, instead of tuning anew for each engine configuration, so restarts and screen arms run the same kernel variants.
  - Shortens engine steps `1.8–4.8 %` at 3–14 streams and `0.6–1.5 %` at one stream in three-pair screens against `r9` ([widths][verdict-midw] · [drafter][verdict-sdr]).
- **NVFP4 KV cache on the sparse-attention layers (`r9`)**
  - Stores the keys and values of the 10 QSA (sparse-attention) layers in NVFP4 (`--kv-cache-dtype nvfp4`); the indexer cache stays `fp8` and the DFlash2 drafter's KV `bf16`.
  - Raised the pool from `1,730,150` to `2,611,521` tokens and the context that fits at 16 running requests from about `1.0M` to `2.1M` tokens (measured on `r9`, 2026-12-06: [KV use][kv-summary] · [fp8 diagnosis][ceiling-diag]).
  - Not lossless: teacher-forced next-token KL against an fp8 KV boot of the same image, over a fixed 1,718-token corpus, `0.0116` nats mean and `96.80 %` top-1 agreement against a boot-to-boot fp8 floor of `0.0076` and `97.56 %` (measured on `r9`, 2026-12-06: [KL][kl-txt] · [fp8 floor][kl-floor-txt]). vLLM's Qwen4 recipe stores these 10 layers' KV in NVFP4, the format the model was trained for.
- **Gated DeltaNet state replay (`r8`)**
  - At 5–16 running requests (at every request count since `r11`) each Gated DeltaNet layer stores one fp32 state per request per step, plus a log of the drafted tokens' update terms, and replays the accepted tokens at the next step, instead of storing a state per drafted token.
  - The replay kernel starts from vLLM's Triton port of the decode kernel and updates the state with the same operations in the same order, so a replayed state equals the one it would have stored ([exactness checks](#method-caveats-and-repository-map)).
  - Shortens decode steps by `4.7–4.8%` at `c16` and `1.0–2.0%` at `c8` against `r7` ([r8 verdict][verdict-r8]); an earlier two-pair screen of the same overlay on the r7 image read `5.4%` at `c16` ([verdict][verdict-gr]).
- **Lossless DFlash2 speculative decoding (`r4`)**
  - Proposes `7` draft tokens per step at 1–4 active requests and `4` at 5–16, while the target model verifies every token against its own distribution.
  - Replaces the checkpoint's 3-token MTP layer, lifting `c1` fresh decode from `474` to `612 tok/s` and `c16` cached code from `3,682` to `4,316 tok/s` ([MTP baseline][mtp-qualify] vs [r4 qualify][qualify-r4-txt]).
- **SM120 GEMM tables and split-K verify kernels (`r5`–`r6`)**
  - Adds SM120 split-K tables for the hyper-connection down-projection + SiLU, routes 32/40/80-row verify GEMMs to CuTe split-K, and uses Triton split-K for the remaining verify GEMMs.
  - Cuts decode step time by `5.8–8.1%` at `c1–c8` in `r5` with zero KV pool loss ([r5 verdict][verdict-r5]).
- **Window-trimmed split-KV drafter attention and `K + 1` query rows (`r5`, `r7`)**
  - Runs the drafter's 2,048-token sliding-window attention with FlashAttention-2 split-KV (`2.5–4×` faster drafter attention at 1–8 requests) and computes `K + 1` query rows instead of `8` when drafting `K < 7` tokens.
  - Adds `1.1–2.2%` step speedup at `c8–c16` on top of `r6` ([r7 verdict][verdict-r7]).
- **NVFP4 drafter `lm_head` and candidate-exchange sampling (`r6`–`r7`)**
  - Gives the drafter an NVFP4 copy of `lm_head` for top-16 candidate proposals (target verification stays BF16) and splits sampling across both cards via batch-sharded sampling plus top-K candidate exchange instead of all-gathering full logit rows.
  - Together cut step time by `4.1–6.7%` across `c4–c16` (`r6` + `r7`) while costing `1.4%` KV pool (`1.75M → 1.73M` tokens) ([r6 verdict][verdict-r6] · [r7 verdict][verdict-r7]).
- **Chunked prefill and host-RAM n-gram table**
  - Caps concurrent prefill chunks at `2,048` tokens (`--long-prefill-token-threshold 2048`) while allowing `8,192`-token batches when a prompt runs alone.
  - Keeps the FP8 n-gram embedding table in pinned host memory (`~32 GiB` shared across both TP workers on the 64 GB host, [r9 memory snapshot][host-mem]), leaving `7.6–7.7 GiB` available around the `r14` gate run ([Gate report][gate-txt]).

## Progression across served configurations

Newest first. Earlier configurations appear only in this section; every other section describes release `r14`, the `r13` image with NVFP4 KV on vLLM's Python frontend, on the checkpoint with re-quantized experts. The managed table lists every publishable qualify receipt for `qwen4-35b-a3b` from `r4` to `r14` (`2026-12-08 07:18` is `r14`, which runs the `r13` image; `2026-12-06 22:40` is `r9`, which ran the `r8` image with NVFP4 KV).

The top four rows (`2026-12-08 07:18`, `r14`, `01:07`, `r13`, `2026-12-07 19:00`, `r12`, and `14:42`, `r11` measured again) draw their fresh-prompt cells from writing and reasoning prompts only; their floor columns are not comparable with the rows below, whose fresh prompts included coding and extraction.

<!-- sonde-llm:progression:start variant=base -->

| Measured (UTC) | Model | Image | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | KV pool | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-08 07:18 | qwen4-35b-a3b | r13 | 494.4 (505.3) | 1,344.2 (331.2) | 2,088.0 (267.0) | 2,939.3 (178.5) | 0.10 | 0.14 | 3,253,048 | `19111833` |
| 2026-12-08 01:07 | qwen4-35b-a3b | r13 | 507.9 (495.7) | 1,296.6 (343.1) | 2,096.8 (269.9) | 2,974.6 (186.0) | 0.10 | 0.23 | 3,251,289 | `a17a4d11` |
| 2026-12-07 19:00 | qwen4-35b-a3b | r12 | 501.7 (495.8) | 1,328.7 (335.9) | 2,088.2 (263.4) | 2,918.4 (178.8) | 0.10 | 0.14 | 3,253,048 | `a490b405` |
| 2026-12-07 14:42 | qwen4-35b-a3b | r11 | 501.0 (480.9) | 1,324.9 (324.9) | 2,115.5 (260.4) | 2,917.0 (179.0) | 0.10 | 0.18 | 3,253,048 | `f9fbd3b2` |
| 2026-12-07 10:16 | qwen4-35b-a3b | r11 | 670.4 (608.0) | 1,536.0 (372.8) | 2,418.9 (301.9) | 3,413.6 (226.9) | 0.10 | 0.22 | 3,253,048 | `e6b70fdd` |
| 2026-12-07 04:17 | qwen4-35b-a3b | r10 | 690.1 (673.3) | 1,634.7 (402.9) | 2,417.8 (307.5) | 3,415.4 (214.2) | 0.10 | 0.22 | — | `d88b3ff2` |
| 2026-12-06 22:40 | qwen4-35b-a3b | r8 | 655.2 (634.8) | 1,613.4 (376.6) | 2,460.6 (301.8) | 3,422.4 (224.4) | 0.10 | 0.15 | — | `55e16f08` |
| 2026-12-06 20:30 | qwen4-35b-a3b | r7 | 662.4 (618.5) | 1,629.8 (390.1) | 2,374.9 (305.8) | 3,170.3 (209.3) | 0.10 | 0.22 | — | `03ce8972` |
| 2026-12-06 20:23 | qwen4-35b-a3b | r8 | 597.0 (562.9) | 1,616.3 (402.2) | 2,463.3 (311.9) | 3,379.6 (224.2) | 0.10 | 0.15 | — | `b44ef1aa` |
| 2026-12-06 17:27 | qwen4-35b-a3b | r7 | 615.8 (635.8) | 1,684.9 (434.9) | 2,320.3 (287.0) | 3,249.4 (210.8) | 0.10 | 0.15 | — | `3de03f33` |
| 2026-12-06 13:23 | qwen4-35b-a3b | r6 | 623.8 (580.1) | 1,597.3 (410.8) | 2,288.6 (279.4) | 3,061.6 (197.8) | 0.10 | 0.24 | — | `a87b12de` |
| 2026-12-06 12:01 | qwen4-35b-a3b | r5 | 565.5 (554.8) | 1,452.6 (349.6) | 2,100.4 (264.5) | 2,863.4 (178.9) | 0.10 | 0.31 | — | `6ecf0f28` |
| 2026-12-06 02:29 | qwen4-35b-a3b | r4 | 600.7 (612.0) | 1,400.9 (337.1) | 2,034.1 (277.7) | 3,116.4 (207.3) | 0.10 | 0.23 | — | `5008058a` |

Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at that concurrency. Receipt is the first eight hex digits of the receipt file's sha256.

<!-- sonde-llm:progression:end -->

Each image stage below was gated on paired alternating-block screens by engine step time (`c1` 2K, `c4/c8/c16` 32K; for `r10`'s width tables, 3 to 14 streams) before baking; `r9`, a launcher change, was screened the same way and checked for KL and decode agreement against fp8 KV, and `r13`'s frontend was screened the same way on the `r12` image; `r14`, a checkpoint with the same tensor shapes on the same kernels, was measured for KL against BF16 and qualified, not screened ([screen methodology](bench/README.md#paired-screens) · [rollback stages](docs/CONFIGURATION.md)).

| Stage | What changed | Step-time gain vs previous stage | Evidence |
| --- | --- | --- | --- |
| **r14** | Checkpoint: routed experts quantized from BF16 with Four-Over-Six block scales (not lossless: other weights) | same kernels and tensor shapes, not screened: `−0.7` to `+0.8%` decode cells · `−2.3` to `+0.2%` depth cells against the r13 qualify (one run each) | [KL][kl-bf16-sampled-txt] · [Qualify][qualify-r14] |
| **r13** | Reasoning-effort aliases in the renderer; launcher: vLLM's Python frontend and 64 images per prompt | frontend: `+1.19%` code c1 · `+0.68%` prose c1 · `+0.36%` c4 · `−0.69%` code c8 · `+0.30%` prose c8 · `+0.20` / `+0.36%` c16 (three pairs, all undecided) | [Verdict][verdict-r12py] · [Qualify][qualify-r13] |
| **r12** | MoE w13 GEMM without stream-K: each output rounded once from fp32, the same on every run | `+0.17%` code c1 · `−0.24%` prose c1 · `−0.33%` c4 · `−0.03` to `−0.13%` c8 · `−0.25` to `−0.62%` c16 (three pairs, all undecided) | [Verdict][verdict-nosk] · [Qualify][qualify-r12] |
| **r11** | One speculative Gated DeltaNet state slot per request (KV pool `+24.2%`) + conv update tile by batch size | slots: `−0.8%` code c1 · `−1.2%` prose c1 · `+2.1%` c4 · `±0.5%` c8–c16; conv tile: `+0.05–0.37%` on six of seven shapes (three pairs each) | [Slots][verdict-gs] · [Conv tile][verdict-cvb] · [Qualify][qualify-r11] |
| **r10** | Split-K at every verify width + drafter skinny GEMMs + pinned all-reduce tactic table | widths: `+3.5%` c3 · `+2.7–2.9%` c6 · `+1.8%` c12 · `+4.8%` c14; drafter: `+0.6–1.5%` c1 · `−0.3` to `−0.7%` c4–c16 (three pairs each) | [Widths][verdict-midw] · [Drafter][verdict-sdr] · [Qualify][qualify-r10] |
| **r9** | NVFP4 KV cache on the 10 QSA layers (launcher flag; not lossless) | `−1.4%` c1 · `+0.9%` c4 · `+0.4%` c8 · `+0.5%` c16 (two pairs) | [Verdict][verdict-r9] · [Qualify][qualify-dir] |
| **r8** | Gated DeltaNet state replay at 5–16 requests² | `−1.0%` c1 · `−0.8%` c4 · `+1.0%` c8 · `+4.7%` c16 (three pairs) | [Verdict][verdict-r8] · [Qualify][qualify-r8] |
| **r7** | Candidate-exchange sampling + `K + 1` drafter query rows | `+0.6%` c1 · `+1.4%` c4 · `+2.8%` c8 · `+4.5%` c16 | [Verdict][verdict-r7] · [Qualify][qualify-r7] |
| **r6** | NVFP4 drafter `lm_head` + batch-sharded sampling + Triton split-K | `+2.9%` c1 · `+6.2%` c4 · `+6.7%` c8 · `+6.0%` c16 | [Verdict][verdict-r6] · [Qualify][qualify-r6] |
| **r5** | SM120 split-K `hc` table + CuTe split-K verify GEMMs + split-KV drafter attention | `+8.1%` c1 · `+5.8%` c4 · `+6.8%` c8 · `+1.3%` c16 | [Verdict][verdict-r5] · [Qualify][qualify-r5] |
| **r4** | DFlash2 drafter (`7/4` drafts) + QSA indexer ring fix + SM120 decode GEMM tables | First served DFlash2 image (`+29%` c1 vs MTP¹) | [Qualify][qualify-r4] |

¹ Pre-DFlash2 baseline on unmodified `vllm/vllm-openai:qwen4` with 3-token MTP (2026-12-05 `23:28 UTC`): `474 tok/s` c1 fresh, `2,750 tok/s` c16 fresh, `3,682 tok/s` c16 cached code ([MTP qualify][mtp-qualify]).

² `r8` served fp8 KV: `1,730,150` tokens in `1,089` blocks, about `40` per running request, so about `1.0M` tokens of context fit at 16 running requests; cached code at 16 streams filled the pool to `98.8–99.7%`, and in two of four runs one request was preempted ([ceiling diagnosis][ceiling-diag]).

## Served configuration

[`scripts/serve.sh`](scripts/serve.sh) launches release `r14`, image `r13` (`sha256:a2a0276c…`) with NVFP4 KV on vLLM's Python frontend on the checkpoint [`scripts/build-experts.sh`](scripts/build-experts.sh) assembles, on `127.0.0.1:18022` with every overlay enabled via image environment variables ([all switches and rollbacks](docs/CONFIGURATION.md)).

| Item | Setting |
| --- | --- |
| Checkpoint | <ul><li>`primitive-ai/Qwen4-35B-A3B-NVFP4A16` (revision `038c3e15`) with its 40 routed-expert shards quantized from `Qwen/Qwen4-35B-A3B` BF16 (revision `e45bb952`) by `tools/quant_nvfp4_experts.py --method 46 --mse-steps 11`</li><li>Shards checked against [`scripts/experts-r14.SHA256SUMS`](scripts/experts-r14.SHA256SUMS); every other file as published</li></ul> |
| Parallelism | <ul><li>TP2 across both RTX 5090 cards</li><li>FlashInfer PCIe IPC all-reduce (`--disable-custom-all-reduce`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`; no NVLink), its tactics loaded from one fixed table (`FLAN_PCIE_AR_TUNE`)</li></ul> |
| Request and cache | <ul><li>`262,144` max context (`245,760` client window + `16,384` margin), `16` concurrent slots</li><li>`nvfp4` KV cache on the 10 QSA layers (`3,253,048` tokens, `12.41×` window), `fp8` sparse-attention indexer cache, `bf16` drafter KV (`"kv_cache_dtype":"auto"`)</li><li>Prefix caching on with `cached_tokens` reported (`--enable-prefix-caching --enable-prompt-tokens-details`)</li></ul> |
| Scheduling | <ul><li>Async scheduling and chunked prefill (`--async-scheduling --enable-chunked-prefill`)</li><li>`8,192`-token max batch budget paired with `--long-prefill-token-threshold 2048`</li></ul> |
| Speculative decode | <ul><li>RadixArk DFlash2 drafter: `7` draft tokens at 1–4 active requests, `4` at 5–16</li><li>NVFP4 drafter `lm_head` for proposals (BF16 target verification), split-KV 2,048-token drafter window attention, `K + 1` query rows</li><li>SM120 skinny-GEMM plans for the drafter's linears at 1–2 requests (`FLAN_SKINNY_DRAFTER=1`)</li></ul> |
| GPU execution | <ul><li>Humming NVFP4 MoE backend (`--moe-backend humming`), its w13 GEMM without stream-K (`FLAN_HUMMING_W13_NO_STREAM_K=1`), its compiled kernels kept in the per-image cache (`HUMMING_CACHE_DIR`)</li><li>SM120 split-K `hc` table, CuTe and Triton split-K verify GEMMs at every verify width from 24 to 80 rows, batch-sharded + candidate-exchange sampling</li><li>Gated DeltaNet state replay with one speculative state slot per request at every request count (`FLAN_GDN_SLOTS=1`)</li><li>Gated DeltaNet conv update tile by batch size (`FLAN_CONV1D_BLOCK_N=1-2:32,4-4:64,16-16:128`)</li><li>`VLLM_ENGINE_READY_TIMEOUT_S=1800`</li></ul> |
| API and multimodal | <ul><li>vLLM's Python frontend (`VLLM_USE_RUST_FRONTEND=0`)</li><li>OpenAI-compatible endpoint with `qwen4` reasoning and tool-call parsers (`--enable-auto-tool-choice`); `reasoning_effort` `minimal`/`medium`/`max` mapped onto `low`/`high`/`xhigh` (`FLAN_QWEN4_EFFORT_ALIASES=1`)</li><li>Up to `64` images per prompt (`--limit-mm-per-prompt`), keeping full screenshot history across turns</li></ul> |

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, no NVLink</li><li>Stock power limits (`575 W` and `600 W`); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D</li><li>64 GB DDR5 (`61,824 MiB` visible; `~32 GiB` pinned shared memory for the FP8 n-gram table, `7.6–7.7 GiB` available around the `r14` gate run)</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - The `## Numbers` figures come from the `2026-12-08` `07:15 UTC` boot of `r14` through this repository's launcher (the `86/86` strict gate, `qualify`, the probes, the image probe, and the pool and memory figures at the top), from a three-pair screen and an image-preprocessing run of `r12` on both frontends (`2026-12-07`), and, for the KL against BF16, from a boot of the `r12` image on the `r14` checkpoint (`2026-12-08`): `r13` and `r14` run `r12`'s kernels, and `r13`'s identity record equals `r12`'s. The step-time figures of earlier stages come from their own screens. The KL against fp8 KV and the context at 16 running requests in the configuration section were measured on `r9` (`2026-12-06`) and were not measured again on `r12`, `r13` or `r14`. Overlay bytes in `docker/overlay/` match the measured images (`python3 scripts/check-overlay.py` verifies them without Docker).
- **Checkpoint build**
  - The measured `r14` checkpoint was built once; `scripts/build-experts.sh` repeats the build and compares the 40 expert shards with its sums. NumPy adds each block's squared errors in float32, in an order that can depend on the CPU and the NumPy build, so a near-tie between two block scales can resolve the other way and change a shard's bytes; the script stops on a mismatch and names the shards (`ALLOW_MISMATCH=1` builds an unmeasured checkpoint).
- **Non-deterministic greedy forks (GDN attention)**
  - vLLM's Gated DeltaNet attention does not support `VLLM_BATCH_INVARIANT=1`, so identical greedy runs can fork at near-tie tokens across batch shapes (5 of 6 identity prompts diverged at tokens 12–99 between two boots of the `r11` image; [qualify table][qualify-r11q3-txt]). On the `r12`, `r13` and `r14` boots two greedy runs of the same prompts gave identical token IDs, which a boot does not show to hold in general.
- **Exact image kernels; lossy KV format and expert weights**
  - The image's overlays keep the target model's output: target verification preserves the target distribution; `r7` candidate-exchange sampling is bit-identical for greedy and top-k and recorded `0` mismatches across `847` greedy + `6,712` top-p verified request-steps on `r7` (with opt-out env switches documented in [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).
  - `r8` state replay ([measurements](bench/README.md#gated-deltanet-replay-microbenchmark)): in a 4,000-step microbenchmark on each card, replayed states and outputs were bit-identical to the replay kernel's direct path. That kernel matches vLLM's Triton port bit for bit (on the steps that share the port's tile) and differs from vLLM's CUDA kernel, which `r7` runs at 5–16 requests, by at most `36–55` ulp of each state's largest element, a rounding-order difference.
  - A canary boot of the `r8` image with fp8 KV, filling every state cell replay leaves stale with NaN, passed its probes: counting to 2,500 in 12 streams and up to 1,500 in 24 staggered streams, `39/39` sampled requests, gate `84` + one host-swap warning, and known answers `53/54`, the miss a bold `**Canberra**` at one stream, where replay is off ([canary files][qualify-r8]).
  - `r10` keeps that class: its width tables run the split-K kernels and rounding class of the `r5`–`r6` routes at other row counts, its drafter plans change only draft tokens, and its pinned table fixes which all-reduce kernel variant each size runs, a choice earlier releases left to each boot's tuning.
  - `r11`'s state slots run the replay kernel at 1–4 requests too, where `r10` ran vLLM's CUDA kernel: the rounding-order difference above, now at every request count. In a 600-step protocol test on three seeds, the slots kernel, its log and the worker's copies gave outputs and states bit-identical to `r8`'s kernel writing every state, and four injected faults failed ([protocol test](bench/README.md#gated-deltanet-state-slots-and-the-conv-tile)). The conv tile was bit-identical at every tile and batch size in its microbenchmark.
  - `r12` rounds each MoE w13 output once from the fp32 accumulator, where `r11`'s stream-K path rounded each K slice to bf16 and summed the slices in bf16, in an order the unordered atomics could change from run to run: one rounding per output instead of one per slice and per addition, the same on every run ([image stages](docker/README.md#stages) · [r12 probes](bench/README.md#release-r12)).
  - `r13` changes no kernel: its renderer maps three `reasoning_effort` values before the chat template, and request preprocessing moves from the Rust frontend's process to vLLM's Python frontend; its six identity prompts gave `r12`'s greedy token IDs.
  - `r14` changes no kernel and no format: it changes the weights of the routed experts, so its output differs from `r13`'s beyond rounding order, and its identity record differs from `r13`'s on five of six prompts.
  - The NVFP4 KV format since `r9` and the re-quantized experts of `r14` are the changes that alter output beyond rounding order: their KL against fp8 KV (measured on `r9`) and against BF16 are in [How the configuration fits](#how-the-configuration-fits-and-scales).
- **Context at 16 streams**
  - When running requests need more blocks than the pool holds, vLLM preempts a request and recomputes it, which stalls that stream. The context that fits at 16 running requests has not been measured on `r11` to `r14`, whose requests each reserve six fewer state blocks than `r10`'s.
- **Host RAM and prefill contention**
  - The pinned n-gram table leaves about `7.6 GiB` available on a 64 GB host (2026-12-08, [Gate report][gate-txt]); avoid running other large RAM workloads alongside the server. Beside a `61,346`-token cold prefill, a concurrent decoding stream ran at `20.3` steps/s vs `194.4` uncontended (2026-12-08, [Gate report][gate-txt]). Screenshots take host memory while they are processed: 64 screenshots of 1280x800 lowered available memory by `0.94 GiB` (2026-12-08, [image probe][images-r14]).
- **Repository map**
  - **Build and config:** [Docker & overlays](docker/README.md) · [Launcher & profile](scripts) · [Expert quantizer](tools) · [Switches & rollbacks](docs/CONFIGURATION.md)
  - **Benchmarks and licences:** [Probes & raw results](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model assets keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-log]: bench/results/20261208T071852Z-qwen4-r14/boot-qualify.log.gz
[qualify-dir]: bench/results/20261206T223157Z-qwen4-kvn4
[qualify-r14]: bench/results/20261208T071852Z-qwen4-r14
[qualify-r13]: bench/results/20261208T010733Z-qwen4-r13
[qualify-r12]: bench/results/20261207T190025Z-qwen4-r12
[qualify-r11]: bench/results/20261207T101115Z-qwen4-r11
[qualify-r10]: bench/results/20261207T041141Z-qwen4-r10
[qualify-json]: bench/results/20261208T071852Z-qwen4-r14/qualify.json
[qualify-txt]: bench/results/20261208T071852Z-qwen4-r14/qualify.txt
[gate-txt]: bench/results/20261208T071852Z-qwen4-r14/gate-r14.txt
[identity-r14]: bench/results/20261208T071852Z-qwen4-r14/identity.txt
[images-r14]: bench/results/20261208T071852Z-qwen4-r14/images-r14.jsonl
[images-r13]: bench/results/20261208T010733Z-qwen4-r13/images-r13.jsonl
[ingest-len]: bench/README.md#reasoning-length-on-the-image-ingest-question
[convert-report]: bench/results/20261208T013911Z-qwen4-4o6-kl-bf16/convert-report.json
[imgcap]: bench/results/20261207T223234Z-qwen4-imgcap
[efforts-r12py]: bench/results/20261207T232346Z-qwen4-frontend/efforts-r12py.jsonl
[qualify-r11q3-txt]: bench/results/20261207T143908Z-qwen4-r11-q3/qualify.txt
[host-mem]: bench/results/20261206T223157Z-qwen4-kvn4/host-mem-r8n4.txt
[kv-summary]: bench/results/20261206T223157Z-qwen4-kvn4/summary.txt
[kl-bf16-txt]: bench/results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-r12q46b-vs-bf16.txt
[kl-bf16-sampled-txt]: bench/results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-sampled-r12q46b-vs-bf16.txt
[kl-r12-txt]: bench/results/20261207T224349Z-qwen4-r12-kl-bf16/kl-r12b-vs-bf16.txt
[kl-r12-sampled-txt]: bench/results/20261207T224349Z-qwen4-r12-kl-bf16/kl-sampled-r12b-vs-bf16.txt
[kl-txt]: bench/results/20261206T223157Z-qwen4-kvn4/kl-r8n4-vs-fp8.txt
[kl-floor-txt]: bench/results/20261206T223157Z-qwen4-kvn4/kl-fp8b-vs-fp8.txt
[ceiling-diag]: bench/README.md#cached-code-at-16-streams-and-the-kv-pool
[mtp-qualify]: bench/results/20261205T232838Z-qwen4-mtp-candidate/qualify.txt
[qualify-r4]: bench/results/20261206T014641Z-qwen4-r4
[qualify-r4-txt]: bench/results/20261206T014641Z-qwen4-r4/qualify.txt
[qualify-r5]: bench/results/20261206T113746Z-qwen4-r5
[qualify-r6]: bench/results/20261206T131659Z-qwen4-r6
[qualify-r7]: bench/results/20261206T171703Z-qwen4-r7
[qualify-r8]: bench/results/20261206T191555Z-qwen4-r8
[verdict-r5]: bench/results/20261206T113746Z-qwen4-r5/verdict-r5-vs-p74.md
[verdict-r6]: bench/results/20261206T085640Z-qwen4-screens/verdict-r6img-vs-r5.md
[verdict-r7]: bench/results/20261206T085640Z-qwen4-screens/verdict-s7-vs-r6img.md
[verdict-r8]: bench/results/20261206T085640Z-qwen4-screens/verdict-r8img-vs-r7img.md
[verdict-r9]: bench/results/20261206T085640Z-qwen4-screens/verdict-kvn4-vs-r8f.md
[verdict-gr]: bench/results/20261206T085640Z-qwen4-screens/verdict-gr-vs-r7img.md
[verdict-midw]: bench/results/20261206T085640Z-qwen4-screens/verdict-midw-vs-r9w.md
[verdict-sdr]: bench/results/20261206T085640Z-qwen4-screens/verdict-sdr-vs-r9s.md
[verdict-nosk]: bench/results/20261206T085640Z-qwen4-screens/verdict-nosk-vs-r11s.md
[verdict-r12py]: bench/results/20261206T085640Z-qwen4-screens/verdict-r12py-vs-r12c.md
[verdict-gs]: bench/results/20261206T085640Z-qwen4-screens/verdict-gs-vs-r10g.md
[verdict-cvb]: bench/results/20261206T085640Z-qwen4-screens/verdict-cvb-vs-r10v.md
