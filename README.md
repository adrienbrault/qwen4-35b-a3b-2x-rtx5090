# Qwen4-35B-A3B on two RTX 5090s

<!-- serve-kit:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2-nvfp4kv, measured 2026-12-06](docs/img/recipe-card-4f456413.png)

<!-- serve-kit:card:end -->

Serving configuration, vLLM image overlay, launch scripts and raw measurements for Qwen4-35B-A3B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to sixteen concurrent coding agents from one desktop box with 64 GB of host RAM and two 32 GB GPUs (`2 × 32,607 MiB`). Two-way tensor parallelism shares one model copy across both cards to maximize the NVFP4 KV pool, prefix caching reuses growing agent histories, chunked prefill keeps decode responsive beside cold prompts, and RadixArk's DFlash2 drafter accelerates generation while the target model verifies every token.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [`primitive-ai/Qwen4-35B-A3B-NVFP4A16`](https://huggingface.co/primitive-ai/Qwen4-35B-A3B-NVFP4A16) (revision `038c3e15`: NVFP4 W4A16 routed experts, FP8 n-gram embedding table, BF16 elsewhere; text and image inputs; Apache-2.0).
  - Paired with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (revision `cb9d9b21`, downloaded from source rather than redistributed).
- **Engine** ([Docker build](docker/README.md) · [Switches](docs/CONFIGURATION.md))
  - `vllm/vllm-openai:qwen4` (`sha256:63a160da…`, TP2) with 21 overlay files across five stages; image `r8` (`sha256:e5e167b5…`) adds SM120 GEMM tables, split-K verify GEMMs, split-KV drafter window attention, candidate-exchange sampling and Gated DeltaNet state replay. Served release `r9` runs that image with NVFP4 KV.
- **Window and KV pool** ([Boot log][boot-log] · [KV use by running requests][kv-summary])
  - `262,144` tokens per request (`245,760` client window plus `16,384` output margin), across `16` concurrent slots sharing `2,611,521` NVFP4 KV tokens (`9.96×` the full window; `2,618,606` and `2,620,023` on the two [served boots][served-boots]), `51 %` more than fp8 KV's `1,730,150`.
  - Each running request also holds about `57` of the pool's `1,843` blocks (`2,240` tokens each) whatever its length; context takes about one block per `2,240` tokens. At `16` running requests about `2.1M` tokens of context fit, about `129K` each; cached code at 16 streams (`16 × 65K` tokens) peaked at `74.7 %` KV use with no preemption.
  - `12.94 GiB` weights, `0.76 GiB` CUDA graphs and `16.59 GiB` available for the KV cache per GPU; minimum free VRAM during a 256K cold prefill was `2,025 MiB`.
- **Enabled features** ([Served configuration](#served-configuration))
  - DFlash2 speculative decoding (`7` drafts at 1–4 requests, `4` at 5–16), Gated DeltaNet state replay at 5–16 requests, prefix caching with `cached_tokens` in usage, chunked prefill, vision inputs (up to 16 images per prompt), reasoning (`reasoning_content`, efforts `low`/`high`/`xhigh`), and automatic tool calls.

## Numbers

Measured on December 6, 2026 UTC (`22:40 UTC`) on the qualify boot of release `r9`: image `r8` (`sha256:e5e167b5…`) with NVFP4 KV, at stock GPU power limits (`575 W` / `600 W`) and temperature zero. Per-stream decode is the median output rate from first to last token; aggregate decode is summed over the concurrent overlap window (never per-stream rate multiplied by concurrency). [Qualify receipt][qualify-json] · [Full table][qualify-txt] · [Gate report][gate-txt]

A second qualify run on the same boot (`22:43 UTC`, no gate attached) read per-stream rates from `5 %` lower (fresh prompts, 16 streams) to `18 %` higher (fresh prompts, one stream) and `5,085 tok/s` summed on cached code at 16 streams, while each cell's median engine step moved by at most `0.07 ms` ([second run][qualify2-txt] · [both runs](bench/README.md#release-r9-nvfp4-kv)).

![Decode: per-stream rate and summed rate at 1, 4, 8 and 16 streams, for fresh prompts, fresh prompts with one long-context stream, and cached code](docs/img/decode.svg)

<details>
<summary>Fresh prompts and cached code full tables (2026-12-06 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65K cached code prompts per stream, 2,048 forced output tokens. [Full table][qualify-txt]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 634.8 | 655.2 | 616.7 | 0.10 / 0.10 | 5.27 |
| Fresh prompts | 4 | 40 | 376.6 | 1,613.4 | 1,469.7 | 0.13 / 0.41 | 7.49 |
| Fresh prompts | 8 | 40 | 301.8 | 2,460.6 | 2,160.1 | 0.13 / 0.74 | 8.34 |
| Fresh prompts | 16 | 40 | 224.4 | 3,422.4 | 2,727.4 | 0.15 / 1.44 | 11.48 |
| Fresh + 1 long stream | 16 | 45 | 206.3 | 3,296.2 | 2,770.3 | 0.15 / 1.46 | 11.63 |
| Cached code (`65K`) | 1 | 1 | 825.2 | 825.2 | 818.3 | 0.02 / 0.02 | 5.41 |
| Cached code (`65K`) | 16 | 16 | 299.9 | 4,763.4 | 4,211.8 | 0.40 / 0.43 | 11.25 |

Step is the engine's median decode step.

| Cold prefill | Requests | Input tok/s | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: |
| `66,001` tokens, uncached | 3 | 23,223.6 | 2.84 / 2.85 |
| `256,186` tokens, uncached ([Gate report][gate-txt]) | 1 | 22,219 | 11.5 / 11.5 |

</details>

![Time to first token, p50 and p99, per cell](docs/img/ttft.svg)

- **Quality: NVFP4 KV is not lossless (2026-12-06 UTC)** ([KL][kl-txt] · [fp8 floor][kl-floor-txt] · [method](bench/README.md#release-r9-nvfp4-kv))
  - Teacher-forced next-token KL against an fp8 KV boot of the same image, over a fixed 1,718-token corpus: mean `0.0116` nats, p95 `0.0510`, top-1 agreement `96.80 %`. A second fp8 boot against the same reference, the boot-to-boot floor, read `0.0076`, `0.0356` and `97.56 %`: NVFP4 KV adds about `0.004` nats and costs `0.8` points of top-1, most on prose.
  - Decode agreement at 16 streams (decoded tokens that prefill also ranks first): `94.18` and `94.24 %` against `94.63 %` for fp8 KV the same evening ([decode agreement](bench/README.md#decode_agreepy)). vLLM's Qwen4 recipe stores these 10 layers' KV in NVFP4, the format the model was trained for.
- **Step time against fp8 KV (2026-12-06 UTC)** ([Verdict][verdict-r9])
  - A two-pair alternating screen on the same image reads engine steps `1.2–1.4 %` longer at one stream and `0.4–0.9 %` shorter at 4 to 16 streams; the verdict rule decides from the third pair, so every shape reads pending.
- **Long context, prefix reuse and prefill contention (2026-12-06 UTC)** ([Gate report][gate-txt])
  - Cold `256,186`-token prefill reached first token in `11.5 s` (`22,219 tok/s`); resent, it hit `0.08 s` TTFT with `255,360` tokens served from the prefix cache, and recalled a needle at `10 %` depth.
  - With that 256K stream decoding among 16 concurrent streams, aggregate decode held `4,833 tok/s` against `5,092 tok/s` for 16 short streams alone.
  - While a `32,698`-token cold prompt prefilled in `2.2 s` (`2,048`-token chunks), the longest inter-token gap across 15 concurrent decoding streams was `100 ms`.
- **Verification gate (2026-12-06 UTC)** ([Gate report][gate-txt])
  - Full strict gate passed `85 / 85` (`0` fail, `0` warn) on the qualify boot: vision history, prefix cache, efforts (`low`/`high`/`xhigh`), reasoning history, tool calls, 16-agent replay, mid-stream cancellation, long-context concurrency, and GPU/host health.

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with NVIDIA Container Toolkit, and `huggingface_hub`. The first boot compiles kernels into `CACHE_ROOT` (up to 30 min; `VLLM_ENGINE_READY_TIMEOUT_S=1800`); subsequent warm boots reuse the cache.

```sh
cp scripts/host.env.example scripts/host.env   # set MODEL_DIR, DRAFT_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh && scripts/fetch-dflash2.sh   # downloads pinned revisions (SHA-256 verified)
docker build --target r8 -t qwen4-35b-a3b-dflash2:r8 docker/
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f qwen4-35b-a3b
```

**Agent clients must send each assistant turn's `reasoning_content` back in conversation history.** The chat template renders prior reasoning on every earlier assistant turn (including tool turns); dropping it breaks prefix-cache reuse from the first altered turn onward ([Gate report][gate-txt]).

## How the configuration fits and scales

- **NVFP4 KV cache on the sparse-attention layers (`r9`)**
  - Stores the keys and values of the 10 QSA (sparse-attention) layers in NVFP4 (`--kv-cache-dtype nvfp4`); the indexer cache stays `fp8` and the DFlash2 drafter's KV `bf16`.
  - Raises the pool from `1,730,150` to `2,611,521` tokens and the context that fits at 16 running requests from about `1.0M` to `2.1M` tokens ([KV use][kv-summary] · [fp8 diagnosis][ceiling-diag]), at `0.004` nats of KL over the fp8 floor.
- **Gated DeltaNet state replay (`r8`)**
  - At 5–16 running requests each Gated DeltaNet layer stores one fp32 state per request per step, plus a log of the drafted tokens' update terms, and replays the accepted tokens at the next step, instead of storing a state per drafted token. At 1–4 requests vLLM's own kernel runs.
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
  - Keeps the FP8 n-gram embedding table in pinned host memory (`~32 GiB` shared across both TP workers on the 64 GB host, leaving `8.0 GiB` available after the r9 qualify boot ([memory snapshot][host-mem]) and `7.3–7.9 GiB` around the gate run).

## Progression across served configurations

Newest first. Earlier configurations appear only in this section; every other section describes release `r9`, the `r8` image with NVFP4 KV, so its receipt names image `r8`. The managed table lists the qualify receipts of `r4` to `r9`; the `r9` row reads image `r8`, the image it runs with NVFP4 KV (r9 was qualified under its own recipe name, so the table is rendered with `--history-recipe` for the earlier one).

<!-- serve-kit:progression:start variant=base -->

| Measured (UTC) | Model | Image | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-06 22:40 | qwen4-35b-a3b | r8 | 655.2 (634.8) | 1,613.4 (376.6) | 2,460.6 (301.8) | 3,422.4 (224.4) | 0.10 | 0.15 | `55e16f08` |
| 2026-12-06 20:30 | qwen4-35b-a3b | r7 | 662.4 (618.5) | 1,629.8 (390.1) | 2,374.9 (305.8) | 3,170.3 (209.3) | 0.10 | 0.22 | `03ce8972` |
| 2026-12-06 20:23 | qwen4-35b-a3b | r8 | 597.0 (562.9) | 1,616.3 (402.2) | 2,463.3 (311.9) | 3,379.6 (224.2) | 0.10 | 0.15 | `b44ef1aa` |
| 2026-12-06 17:27 | qwen4-35b-a3b | r7 | 615.8 (635.8) | 1,684.9 (434.9) | 2,320.3 (287.0) | 3,249.4 (210.8) | 0.10 | 0.15 | `3de03f33` |
| 2026-12-06 13:23 | qwen4-35b-a3b | r6 | 623.8 (580.1) | 1,597.3 (410.8) | 2,288.6 (279.4) | 3,061.6 (197.8) | 0.10 | 0.24 | `a87b12de` |
| 2026-12-06 12:01 | qwen4-35b-a3b | r5 | 565.5 (554.8) | 1,452.6 (349.6) | 2,100.4 (264.5) | 2,863.4 (178.9) | 0.10 | 0.31 | `6ecf0f28` |
| 2026-12-06 02:29 | qwen4-35b-a3b | r4 | 600.7 (612.0) | 1,400.9 (337.1) | 2,034.1 (277.7) | 3,116.4 (207.3) | 0.10 | 0.23 | `5008058a` |

Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at that concurrency. Receipt is the first eight hex digits of the receipt file's sha256.

<!-- serve-kit:progression:end -->

Each image stage below was gated on paired alternating-block screens by engine step time (`c1` 2K, `c4/c8/c16` 32K) before baking; `r9`, a launcher change, was screened the same way and checked for KL and decode agreement against fp8 KV ([screen methodology](bench/README.md#paired-screens) · [rollback stages](docs/CONFIGURATION.md)).

| Stage | What changed | Step-time gain vs previous stage | Evidence |
| --- | --- | --- | --- |
| **r9** | NVFP4 KV cache on the 10 QSA layers (launcher flag; not lossless) | `−1.4%` c1 · `+0.9%` c4 · `+0.4%` c8 · `+0.5%` c16 (two pairs) | [Verdict][verdict-r9] · [Qualify][qualify-dir] |
| **r8** | Gated DeltaNet state replay at 5–16 requests² | `−1.0%` c1 · `−0.8%` c4 · `+1.0%` c8 · `+4.7%` c16 (three pairs) | [Verdict][verdict-r8] · [Qualify][qualify-r8] |
| **r7** | Candidate-exchange sampling + `K + 1` drafter query rows | `+0.6%` c1 · `+1.4%` c4 · `+2.8%` c8 · `+4.5%` c16 | [Verdict][verdict-r7] · [Qualify][qualify-r7] |
| **r6** | NVFP4 drafter `lm_head` + batch-sharded sampling + Triton split-K | `+2.9%` c1 · `+6.2%` c4 · `+6.7%` c8 · `+6.0%` c16 | [Verdict][verdict-r6] · [Qualify][qualify-r6] |
| **r5** | SM120 split-K `hc` table + CuTe split-K verify GEMMs + split-KV drafter attention | `+8.1%` c1 · `+5.8%` c4 · `+6.8%` c8 · `+1.3%` c16 | [Verdict][verdict-r5] · [Qualify][qualify-r5] |
| **r4** | DFlash2 drafter (`7/4` drafts) + QSA indexer ring fix + SM120 decode GEMM tables | First served DFlash2 image (`+29%` c1 vs MTP¹) | [Qualify][qualify-r4] |

¹ Pre-DFlash2 baseline on unmodified `vllm/vllm-openai:qwen4` with 3-token MTP (2026-12-05 `23:28 UTC`): `474 tok/s` c1 fresh, `2,750 tok/s` c16 fresh, `3,682 tok/s` c16 cached code ([MTP qualify][mtp-qualify]).

² `r8` served fp8 KV: `1,730,150` tokens in `1,089` blocks, about `40` per running request, so about `1.0M` tokens of context fit at 16 running requests; cached code at 16 streams filled the pool to `98.8–99.7%`, and in two of four runs one request was preempted ([ceiling diagnosis][ceiling-diag]).

## Served configuration

[`scripts/serve.sh`](scripts/serve.sh) launches release `r9`, image `r8` (`sha256:e5e167b5…`) with NVFP4 KV, on `127.0.0.1:18022` with every overlay enabled via image environment variables ([all switches and rollbacks](docs/CONFIGURATION.md)).

| Item | Setting |
| --- | --- |
| Parallelism | <ul><li>TP2 across both RTX 5090 cards</li><li>FlashInfer PCIe IPC all-reduce (`--disable-custom-all-reduce`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`; no NVLink)</li></ul> |
| Request and cache | <ul><li>`262,144` max context (`245,760` client window + `16,384` margin), `16` concurrent slots</li><li>`nvfp4` KV cache on the 10 QSA layers (`2,611,521` tokens, `9.96×` window), `fp8` sparse-attention indexer cache, `bf16` drafter KV (`"kv_cache_dtype":"auto"`)</li><li>Prefix caching on with `cached_tokens` reported (`--enable-prefix-caching --enable-prompt-tokens-details`)</li></ul> |
| Scheduling | <ul><li>Async scheduling and chunked prefill (`--async-scheduling --enable-chunked-prefill`)</li><li>`8,192`-token max batch budget paired with `--long-prefill-token-threshold 2048`</li></ul> |
| Speculative decode | <ul><li>RadixArk DFlash2 drafter: `7` draft tokens at 1–4 active requests, `4` at 5–16</li><li>NVFP4 drafter `lm_head` for proposals (BF16 target verification), split-KV 2,048-token drafter window attention, `K + 1` query rows</li></ul> |
| GPU execution | <ul><li>Humming NVFP4 MoE backend (`--moe-backend humming`), its compiled kernels kept in the per-image cache (`HUMMING_CACHE_DIR`)</li><li>SM120 split-K `hc` table, CuTe and Triton split-K verify GEMMs, batch-sharded + candidate-exchange sampling</li><li>Gated DeltaNet state replay at 5–16 running requests (`FLAN_GDN_REPLAY=5-16`)</li><li>`VLLM_USE_RUST_FRONTEND=1`, `VLLM_ENGINE_READY_TIMEOUT_S=1800`</li></ul> |
| API and multimodal | <ul><li>OpenAI-compatible endpoint with `qwen4` reasoning and tool-call parsers (`--enable-auto-tool-choice`)</li><li>Up to `16` images per prompt (`--limit-mm-per-prompt`), keeping full screenshot history across turns</li></ul> |

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, no NVLink</li><li>Stock power limits (`575 W` and `600 W`); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D</li><li>64 GB DDR5 (`61,824 MiB` visible; `~32 GiB` pinned shared memory for the FP8 n-gram table, `8.0 GiB` available after the r9 qualify boot)</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - All `## Numbers` figures come from one `2026-12-06` boot of `r9` (the `85/85` strict gate, then the first of two `qualify` runs) and from two fp8 KV boots of the same image the same evening (the KL reference and floor, the decode-agreement control). That boot's launcher lacked only `HUMMING_CACHE_DIR`, which keeps compiled MoE kernels between boots. Overlay bytes in `docker/overlay/` match the measured images (`python3 scripts/check-overlay.py` verifies them without Docker).
- **Non-deterministic greedy forks (GDN attention)**
  - vLLM's Gated DeltaNet attention does not support `VLLM_BATCH_INVARIANT=1`, so identical greedy runs can fork at near-tie tokens across batch shapes (5 of 6 identity prompts diverged at tokens 12–99 between boots of the same image; [qualify table][qualify-txt]).
- **Exact image kernels, lossy KV format**
  - The image's overlays keep the target model's output: target verification preserves the target distribution; `r7` candidate-exchange sampling is bit-identical for greedy and top-k and recorded `0` mismatches across `847` greedy + `6,712` top-p verified request-steps on `r7` (with opt-out env switches documented in [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).
  - `r8` state replay ([measurements](bench/README.md#gated-deltanet-replay-microbenchmark)): in a 4,000-step microbenchmark on each card, replayed states and outputs were bit-identical to the replay kernel's direct path. That kernel matches vLLM's Triton port bit for bit (on the steps that share the port's tile) and differs from vLLM's CUDA kernel, which `r7` runs at 5–16 requests, by at most `36–55` ulp of each state's largest element, a rounding-order difference.
  - A canary boot of the `r8` image with fp8 KV, filling every state cell replay leaves stale with NaN, passed its probes: counting to 2,500 in 12 streams and up to 1,500 in 24 staggered streams, `39/39` sampled requests, gate `84` + one host-swap warning, and known answers `53/54`, the miss a bold `**Canberra**` at one stream, where replay is off ([canary files][qualify-r8]).
  - The NVFP4 KV format of `r9` is the one change that alters output: its KL and decode agreement against fp8 KV are in [Numbers](#numbers).
- **Context at 16 streams**
  - At `16` running requests the pool holds about `2.1M` tokens of context (about `129K` per request); past that vLLM preempts a request and recomputes it, which stalls that stream. Cached code at 16 streams (`16 × 65K` tokens plus `2,048` output each) peaked at `74.7 %` KV use ([KV use by running requests][kv-summary]).
- **Host RAM and prefill contention**
  - The pinned n-gram table leaves about `7–8 GiB` free on a 64 GB host; avoid running other large RAM workloads alongside the server. Beside a `61,001`-token cold prefill, a concurrent decoding stream ran at `19.0` steps/s vs `191.3` uncontended ([Gate report][gate-txt]).
- **Repository map**
  - **Build and config:** [Docker & overlays](docker/README.md) · [Launcher & profile](scripts) · [Switches & rollbacks](docs/CONFIGURATION.md)
  - **Benchmarks and licences:** [Probes & raw results](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model assets keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-log]: bench/results/20261206T223157Z-qwen4-kvn4/boot-r8n4.log
[served-boots]: bench/results/20261207T004752Z-qwen4-r9
[qualify-dir]: bench/results/20261206T223157Z-qwen4-kvn4
[qualify-json]: bench/results/20261206T223157Z-qwen4-kvn4/qualify.json
[qualify-txt]: bench/results/20261206T223157Z-qwen4-kvn4/qualify.txt
[qualify2-txt]: bench/results/20261206T223157Z-qwen4-kvn4/qualify-2.txt
[gate-txt]: bench/results/20261206T223157Z-qwen4-kvn4/gate-r8n4.txt
[host-mem]: bench/results/20261206T223157Z-qwen4-kvn4/host-mem-r8n4.txt
[kv-summary]: bench/results/20261206T223157Z-qwen4-kvn4/summary.txt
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
