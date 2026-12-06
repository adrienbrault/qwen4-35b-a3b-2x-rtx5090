# Qwen4-35B-A3B on two RTX 5090s

<!-- serve-kit:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2, measured 2026-12-06](docs/img/recipe-card-eb9a1973.png)

<!-- serve-kit:card:end -->

Serving configuration, vLLM image overlay, launch scripts and raw measurements for Qwen4-35B-A3B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to sixteen concurrent coding agents from one desktop box with 64 GB of host RAM and two 32 GB GPUs (`2 × 32,607 MiB`). Two-way tensor parallelism shares one model copy across both cards to maximize the FP8 KV pool, prefix caching reuses growing agent histories, chunked prefill keeps decode responsive beside cold prompts, and RadixArk's DFlash2 drafter accelerates generation while the target model verifies every token.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [`primitive-ai/Qwen4-35B-A3B-NVFP4A16`](https://huggingface.co/primitive-ai/Qwen4-35B-A3B-NVFP4A16) (revision `038c3e15`: NVFP4 W4A16 routed experts, FP8 n-gram embedding table, BF16 elsewhere; text and image inputs; Apache-2.0).
  - Paired with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (revision `cb9d9b21`, downloaded from source rather than redistributed).
- **Engine** ([Docker build](docker/README.md) · [Switches](docs/CONFIGURATION.md))
  - `vllm/vllm-openai:qwen4` (`sha256:63a160da…`, TP2) with 18 overlay files across four stages; served release `r7` (`sha256:32686201…`) adds SM120 GEMM tables, split-K verify GEMMs, split-KV drafter window attention and candidate-exchange sampling.
- **Window and KV pool** ([Boot log][boot-log])
  - `262,144` tokens per request (`245,760` client window plus `16,384` output margin), across `16` concurrent slots sharing `1,730,150` FP8 KV tokens (`6.60×` the full window).
  - `12.94 GiB` weights, `0.75 GiB` CUDA graphs, and `16.6 GiB` KV cache per GPU; minimum free VRAM during a 257K cold prefill was `2,019 MiB`.
- **Enabled features** ([Served configuration](#served-configuration))
  - DFlash2 speculative decoding (`7` drafts at 1–4 requests, `4` at 5–16), prefix caching with `cached_tokens` in usage, chunked prefill, vision inputs (up to 16 images per prompt), reasoning (`reasoning_content`, efforts `low`/`high`/`xhigh`), and automatic tool calls.

## Numbers

Measured on December 6, 2026 UTC (`17:27 UTC`) on one boot of release `r7` (`sha256:32686201…`) at stock GPU power limits (`575 W` / `600 W`) and temperature zero. Per-stream decode is the median output rate from first to last token; aggregate decode is summed over the concurrent overlap window (never per-stream rate multiplied by concurrency). [Qualify receipt][qualify-json] · [Full table][qualify-txt] · [Gate report][gate-txt]

![Decode: per-stream rate and summed rate at 1, 4, 8 and 16 streams, for fresh prompts, fresh prompts with one long-context stream, and cached code](docs/img/decode.svg)

<details>
<summary>Fresh prompts and cached code full tables (2026-12-06 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65K cached code prompts per stream, 2,048 forced output tokens. [Full table][qualify-txt]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 635.8 | 615.8 | 581.9 | 0.10 / 0.10 |
| Fresh prompts | 4 | 40 | 434.9 | 1,684.9 | 1,526.3 | 0.13 / 0.38 |
| Fresh prompts | 8 | 40 | 287.0 | 2,320.3 | 2,099.7 | 0.13 / 0.74 |
| Fresh prompts | 16 | 40 | 210.8 | 3,249.4 | 2,708.7 | 0.15 / 1.40 |
| Fresh + 1 long stream | 16 | 44 | 207.0 | 3,181.7 | 2,748.5 | 0.20 / 1.40 |
| Cached code (`65K`) | 1 | 1 | 843.5 | 843.5 | 829.7 | 0.04 / 0.04 |
| Cached code (`65K`) | 16 | 16 | 286.9 | 4,675.9 | 4,193.6 | 0.48 / 1.11 |

| Cold prefill | Requests | Input tok/s | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: |
| `65,681` tokens, uncached | 3 | 23,443.6 | 2.80 / 2.80 |
| `257,167` tokens, uncached ([Gate report][gate-txt]) | 1 | 22,336 | 11.5 / 11.5 |

</details>

![Time to first token, p50 and p99, per cell](docs/img/ttft.svg)

- **Long context and prefix reuse (2026-12-06 UTC)** ([Gate report][gate-txt])
  - Cold `257,167`-token prefill reached first token in `11.5 s` (`22,336 tok/s`); resent, it hit `0.12 s` TTFT with `255,360` tokens served from the prefix cache, and recalled a needle at `10%` depth.
  - With that 257K stream decoding among 16 concurrent streams, aggregate decode held `4,516 tok/s` against `4,674 tok/s` for 16 short streams alone.
- **Mixed prefill contention (2026-12-06 UTC)** ([Gate report][gate-txt])
  - While a `33,321`-token cold prompt prefilled in `2.0 s` (`2,048`-token chunks), the longest inter-token gap across 15 concurrent decoding streams was `99 ms`.
- **Verification gate (2026-12-06 UTC)** ([Gate report][gate-txt])
  - Full strict gate passed `85 / 85` (`0` fail, `0` warn): vision history, prefix cache, efforts (`low`/`high`/`xhigh`), reasoning history, tool calls, 16-agent replay, mid-stream cancellation, long-context concurrency, and GPU/host health.

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with NVIDIA Container Toolkit, and `huggingface_hub`. The first boot compiles kernels into `CACHE_ROOT` (up to 30 min; `VLLM_ENGINE_READY_TIMEOUT_S=1800`); subsequent warm boots reuse the cache.

```sh
cp scripts/host.env.example scripts/host.env   # set MODEL_DIR, DRAFT_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh && scripts/fetch-dflash2.sh   # downloads pinned revisions (SHA-256 verified)
docker build --target r7 -t qwen4-35b-a3b-dflash2:r7 docker/
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f qwen4-35b-a3b
```

**Agent clients must send each assistant turn's `reasoning_content` back in conversation history.** The chat template renders prior reasoning on every earlier assistant turn (including tool turns); dropping it breaks prefix-cache reuse from the first altered turn onward ([Gate report][gate-txt]).

## How the configuration fits and scales

- **Lossless DFlash2 speculative decoding (`r4`)**
  - Proposes `7` draft tokens per step at 1–4 active requests and `4` at 5–16, while the target model verifies every token against its own distribution.
  - Replaces the checkpoint's 3-token MTP layer, lifting `c1` fresh decode from `474` to `636 tok/s` and `c16` cached code from `3,682` to `4,676 tok/s` ([MTP baseline][mtp-qualify] vs [r7 qualify][qualify-txt]).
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
  - Keeps the FP8 n-gram embedding table in pinned host memory (`~33 GiB` shared across both TP workers on the 64 GB host, leaving `~8.5 GiB` available during the gate run; [memory snapshot][host-mem]).

## Progression across served configurations

Newest first. Earlier configurations appear only in this section; every other section describes release `r7`.

<!-- serve-kit:progression:start variant=base -->

| Measured (UTC) | Model | Image | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-06 17:27 | qwen4-35b-a3b | r7 | 615.8 (635.8) | 1,684.9 (434.9) | 2,320.3 (287.0) | 3,249.4 (210.8) | 0.10 | 0.15 | `3de03f33` |
| 2026-12-06 13:23 | qwen4-35b-a3b | r6 | 623.8 (580.1) | 1,597.3 (410.8) | 2,288.6 (279.4) | 3,061.6 (197.8) | 0.10 | 0.24 | `a87b12de` |
| 2026-12-06 12:01 | qwen4-35b-a3b | r5 | 565.5 (554.8) | 1,452.6 (349.6) | 2,100.4 (264.5) | 2,863.4 (178.9) | 0.10 | 0.31 | `6ecf0f28` |
| 2026-12-06 02:29 | qwen4-35b-a3b | r4 | 600.7 (612.0) | 1,400.9 (337.1) | 2,034.1 (277.7) | 3,116.4 (207.3) | 0.10 | 0.23 | `5008058a` |

Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at that concurrency. Receipt is the first eight hex digits of the receipt file's sha256.

<!-- serve-kit:progression:end -->

Each stage below was gated on paired alternating-block screens by engine step time (`c1` 2K, `c4/c8/c16` 32K) before baking ([screen methodology](bench/README.md#paired-screens) · [rollback stages](docs/CONFIGURATION.md)).

| Stage | What changed | Step-time gain vs previous stage | Evidence |
| --- | --- | --- | --- |
| **r7** | Candidate-exchange sampling + `K + 1` drafter query rows | `+0.6%` c1 · `+1.4%` c4 · `+2.8%` c8 · `+4.5%` c16 | [Verdict][verdict-r7] · [Qualify][qualify-dir] |
| **r6** | NVFP4 drafter `lm_head` + batch-sharded sampling + Triton split-K | `+2.9%` c1 · `+6.2%` c4 · `+6.7%` c8 · `+6.0%` c16 | [Verdict][verdict-r6] · [Qualify][qualify-r6] |
| **r5** | SM120 split-K `hc` table + CuTe split-K verify GEMMs + split-KV drafter attention | `+8.1%` c1 · `+5.8%` c4 · `+6.8%` c8 · `+1.3%` c16 | [Verdict][verdict-r5] · [Qualify][qualify-r5] |
| **r4** | DFlash2 drafter (`7/4` drafts) + QSA indexer ring fix + SM120 decode GEMM tables | First served DFlash2 image (`+34%` c1 vs MTP¹) | [Qualify][qualify-r4] |

¹ Pre-DFlash2 baseline on unmodified `vllm/vllm-openai:qwen4` with 3-token MTP (2026-12-05 `23:28 UTC`): `474 tok/s` c1 fresh, `2,750 tok/s` c16 fresh, `3,682 tok/s` c16 cached code ([MTP qualify][mtp-qualify]).

## Served configuration

[`scripts/serve.sh`](scripts/serve.sh) launches release `r7` (`sha256:32686201…`) on `127.0.0.1:18022` with every overlay enabled via image environment variables ([all switches and rollbacks](docs/CONFIGURATION.md)).

| Item | Setting |
| --- | --- |
| Parallelism | <ul><li>TP2 across both RTX 5090 cards</li><li>FlashInfer PCIe IPC all-reduce (`--disable-custom-all-reduce`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`; no NVLink)</li></ul> |
| Request and cache | <ul><li>`262,144` max context (`245,760` client window + `16,384` margin), `16` concurrent slots</li><li>`fp8` KV cache (`1,730,150` tokens, `6.60×` window) and `fp8` sparse-attention indexer cache</li><li>Prefix caching on with `cached_tokens` reported (`--enable-prefix-caching --enable-prompt-tokens-details`)</li></ul> |
| Scheduling | <ul><li>Async scheduling and chunked prefill (`--async-scheduling --enable-chunked-prefill`)</li><li>`8,192`-token max batch budget paired with `--long-prefill-token-threshold 2048`</li></ul> |
| Speculative decode | <ul><li>RadixArk DFlash2 drafter: `7` draft tokens at 1–4 active requests, `4` at 5–16</li><li>NVFP4 drafter `lm_head` for proposals (BF16 target verification), split-KV 2,048-token drafter window attention, `K + 1` query rows</li></ul> |
| GPU execution | <ul><li>Humming NVFP4 MoE backend (`--moe-backend humming`)</li><li>SM120 split-K `hc` table, CuTe and Triton split-K verify GEMMs, batch-sharded + candidate-exchange sampling</li><li>`VLLM_USE_RUST_FRONTEND=1`, `VLLM_ENGINE_READY_TIMEOUT_S=1800`</li></ul> |
| API and multimodal | <ul><li>OpenAI-compatible endpoint with `qwen4` reasoning and tool-call parsers (`--enable-auto-tool-choice`)</li><li>Up to `16` images per prompt (`--limit-mm-per-prompt`), keeping full screenshot history across turns</li></ul> |

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, no NVLink</li><li>Stock power limits (`575 W` and `600 W`); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D</li><li>64 GB DDR5 (`61,824 MiB` visible; `~33 GiB` pinned shared memory for the FP8 n-gram table, `~8.5 GiB` available under serving load)</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - All `## Numbers` figures come from one `2026-12-06` boot of `r7` (`85/85` strict gate followed by `qualify`). Overlay bytes in `docker/overlay/` match the measured images (`python3 scripts/check-overlay.py` verifies them without Docker).
- **Non-deterministic greedy forks (GDN attention)**
  - vLLM's Gated DeltaNet attention does not support `VLLM_BATCH_INVARIANT=1`, so identical greedy runs can fork at near-tie tokens across batch shapes (5 of 6 identity prompts diverged at tokens 12–99 between boots of the same image; [qualify table][qualify-txt]).
- **Lossless verification and sampling fast path**
  - Target verification preserves the target distribution; `r7` candidate-exchange sampling is bit-identical for greedy and top-k and recorded `0` mismatches across `847` greedy + `6,712` top-p verified request-steps on `r7` (with opt-out env switches documented in [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).
- **Host RAM and prefill contention**
  - The pinned n-gram table leaves `~8.5 GiB` free on a 64 GB host; avoid running other large RAM workloads alongside the server. Beside a `61,486`-token cold prefill, a concurrent decoding stream ran at `19.7` steps/s vs `192.9` uncontended ([Gate report][gate-txt]).
- **Repository map**
  - **Build and config:** [Docker & overlays](docker/README.md) · [Launcher & profile](scripts) · [Switches & rollbacks](docs/CONFIGURATION.md)
  - **Benchmarks and licences:** [Probes & raw results](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model assets keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-log]: bench/results/20261206T171703Z-qwen4-r7/boot-qualify.log
[qualify-dir]: bench/results/20261206T171703Z-qwen4-r7
[qualify-json]: bench/results/20261206T171703Z-qwen4-r7/qualify.json
[qualify-txt]: bench/results/20261206T171703Z-qwen4-r7/qualify.txt
[gate-txt]: bench/results/20261206T171703Z-qwen4-r7/gate-r7.txt
[host-mem]: bench/results/20261206T171703Z-qwen4-r7/host-mem-qualify.txt
[mtp-qualify]: bench/results/20261205T232838Z-qwen4-mtp-candidate/qualify.txt
[qualify-r4]: bench/results/20261206T014641Z-qwen4-r4
[qualify-r5]: bench/results/20261206T113746Z-qwen4-r5
[qualify-r6]: bench/results/20261206T131659Z-qwen4-r6
[verdict-r5]: bench/results/20261206T113746Z-qwen4-r5/verdict-r5-vs-p74.md
[verdict-r6]: bench/results/20261206T085640Z-qwen4-screens/verdict-r6img-vs-r5.md
[verdict-r7]: bench/results/20261206T085640Z-qwen4-screens/verdict-s7-vs-r6img.md
