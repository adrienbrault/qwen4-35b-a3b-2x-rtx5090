# Qwen4-35B-A3B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2-nvfp4kv, measured 2026-12-08](docs/img/recipe-card-b33ff9be.png)

<!-- sonde-llm:card:end -->

Serving configuration, vLLM image overlay, launch scripts and raw measurements for Qwen4-35B-A3B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to sixteen concurrent coding agents from one desktop box with 64 GB of host RAM and two 32 GB GPUs (`2 × 32,607 MiB`). Tensor parallelism shares one model copy across both cards to maximize the NVFP4 KV pool, prefix caching reuses growing agent histories, chunked prefill keeps decode responsive beside cold prompts, and RadixArk's DFlash2 drafter accelerates generation while the target model verifies every token.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [`AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24`](https://huggingface.co/AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24) (`608c9c7f`, Apache-2.0): [`primitive-ai/Qwen4-35B-A3B-NVFP4A16`](https://huggingface.co/primitive-ai/Qwen4-35B-A3B-NVFP4A16) (`038c3e15`) with its 40 routed-expert shards re-quantized from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) BF16 (`e45bb952`): FP8 on layers 15–24 and Four-Over-Six NVFP4 on the other 30 ([quantizers](tools); outputs identical to the measured build, [Hub checkpoint check](bench/results/20261208T170347Z-qwen4-r15-hub-checkpoint)).
  - Paired with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`cb9d9b21`, downloaded from source).
- **Engine** ([Docker build](docker/README.md) · [Switches](docs/CONFIGURATION.md))
  - `vllm/vllm-openai:qwen4` (`sha256:63a160da…`, TP2) built to image `r13` (`sha256:a2a0276c…`) with SM120 split-K GEMM tables, single-slot Gated DeltaNet state replay, candidate-exchange sampling, non-stream-K MoE `w13` GEMMs, and reasoning-effort aliases.
  - Served release `r15` runs that image on vLLM's Python frontend with NVFP4 KV cache and Humming MoE kernels (FP8/NVFP4 weights, BF16 activations).
- **Window and KV pool** ([Boot log][boot-log] · [Gate report][gate-txt])
  - `262,144` tokens per request (`245,760` client window + `16,384` output margin), across `16` concurrent slots sharing `2,823,765` NVFP4 KV tokens (`10.77×` window).
  - Per GPU: `14.6 GiB` weights, `0.77 GiB` CUDA graphs, and `14.98 GiB` available for KV cache (`1,605` blocks); minimum free VRAM during a 255K cold prefill was `1,941 MiB` (2026-12-08).
- **Enabled features** ([Served configuration](#served-configuration))
  - DFlash2 speculative decoding (`7` drafts at 1–4 streams, `4` at 5–16), prefix caching with `cached_tokens` in usage, chunked prefill, vision up to 64 images per prompt, reasoning (`reasoning_content`, efforts `low`/`high`/`xhigh` plus `minimal`/`medium`/`max` aliases), and automatic tool calls.

## Numbers

Measured on 2026-12-08 UTC (`11:21 UTC`) on the qualify boot of release `r15` (image `r13`, `sha256:a2a0276c…`, Python frontend, NVFP4 KV, FP8 experts on layers 15–24) at stock GPU power limits (`575 W` / `600 W`) and temperature zero. Per-stream decode is median first-to-last token rate; aggregate decode is summed over the concurrent overlap window. [Qualify receipt][qualify-json] · [Full table][qualify-txt] · [Gate report][gate-txt]

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 256K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-08 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65K cached code prompts per stream, 2,048 forced output tokens. [Full table][qualify-txt]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 511.7 | 521.5 | 486.1 | 0.10 / 0.11 | 5.26 | 2.74 |
| Fresh prompts | 4 | 40 | 309.3 | 1,258.9 | 1,155.2 | 0.13 / 0.45 | 7.50 | 2.56 |
| Fresh prompts | 8 | 40 | 247.8 | 2,018.5 | 1,800.2 | 0.14 / 0.77 | 8.45 | 2.44 |
| Fresh prompts | 16 | 40 | 178.5 | 2,794.9 | 2,371.7 | 0.14 / 1.46 | 11.46 | 2.42 |
| Fresh + 1 long stream | 16 | 46 | 183.0 | 2,972.1 | 2,517.3 | 0.15 / 1.42 | 11.80 | 2.65 |
| Cached code (`65K`) | 1 | 1 | 856.4 | 856.4 | 843.3 | 0.04 / 0.04 | 5.44 | 4.68 |
| Cached code (`65K`) | 16 | 16 | 289.5 | 4,626.7 | 3,995.3 | 0.83 / 0.85 | 11.73 | 3.43 |

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-08 UTC)</summary>

One prompt grown in doubling steps, each a prefix of the next, so each step prefills only the appended tokens; each step then decodes 256 tokens of prose analysis at one stream ([method](bench/README.md#what-qualify-measures)). [Full table][qualify-txt]

| Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,193 | 0 | 4,193 | 0.19 | 21,992 | 497.7 | 5.30 | 2.59 |
| 8,318 | 2,240 | 6,078 | 0.27 | 22,266 | 506.7 | 5.24 | 2.64 |
| 16,551 | 6,720 | 9,831 | 0.47 | 20,715 | 575.3 | 5.17 | 2.81 |
| 32,968 | 15,680 | 17,288 | 0.79 | 22,022 | 532.8 | 5.18 | 2.69 |
| 65,858 | 31,360 | 34,498 | 1.52 | 22,740 | 577.7 | 5.29 | 3.05 |
| 131,519 | 64,960 | 66,559 | 3.04 | 21,906 | 504.3 | 5.01 | 2.51 |
| 256,826 | 129,920 | 126,906 | 6.07 | 20,922 | 616.8 | 5.38 | 3.24 |

Appended prefill holds `20,715–22,740 tok/s` from 4K to 256K context with decode steps at `5.01–5.38 ms`. A cold `254,612`-token prompt reached first token in `11.6 s` (`21,856 tok/s`, [Gate report][gate-txt]).

</details>

### Quality against BF16 (2026-12-08 UTC)

Mean next-token KL divergence (nats, lower is better) and top-1 agreement against `Qwen/Qwen4-35B-A3B` BF16 (`849378c8`, TP4 eager, BF16 KV; repeat floor `0`). All quantized rows run on the same served image with NVFP4 KV ([method](bench/README.md#kl-against-bf16-on-the-r15-checkpoint)).

| Checkpoint | Frozen (1,718 tok) | BF16-sampled (23,482 tok) | KV pool | Evidence |
| --- | ---: | ---: | ---: | --- |
| **`r15` (FP8 layers 15–24 + 4/6 NVFP4)** | **0.0178 (94.82 %)** | **0.0376 (95.03 %)** | 2,823,765 | [Frozen][kl-r15-txt] · [Sampled][kl-r15-sampled-txt] |
| `r14` (all 40 layers 4/6 NVFP4) | 0.0202 (94.12 %) | 0.0455 (94.64 %) | 3,253,048 | [Frozen][kl-bf16-txt] · [Sampled][kl-bf16-sampled-txt] |
| `r12` (`primitive-ai` min-max RTN) | 0.0205 (95.46 %) | 0.0475 (94.56 %) | 3,253,048 | [Frozen][kl-r12-txt] · [Sampled][kl-r12-sampled-txt] |

- **What `r15` trades against `r14` (2026-12-08 UTC)** ([Verdict][verdict-p10] · [r15 probes](bench/README.md#release-r15))
  - Cuts BF16-sampled KL from `0.0455` to `0.0376` nats (chat `0.0912 → 0.0779`, chat-think `0.1054 → 0.0819`) in exchange for `3.0–5.1 %` longer decode steps in a three-pair screen and a `13.2 %` smaller KV pool.
  - Decode agreement at 16 streams holds `94.36–94.49 %` (`r14`: `94.32–94.41 %`); counting to 2,500 passes `12/12` and `16/16` churning streams; two-turn cache equality passes `16/16`.
- **Long context, prefix reuse and prefill contention (2026-12-08 UTC)** ([Gate report][gate-txt])
  - Cold `254,612`-token prefill took `11.6 s` (`21,856 tok/s`); resent, first token returned in `0.16 s` (`253,120` cached tokens), and a `254,616`-token prompt recalled a needle at `10 %` depth.
  - Beside a `33,039`-token cold prefill (`2.0 s`, `2,048`-token chunks), max inter-token gap across 15 concurrent decoding streams was `101 ms`; adding a 255K stream to 16 concurrent streams held `4,397 tok/s` aggregate decode.
- **Vision and reasoning efforts (2026-12-08 UTC)** ([image probe][images-r15] · [frontend screen][verdict-r12py])
  - Switching to vLLM's Python frontend cut 16-screenshot (`1280×800`) TTFT from `35–45 s` cold / `17–19 s` warm on the Rust frontend to `1.5 s` / `0.08 s`, with flat decode steps.
  - 1, 16, 32 and 64 screenshots answered correctly (`0.13`, `1.49`, `2.96`, `5.98 s` cold; `0.06–0.11 s` warm; `<= 1.10 GiB` host RAM delta). Efforts `minimal`/`medium`/`max` alias cleanly to `low`/`high`/`xhigh`.
- **Verification gate (2026-12-08 UTC)** ([Gate report][gate-txt] · [near-tie](bench/README.md#the-chat-canberra-near-tie))
  - Strict gate passed `85/86` checks (`0` warn), covering 33-screenshot vision history, prefix reuse, reasoning history, tool calls, 16-agent replay, cancellation, long-context concurrency, and host health.
  - The sole failure is `chat-canberra` at one stream: `r15` answers `**Canberra**` in markdown bold (BF16 answers plain `Canberra` by only `0.125` nats; `r15` prefers `**` by `0.625` nats; [r15][margin-r15] · [BF16][margin-bf16]). At 4 streams `r15` answers plain `Canberra` `12/12` times.

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with NVIDIA Container Toolkit, `huggingface_hub`, and Python 3 with NumPy. First boot compiles kernels into `CACHE_ROOT` (up to 30 min); warm boots reuse the cache.

```sh
cp scripts/host.env.example scripts/host.env   # set BASE_MODEL_DIR, R14_MODEL_DIR, MODEL_DIR, DRAFT_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh && scripts/fetch-dflash2.sh   # r15 checkpoint and drafter at pinned revisions (SHA-256 verified)
docker build --target r13 -t qwen4-35b-a3b-dflash2:r13 docker/
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f qwen4-35b-a3b
```

To rebuild the r15 checkpoint from source instead, run `scripts/fetch.sh base`, `scripts/build-experts.sh` (r14's 4/6 NVFP4 experts from BF16, about 40 min, writes 17 GiB) and `scripts/build-fp8-experts.sh` (FP8 experts on layers 15–24, about 10 s per layer, writes 7.5 GiB). Set `MODEL_DIR=$R14_MODEL_DIR` to serve `r14` (full NVFP4, `3.25M` KV pool; `scripts/fetch.sh r14` downloads it) or `MODEL_DIR=$BASE_MODEL_DIR` for `r13` (`scripts/fetch.sh base`).

**Agent clients must send each assistant turn's `reasoning_content` back in conversation history.** The chat template renders prior reasoning on every earlier assistant turn (including tool turns); dropping it breaks prefix-cache reuse from the first altered turn onward ([Gate report][gate-txt]).

## How the configuration fits and scales

- **Mixed-precision routed experts (`r14`–`r15`)**
  - Layers 15–24 use FP8 E4M3 routed experts with per-channel FP32 scales (`0.026` relative RMS weight error), while the other 30 layers use data-free Four-Over-Six NVFP4 (`0.082` RMS error, searching 15 candidate scales per 16-weight block; [quantizers](tools)).
  - Cuts BF16-sampled KL from `0.0475` (`primitive-ai` RTN) → `0.0455` (`r14`) → `0.0376` (`r15`) at `1.66 GiB`/GPU extra weight footprint (`−13.2 %` KV pool, `+3.0–5.1 %` step vs `r14`; [verdict][verdict-p10]).
- **NVFP4 KV cache and single-slot Gated DeltaNet replay (`r8`–`r9`, `r11`)**
  - The 10 sparse-attention (QSA) layers store KV in NVFP4 (`fp8` indexer, `bf16` drafter), raising the pool from `1.73M` to `2.62M` tokens (`r9`, [KV summary][kv-summary]).
  - Gated DeltaNet layers store one speculative state slot per request (instead of seven) and replay accepted tokens from a compact update log, lifting the pool `+24.2 %` (`2.62M → 3.25M` in `r11`, `2.82M` with `r15` FP8 layers) while cutting `c16` step time `4.7 %` ([r8 verdict][verdict-r8] · [slots verdict][verdict-gs]).
- **Lossless DFlash2 speculative decoding (`r4`–`r7`)**
  - Proposes `7` draft tokens at 1–4 streams and `4` at 5–16 while the target model verifies every token; lifts `c1` fresh decode from `474` to `612 tok/s` vs 3-token MTP ([MTP qualify][mtp-qualify] vs [r4 qualify][qualify-r4-txt]).
  - Window-trimmed split-KV drafter attention (`2.5–4×` faster drafter attention), `K + 1` query rows, SM120 skinny-GEMM drafter linears, and an NVFP4 drafter `lm_head` cut drafter overhead across all batch sizes ([r6][verdict-r6] · [r7][verdict-r7] · [r10][verdict-sdr]).
- **SM120 GEMM tables, split-K verify kernels and candidate-exchange sampling (`r5`–`r7`, `r10`, `r12`)**
  - Custom SM120 split-K `hc` tables, CuTe/Triton split-K verify GEMMs at every width (24–80 rows), and a pinned PCIe IPC all-reduce tactic table cut decode steps `5.8–8.1 %` (`r5`) plus `1.8–4.8 %` at intermediate widths (`r10`; [widths verdict][verdict-midw]).
  - Batch-sharded sampling with top-K candidate exchange replaces full-logit all-gathers (`r6`–`r7`), and disabling stream-K on the Humming `w13` GEMM rounds each output once from fp32 deterministically (`r12`, [nosk verdict][verdict-nosk]).
- **Python frontend, 64-image cap and reasoning-effort aliases (`r13`)**
  - Moving request preprocessing from the Rust frontend to vLLM's Python frontend eliminates a `35–45 s` cold / `17–19 s` warm 16-screenshot bottleneck (`1.5 s` / `0.08 s`), raises `--limit-mm-per-prompt` to `64` at zero KV cost, and aliases `minimal`/`medium`/`max` onto `low`/`high`/`xhigh` ([verdict][verdict-r12py] · [images][images-r13]).
- **Chunked prefill and host-RAM n-gram table**
  - Caps concurrent prefill chunks at `2,048` tokens (`8,192` solo) and keeps the 20B FP8 n-gram table in pinned host memory (`~32 GiB` shared across TP2 workers, leaving `~7.7 GiB` free on a 64 GB host; [Gate report][gate-txt]).

## Progression across served configurations

Newest first. All other sections describe release `r15`. The top five rows (`2026-12-07 14:42` onward) use writing/reasoning floor prompts only; earlier rows mixed coding and extraction prompts and are not directly comparable on floor tok/s.

<!-- sonde-llm:progression:start variant=base -->

| Measured (UTC) | Model | Image | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | KV pool | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-08 11:21 | qwen4-35b-a3b | r13 | 521.5 (511.7) | 1,258.9 (309.3) | 2,018.5 (247.8) | 2,794.9 (178.5) | 0.10 | 0.14 | 2,823,765 | `e458c699` |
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

Each stage below was gated on paired alternating-block screens or KL checks before promotion ([methodology](bench/README.md#paired-screens) · [rollbacks](docs/CONFIGURATION.md)).

| Stage | What changed | Key effect vs previous stage | Evidence |
| --- | --- | --- | --- |
| **r15** | FP8 routed experts on layers 15–24 (`−13.2 %` KV pool) | Sampled KL `0.0455 → 0.0376`; steps `+3.0–5.1 %` | [Verdict][verdict-p10] · [KL][kl-r15-sampled-txt] · [Qualify][qualify-r15] |
| **r14** | Four-Over-Six NVFP4 routed experts (data-free) | Sampled KL `0.0475 → 0.0455`; step & pool flat | [KL][kl-bf16-sampled-txt] · [Qualify][qualify-r14] |
| **r13** | Python frontend, 64-image cap, effort aliases | 16-image TTFT `35–45 s → 1.5 s`; decode steps flat | [Verdict][verdict-r12py] · [Qualify][qualify-r13] |
| **r12** | Humming MoE `w13` GEMM without stream-K | Deterministic fp32 rounding; steps within `±0.6 %` | [Verdict][verdict-nosk] · [Qualify][qualify-r12] |
| **r11** | Single GDN speculative slot + batch conv tile | KV pool `+24.2 %`; `c4` `+2.1 %`, `c1` `−1 %` | [Slots][verdict-gs] · [Conv][verdict-cvb] · [Qualify][qualify-r11] |
| **r10** | Full-width split-K + drafter skinny GEMMs + AR table | `c3–c14` `+1.8–4.8 %`; `c1` `+0.6–1.5 %` | [Widths][verdict-midw] · [Drafter][verdict-sdr] · [Qualify][qualify-r10] |
| **r9** | NVFP4 KV cache on the 10 QSA layers | KV pool `+51 %` (`1.73M → 2.62M`); steps flat | [Verdict][verdict-r9] · [Qualify][qualify-dir] |
| **r8** | Gated DeltaNet state replay (5–16 streams) | `c16` `+4.7 %`, `c8` `+1.0 %` | [Verdict][verdict-r8] · [Qualify][qualify-r8] |
| **r7** | Candidate-exchange sampling + `K + 1` query rows | `c8` `+2.8 %`, `c16` `+4.5 %` | [Verdict][verdict-r7] · [Qualify][qualify-r7] |
| **r6** | NVFP4 drafter `lm_head` + batch-sharded sampling | `c4–c16` `+6.0–6.7 %`, `c1` `+2.9 %` | [Verdict][verdict-r6] · [Qualify][qualify-r6] |
| **r5** | SM120 split-K `hc` + verify GEMMs + split-KV drafter | `c1–c8` `+5.8–8.1 %` | [Verdict][verdict-r5] · [Qualify][qualify-r5] |
| **r4** | DFlash2 drafter (`7/4` drafts) + SM120 decode tables | `c1` fresh `+29 %` vs 3-token MTP¹ | [Qualify][qualify-r4] |

¹ Pre-DFlash2 baseline on unmodified `vllm/vllm-openai:qwen4` with 3-token MTP (2026-12-05 `23:28 UTC`): `474 tok/s` c1 fresh, `2,750 tok/s` c16 fresh, `3,682 tok/s` c16 cached code ([MTP qualify][mtp-qualify]).

## Served configuration

[`scripts/serve.sh`](scripts/serve.sh) launches release `r15` (image `r13`, `sha256:a2a0276c…`) on `127.0.0.1:18022` with all overlays enabled via image environment variables ([switches and rollbacks](docs/CONFIGURATION.md)).

| Item | Setting |
| --- | --- |
| Checkpoint | <ul><li>[`AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24`](https://huggingface.co/AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24) (`608c9c7f`), downloaded by `scripts/fetch.sh` and checked against its `SHA256SUMS`</li><li>`primitive-ai/Qwen4-35B-A3B-NVFP4A16` (`038c3e15`) with routed experts quantized from BF16 (`e45bb952`): layers 15–24 in FP8 (`tools/quant_fp8_experts.py`), other 30 layers in Four-Over-Six NVFP4 (`tools/quant_nvfp4_experts.py`)</li><li>Rebuilt shards verified against [`scripts/experts-r15-fp8.SHA256SUMS`](scripts/experts-r15-fp8.SHA256SUMS) and [`scripts/experts-r14.SHA256SUMS`](scripts/experts-r14.SHA256SUMS)</li></ul> |
| Parallelism | <ul><li>TP2 across both RTX 5090 cards (no NVLink)</li><li>FlashInfer PCIe IPC all-reduce (`--disable-custom-all-reduce`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`) with a fixed tactic table</li></ul> |
| Request and cache | <ul><li>`262,144` max context (`245,760` client window + `16,384` margin), `16` concurrent slots</li><li>`nvfp4` KV cache on the 10 QSA layers (`2,823,765` tokens, `10.77×` window), `fp8` indexer cache, `bf16` drafter KV</li><li>Prefix caching enabled with `cached_tokens` reported (`--enable-prefix-caching --enable-prompt-tokens-details`)</li></ul> |
| Scheduling | <ul><li>Async scheduling and chunked prefill (`--async-scheduling --enable-chunked-prefill`)</li><li>`8,192`-token max batch budget paired with `--long-prefill-token-threshold 2048`</li></ul> |
| Speculative decode | <ul><li>RadixArk DFlash2 drafter: `7` drafts at 1–4 streams, `4` at 5–16</li><li>NVFP4 drafter `lm_head` (BF16 target verification), split-KV 2,048-token drafter attention, `K + 1` query rows, SM120 skinny-GEMM drafter linears</li></ul> |
| GPU execution & API | <ul><li>Humming MoE backend (`--moe-backend humming`, non-stream-K `w13`), SM120 split-K `hc`/verify GEMMs, single-slot GDN replay, batch-sized GDN conv tiles, candidate-exchange sampling</li><li>Python frontend (`VLLM_USE_RUST_FRONTEND=0`), `qwen4` reasoning and tool-call parsers, `minimal`/`medium`/`max` effort aliases, `--limit-mm-per-prompt '{"image":64}'`</li></ul> |

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, no NVLink</li><li>Stock power limits (`575 W` and `600 W`); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~32 GiB` pinned shared memory for the FP8 n-gram table, leaving `7.7–7.8 GiB` available during the `r15` gate run</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - `## Numbers` comes from the 2026-12-08 `11:17 UTC` qualify boot of `r15`, paired three-block screens (`r15` vs `r14`, `r12` Python vs Rust frontend), and same-day KL runs against BF16 (`849378c8`). Overlay bytes in `docker/overlay/` are checked against measured images by `python3 scripts/check-overlay.py`.
- **Checkpoint build and W8A8 activation handling**
  - `scripts/build-experts.sh` checks every shard against pinned SHA-256 sums (float32 tie-breaking in NumPy can differ across CPUs; pass `ALLOW_MISMATCH=1` only for unmeasured builds). FP8 layers declare W8A8 in `config.json` but run with BF16 activations under Humming MoE; a backend that quantizes activations will yield different numbers.
- **Exactness and GDN non-determinism**
  - Image overlays preserve target verification and sampling semantics (per-stage microbenchmarks and canary receipts live in [bench/README.md](bench/README.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md)). vLLM's Gated DeltaNet attention does not support `VLLM_BATCH_INVARIANT=1`, so identical greedy prompts can fork at near-ties across batch shapes.
- **Host RAM and prefill contention**
  - The pinned n-gram table leaves `~7.7 GiB` free on a 64 GB host; avoid running other large RAM workloads alongside vLLM. Beside a `61,013`-token cold prefill, a concurrent decoding stream ran at `19.6` steps/s vs `189.1` uncontended ([Gate report][gate-txt]).
- **Repository map**
  - **Build and config:** [Docker & overlays](docker/README.md) · [Launcher & profile](scripts) · [Expert quantizer](tools) · [Switches & rollbacks](docs/CONFIGURATION.md)
  - **Benchmarks and licences:** [Probes & raw results](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model assets keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-log]: bench/results/20261208T112112Z-qwen4-r15/boot-qualify.log.gz
[qualify-dir]: bench/results/20261206T223157Z-qwen4-kvn4
[qualify-r15]: bench/results/20261208T112112Z-qwen4-r15
[qualify-r14]: bench/results/20261208T071852Z-qwen4-r14
[qualify-r13]: bench/results/20261208T010733Z-qwen4-r13
[qualify-r12]: bench/results/20261207T190025Z-qwen4-r12
[qualify-r11]: bench/results/20261207T101115Z-qwen4-r11
[qualify-r10]: bench/results/20261207T041141Z-qwen4-r10
[qualify-json]: bench/results/20261208T112112Z-qwen4-r15/qualify.json
[qualify-txt]: bench/results/20261208T112112Z-qwen4-r15/qualify.txt
[gate-txt]: bench/results/20261208T112112Z-qwen4-r15/gate-p10.txt
[images-r15]: bench/results/20261208T112112Z-qwen4-r15/images-p10.jsonl
[margin-r15]: bench/results/20261208T112112Z-qwen4-r15/margin-qwen4-35b-r14p10.jsonl
[margin-bf16]: bench/results/20261207T202241Z-qwen4-bf16-margin/margin-qwen4-35b-bf16.jsonl
[images-r13]: bench/results/20261208T010733Z-qwen4-r13/images-r13.jsonl
[kv-summary]: bench/results/20261206T223157Z-qwen4-kvn4/summary.txt
[kl-r15-txt]: bench/results/20261208T094105Z-qwen4-fp8-kl-bf16/p10/kl-r14p10-vs-bf16.txt
[kl-r15-sampled-txt]: bench/results/20261208T094105Z-qwen4-fp8-kl-bf16/p10/kl-sampled-r14p10-vs-bf16.txt
[kl-bf16-txt]: bench/results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-r12q46b-vs-bf16.txt
[kl-bf16-sampled-txt]: bench/results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-sampled-r12q46b-vs-bf16.txt
[kl-r12-txt]: bench/results/20261207T224349Z-qwen4-r12-kl-bf16/kl-r12b-vs-bf16.txt
[kl-r12-sampled-txt]: bench/results/20261207T224349Z-qwen4-r12-kl-bf16/kl-sampled-r12b-vs-bf16.txt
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
[verdict-midw]: bench/results/20261206T085640Z-qwen4-screens/verdict-midw-vs-r9w.md
[verdict-sdr]: bench/results/20261206T085640Z-qwen4-screens/verdict-sdr-vs-r9s.md
[verdict-nosk]: bench/results/20261206T085640Z-qwen4-screens/verdict-nosk-vs-r11s.md
[verdict-r12py]: bench/results/20261206T085640Z-qwen4-screens/verdict-r12py-vs-r12c.md
[verdict-gs]: bench/results/20261206T085640Z-qwen4-screens/verdict-gs-vs-r10g.md
[verdict-p10]: bench/results/20261206T085640Z-qwen4-screens/verdict-p10-vs-q14.md
[verdict-cvb]: bench/results/20261206T085640Z-qwen4-screens/verdict-cvb-vs-r10v.md
