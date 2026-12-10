# Qwen4-35B-A3B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2-nvfp4kv, measured 2026-12-10](docs/img/recipe-card-e4db6ab9.png)

<!-- sonde-llm:card:end -->

Serving configuration, vLLM image overlay, launch scripts and raw measurements for Qwen4-35B-A3B on two NVIDIA RTX 5090 cards.

**Goal.** Run many coding agents concurrently on two RTX 5090s and 64 GB RAM, balancing quality, speed, and concurrency.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24](https://huggingface.co/AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24) (29.9 GB VRAM + 20.5 GB host RAM)
    - Data-free quantization from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) BF16
    - FP8 routed experts on layers 15–24
    - [Four-Over-Six NVFP4](https://arxiv.org/abs/2512.02010) routed experts on the other 30 layers
    - FP8 n-gram table (host RAM), BF16 elsewhere
  - Paired with [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Engine** ([Docker build](docker/README.md) · [Switches](docs/CONFIGURATION.md))
  - [vLLM main](https://github.com/vllm-project/vllm/commit/168833ef852b30f3538f66f1fe6db8e7be633713) as a wheel over the [vLLM nightly image](https://hub.docker.com/r/vllm/vllm-openai/tags?name=nightly-f07ca06331e194be6b7ef56504f38a0f258535ee) (TP2), extended with [our overlay Dockerfile](docker/Dockerfile):
    - SM120 split-K GEMM tables, non-stream-K MoE `w13` GEMMs and PLE without a draft-block reservation
    - Single-slot Gated DeltaNet state replay, candidate-exchange sampling and the drafter on Triton window segments
    - Sampled DFlash2 drafts checked by exact rejection sampling, a Mamba in-flight state wait and tool-call argument fixes
  - [Launcher](scripts/serve.sh): vLLM Python frontend, NVFP4 KV cache, Humming MoE kernels (FP8/NVFP4 weights, BF16 activations)
- **Window and KV pool** ([Boot log][boot-log-r17] · [Gate report][gate-r17])
  - **262,144** tokens per request
  - **16** concurrent slots
  - **2,858,786** NVFP4 KV tokens (10.91× window)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DFlash2 speculative decoding (7 drafts at 1–4 streams, 4 at 5–16; sampled requests draft from the top 8 candidates)
  - Prefix caching with `cached_tokens` in usage and chunked prefill
  - Vision up to 64 images per prompt

## Numbers

Measured on 2026-12-10 UTC at stock GPU power limits (`575 W` / `600 W`, `T=0`). [Qualify receipt][qualify-r17] · [Full table][qualify-txt-r17] · [Gate report][gate-r17]

Benchmarks bracket real coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode, where speculative acceptance is lowest) and a **ceiling** (65K cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 256K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-10 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65K cached code prompts per stream, 2,048 forced output tokens. Both run at temperature 0, where every request drafts argmax tokens. [Full table][qualify-txt-r17]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 476.5 | 481.9 | 459.9 | 0.10 / 0.11 | 5.1 | 2.45 |
| Fresh prompts | 4 | 40 | 308.9 | 1,263.7 | 1,177.3 | 0.13 / 0.40 | 7.4 | 2.55 |
| Fresh prompts | 8 | 40 | 259.9 | 2,021.4 | 1,794.8 | 0.13 / 0.75 | 8.3 | 2.48 |
| Fresh prompts | 16 | 40 | 175.5 | 2,927.6 | 2,365.9 | 0.14 / 1.47 | 11.5 | 2.51 |
| Fresh + 1 long stream | 16 | 46 | 192.3 | 3,005.0 | 2,523.8 | 0.22 / 1.43 | 11.7 | 2.65 |
| Cached code (`65K`) | 1 | 1 | 845.6 | 845.6 | 811.2 | 0.10 / 0.10 | 5.3 | 4.43 |
| Cached code (`65K`) | 16 | 16 | 302.4 | 4,827.6 | 4,226.2 | 0.84 / 1.11 | 11.5 | 3.64 |

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step. Evidence: `receipt=bench/results/20261210T132648Z-qwen4-r17/qualify.json`, `kl=kl-sq-vs-bf16.json,kl-sampled-sq-vs-bf16.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-10 UTC)</summary>

One prompt grown in doubling steps, each a prefix of the next, so each step prefills only the appended tokens; each step then decodes 256 tokens of prose analysis at one stream ([method](bench/README.md#what-qualify-measures)). [Full table][qualify-txt-r17]

| Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,171 | 0 | 4,171 | 0.19 | 21,458 | 517.9 | 5.1 | 2.61 |
| 8,322 | 2,240 | 6,082 | 0.28 | 21,450 | 482.8 | 5.1 | 2.44 |
| 16,572 | 6,720 | 9,852 | 0.46 | 21,397 | 521.4 | 5.1 | 2.64 |
| 33,019 | 15,680 | 17,339 | 0.81 | 21,314 | 524.9 | 5.0 | 2.64 |
| 65,964 | 31,360 | 34,604 | 1.61 | 21,547 | 464.8 | 5.1 | 2.37 |
| 131,907 | 64,960 | 66,947 | 3.18 | 21,044 | 541.5 | 5.2 | 2.81 |
| 257,232 | 129,920 | 127,312 | 6.40 | 19,901 | 559.3 | 5.2 | 2.94 |

Appended prefill holds `19,901–21,547 tok/s` from 4K to 256K context with decode steps at `5.04–5.22 ms`. A cold `257,054`-token prompt reached first token in `12.3 s` (`20,831 tok/s`, [Gate report][gate-r17]).

</details>

### Sampled requests

Sampled requests draft from the top 8 of the drafter's 16 candidates at half the request temperature; greedy requests, as in the tables above, keep argmax drafts. Both pairs below compare that against argmax drafts on the same image, one boot per arm, with identical prompts and the server's default sampler (`T=1.0`, `top_p=0.95`, `top_k=20`).

- **Thinking at 128K, steady state** (2026-12-10 12:23–12:41 UTC; [Pair][sq-steady] · [Summary][sq-steady-json])
  - Per-stream decode **+5.5 %** at 4 streams and **+7.9 %** at 8 (median of three paired blocks on one boot per arm, control booted first; blocks `+2.6..+14.0 %` and `+6.1..+10.2 %`; repetitions 2–3 alone `+1.3 %` and `+5.3 %`)
  - ~135K-token prompts already in the prefix cache, effort high, 1,024 forced thinking tokens per request; append TTFT within `±3.3 %`, KV pool equal
- **Code at 128K** (2026-12-10 05:45–07:00 UTC; [Control first][sq-screen] · [Candidate first][sq-screen-rev])
  - Per-stream decode **+9.4 %** at 4 streams and **+9.3 %** at 8 (median of six paired blocks over both boot orders)
  - DFlash2 acceptance `32 → 37 %` in both orders with the engine step within `±1 %`

### Quality against BF16

Mean next-token KL divergence (nats, lower is better) and top-1 agreement against Qwen/Qwen4-35B-A3B BF16 (BF16 KV; repeat floor 0), with NVFP4 KV. The served row ran on this release on 2026-12-10; the other two checkpoints ran on the r12 image on 2026-12-07 and 2026-12-08 ([method](bench/README.md#kl-against-bf16-on-the-r15-checkpoint)). Sampled drafts leave the target's logits unchanged: the scores equal those of the same image with argmax drafts ([KL][kl-r17-main-sampled-txt]).

| Checkpoint | Frozen (1,718) | BF16-sampled (23,482) | KV pool | Receipts |
| --- | ---: | ---: | ---: | --- |
| **Served (FP8 15–24 + 4/6 NVFP4)** | **0.0178 (94.8%)** | **0.0383 (94.9%)** | 2.86M | [Frozen][kl-r17-txt] · [Sampled][kl-r17-sampled-txt] |
| All-NVFP4 (4/6) | 0.0202 (94.1%) | 0.0455 (94.6%) | 3.25M | [Frozen][kl-bf16-txt] · [Sampled][kl-bf16-sampled-txt] |
| Min-max RTN (primitive-ai) | 0.0205 (95.5%) | 0.0475 (94.6%) | 3.25M | [Frozen][kl-r12-txt] · [Sampled][kl-r12-sampled-txt] |

- **Tradeoff vs all-NVFP4** (same day on the r13 image, 2026-12-08; [Probes](bench/README.md#release-r15))
  - **−17%** sampled KL (`0.0455 → 0.0376`), largest on chat (`0.0912 → 0.0779`) and chat-think (`0.1054 → 0.0819`)
  - **−13.2%** KV pool (`3.25M → 2.82M`)
- **Probes on the qualify boot** ([Counting][count-r17] · [Two-turn][two-turn-r17] · [Decode agreement][agree-r17])
  - Counting to 2,500 passes **12/12** and **16/16** churning streams; 16-stream decode agreement holds **94.1%** and **94.2%**
  - Two-turn probe: **15/16** streams decode turn 2 identically with and without turn 1 cached; the other's first token differs, picked at a `0.125`-nat margin in the uncached run (the batch-shape near-tie in the caveats). Unpadded run: the cached send read only the prompt's blocks, not the decode-written ones, so the probe's hit check fails ([two-turn probe](bench/README.md#two_turn_probepy))

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-r17])
  - **12.3 s** cold 257K prefill (`20.8k tok/s`), **0.16 s** resent (`255K` of `257K` prompt tokens cached), 257K needle recalled at 10% depth
  - **104 ms** max inter-token gap across 15 decoding streams during a 33K cold prefill; **4,676 tok/s** aggregate across 16 streams with one at 257K (`100%` of the short-only rate)
- **Vision** ([Image probe][images-r17])
  - 16-screenshot (`1280×800`) TTFT **1.56 s** cold and **0.08 s** warm in the gate
  - **1, 16, 32, and 64** screenshots answered correctly (`0.13 / 1.54 / 3.06 / 6.15 s` cold, `0.06–0.11 s` warm resends, `<= 1.36 GiB` host RAM delta)
- **Verification gate** ([Gate report][gate-r17] · [Known answers][ka-r17])
  - **87 / 87** strict checks passed (0 warn): 33-screenshot vision history, prefix reuse and append, reasoning history, tool calls, 16-agent replay, cancellation, long-context concurrency, and host health
  - Known answers **72 / 72**, including `chat-canberra` (plain `Canberra` in 24 of 24 requests at one and four streams)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, and Python 3 with NumPy. First boot compiles kernels into `CACHE_ROOT` (up to 30 min); warm boots reuse the cache.

```sh
cp scripts/host.env.example scripts/host.env   # set BASE_MODEL_DIR, R14_MODEL_DIR, MODEL_DIR, DRAFT_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh && scripts/fetch-dflash2.sh   # checkpoint and drafter at pinned revisions (SHA-256 verified)
docker build --target r17 -t qwen4-35b-a3b-dflash2:r17 docker/
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f qwen4-35b-a3b
```

To rebuild the checkpoint from BF16 or switch to the all-NVFP4 variant, see [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

**Agent clients must send each assistant turn's `reasoning_content` back in conversation history.** The chat template renders prior reasoning on every earlier assistant turn (including tool turns); dropping it breaks prefix-cache reuse from the first altered turn onward ([Gate report][gate-r17]).

## Changes, configs, and patches applied

Every optimization layered onto vLLM, newest first: r4–r16 on `vllm/vllm-openai:qwen4`, r17 on vLLM main ([Dockerfile](docker/Dockerfile) · [launcher](scripts/serve.sh) · [all switches](docs/CONFIGURATION.md)):

- **r17 — vLLM main rebase + sampled DFlash2 drafts** ([Qualify][qualify-r17] · [Main rebase][qualify-r17-main] · [Steady pair][sq-steady] · [Code screens][sq-screen])
  - vLLM main `168833ef85` with r4–r16's changes carried over, plus `#72171` (Mamba in-flight wait) and `#71944`/`#71989` (tool-call arguments); KV pool `2.83M → 2.86M`, sampled KL `0.0376 → 0.0383`, gate 87/87
  - Sampled drafts: top 8 of 16 candidates at `0.5 × T`, verified against that distribution so sampled output keeps the target's; **+5.5 %** c4 and **+7.9 %** c8 per-stream sampled thinking decode at 128K; greedy requests keep argmax drafts
- **r16 — survey bundle: PLE without a draft-block reservation, small-M hyper-connections, drafter batching** ([Qualify][qualify-r16] · [Screen][screen-r16])
  - `#72629` PLE reserves no draft block (+0.68 % KV pool), `#71783` fused small-M HC up, `#72560` SM120 HC split-K plans, `#72422` one drafter K/V launch (bitwise), `#72146` drafter on TRITON_ATTN window segments
  - Steps **1.6–3.1 % faster** against r15 at seven shapes (step ms down); quality and KV pool otherwise unchanged; gate 86/86
- **r15 — FP8 routed experts on layers 15–24** ([Verdict][verdict-p10] · [KL][kl-r15-sampled-txt])
  - Quality: **−17%** sampled KL vs `r14` (`0.0455 → 0.0376`)
  - Tradeoff: **−3.0–5.1%** decode step speed, **−13.2%** KV pool (`3.25M → 2.82M`)
- **r14 — Data-free Four-Over-Six NVFP4 routed experts** ([KL][kl-bf16-sampled-txt] · [Qualify][qualify-r14])
  - Quality: sampled KL `0.0475 → 0.0455` vs min-max RTN
  - Tradeoff: flat speed and KV pool (`3.25M`)
- **r13 — Python frontend, 64-image cap, effort aliases** ([Verdict][verdict-r12py] · [Images][images-r13])
  - Vision TTFT: 16 screenshots (`1280×800`) **35–45 s → 1.5 s** cold, **17–19 s → 0.08 s** warm
  - Decode speed & KV pool: flat; 64 images/prompt at zero extra KV cost
- **r12 — Non-stream-K Humming `w13` MoE GEMM** ([Verdict][verdict-nosk])
  - Numerics: single fp32→bf16 rounding, deterministic across runs
  - Speed & KV pool: flat (±0.6% step)
- **r11 — Single Gated DeltaNet speculative slot + batch conv tiles** ([Slots][verdict-gs] · [Conv][verdict-cvb])
  - KV pool: **+24.2%** (`2.62M → 3.25M` tokens)
  - Speed: **+2.1%** c4, **−1%** c1
- **r10 — Full-width split-K (24–80 rows), skinny drafter, pinned all-reduce table** ([Widths][verdict-midw] · [Drafter][verdict-sdr])
  - Speed: **+1.8–4.8%** c3–c14, **+0.6–1.5%** c1; stable PCIe IPC all-reduce tactics
- **r9 — NVFP4 KV cache on 10 QSA layers** ([Verdict][verdict-r9] · [KV][kv-summary])
  - KV pool: **+51%** (`1.73M → 2.62M` tokens); FP8 indexer, BF16 drafter
  - Tradeoff: flat speed; `+0.005` KL at 16K/64K depth
- **r8 — Gated DeltaNet state replay (5–16 streams)** ([Verdict][verdict-r8])
  - Speed: **+4.7%** c16, **+1.0%** c8
- **r7 — Candidate-exchange sampling + `K + 1` drafter query rows** ([Verdict][verdict-r7])
  - Speed: **+4.5%** c16, **+2.8%** c8; exact greedy & top-k
- **r6 — NVFP4 drafter `lm_head` + batch-sharded sampling** ([Verdict][verdict-r6])
  - Speed: **+6.0–6.7%** c4–c16, **+2.9%** c1; KV pool **−1.4%**
- **r5 — SM120 split-K `hc` & verify GEMMs + split-KV drafter attention** ([Verdict][verdict-r5])
  - Speed: **+5.8–8.1%** c1–c8; 0% KV cost
- **r4 — DFlash2 speculative decoding (`7` drafts c1–4, `4` c5–16)** ([Qualify][qualify-r4])
  - Speed: **+29%** c1 fresh vs 3-token MTP ([MTP qualify][mtp-qualify]); lossless target verification
- **Base — Chunked prefill (`2,048` / `8,192`) + pinned host-RAM n-gram table** ([Gate][gate-txt])
  - Contention: **101 ms** max inter-token gap across 15 streams during a 33K cold prefill; `~32 GiB` shared host RAM (`~7.7 GiB` free)

## Progression across served configurations

The chart follows each qualify measurement from the first boot (2026-12-05) through r17 (2026-12-10). The vertical line separates the two r11 measurements; the second used only writing and reasoning prompts. The point before r17 is `r17-main`, the 2026-12-09 main rebase with argmax drafts; qualify runs at temperature 0, where r17 also drafts argmax tokens, so the two differ by boot, not by configuration. [First boot](bench/results/20261205T152358Z-qwen4-day0/qualify.json) · [MTP baseline][mtp-qualify] · [Benchmark method](bench/README.md#what-qualify-measures) · [r17 measurement](bench/results/20261210T132648Z-qwen4-r17/qualify.json) · [r17-main measurement](bench/results/20261209T191202Z-qwen4-r17-main/qualify.json)

<p align="center">
  <img src="docs/img/release-history.svg" width="900" alt="Day 0 through r17 on two RTX 5090s. The main panel shows per-stream decode at 1, 4, 8 and 16 requests with a break at the r11 prompt change. Smaller panels track aggregate decode, p50 and p99 first-token latency, prefill, recorded KV capacity and sampled KL." />
</p>

At r11 the prefill benchmark switched from one cold prompt to an append sequence, and the second r11 run also changed the prompt text; breaks in the prefill curve mark both changes. [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json) · [How to regenerate](bench/README.md#release-history-chart)

Newest first. The five rows below use writing/reasoning-only floor prompts; the collapsible table holds the earlier rows, with `r4–r11` on the mixed coding/extraction floor and the second r11 run and r12 on the writing/reasoning floor.

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r17**<br>`26-12-10` | 481.9 (476.5) | 1,263.7 (308.9) | 2,021.4 (259.9) | 2,927.6 (175.5) | 0.10<br>0.14 | 21.1k | 2.86M | `68b162fb` | vLLM main with the r4–r16 changes carried over; sampled DFlash2 drafts (top 8 of 16 at `0.5 × T`, exact rejection): sampled 128K thinking decode per stream `+5.5 %` c4, `+7.9 %` c8 against argmax drafts ([Qualify][qualify-r17] · [Steady pair][sq-steady]) |
| **r17-main**<br>`26-12-09` | 498.0 (507.3) | 1,331.7 (330.3) | 1,999.9 (250.8) | 2,831.0 (172.4) | 0.10<br>0.14 | 21.2k | 2.86M | `1ba20737` | r17 before sampled drafts: the vLLM main rebase with argmax drafts for every request; the floor cells are greedy, where r17 drafts argmax too ([Qualify][qualify-r17-main]) |
| **r16**<br>`26-12-09` | 510.0 (482.9) | 1,318.8 (323.8) | 2,059.2 (267.7) | 2,879.0 (174.6) | 0.10<br>0.14 | 21.5k | 2.83M | `c4da1100` | Survey bundle on r15 (FP8 experts on layers 15–24, not listed: its receipt fails the strict gate's `chat-canberra` check): PLE without a draft-block reservation, small-M hyper-connections, HC split-K plans, batched drafter K/V, drafter on Triton window segments; steps `1.6..3.1 % faster` ([Qualify][qualify-r16] · [Screen][screen-r16]) |
| **r14**<br>`26-12-08` | 494.4 (505.3) | 1,344.2 (331.2) | 2,088.0 (267.0) | 2,939.3 (178.5) | 0.10<br>0.14 | 22.2k | 3.25M | `19111833` | Four-Over-Six NVFP4 experts on the r13 image; sampled KL `0.0475 → 0.0455` ([Qualify][qualify-r14] · [KL][kl-bf16-sampled-txt]) |
| **r13**<br>`26-12-08` | 507.9 (495.7) | 1,296.6 (343.1) | 2,096.8 (269.9) | 2,974.6 (186.0) | 0.10<br>0.23 | 22.2k | 3.25M | `a17a4d11` | Python frontend (`35–45 s → 1.5 s` 16-image TTFT), 64 images, effort aliases ([Qualify][qualify-r13] · [Verdict][verdict-r12py]) |

<details>
<summary>Earlier releases (11)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r12**<br>`26-12-07` | 501.7 (495.8) | 1,328.7 (335.9) | 2,088.2 (263.4) | 2,918.4 (178.8) | 0.10<br>0.14 | 22.6k | 3.25M | `a490b405` | Humming MoE `w13` without stream-K (deterministic fp32 rounding) ([Qualify][qualify-r12] · [Verdict][verdict-nosk]) |
| **r11**<br>`26-12-07` | 501.0 (480.9) | 1,324.9 (324.9) | 2,115.5 (260.4) | 2,917.0 (179.0) | 0.10<br>0.18 | 22.7k | 3.25M | `f9fbd3b2` | r11 re-qualified on writing/reasoning-only floor prompts, the floor of every row above ([Qualify][qualify-r11-q3]) |
| **r11**<br>`26-12-07` | 670.4 (608.0) | 1,536.0 (372.8) | 2,418.9 (301.9) | 3,413.6 (226.9) | 0.10<br>0.22 | 22.6k | 3.25M | `e6b70fdd` | Single GDN speculative slot (`+24.2 %` KV pool) + batch conv tile; mixed coding/extraction floor, as every row below ([Slots][verdict-gs] · [Conv][verdict-cvb]) |
| **r10**<br>`26-12-07` | 690.1 (673.3) | 1,634.7 (402.9) | 2,417.8 (307.5) | 3,415.4 (214.2) | 0.10<br>0.22 | 23.3k cold | — | `d88b3ff2` | Full-width split-K (`+1.8–4.8 %`), drafter skinny GEMMs, pinned AR table ([Widths][verdict-midw] · [Qualify][qualify-r10]) |
| **r9**<br>`26-12-06` | 655.2 (634.8) | 1,613.4 (376.6) | 2,460.6 (301.8) | 3,422.4 (224.4) | 0.10<br>0.15 | 23.2k cold | — | `55e16f08` | NVFP4 KV on 10 QSA layers of the r8 image (`+51 %` KV pool) ([Verdict][verdict-r9] · [Qualify][qualify-dir]) |
| **r7**<br>`26-12-06` | 662.4 (618.5) | 1,629.8 (390.1) | 2,374.9 (305.8) | 3,170.3 (209.3) | 0.10<br>0.22 | 23.5k cold | — | `03ce8972` | The r7 image re-qualified on its own boot the evening of r8's qualify ([Qualify][qualify-r8]) |
| **r8**<br>`26-12-06` | 597.0 (562.9) | 1,616.3 (402.2) | 2,463.3 (311.9) | 3,379.6 (224.2) | 0.10<br>0.15 | 23.5k cold | — | `b44ef1aa` | Gated DeltaNet state replay at 5–16 streams (`c16 +4.7 %`) ([Verdict][verdict-r8] · [Qualify][qualify-r8]) |
| **r7**<br>`26-12-06` | 615.8 (635.8) | 1,684.9 (434.9) | 2,320.3 (287.0) | 3,249.4 (210.8) | 0.10<br>0.15 | 23.4k cold | — | `3de03f33` | Candidate-exchange sampling + `K + 1` drafter query rows (`c16 +4.5 %`) ([Verdict][verdict-r7] · [Qualify][qualify-r7]) |
| **r6**<br>`26-12-06` | 623.8 (580.1) | 1,597.3 (410.8) | 2,288.6 (279.4) | 3,061.6 (197.8) | 0.10<br>0.24 | 23.5k cold | — | `a87b12de` | NVFP4 drafter `lm_head` + batch-sharded sampling (`c4–c16 +6.0–6.7 %`) ([Verdict][verdict-r6] · [Qualify][qualify-r6]) |
| **r5**<br>`26-12-06` | 565.5 (554.8) | 1,452.6 (349.6) | 2,100.4 (264.5) | 2,863.4 (178.9) | 0.10<br>0.31 | 23.4k cold | — | `6ecf0f28` | SM120 split-K `hc` + verify GEMMs + split-KV drafter (`c1–c8 +5.8–8.1 %`) ([Verdict][verdict-r5] · [Qualify][qualify-r5]) |
| **r4**<br>`26-12-06` | 600.7 (612.0) | 1,400.9 (337.1) | 2,034.1 (277.7) | 3,116.4 (207.3) | 0.10<br>0.23 | 23.4k cold | — | `5008058a` | First served DFlash2 image, `+29 %` c1 against the 3-token MTP baseline ([Qualify][qualify-r4] · [MTP qualify][mtp-qualify]) |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, **PCIe P2P enabled**, no NVLink</li><li>Stock power limits (`575 W` and `600 W`); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~32 GiB` pinned shared memory for the FP8 n-gram table, leaving `8.1–8.2 GiB` available during the r17 gate run</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - `## Numbers` comes from the 2026-12-10 `13:26 UTC` qualify boot of r17 with the strict gate attached, its KL run against the BF16 records (`849378c8`) on the same boot, and the paired runs of 2026-12-10 that compare sampled with argmax drafts. Overlay bytes in `docker/overlay/` are checked against measured images by `python3 scripts/check-overlay.py`.
- **Checkpoint build and W8A8 activation handling**
  - `scripts/build-experts.sh` checks every shard against pinned SHA-256 sums (float32 tie-breaking in NumPy can differ across CPUs; pass `ALLOW_MISMATCH=1` only for unmeasured builds). FP8 layers declare W8A8 in `config.json` but run with BF16 activations under Humming MoE; a backend that quantizes activations will yield different numbers.
- **Exactness and GDN non-determinism**
  - Image overlays preserve target verification; sampled drafts are verified against the distribution they were drawn from, with 0 verifier mismatches across 26 sampler settings and a mixed phase in a shadow check ([Settings mix][sq-mix]); in the control-first code screen's shadow run one rank's token-mismatch counter read 1 among 63,655 shadow-verified requests, inside the gate's tolerance of max(2, 10⁻⁴ × verifies), and 0 in the other order ([bench README](bench/README.md#sampled-drafts-against-argmax-drafts)). vLLM's Gated DeltaNet attention does not support `VLLM_BATCH_INVARIANT=1`, so identical greedy prompts can fork at near-ties across batch shapes.
- **Allowed-token and logit-bias lists**
  - On this vLLM base, one request with more than 1,024 `allowed_token_ids` or `logit_bias` entries raises in the sampler and stops the engine (upstream vLLM PR #55164 is open); in the first settings-mix attempt every request after that phase failed ([Attempt 1][sq-mix-attempt1]). Keep both lists at 1,024 entries or fewer.
- **Host RAM and prefill contention**
  - The pinned n-gram table leaves `~8.1 GiB` free on a 64 GB host; avoid running other large RAM workloads alongside vLLM. Beside a `61,386`-token cold prefill, a concurrent decoding stream ran at `18.6` steps/s vs `195.6` uncontended ([Gate report][gate-r17]).
- **Repository map**
  - **Build and config:** [Docker & overlays](docker/README.md) · [Launcher & profile](scripts) · [Expert quantizer](tools) · [Switches & rollbacks](docs/CONFIGURATION.md)
  - **Benchmarks and licences:** [Probes & raw results](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model assets keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-log-r17]: bench/results/20261210T132648Z-qwen4-r17/boot-qualify.log.gz
[qualify-r17]: bench/results/20261210T132648Z-qwen4-r17/qualify.json
[qualify-txt-r17]: bench/results/20261210T132648Z-qwen4-r17/qualify.txt
[gate-r17]: bench/results/20261210T132648Z-qwen4-r17/gate-main-168833ef85.txt
[images-r17]: bench/results/20261210T132648Z-qwen4-r17/images-main-168833ef85.jsonl
[ka-r17]: bench/results/20261210T132648Z-qwen4-r17/known-answer-main-168833ef85.jsonl
[count-r17]: bench/results/20261210T132648Z-qwen4-r17/count-main-168833ef85-16-2500-churn20.jsonl
[two-turn-r17]: bench/results/20261210T132648Z-qwen4-r17/two-turn-main-168833ef85-n16.jsonl
[agree-r17]: bench/results/20261210T132648Z-qwen4-r17/decode-agree-main-168833ef85-lp-run1.jsonl
[kl-r17-txt]: bench/results/20261210T132648Z-qwen4-r17/kl-sq-vs-bf16.txt
[kl-r17-sampled-txt]: bench/results/20261210T132648Z-qwen4-r17/kl-sampled-sq-vs-bf16.txt
[qualify-r17-main]: bench/results/20261209T191202Z-qwen4-r17-main/qualify.json
[kl-r17-main-sampled-txt]: bench/results/20261209T191202Z-qwen4-r17-main/kl-sampled-r17-vs-bf16.txt
[sq-steady]: bench/results/20261210T054456Z-qwen4-sparse-q/qualify/pair-steady-control-first.txt
[sq-steady-json]: bench/results/20261210T054456Z-qwen4-sparse-q/qualify/steady-summary.json
[sq-screen]: bench/results/20261210T054456Z-qwen4-sparse-q/screen/summary.txt
[sq-screen-rev]: bench/results/20261210T054456Z-qwen4-sparse-q/reverse/screen/summary.txt
[sq-mix]: bench/results/20261210T054456Z-qwen4-sparse-q/qualify/mix/settings.txt
[sq-mix-attempt1]: bench/results/20261210T054456Z-qwen4-sparse-q/qualify/rest-attempt1/mix/settings.txt
[qualify-r16]: bench/results/20261209T033123Z-qwen4-r16/qualify.json
[screen-r16]: bench/results/20261209T020004Z-qwen4-bundle/verdict-svb-vs-r15e.md
[qualify-dir]: bench/results/20261206T223157Z-qwen4-kvn4
[qualify-r14]: bench/results/20261208T071852Z-qwen4-r14
[qualify-r13]: bench/results/20261208T010733Z-qwen4-r13
[qualify-r12]: bench/results/20261207T190025Z-qwen4-r12
[qualify-r11-q3]: bench/results/20261207T143908Z-qwen4-r11-q3
[qualify-r10]: bench/results/20261207T041141Z-qwen4-r10
[gate-txt]: bench/results/20261208T112112Z-qwen4-r15/gate-p10.txt
[images-r13]: bench/results/20261208T010733Z-qwen4-r13/images-r13.jsonl
[kv-summary]: bench/results/20261206T223157Z-qwen4-kvn4/summary.txt
[kl-r15-sampled-txt]: bench/results/20261208T094105Z-qwen4-fp8-kl-bf16/p10/kl-sampled-r14p10-vs-bf16.txt
[kl-bf16-txt]: bench/results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-r12q46b-vs-bf16.txt
[kl-bf16-sampled-txt]: bench/results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-sampled-r12q46b-vs-bf16.txt
[kl-r12-txt]: bench/results/20261207T224349Z-qwen4-r12-kl-bf16/kl-r12b-vs-bf16.txt
[kl-r12-sampled-txt]: bench/results/20261207T224349Z-qwen4-r12-kl-bf16/kl-sampled-r12b-vs-bf16.txt
[mtp-qualify]: bench/results/20261205T232838Z-qwen4-mtp-candidate/qualify.txt
[qualify-r4]: bench/results/20261206T014641Z-qwen4-r4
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
