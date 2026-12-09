# Qwen4-35B-A3B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2-nvfp4kv, measured 2026-12-09](docs/img/recipe-card-5367a3a1.png)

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
  - [vllm/vllm-openai:qwen4](https://hub.docker.com/r/vllm/vllm-openai/tags?name=qwen4) (TP2) extended with [our overlay Dockerfile](docker/Dockerfile):
    - SM120 split-K GEMM tables and non-stream-K MoE `w13` GEMMs
    - Single-slot Gated DeltaNet state replay and candidate-exchange sampling
    - Small-M hyper-connection kernels, PLE without a draft-block reservation, a batched drafter K/V launch and the drafter on Triton window segments (r16)
  - [Launcher](scripts/serve.sh): vLLM Python frontend, NVFP4 KV cache, Humming MoE kernels (FP8/NVFP4 weights, BF16 activations)
- **Window and KV pool** ([Boot log][boot-log-r16] · [Gate report][gate-r16])
  - **262,144** tokens per request
  - **16** concurrent slots
  - **2,833,989** NVFP4 KV tokens (10.81× window)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DFlash2 speculative decoding (7 drafts at 1–4 streams, 4 at 5–16)
  - Prefix caching with `cached_tokens` in usage and chunked prefill
  - Vision up to 64 images per prompt

## Numbers

Measured on 2026-12-09 UTC at stock GPU power limits (`575 W` / `600 W`, `T=0`). [Qualify receipt][qualify-r16] · [Full table][qualify-txt-r16] · [Gate report][gate-r16]

Benchmarks bracket real coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode, where speculative acceptance is lowest) and a **ceiling** (65K cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 256K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-09 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65K cached code prompts per stream, 2,048 forced output tokens. [Full table][qualify-txt]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 482.9 | 510.0 | 484.8 | 0.10 / 0.10 | 5.1 | 2.58 |
| Fresh prompts | 4 | 40 | 323.8 | 1,318.8 | 1,202.2 | 0.13 / 0.42 | 7.3 | 2.59 |
| Fresh prompts | 8 | 40 | 267.7 | 2,059.2 | 1,829.4 | 0.14 / 0.74 | 8.3 | 2.48 |
| Fresh prompts | 16 | 40 | 174.6 | 2,879.0 | 2,401.2 | 0.14 / 1.45 | 11.3 | 2.44 |
| Fresh + 1 long stream | 16 | 46 | 186.3 | 2,934.0 | 2,494.8 | 0.20 / 1.52 | 11.6 | 2.64 |
| Cached code (`65K`) | 1 | 1 | 868.3 | 868.3 | 827.4 | 0.12 / 0.12 | 5.2 | 4.54 |
| Cached code (`65K`) | 16 | 16 | 305.8 | 4,857.5 | 3,980.7 | 0.43 / 0.71 | 11.6 | 3.51 |

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step. Evidence: `receipt=bench/results/20261209T033123Z-qwen4-r16/qualify.json`, `kl=kl-r16-vs-bf16.json,kl-sampled-r16-vs-bf16.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-09 UTC)</summary>

One prompt grown in doubling steps, each a prefix of the next, so each step prefills only the appended tokens; each step then decodes 256 tokens of prose analysis at one stream ([method](bench/README.md#what-qualify-measures)). [Full table][qualify-txt]

| Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,144 | 0 | 4,144 | 0.19 | 21,885 | 570.4 | 5.1 | 2.84 |
| 8,233 | 2,240 | 5,993 | 0.27 | 22,327 | 509.9 | 5.1 | 2.56 |
| 16,385 | 6,720 | 9,665 | 0.51 | 18,904 | 667.6 | 5.0 | 2.75 |
| 32,795 | 15,680 | 17,115 | 0.76 | 22,512 | 587.0 | 5.0 | 2.94 |
| 65,593 | 31,360 | 34,233 | 1.52 | 22,557 | 545.9 | 5.1 | 2.72 |
| 131,122 | 64,960 | 66,162 | 3.00 | 22,028 | 639.0 | 5.2 | 3.12 |
| 255,791 | 129,920 | 125,871 | 6.01 | 20,926 | 480.3 | 5.2 | 2.48 |

Appended prefill holds `18,904–22,557 tok/s` from 4K to 256K context with decode steps at `5.0–5.2 ms`. A cold `254,612`-token prompt reached first token in `11.6 s` (`21,856 tok/s`, [Gate report][gate-txt]).

</details>

### Quality against BF16

Mean next-token KL divergence (nats, lower is better) and top-1 agreement against Qwen/Qwen4-35B-A3B BF16 (BF16 KV; repeat floor 0). All rows below run on the served stack with NVFP4 KV ([method](bench/README.md#kl-against-bf16-on-the-r15-checkpoint)).

| Checkpoint | Frozen (1,718) | BF16-sampled (23,482) | KV pool | Receipts |
| --- | ---: | ---: | ---: | --- |
| **Served (FP8 15–24 + 4/6 NVFP4)** | **0.0178 (94.8%)** | **0.0376 (95.0%)** | 2.83M | [Frozen][kl-r16-txt] · [Sampled][kl-r16-sampled-txt] |
| All-NVFP4 (4/6) | 0.0202 (94.1%) | 0.0455 (94.6%) | 3.25M | [Frozen][kl-bf16-txt] · [Sampled][kl-bf16-sampled-txt] |
| Min-max RTN (primitive-ai) | 0.0205 (95.5%) | 0.0475 (94.6%) | 3.25M | [Frozen][kl-r12-txt] · [Sampled][kl-r12-sampled-txt] |

- **Tradeoff vs all-NVFP4** ([Verdict][verdict-p10] · [Probes](bench/README.md#release-r15))
  - **−17%** sampled KL (`0.0455 → 0.0376`), largest on chat (`0.0912 → 0.0779`) and chat-think (`0.1054 → 0.0819`)
  - Costs **+3.0–5.1%** decode step time and **−13.2%** KV pool (`3.25M → 2.83M`)
  - Counting to 2,500 passes **12/12** and **16/16** churning streams; on r16's qualify boot the 15 follow-up streams that hit the prefix cache were token-equal (max logprob gap `0.22`) and the one that did not re-prefilled under 16-way load and flipped its first token (the same stream flips on r15 across boots); 16-stream decode agreement holds **94.1%**

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-r16])
  - **11.8 s** cold 255K prefill (`21.0k tok/s`), **0.16 s** resent (`255K` of `257K` prompt tokens cached), 255K needle recalled at 10% depth
  - **101 ms** max inter-token gap across 15 decoding streams during a 33K cold prefill; **5,392 tok/s** aggregate across 16 streams with one at 255K (`99%` of the short-only rate)
- **Vision** ([Image probe][images-r16] · [Frontend verdict][verdict-r12py])
  - Switching to vLLM's Python frontend cut 16-screenshot (`1280×800`) TTFT from **35–45 s → 1.5 s** cold and **17–19 s → 0.08 s** warm, with flat decode speed
  - **1, 16, 32, and 64** screenshots answered correctly (`0.13 / 1.48 / 2.96 / 6.00 s` cold, `0.06–0.12 s` warm resends, `<= 1.05 GiB` host RAM delta)
- **Verification gate** ([Gate report][gate-r16] · [Near-tie](bench/README.md#the-chat-canberra-near-tie))
  - **86 / 86** strict checks passed (0 warn): 33-screenshot vision history, prefix reuse, reasoning history, tool calls, 16-agent replay, cancellation, long-context concurrency, and host health
  - The `chat-canberra` near-tie passed this boot (plain `Canberra`); at one stream it outputs bold `**Canberra**` on some boots (a `0.125`-nat near-tie in BF16; [served][margin-r15] · [BF16][margin-bf16]; passes **12/12** plain at 4 streams)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with NVIDIA Container Toolkit, `huggingface_hub`, and Python 3 with NumPy. First boot compiles kernels into `CACHE_ROOT` (up to 30 min); warm boots reuse the cache.

```sh
cp scripts/host.env.example scripts/host.env   # set BASE_MODEL_DIR, R14_MODEL_DIR, MODEL_DIR, DRAFT_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh && scripts/fetch-dflash2.sh   # r15 checkpoint and drafter at pinned revisions (SHA-256 verified)
docker build --target r16 -t qwen4-35b-a3b-dflash2:r16 docker/
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f qwen4-35b-a3b
```

To rebuild the checkpoint from BF16 or switch to the all-NVFP4 variant, see [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

**Agent clients must send each assistant turn's `reasoning_content` back in conversation history.** The chat template renders prior reasoning on every earlier assistant turn (including tool turns); dropping it breaks prefix-cache reuse from the first altered turn onward ([Gate report][gate-txt]).

## Changes, configs, and patches applied

Every optimization layered onto `vllm/vllm-openai:qwen4`, newest first ([Dockerfile](docker/Dockerfile) · [launcher](scripts/serve.sh) · [all switches](docs/CONFIGURATION.md)):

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
  - Speed: **+29%** c1 fresh vs 3-token MTP; lossless target verification
- **Base — Chunked prefill (`2,048` / `8,192`) + pinned host-RAM n-gram table** ([Gate][gate-txt])
  - Contention: **101 ms** max inter-token gap across 15 streams during a 33K cold prefill; `~32 GiB` shared host RAM (`~7.7 GiB` free)

## Progression across served configurations

Newest first. The five rows below use writing/reasoning-only floor prompts; earlier releases (`r4–r11`, mixed coding/extraction floor) are in the collapsible table.

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 | Floor c4 | Floor c8 | Floor c16 | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **r16**<br>`26-12-09` | 510.0 (482.9) | 1,318.8 (323.8) | 2,059.2 (267.7) | 2,879.0 (174.6) | 0.10<br>0.14 | 21.5k | 2.83M | PLE without a draft-block reservation, small-M hyper-connections, HC split-K plans, batched drafter K/V, drafter on Triton window segments; steps `1.6..3.1 % faster` ([Qualify][qualify-r16] · [Screen][screen-r16]) |
| **r15**<br>`26-12-08` | 521.5 (511.7) | 1,258.9 (309.3) | 2,018.5 (247.8) | 2,794.9 (178.5) | 0.10<br>0.14 | 21.8k | 2.82M | FP8 experts on layers 15–24; sampled KL `0.0455 → 0.0376` ([Qualify][qualify-r15] · [Verdict][verdict-p10]) |
| **r14**<br>`26-12-08` | 494.4 (505.3) | 1,344.2 (331.2) | 2,088.0 (267.0) | 2,939.3 (178.5) | 0.10<br>0.14 | 22.3k | 3.25M | Four-Over-Six NVFP4 experts; sampled KL `0.0475 → 0.0455` ([Qualify][qualify-r14] · [KL][kl-bf16-sampled-txt]) |
| **r13**<br>`26-12-08` | 507.9 (495.7) | 1,296.6 (343.1) | 2,096.8 (269.9) | 2,974.6 (186.0) | 0.10<br>0.23 | 22.3k | 3.25M | Python frontend (`35–45 s → 1.5 s` 16-image TTFT), 64 images, effort aliases ([Qualify][qualify-r13] · [Verdict][verdict-r12py]) |
| **r12**<br>`26-12-07` | 501.7 (495.8) | 1,328.7 (335.9) | 2,088.2 (263.4) | 2,918.4 (178.8) | 0.10<br>0.14 | 22.7k | 3.25M | Humming MoE `w13` without stream-K (deterministic fp32 rounding) ([Qualify][qualify-r12] · [Verdict][verdict-nosk]) |
| **r11** (new floor)<br>`26-12-07` | 501.0 (480.9) | 1,324.9 (324.9) | 2,115.5 (260.4) | 2,917.0 (179.0) | 0.10<br>0.18 | 22.6k | 3.25M | Re-qualified on writing/reasoning-only floor prompts ([Qualify][qualify-r11]) |

Floor columns hold decode aggregate with per-stream p50 in parentheses (`tok/s`); Prefill is mean appended prefill (`tok/s`) across the depth ramp; TTFT is p50.

<!-- sonde-llm:progression:end -->

<details>
<summary>Earlier releases (r4–r11, old mixed floor workload)</summary>

| Release | Floor c1 | Floor c4 | Floor c8 | Floor c16 | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **r11**<br>`26-12-07` | 670.4 (608.0) | 1,536.0 (372.8) | 2,418.9 (301.9) | 3,413.6 (226.9) | 0.10<br>0.22 | 22.6k | 3.25M | Single GDN speculative slot (`+24.2 %` KV pool) + batch conv tile ([Slots][verdict-gs] · [Conv][verdict-cvb]) |
| **r10**<br>`26-12-07` | 690.1 (673.3) | 1,634.7 (402.9) | 2,417.8 (307.5) | 3,415.4 (214.2) | 0.10<br>0.22 | 23.3k | 2.62M | Full-width split-K (`+1.8–4.8 %`), drafter skinny GEMMs, pinned AR table ([Widths][verdict-midw] · [Qualify][qualify-r10]) |
| **r9**<br>`26-12-06` | 655.2 (634.8) | 1,613.4 (376.6) | 2,460.6 (301.8) | 3,422.4 (224.4) | 0.10<br>0.15 | 23.2k | 2.62M | NVFP4 KV on 10 QSA layers (`+51 %` KV pool) ([Verdict][verdict-r9] · [Qualify][qualify-dir]) |
| **r8**<br>`26-12-06` | 597.0 (562.9) | 1,616.3 (402.2) | 2,463.3 (311.9) | 3,379.6 (224.2) | 0.10<br>0.15 | 23.5k | 1.73M | Gated DeltaNet state replay at 5–16 streams (`c16 +4.7 %`) ([Verdict][verdict-r8] · [Qualify][qualify-r8]) |
| **r7**<br>`26-12-06` | 615.8 (635.8) | 1,684.9 (434.9) | 2,320.3 (287.0) | 3,249.4 (210.8) | 0.10<br>0.15 | 23.4k | 1.73M | Candidate-exchange sampling + `K + 1` drafter query rows (`c16 +4.5 %`) ([Verdict][verdict-r7] · [Qualify][qualify-r7]) |
| **r6**<br>`26-12-06` | 623.8 (580.1) | 1,597.3 (410.8) | 2,288.6 (279.4) | 3,061.6 (197.8) | 0.10<br>0.24 | 23.5k | 1.73M | NVFP4 drafter `lm_head` + batch-sharded sampling (`c4–c16 +6.0–6.7 %`) ([Verdict][verdict-r6] · [Qualify][qualify-r6]) |
| **r5**<br>`26-12-06` | 565.5 (554.8) | 1,452.6 (349.6) | 2,100.4 (264.5) | 2,863.4 (178.9) | 0.10<br>0.31 | 23.4k | 1.75M | SM120 split-K `hc` + verify GEMMs + split-KV drafter (`c1–c8 +5.8–8.1 %`) ([Verdict][verdict-r5] · [Qualify][qualify-r5]) |
| **r4**<br>`26-12-06` | 600.7 (612.0) | 1,400.9 (337.1) | 2,034.1 (277.7) | 3,116.4 (207.3) | 0.10<br>0.23 | 23.4k | 1.75M | First served DFlash2 image (`+29 %` c1 vs 3-token MTP¹) ([Qualify][qualify-r4]) |

¹ Pre-DFlash2 baseline on unmodified `vllm/vllm-openai:qwen4` with 3-token MTP (2026-12-05 `23:28 UTC`): `474 tok/s` c1 fresh, `2,750 tok/s` c16 fresh, `3,682 tok/s` c16 cached code ([MTP qualify][mtp-qualify]).

</details>

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, **PCIe P2P enabled**, no NVLink</li><li>Stock power limits (`575 W` and `600 W`); power draw not logged</li></ul> |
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
[qualify-txt-r16]: bench/results/20261209T033123Z-qwen4-r16/qualify.txt
[gate-r16]: bench/results/20261209T033123Z-qwen4-r16/gate-r16.txt
[gate-json-r16]: bench/results/20261209T033123Z-qwen4-r16/gate-r16.json
[images-r16]: bench/results/20261209T033123Z-qwen4-r16/images-r16.jsonl
[boot-log-r16]: bench/results/20261209T033123Z-qwen4-r16/boot-qualify.log.gz
[kl-r16-txt]: bench/results/20261209T033123Z-qwen4-r16/kl-r16-vs-bf16.txt
[kl-r16-sampled-txt]: bench/results/20261209T033123Z-qwen4-r16/kl-sampled-r16-vs-bf16.txt
[qualify-r16]: bench/results/20261209T033123Z-qwen4-r16/qualify.json
[screen-r16]: bench/results/20261209T020004Z-qwen4-bundle/verdict-svb-vs-r15e.md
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
