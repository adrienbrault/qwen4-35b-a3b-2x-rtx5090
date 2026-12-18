# Qwen4-35B-A3B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2-nvfp4kv, measured 2026-12-18](docs/img/recipe-card-769ea874.png)

<!-- sonde-llm:card:end -->

Serving configuration, vLLM image overlay, launch scripts and raw measurements for Qwen4-35B-A3B on two NVIDIA RTX 5090 cards.

**Goal.** Run many coding agents concurrently on two RTX 5090s and 64 GB RAM, balancing quality, speed, and concurrency.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24) (29.9 GB VRAM + 20.5 GB host RAM)
    - Activation-calibrated mixed quantization of [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) BF16
    - FP8 routed experts on layers 15–24
    - [Four-Over-Six NVFP4](https://arxiv.org/abs/2512.02010) + 30-layer sign-SGD routed experts on the other 30 layers (eval-disjoint public calibration)
    - FP8 n-gram table (host RAM, pinned with upstream `#59848` exact-size `cudaHostRegister`), BF16 elsewhere (all BF16 weights untouched)
  - Smaller all-NVFP4 sibling (46.87 GB, `3.67M` KV): [AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6)
  - Paired with [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Engine** ([Docker build](docker/README.md) · [Switches](docs/CONFIGURATION.md))
  - [vLLM main](https://github.com/vllm-project/vllm/commit/bbeefbde4d0914d96e92674cce4458e0bcce4b22) (`vllm 0.36.0rc1`, `flashinfer 0.7.7`, `humming-kernels 0.1.21.post1`, TP2), extended with [our overlay Dockerfile](docker/Dockerfile) (target `r25`):
    - Upstream `#72349` fused DFlash2 QK-norm/RoPE/KV writes, `#74677` TP column-parallel draft `fc`, `#72290` `uint2` GDN decode, `#72950` in-place FlashInfer GDN prefill, `#73348` SM120 Triton HC, `#74881`, `#69873`/`#74672` Mamba/GDN CPU state offload, `#75342` QSA null-block fix, and native `#59848` exact-size PLE pin (`20.1 GiB` host RAM free)
    - Baked `r24` & `sparse-q` overlays: 1-CTA CUDA `moe_align_block_size` with PDL (`FLAN_MOE_ALIGN_256=1`), `M=8/16` and mid-M Triton split-K (`FLAN_R24_M8_TRITON=1`, `FLAN_R22_MIDM=1`), fused `shared_expert_gate` (`FLAN_FUSED_SHARED_GATE=1`), zero-alloc fused `cand_exchange`→`sparse_verifier`, FULL-graph persistent QSA 512K indexer, single-slot GDN state replay, and sampled DFlash2 drafts
  - [Launcher](scripts/serve.sh): vLLM Python frontend, NVFP4 KV cache with NVMe offload tier, Humming MoE kernels (FP8/NVFP4 weights, BF16 activations)
- **Window and KV pool** ([Boot audit][boot-log-r25] · [Gate report][gate-r25])
  - **524,288** tokens per request
  - **16** concurrent slots
  - **3,216,952** NVFP4 KV tokens on GPU (6.14× window) + NVMe filesystem offload tier (2 GiB pinned host staging)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DFlash2 speculative decoding (7 drafts at 1–4 streams, 4 at 5–16; sampled requests draft from the top 8 candidates)
  - Prefix caching with `cached_tokens` in usage, NVMe KV-cache offload, and chunked prefill
  - Vision up to **256** images per prompt

## Numbers

Measured on 2026-12-18 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset, `T=0`). [Qualify receipt][qualify-r25] · [Gate report][gate-r25]

Benchmarks bracket real coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode, where speculative acceptance is lowest) and a **ceiling** (65K cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 508K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-18 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65K cached code prompts per stream, 2,048 forced output tokens. Both run at temperature 0, where every request drafts argmax tokens. [Qualify receipt][qualify-r25]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 533.0 | 559.0 | 515.5 | 0.10 / 0.10 | 4.88 | 2.73 |
| Fresh prompts | 4 | 40 | 353.0 | 1,408.4 | 1,301.3 | 0.12 / 0.36 | 7.04 | 2.70 |
| Fresh prompts | 8 | 40 | 271.0 | 2,145.9 | 1,897.2 | 0.12 / 0.69 | 8.01 | 2.46 |
| Fresh prompts | 16 | 40 | 185.4 | 3,023.6 | 2,526.8 | 0.13 / 1.34 | 10.79 | 2.44 |
| Fresh + 1 long stream | 16 | 43 | 189.9 | 2,928.7 | 2,516.1 | 0.13 / 1.50 | 10.99 | 2.46 |
| Cached code (`65K`) | 1 | 1 | 850.3 | 850.3 | 830.3 | 0.06 / 0.06 | 5.04 | 4.29 |
| Cached code (`65K`) | 16 | 16 | 328.1 | 5,250.6 | 4,672.0 | 0.45 / 0.45 | 10.96 | 3.63 |

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step. Evidence: `receipt=bench/results/20261218T141936Z-qwen4-r25/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-18 UTC)</summary>

One prompt grown in doubling steps from 4K to 508K tokens, each a prefix of the next, so each step prefills only the appended tokens; each step then decodes 256 tokens of prose analysis at one stream ([method](bench/README.md#what-qualify-measures)). [Qualify receipt][qualify-r25]

| Prompt tokens | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,116 | 0.18 | 22,657 | 478.4 | 4.88 | 2.33 |
| 8,182 | 0.26 | 23,231 | 621.2 | 4.86 | 3.01 |
| 16,320 | 0.41 | 23,114 | 498.7 | 4.87 | 2.42 |
| 32,601 | 0.73 | 23,130 | 621.1 | 4.86 | 3.01 |
| 65,115 | 1.45 | 23,286 | 568.6 | 4.89 | 2.81 |
| 130,072 | 2.84 | 22,934 | 495.0 | 4.95 | 2.44 |
| 260,080 | 5.87 | 22,177 | 522.9 | 5.02 | 2.61 |
| 508,254 | 12.06 | 20,590 | 599.3 | 5.09 | 3.05 |

Appended prefill holds `20,590–23,286 tok/s` from 4K to 508K context (+7.2–8.2% over r24) with decode steps at `4.86–5.09 ms` ([Gate report][gate-r25]: 84/84 PASS, zero waivers).

</details>

### Quality against BF16

Mean next-token KL divergence (nats, lower is better) and top-1 agreement against each model's own BF16 reference (BF16 KV; repeat floor 0), with NVFP4 KV ([method](bench/README.md#kl-against-bf16-on-the-r15-checkpoint)).

| Checkpoint | Reference | Frozen (1,718) | Sampled (23,482) | KV pool | Receipts |
| --- | --- | ---: | ---: | ---: | --- |
| **Served Swift-Qwen4 (FP8 15–24 + 30L SGD NVFP4, r20)** | Swift-Qwen4 BF16 | **0.0163** (95.3%) | **0.0348** (95.1%) | **3.19M** | [Frozen][kl-r20-txt] · [Sampled][kl-r20-sampled-txt] · [Gate][gate-r20] |
| Swift-Qwen4 data-free (FP8 15–24 + 4/6 NVFP4, r19) | Swift-Qwen4 BF16 | 0.0172 (95.6%) | 0.0369 (95.0%) | 3.19M | [Qualify][qualify-r19] · [Gate][gate-r19] |
| Swift-Qwen4 all-NVFP4 (4/6 sibling) | Swift-Qwen4 BF16 | 0.0184 (95.5%) | 0.0428 (94.7%) | 3.67M | [HF card](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6) |
| ThinkingCap (FP8 15–24 + 4/6 NVFP4, r18) | ThinkingCap BF16 | 0.0200 (94.9%) | 0.0416 (94.7%) | 3.19M | [Frozen][kl-r18-txt] · [Sampled][kl-r18-sampled-txt] |
| Base Qwen4 (FP8 15–24 + 4/6 NVFP4, r17) | Base Qwen4 BF16 | 0.0178 (94.8%) | 0.0383 (94.9%) | 2.86M | [Frozen][kl-r17-txt] · [Sampled][kl-r17-sampled-txt] |
| Base Qwen4 all-NVFP4 (4/6, r14) | Base Qwen4 BF16 | 0.0202 (94.1%) | 0.0455 (94.6%) | 3.25M | [Frozen][kl-bf16-txt] · [Sampled][kl-bf16-sampled-txt] |
| Base Qwen4 min-max RTN (r12) | Base Qwen4 BF16 | 0.0205 (95.5%) | 0.0475 (94.6%) | 3.25M | [Frozen][kl-r12-txt] · [Sampled][kl-r12-sampled-txt] |

- **Swift-Qwen4 vs ThinkingCap (paired 560-item held-out eval, 2026-12-11 UTC)**
  - **+3 AIME 2025** at low effort (`24/30` vs `21/30`; `27/30` tie at high effort), level on BFCL v3 tools (`156/180` low, `155/180` high), and **10–19% faster** time-to-correct-answer (`0.81×` low, `0.90×` high)
  - Passes every strict contract check (`46/46 PASS`, zero waivers — no bold-formatting mismatch on `live/chat-canberra`)
- **Terminal-Bench 4.1 (`terminal-bench@4.1.0`, Claude Code `--effort max`, 2026-12-12 UTC)** ([Results][tb41-r20])
  - **12 / 61 completed (`19.7%`)** on served r20 (`12 / 63` non-GPU = `19.0%`; `12 / 66` full = `18.2%`), against `21.2%` (`14 / 66`) published for BF16 Qwen4-35B-A3B
  - Three H100 GPU tasks excluded, two long-running tasks stopped early (`ctr-optimization`, `layout-config-recreation`), one harness `RuntimeError` (`cumulative-layout-shift`)

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-r19])
  - **12.8 s** cold 266K prefill (`20.8k tok/s`), **0.14 s** resent (`264K` of `266K` prompt tokens cached), 266K needle recalled at 10% depth
  - **103 ms** max inter-token gap across 15 decoding streams during a 33K cold prefill; **18,061 tok/s** appended prefill at 515K context
- **Vision** ([Gate report][gate-r19] · [r17 Image probe][images-r17])
  - Up to **256** images per prompt configured at zero extra KV-pool cost; 33-screenshot vision history verified in the gate
- **Verification gate** ([Gate report][gate-r19])
  - **46 / 46** strict checks passed (0 fail, 0 warn, 0 waivers): 33-screenshot vision history, prefix reuse and append, reasoning history, tool calls, 16-agent replay, cancellation, long-context concurrency, and host health (`19.8 GiB` host RAM free with `#59848` PLE pin, `1.97 GiB` min VRAM free per card)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, and Python 3 with NumPy. First boot compiles kernels into `CACHE_ROOT` (up to 30 min); warm boots reuse the cache.

```sh
cp scripts/host.env.example scripts/host.env   # set BASE_MODEL_DIR, R14_MODEL_DIR, MODEL_DIR, DRAFT_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh && scripts/fetch-dflash2.sh   # checkpoint and drafter at pinned revisions (SHA-256 verified)
docker build --target r25 -t qwen4-35b-a3b-dflash2:r25 docker/
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f qwen4-35b-a3b
```

To rebuild the checkpoint from BF16 or switch to the all-NVFP4 variant, see [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

**Agent clients must send each assistant turn's `reasoning_content` back in conversation history.** The chat template renders prior reasoning on every earlier assistant turn (including tool turns); dropping it breaks prefix-cache reuse from the first altered turn onward ([Gate report][gate-r19]).

## Changes, configs, and patches applied

Every optimization layered onto vLLM, newest first: r4–r16 on `vllm/vllm-openai:qwen4`, r17–r25 on vLLM main ([Dockerfile](docker/Dockerfile) · [launcher](scripts/serve.sh) · [all switches](docs/CONFIGURATION.md)):

- **r25 — vLLM main `bbeefbde4d` rebase + baked `r24` & `sparse-q`** ([Qualify][qualify-r25] · [Gate][gate-r25])
  - Rebases all `r4`–`r24` and `sparse-q` overlays onto vLLM `main` `bbeefbde4d` (`0.36.0rc1`, `flashinfer 0.7.7`, `humming-kernels 0.1.21.post1`) with upstream `#72349`, `#74677`, `#72290`, `#72950`, `#73348`, `#74881`, `#69873`/`#74672`, `#75342`, and native `#59848` PLE pin
  - Appended prefill rises **+7.2–8.2%** across every depth (`64K`: `23,286 tok/s`, `501K`: `20,590 tok/s`); `floor@c1` `559.0`, `floor@c4` `1,408.4`, `floor@c16` `3,023.6`, `ceiling@c16` `5,250.6 tok/s`, KV pool `3,216,952` (`+25.7K`), strict gate `84/84 PASS`
- **r24 — 1-CTA CUDA `moe_align_block_size` + `M=8/16` Triton split-K + GPU 0 `+120 MHz`** ([Qualify][qualify-r24] · [Gate][gate-r24])
  - 1-CTA 256-thread SMEM warp-scan CUDA `moe_align_block_size` with PDL (`FLAN_MOE_ALIGN_256=1`) and `M=8/16` Triton split-K (`FLAN_R24_M8_TRITON=1`): `step_ms_p50` drops `-1.6%` to `-3.0%` vs r23 across every cell, strict gate `84/84 PASS`
- **r23 — Fused `shared_expert_gate` sigmoid-mul across 40 MoE layers** ([Qualify][qualify-r23] · [Gate][gate-r23])
  - Replaces `cublas gemvx` + `sigmoid` + `mul` (`F.sigmoid(self.expert_gate(x)[0]) * out`) with a single bit-exact Triton kernel (`FLAN_FUSED_SHARED_GATE=1`, `launch_pdl=True`), eliminating 80 kernel launches/step: `floor@c1` aggregate `563.8 tok/s`, `floor@c16` `3,047.4 tok/s`, `prefill@501k` `19,266 tok/s`, strict gate `84/84 PASS` with bit-exact greedy digest match vs r22
- **r22 — Target & DFlash2 drafter mid-M Triton split-K + zero-alloc fused `cand_exchange`** ([Qualify][qualify-r22] · [Gate][gate-r22])
  - Adds and upgrades SM120 CUDA-graph-measured mid-M Triton split-K plans (`FLAN_R22_MIDM=1`) for `hc_up` (`8192×256`), `sh_dn` (`2048×256`), `gdn_qkvz` (`6144×2048 @ M=65..80`), `out_proj` (`2048×2048`), `qsa_qkv` (`5248×2048 @ M=70..80`), `sh_gu` (`512×2048 @ M=80`), and DFlash2 drafter linears (`M=24..80`, preserving `M=8/16` skinny plans)
  - Zero-alloc fused `cand_exchange` (`FLAN_COMPACT_FUSED=1`) reuses internal scratch buffers and inlines `gather_draft_sampled`, tail `-1` fill, and `get_num_sampled_and_rejected` with `launch_pdl=True`: `floor@c16` reaches `3,010.9 tok/s`, `ceiling@c1` `932.2 tok/s` (`+5.9%`), `ceiling@c16` `5,253.9 tok/s` (`+4.9%`), `code@c16-32k` step drops `11.21 → 11.00 ms` (`-1.92%`), strict gate `84/84 PASS`
- **r21 — FULL-graph persistent QSA 512K indexer + compact `cand_exchange`→`sparse_verifier`** ([Qualify][qualify-r21] · [Gate][gate-r21])
  - Keeps QSA 512K index selection inside FULL CUDA graphs with an SM-bounded persistent grid + `launch_pdl=True` (`FLAN_QSA_PERSISTENT_PROGS=2048`) paired with the baked bounded top-k kernel (`FLAN_QSA_BOUNDED_TOPK=1`): appended prefill at 517K rises `18,237 → 19,208 tok/s` (`+5.3%`), 264K rises `19,906 → 20,579 tok/s` (`+3.4%`)
  - Compact `cand_exchange`→`sparse_verifier` fast path (`FLAN_COMPACT_VERIFY=1`) bypasses dense `[n_own, 248320]` bf16/fp32 rebuilds and `O(V)` rejection/residual scans while preserving exact `murmur3` Gumbel noise and `min_tokens` masking: `floor@c4/c8/c16` aggregate `1,353.3 / 2,138.1 / 2,966.5 tok/s` (`+3.2–4.2%`), `ceiling@c16` `5,008.5 tok/s`, strict gate `46/46 PASS`, KV pool unchanged (`3.19M`)
- **r20 — 30-layer sign-SGD calibrated Swift-Qwen4 NVFP4 experts** ([Gate][gate-r20] · [KL][kl-r20-sampled-txt])
  - Refines the 30 NVFP4 routed-expert layers (`0–14`, `25–39`) with activation-aware sign-SGD (`ecb71bed`) on 779 eval-disjoint public examples while keeping every BF16 weight untouched: frozen KL `0.0172 → 0.0163`, sampled KL `0.0369 → 0.0348` (−5.7%, `tool` KL `0.0192 → 0.0095` at `99.16%` top-1), strict gate `46/46 PASS`, flat speed and KV pool (`3.19M`)
- **r19 — Swift-Qwen4 mixed quant, HC table off, `#59848` PLE pin** ([Qualify][qualify-r19] · [Gate][gate-r19])
  - Switches the default checkpoint to [AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24) (`68c6a494`), passes the strict gate `46/46` with zero waivers, disables `FLAN_HC_SM120_TABLE=0`, and applies upstream `#59848` exact-size PLE pinning (`19.8 GiB` host RAM free)
- **r18 — ThinkingCap mixed quant, 512K window, NVMe KV offload, 256-image cap** ([Qualify][qualify-r18] · [Gate][gate-r18] · [KL][kl-r18-sampled-txt])
  - Switched checkpoint to `AdrienBrault/ThinkingCap-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24` (same FP8 15–24 + Four-Over-Six NVFP4 recipe); c1 fresh decode **+8.8%** p50 / **+11.2%** aggregate (`481.9 → 535.8 tok/s`), cached-code c16 aggregate `4,827.6 → 4,905.1 tok/s`, sampled KL `0.0416` vs ThinkingCap BF16
  - Expanded context window `262,144 → 524,288` (prefill `18.2k–21.6k tok/s` through 515K, `569.3 tok/s` decode at 515K), added NVMe KV-cache offload tier (`2 GiB` pinned host staging, GPU KV pool `3.19M` tokens), and raised image cap `64 → 256`; gate 86/87 (`chat-canberra` bold answer waived)
- **r17 — vLLM main rebase + sampled DFlash2 drafts** ([Qualify][qualify-r17] · [Main rebase][qualify-r17-main] · [Steady pair][sq-steady] · [Code screens][sq-screen])
  - vLLM main `168833ef85` with r4–r16's changes carried over, plus `#72171` (Mamba in-flight wait) and `#71944`/`#71989` (tool-call arguments); KV pool `2.83M → 2.86M`, sampled KL `0.0376 → 0.0383`, gate 87/87
  - Sampled drafts: top 8 of 16 candidates at `0.5 × T`, verified against that distribution so sampled output keeps the target's; **+5.5 %** c4 and **+7.9 %** c8 per-stream sampled thinking decode at 128K; greedy requests keep argmax drafts
- **r16 — Survey bundle** ([Qualify][qualify-r16] · [Screen][screen-r16]): `#72629` PLE no-spec, `#71783`/`#72560` HC small-M/plans, `#72422` drafter K/V batch, `#72146` Triton window segments (`1.6–3.1%` faster steps, gate 86/86)
- **r15 — FP8 layers 15–24** ([Verdict][verdict-p10] · [KL][kl-r15-sampled-txt]): sampled KL `0.0455 → 0.0376` (`-17%`); KV `3.25M → 2.82M`
- **r14 — Four-Over-Six NVFP4 experts** ([KL][kl-bf16-sampled-txt] · [Qualify][qualify-r14]): sampled KL `0.0475 → 0.0455` vs RTN, flat speed
- **r13 — Python frontend, 64-image cap, effort aliases** ([Verdict][verdict-r12py] · [Images][images-r13]): 16-image TTFT `35–45 s → 1.5 s` cold, `0.08 s` warm
- **r12 — Non-stream-K Humming `w13`** ([Verdict][verdict-nosk]): deterministic single fp32→bf16 rounding, flat speed
- **r11 — Single GDN spec slot + batch conv tiles** ([Slots][verdict-gs] · [Conv][verdict-cvb]): KV `+24.2%` (`2.62M → 3.25M`), `+2.1%` c4
- **r10 — Full-width split-K, skinny drafter, pinned all-reduce** ([Widths][verdict-midw] · [Drafter][verdict-sdr]): `+1.8–4.8%` c3–c14
- **r9 — NVFP4 KV on 10 QSA layers** ([Verdict][verdict-r9] · [KV][kv-summary]): KV `+51%` (`1.73M → 2.62M`)
- **r8–r4 — GDN state replay (`+4.7%` c16), candidate-exchange (`+4.5%` c16), NVFP4 draft `lm_head` (`+6%`), SM120 split-K (`+6–8%`), DFlash2 (`+29%` c1)** ([r8][verdict-r8] · [r7][verdict-r7] · [r6][verdict-r6] · [r5][verdict-r5] · [r4][qualify-r4] · [MTP][mtp-qualify] · [Base][gate-txt])

## Progression across served configurations

The chart follows each qualify measurement from the first boot (2026-12-05) through r25 (2026-12-18). The vertical line separates the two r11 measurements; the second used only writing and reasoning prompts. [First boot](bench/results/20261205T152358Z-qwen4-day0/qualify.json) · [MTP baseline][mtp-qualify] · [Benchmark method](bench/README.md#what-qualify-measures) · [r25 measurement][qualify-r25] · [r24 measurement][qualify-r24] · [r23 measurement][qualify-r23] · [r22 measurement][qualify-r22] · [r21 measurement][qualify-r21] · [r20 gate][gate-r20] · [r19 measurement][qualify-r19] · [r18 measurement][qualify-r18] · [r17 measurement][qualify-r17]

<p align="center">
  <img src="docs/img/release-history.svg" width="900" alt="Day 0 through r19/r20 on two RTX 5090s. The main panel shows per-stream decode at 1, 4, 8 and 16 requests with a break at the r11 prompt change. Smaller panels track aggregate decode, p50 and p99 first-token latency, prefill, recorded KV capacity and sampled KL." />
</p>

At r11 the prefill benchmark switched from one cold prompt to an append sequence, and the second r11 run also changed the prompt text; breaks in the prefill curve mark both changes. [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json) · [How to regenerate](bench/README.md#release-history-chart)

Newest first. The five rows below use writing/reasoning-only floor prompts; the collapsible table holds the earlier rows, with `r4–r11` on the mixed coding/extraction floor and the second r11 run and r12 on the writing/reasoning floor.

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r25**<br>`26-12-18` | 559.0 (533.0) | 1,408.4 (353.0) | 2,145.9 (271.0) | 3,023.6 (185.4) | 0.10<br>0.13 | 22.6k | 3.22M | `37bb5f79` | vLLM main bbeefbde4d rebase (0.36.0rc1, flashinfer 0.7.7, humming-kernels 0.1.21.post1, #72349/#74677/#72290/#72950/#73348/#74881/#69873/#75342) + baked r24 & sparse-q (3,216,952 KV, 23,285.7 prefill@64k, 20,590.4 prefill@501k, 3,023.6 floor@c16, 2,928.7 floor-long@c16, 559.0 floor@c1, 84/84 gate) |
| **r24**<br>`26-12-13` | 542.9 (541.1) | 1,388.5 (326.7) | 2,155.1 (272.7) | 3,015.7 (184.0) | 0.10<br>0.23 | 21.0k | 3.20M | `3bb77269` | 1-CTA CUDA moe_align_block_size with PDL + M=8/16 Triton split-K + GPU 0 +120 MHz SM clock equalization (3,015.7 floor@c16, 2,879.1 floor-long@c16, 2,155.1 floor@c8, 84/84 gate) |
| **r23**<br>`26-12-13` | 563.8 (541.0) | 1,354.6 (327.3) | 2,115.4 (260.0) | 3,047.4 (182.4) | 0.10<br>0.14 | 21.0k | 3.19M | `c05dd4f5` | Fused shared_expert_gate (1-launch bit-exact Triton sigmoid-mul across 40 MoE layers; 3,047.4 floor@c16, 563.8 floor@c1, 84/84 gate) |
| **r22**<br>`26-12-13` | 516.0 (550.0) | 1,355.9 (344.2) | 2,071.3 (257.9) | 3,010.9 (185.7) | 0.10<br>0.22 | 21.0k | 3.19M | `af0bc8d5` | Target & DFlash2 drafter mid-M Triton split-K + zero-alloc fused cand_exchange (3,010.9 floor@c16, 5,253.9 ceiling@c16, 84/84 gate) |
| **r21**<br>`26-12-13` | 530.5 (498.4) | 1,353.3 (355.7) | 2,138.1 (261.8) | 2,966.5 (178.0) | 0.10<br>0.14 | 21.0k | 3.19M | `e74cc72f` | FULL-graph persistent QSA 512K indexer + compact cand_exchange->sparse_verifier (+5.3% 501K prefill, +1.2-1.9% c4-c16 step, 46/46 gate) |

<details>
<summary>Earlier releases (18)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r20**<br>`26-12-12` | 529.9 (507.1) | 1,308.6 (338.4) | 2,051.3 (254.7) | 2,874.3 (173.4) | 0.10<br>0.14 | 20.8k | 3.19M | `8383c22a` | 30-layer sign-SGD calibrated Swift-Qwen4 NVFP4 (0.0163/0.0348 KL, 84/84 gate) |
| **r19**<br>`26-12-11` | 513.8 (482.3) | 1,363.5 (328.6) | 2,103.2 (270.3) | 2,861.6 (180.7) | 0.10<br>0.14 | 20.7k | 3.19M | `ccee1fb7` | Swift-Qwen4 mixed quant (FP8 15–24 + 4/6 NVFP4), HC table off, #59848 PLE pin ([Qualify][qualify-r19] · [Gate][gate-r19]) |
| *Workload changed between the rows above and below (floor\_long.context\_tokens, prefill.depths): not comparable* |  |  |  |  |  |  |  |  |  |
| **r17**<br>`26-12-10` | 481.9 (476.5) | 1,263.7 (308.9) | 2,021.4 (259.9) | 2,927.6 (175.5) | 0.10<br>0.14 | 21.1k | 2.86M | `68b162fb` | vLLM main with the r4–r16 changes carried over; sampled DFlash2 drafts (top 8 of 16 at `0.5 × T`, exact rejection): sampled 128K thinking decode per stream `+5.5 %` c4, `+7.9 %` c8 against argmax drafts ([Qualify][qualify-r17] · [Steady pair][sq-steady]) |
| **r17-main**<br>`26-12-09` | 498.0 (507.3) | 1,331.7 (330.3) | 1,999.9 (250.8) | 2,831.0 (172.4) | 0.10<br>0.14 | 21.2k | 2.86M | `1ba20737` | r17 before sampled drafts: the vLLM main rebase with argmax drafts for every request; the floor cells are greedy, where r17 drafts argmax too ([Qualify][qualify-r17-main]) |
| **r16**<br>`26-12-09` | 510.0 (482.9) | 1,318.8 (323.8) | 2,059.2 (267.7) | 2,879.0 (174.6) | 0.10<br>0.14 | 21.5k | 2.83M | `c4da1100` | Survey bundle on r15 (FP8 experts on layers 15–24, not listed: its receipt fails the strict gate's `chat-canberra` check): PLE without a draft-block reservation, small-M hyper-connections, HC split-K plans, batched drafter K/V, drafter on Triton window segments; steps `1.6..3.1 % faster` ([Qualify][qualify-r16] · [Screen][screen-r16]) |
| **r14**<br>`26-12-08` | 494.4 (505.3) | 1,344.2 (331.2) | 2,088.0 (267.0) | 2,939.3 (178.5) | 0.10<br>0.14 | 22.2k | 3.25M | `19111833` | Four-Over-Six NVFP4 experts on the r13 image; sampled KL `0.0475 → 0.0455` ([Qualify][qualify-r14] · [KL][kl-bf16-sampled-txt]) |
| **r13**<br>`26-12-08` | 507.9 (495.7) | 1,296.6 (343.1) | 2,096.8 (269.9) | 2,974.6 (186.0) | 0.10<br>0.23 | 22.2k | 3.25M | `a17a4d11` | Python frontend (`35–45 s → 1.5 s` 16-image TTFT), 64 images, effort aliases ([Qualify][qualify-r13] · [Verdict][verdict-r12py]) |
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
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, **PCIe P2P enabled**, no NVLink</li><li>Stock power limits (`575 W` and `600 W`); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`20.5 GiB` pinned shared memory for the FP8 n-gram table (with upstream `#59848` exact-size `cudaHostRegister`) + `2 GiB` NVMe KV staging pin, leaving `19.8 GiB` available during the r19/r20 gate runs</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - `## Numbers` comes from the 2026-12-18 `14:19 UTC` qualify boot of r25 (`84/84 PASS`, zero waivers) and the 2026-12-12 KL run of the same r20–r25 Swift-Qwen4 checkpoint against Swift-Qwen4 BF16. Overlay bytes in `docker/overlay/` are checked against measured images by `python3 scripts/check-overlay.py`.
- **Checkpoint build and W8A8 activation handling**
  - `scripts/build-experts.sh` checks every shard against pinned SHA-256 sums (float32 tie-breaking in NumPy can differ across CPUs; pass `ALLOW_MISMATCH=1` only for unmeasured builds). FP8 layers declare W8A8 in `config.json` but run with BF16 activations under Humming MoE; a backend that quantizes activations will yield different numbers.
- **Exactness and GDN non-determinism**
  - Image overlays preserve target verification; sampled drafts are verified against the distribution they were drawn from, with 0 verifier mismatches across 26 sampler settings and a mixed phase in a shadow check ([Settings mix][sq-mix]); in the control-first code screen's shadow run one rank's token-mismatch counter read 1 among 63,655 shadow-verified requests, inside the gate's tolerance of max(2, 10⁻⁴ × verifies), and 0 in the other order ([bench README](bench/README.md#sampled-drafts-against-argmax-drafts)). vLLM's Gated DeltaNet attention does not support `VLLM_BATCH_INVARIANT=1`, so identical greedy prompts can fork at near-ties across batch shapes.
- **Allowed-token and logit-bias lists**
  - On this vLLM base, one request with more than 1,024 `allowed_token_ids` or `logit_bias` entries raises in the sampler and stops the engine (upstream vLLM PR #55164 is open); in the first settings-mix attempt every request after that phase failed ([Attempt 1][sq-mix-attempt1]). Keep both lists at 1,024 entries or fewer.
- **Host RAM and prefill contention**
  - With `#59848` exact-size PLE pinning plus the `2 GiB` NVMe KV staging tier, `~19.8 GiB` stays free on a 64 GB host. Beside a `33K` cold prefill, 15 concurrent decoding streams held a `103 ms` max inter-token gap ([Gate report][gate-r19]).
- **Repository map**
  - **Build and config:** [Docker & overlays](docker/README.md) · [Launcher & profile](scripts) · [Expert quantizer](tools) · [Switches & rollbacks](docs/CONFIGURATION.md)
  - **Benchmarks and licences:** [Probes & raw results](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model assets keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-log-r25]: bench/results/20261218T141936Z-qwen4-r25/boot-audit.json
[qualify-r25]: bench/results/20261218T141936Z-qwen4-r25/qualify.json
[gate-r25]: bench/results/20261218T141936Z-qwen4-r25/gate.json
[qualify-r24]: bench/results/20261213T152400Z-qwen4-r24/qualify.json
[gate-r24]: bench/results/20261213T152400Z-qwen4-r24/gate.json
[boot-log-r23]: bench/results/20261213T101640Z-qwen4-r23/boot-qualify.log.gz
[qualify-r23]: bench/results/20261213T101640Z-qwen4-r23/qualify.json
[gate-r23]: bench/results/20261213T101640Z-qwen4-r23/gate.json
[boot-log-r22]: bench/results/20261213T092520Z-qwen4-r22/boot-qualify.log.gz
[qualify-r22]: bench/results/20261213T092520Z-qwen4-r22/qualify.json
[gate-r22]: bench/results/20261213T092520Z-qwen4-r22/gate.json
[boot-log-r21]: bench/results/20261213T005609Z-qwen4-r21/boot-qualify.log.gz
[qualify-r21]: bench/results/20261213T005609Z-qwen4-r21/qualify.json
[gate-r21]: bench/results/20261213T005609Z-qwen4-r21/gate.json
[gate-r20]: bench/results/20261212T081000Z-qwen4-r20/gate-r20.txt
[kl-r20-txt]: bench/results/20261212T081000Z-qwen4-r20/kl-frozen-r20.txt
[kl-r20-sampled-txt]: bench/results/20261212T081000Z-qwen4-r20/kl-sampled-r20.txt
[boot-log-r19]: bench/results/20261211T215849Z-qwen4-r19/boot-qualify.log.gz
[qualify-r19]: bench/results/20261211T215849Z-qwen4-r19/qualify.json
[qualify-txt-r19]: bench/results/20261211T215849Z-qwen4-r19/qualify.txt
[gate-r19]: bench/results/20261211T215849Z-qwen4-r19/gate-r19.txt
[boot-log-r18]: bench/results/20261211T175230Z-qwen4-r18/boot-qualify.log.gz
[qualify-r18]: bench/results/20261211T175230Z-qwen4-r18/qualify.json
[qualify-txt-r18]: bench/results/20261211T175230Z-qwen4-r18/qualify.txt
[gate-r18]: bench/results/20261211T175230Z-qwen4-r18/gate-r18.txt
[waiver-r18]: bench/results/20261211T175230Z-qwen4-r18/qualify.waivers.json
[kl-r18-txt]: bench/results/20261211T175230Z-qwen4-r18/kl-frozen-tcq-vs-tcbf16.txt
[kl-r18-sampled-txt]: bench/results/20261211T175230Z-qwen4-r18/kl-bf16sampled-tcq-vs-tcbf16.txt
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
[tb41-r20]: bench/results/20261212-qwen4-r20-tb41/RESULTS.md
