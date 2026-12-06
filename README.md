# Qwen4-35B-A3B on two RTX 5090s

<!-- serve-kit:card:start variant=base -->

![Recipe card: qwen4-35b-a3b-dflash2, measured 2026-12-06](docs/img/recipe-card-4b26d972.png)

<!-- serve-kit:card:end -->

Serving configuration, vLLM image overlay, launch scripts and raw measurements for [Qwen4-35B-A3B](https://huggingface.co/primitive-ai/Qwen4-35B-A3B-NVFP4A16) (primitive-ai's NVFP4 W4A16 checkpoint) with [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), on x86-64 Linux with two RTX 5090s (32 GB each), Docker and the NVIDIA Container Toolkit.

**Goal**: run 16 coding agents at once from one desktop box, each with a context window of up to 262,144 tokens. Agent traffic is long conversations resent with every tool call: each turn appends a few thousand tokens to a prompt that is mostly in the prefix cache, and many sessions decode at the same time. The configuration follows from that: both cards serve one model copy with tensor parallelism so the fp8 KV pool is as large as possible, 16 sequences share it with prefix caching on, the DFlash2 drafter proposes 7 tokens per step when few requests run and 4 when many do, a long prompt prefills in 2,048-token chunks between the other streams' decode steps, and an overlay on vLLM's Qwen4 image shortens each decode step on the RTX 5090 (SM120 GEMM tables, the drafter's window attention, sampling split across the two cards). The overlay changes kernels, the drafter's internals and the sampler's data path, not the model: the target verifies every drafted token, the kernel changes alter at most the order of floating-point sums, and the sampler's fast path matches the unchanged sampler apart from the top-p case described under [caveats](#method-caveats-and-repository-map).

- **Model**: [Qwen4-35B-A3B](https://huggingface.co/primitive-ai/Qwen4-35B-A3B-NVFP4A16) as quantized by primitive-ai (revision `038c3e15`: NVFP4 W4A16 routed experts, an FP8 n-gram embedding table, BF16 elsewhere; text and images in), served as `qwen4-35b-a3b`, with RadixArk's [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (revision `cb9d9b21`). The checkpoint and its Qwen base model are Apache-2.0; the drafter's repository declares no licence, and this repository downloads it from the source instead of redistributing it ([THIRD_PARTY.md](THIRD_PARTY.md)).
- **Engine**: vLLM's `vllm/vllm-openai:qwen4` image (pinned by digest `sha256:63a160da…`) with 18 overlay files in four stages, built by [`docker/`](docker/README.md); the served image is r7 (`sha256:32686201…`). Every overlay and the code it builds on is credited in [THIRD_PARTY.md](THIRD_PARTY.md).
- **Window and KV pool**: up to 262,144 tokens per request, 16 sequences, fp8 KV cache shared by all of them, tensor parallel over both cards. The served boot's pool size is not in the archived results; a boot of the r4 image on 2026-12-06 logged 1,753,981 tokens ([boot log](bench/results/20261206T084745Z-qwen4-r4-profile-boot/boot.log)), and r6's drafter changes take a little of that memory.
- **Enabled**: images, reasoning (returned in `reasoning_content`; the efforts `low`, `high` and `xhigh` are checked), tool calls with automatic tool choice, prefix caching with `cached_tokens` reported in `usage`.

[Quick start](#quick-start)

## Numbers

The served image r7, one boot on 2026-12-06 (qualify at 17:27 UTC), both cards at their stock power limits, temperature 0 ([receipt](bench/results/20261206T171703Z-qwen4-r7/qualify.json), [table](bench/results/20261206T171703Z-qwen4-r7/qualify.txt)). Two loads:

- **Fresh prompts** (the receipt's floor cells): every request starts from a new prompt of about 2,100 tokens (a filler prefix before a Spec-Bench-style question, nothing cached) and decodes 1,024 tokens, so new prompts are read while the other streams decode.
- **Cached code** (the ceiling cells): every stream decodes 2,048 tokens on its own code prompt of about 65,000 tokens that is already in the prefix cache, the steady state of an agent between tool calls.

Per-stream decode is one stream's output tokens per second from its first to its last token, the median over the cell's requests. The summed rate is measured over the time the streams decode together; it is never the per-stream rate multiplied by the stream count. Time to first token is reported separately.

![Decode: per-stream rate and summed rate at 1, 4, 8 and 16 streams, for fresh prompts, fresh prompts with one long-context stream, and cached code](docs/img/decode.svg)

- **1 agent**: 636 tok/s on a fresh prompt, 844 tok/s on cached code. The summed rate at one stream reads 616 tok/s: it is averaged over the time the stream decoded, where the per-stream figure is the median of the 12 requests' rates.
- **4 agents**: 435 tok/s each, 1,685 tok/s summed, fresh prompts.
- **8 agents**: 287 tok/s each, 2,320 tok/s summed, fresh prompts.
- **16 agents**: 211 tok/s each and 3,249 tok/s summed on fresh prompts; 207 each and 3,182 summed when one of the 16 streams resumes a long cached prompt; 287 each and 4,676 summed on cached code.

![Time to first token, p50 and p99, per cell](docs/img/ttft.svg)

- **Time to first token** on a fresh 2,100-token prompt, p50 / p99: 0.10 / 0.10 s at 1 agent, 0.13 / 0.38 s at 4, 0.13 / 0.74 s at 8, 0.15 / 1.40 s at 16. On cached code: 0.04 s at 1 agent, 0.48 / 1.11 s at 16.
- **Cold prefill**: 23,444 tok/s on a 65,681-token prompt with nothing cached (three requests, 2.80 s median to the first token, same receipt).
- **Long context** (gate run on the same boot, 2026-12-06, [report](bench/results/20261206T171703Z-qwen4-r7/gate-r7.txt)): a cold 257,167-token prompt took 11.5 s to its first token (22,336 tok/s); resent, 0.12 s, with 255,360 of its tokens served from the prefix cache. With that stream decoding among 16, the 16 streams summed 4,516 tok/s, against 4,674 for 16 short streams alone (prompts of 1,048 tokens). A number stated at 10 % depth of a 257,171-token prompt was recalled.
- **Decoding beside a cold prompt** (same gate run): while a 33,321-token cold prompt prefilled in 2.0 s, the longest output gap of the 15 decoding streams was 99 ms.

Sources: qualify [`20261206T171703Z-qwen4-r7`](bench/results/20261206T171703Z-qwen4-r7). Every cell, with step times and tokens per step: [`qualify.txt`](bench/results/20261206T171703Z-qwen4-r7/qualify.txt). How each number is measured: [bench/README.md](bench/README.md).

## Quick start

Use x86-64 Linux, two RTX 5090s (32 GB each), Git, Bash, the Hugging Face CLI (`pip install huggingface_hub`), curl, and a local Docker Engine with the NVIDIA Container Toolkit. The base image is built on CUDA 13.2, so the host needs a CUDA 13 driver. Plan for 64 GB of host RAM with little else running: vLLM keeps the checkpoint's n-gram embedding table in pinned host memory ([caveats](#method-caveats-and-repository-map)). The first build pulls the base image from Docker Hub; the downloads need the Hugging Face Hub.

1. Set this machine's paths and download the checkpoint and the drafter at the measured revisions (the drafter's weights are checked by SHA-256):

   ```bash
   cp scripts/host.env.example scripts/host.env    # edit MODEL_DIR, DRAFT_DIR and CACHE_ROOT
   . scripts/host.env
   scripts/fetch.sh
   scripts/fetch-dflash2.sh
   ```

2. Build the image (the build checks every overlay file against its stage's `SHA256SUMS`):

   ```bash
   docker build --target r7 -t qwen4-35b-a3b-dflash2:r7 docker/
   ```

3. Start the server on `127.0.0.1:18022` and follow its log. The first boot of a new image compiles its kernels into a fresh cache under `CACHE_ROOT` and can take longer than vLLM's default 600 s startup budget, which the launcher raises to 1,800 s; later boots reuse the cache.

   ```bash
   scripts/serve.sh
   docker logs -f qwen4-35b-a3b
   ```

4. Send a request:

   ```bash
   curl -s http://127.0.0.1:18022/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model": "qwen4-35b-a3b",
     "messages": [{"role": "user", "content": "Write a Python function that reverses a linked list."}],
     "max_tokens": 2048
   }'
   ```

The server has no API key and listens on loopback only; expose it through an authenticating gateway. Stop it with `docker rm -f qwen4-35b-a3b`.

**Agent clients must send each assistant turn's reasoning back** in `reasoning_content`. The served chat template renders it on every earlier assistant turn, including turns before the latest user message and tool-calling turns: serve-kit's reasoning-history check found the prior reasoning in the prompt token IDs in all three cases (gate of 2026-12-06, [report](bench/results/20261206T171703Z-qwen4-r7/gate-r7.txt), rows `live/reasoning-history`). A client that drops it sends a prompt without the model's earlier reasoning, and the prefix cache stops matching at the first turn that changed.

## How the configuration fits

Two RTX 5090s with 32,607 MiB each hold one copy of the model at tensor parallel 2. On a boot of the r4 image (2026-12-06 08:48 UTC, [boot log](bench/results/20261206T084745Z-qwen4-r4-profile-boot/boot.log)), loading the model took 12.8 GiB per card, CUDA graphs 0.76 GiB, and 16.77 GiB per card was left for the KV cache: 1,753,981 tokens of fp8 KV, 6.69 times the 262,144-token window. The 16 sequences share that pool, so 16 agents at the full window do not fit at once; agents with shorter histories do, and the prefix cache keeps each agent's history resident between turns as long as the pool allows. Images r6 and r7 add an nvfp4 copy of the lm_head for the drafter and the sampler's buffers, which take a little of the pool; their pool sizes were logged but not archived. During the r7 gate (2026-12-06), the lowest free memory was 2,023 MiB on GPU 0 and 2,019 MiB on GPU 1, measured during a 257K-token prefill ([report](bench/results/20261206T171703Z-qwen4-r7/gate-r7.txt), row `cliff/gpu-health`).

The window is vLLM's `--max-model-len 262144`. The serve-kit profile sets the client window to 245,760 tokens with a 16,384-token margin for the answer.

Host memory: vLLM keeps the checkpoint's FP8 n-gram embedding table in pinned host memory (`EngramConfig(cpu_offload=True, ...)` in the boot log). On the r4 boot the host's 61,824 MiB held 33,050 MiB of shared memory, each tensor-parallel worker accounting for about 16.1 GiB of it (16,883,729 kB proportional share), with 8,228 MiB available ([snapshot](bench/results/20261206T084745Z-qwen4-r4-profile-boot/host-mem.txt)). During the r7 gate run, 8,397 MiB was available before and 8,595 MiB after, with 4,092 MiB of swap in use (row `cliff/host-memory`).

## Progression across served configurations

Newest first. This is the only section that describes earlier configurations; every other section describes the current release.

<!-- serve-kit:progression:start variant=base -->

| Measured (UTC) | Model | Image | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-06 17:27 | qwen4-35b-a3b | r7 | 615.8 (635.8) | 1,684.9 (434.9) | 2,320.3 (287.0) | 3,249.4 (210.8) | 0.10 | 0.15 | `3de03f33` |
| 2026-12-06 13:23 | qwen4-35b-a3b | r6 | 623.8 (580.1) | 1,597.3 (410.8) | 2,288.6 (279.4) | 3,061.6 (197.8) | 0.10 | 0.24 | `a87b12de` |
| 2026-12-06 12:01 | qwen4-35b-a3b | r5 | 565.5 (554.8) | 1,452.6 (349.6) | 2,100.4 (264.5) | 2,863.4 (178.9) | 0.10 | 0.31 | `6ecf0f28` |
| 2026-12-06 02:29 | qwen4-35b-a3b | r4 | 600.7 (612.0) | 1,400.9 (337.1) | 2,034.1 (277.7) | 3,116.4 (207.3) | 0.10 | 0.23 | `5008058a` |

Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at that concurrency. Receipt is the first eight hex digits of the receipt file's sha256.

<!-- serve-kit:progression:end -->

These qualify cells move by several percent between boots of one configuration, with the greedy text the drafter sees: the DFlash2 configuration measured 654 tok/s at one stream with its overlay files mounted on the unmodified image ([candidate](bench/results/20261206T005208Z-qwen4-dflash2-candidate/qualify.txt)) and 612 baked as image r4 ([r4](bench/results/20261206T014641Z-qwen4-r4/qualify.txt)). Each change was decided instead on paired screens: one boot per configuration, measured in alternating blocks on seven shapes (code and prose at one stream with 2K context, code at 4, 8 and 16 streams with 32K context each, prose at 8 and 16 streams), compared by engine step time ([how the screens work](bench/README.md#paired-screens)). Step changes below are shorter steps in percent, in that shape order, two block pairs each, all on 2026-12-06.

| Image | What it adds | Step change against the image before | Evidence |
| --- | --- | --- | --- |
| r7 | Candidate-exchange sampling: each card sends its peer the top-K candidates of its vocabulary shard for the rows the peer samples, instead of half of every logit row. The drafter computes K + 1 query rows when it drafts K < 7 tokens, instead of 8. Both on through the image's environment. | +0.57 / +0.59 / +1.35 / +2.78 / +2.74 / +4.53 / +4.15 % | [`verdict-s7-vs-r6img`](bench/results/20261206T085640Z-qwen4-screens/verdict-s7-vs-r6img.md); each change alone: sampling +1.38 to +2.59 % on every shape ([`cand`](bench/results/20261206T085640Z-qwen4-screens/verdict-cand-vs-r6img.md)), query rows +0.09 to +1.98 % ([`qr`](bench/results/20261206T085640Z-qwen4-screens/verdict-qr-vs-r6img.md)); qualify [`qwen4-r7`](bench/results/20261206T171703Z-qwen4-r7) |
| r6 | The drafter's top-16 candidate pass reads an nvfp4 copy of the shared lm_head (the target still verifies with its own BF16 head); each card samples half of the requests from vocabulary shards (`--enable-batch-sharded-sampling`); Triton split-K for the verify GEMMs the CuTe kernel does not win. | +2.90 / +2.50 / +6.22 / +6.71 / +5.70 / +6.02 / +5.52 % | [`verdict-r6img-vs-r5`](bench/results/20261206T085640Z-qwen4-screens/verdict-r6img-vs-r5.md); the first two together +4.08 to +4.86 % ([`s5`](bench/results/20261206T085640Z-qwen4-screens/verdict-s5-vs-r5.md)), Triton split-K alone +0.10 to +2.93 % ([`t`](bench/results/20261206T085640Z-qwen4-screens/verdict-t-vs-r5.md)); qualify [`qwen4-r6`](bench/results/20261206T131659Z-qwen4-r6) |
| r5 | The hyper-connection down-projection + SiLU picks its split-K partition from an SM120 table; the 32-, 40- and 80-row verify GEMMs run on the image's CuTe split-K kernel; the drafter's sliding-window attention runs as FlashAttention-2 split-KV over the 2,048-token window. | +8.08 / +7.05 / +5.79 / +6.76 / +7.55 / +1.27 / +1.26 % | [`verdict-r5-vs-p74`](bench/results/20261206T113746Z-qwen4-r5/verdict-r5-vs-p74.md) (`p74` is the r4 recipe); each change: [`hc`](bench/results/20261206T085640Z-qwen4-screens/verdict-hc-vs-p74.md), [`hg`](bench/results/20261206T085640Z-qwen4-screens/verdict-hg-vs-hc.md), [`hgw`](bench/results/20261206T085640Z-qwen4-screens/verdict-hgw-vs-hg.md); microbenchmarks [`hc-midm-bench`](bench/results/20261206T1009Z-qwen4-hc-midm-bench), [`window-bench`](bench/results/20261206T1055Z-qwen4-window-bench); qualify [`qwen4-r5`](bench/results/20261206T113746Z-qwen4-r5) |
| r4 | The DFlash2 drafter on Qwen4 (the decoder hands the drafter its hidden states, the speculative method guard admits `dflash`, the sparse-attention indexer's key ring fits 5 to 8 drafted tokens) and SM120 tables for Qwen4's decode GEMMs. | first served image | qualify [`qwen4-r4`](bench/results/20261206T014641Z-qwen4-r4) |

Before r4, the unmodified `vllm/vllm-openai:qwen4` image with Qwen's recipe flags (the checkpoint's MTP layer drafting 3 tokens) measured 474 tok/s per stream at one stream and 2,750 tok/s summed at 16 on fresh prompts, and 3,682 tok/s summed at 16 on cached code ([qualify](bench/results/20261205T232838Z-qwen4-mtp-candidate/qualify.txt), 2026-12-05 23:28 UTC). The first DFlash2 boot, with its overlay files mounted on that image, measured 654, 3,017 and 4,180 ([qualify](bench/results/20261206T005208Z-qwen4-dflash2-candidate/qualify.txt), 2026-12-06 00:52 UTC). Neither receipt is publishable by serve-kit's rule (their gates ended with 2 warnings); they are kept as the record of why DFlash2 replaced MTP.

In the r7 screens, `s7` against `cand` alone stepped 0.90 to 1.17 % slower at 1 to 4 streams, where the K + 1 change does not act (K is 7 there and the drafter already runs 8 rows), and 1.14 to 2.20 % faster at 8 and 16 ([`verdict-s7-vs-cand`](bench/results/20261206T085640Z-qwen4-screens/verdict-s7-vs-cand.md)); against r6 every shape stepped faster. Rollback images and the switch for each change: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Served configuration

[`scripts/serve.sh`](scripts/serve.sh) is the launcher, with the reason for each setting beside it; its vLLM flags, environment and speculative config are the served ones. The settings:

| Setting | Value | Why |
| --- | --- | --- |
| `--tensor-parallel-size` | 2 | one model copy over both cards, so the KV pool takes the rest of both |
| `--max-model-len` / `--max-num-seqs` | 262,144 / 16 | the agent window and the number of agents served at once |
| `--kv-cache-dtype`, `--attention-config.indexer_kv_dtype` | fp8, fp8 | twice the context in the same memory; the sparse-attention indexer's cache as in Qwen's recipe |
| `--speculative-config` | DFlash2 at `/qwen4-dflash2`, 7 tokens at 1-4 running requests and 4 at 5-16, drafter KV in its own dtype, `draft_lm_head_quantization: nvfp4` (r6 and later) | the drafter proposes, the target verifies every token |
| `--enable-batch-sharded-sampling` | r6 and later | each card samples half of the requests |
| `--enable-prefix-caching`, `--enable-prompt-tokens-details` | on | agents resend their history; clients see `cached_tokens` |
| `--async-scheduling`, `--enable-chunked-prefill` | on | no gap between steps; long prompts prefill in chunks between decode steps |
| `--max-num-batched-tokens`, `--long-prefill-token-threshold` | 8,192, 2,048 | 2,048-token chunks while other requests run, 8,192 when a prompt is alone |
| `--moe-backend` | `humming` | Humming's NVFP4 MoE kernels for the routed experts |
| `--disable-custom-all-reduce`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` | | the tensor-parallel all-reduce over FlashInfer's PCIe IPC kernel: the cards have no NVLink |
| `--reasoning-parser`, `--tool-call-parser` | `qwen4`, `qwen4` with `--enable-auto-tool-choice` | reasoning in `reasoning_content`, structured tool calls |
| `--limit-mm-per-prompt` | 16 images | agents resend every screenshot in their history |
| `VLLM_USE_RUST_FRONTEND=1` | | Qwen's recipe setting |
| `VLLM_ENGINE_READY_TIMEOUT_S=1800` | | the first boot of a new image compiles past the default 600 s |

The launcher passes `--speculative-config` twice, as the served launcher does: first Qwen's MTP setting from the starter recipe, then the DFlash2 one. vLLM keeps the last value and logs "Found duplicate keys --speculative-config" ([boot log](bench/results/20261206T084745Z-qwen4-r4-profile-boot/boot.log)). The image's environment turns on the overlay switches (`FLAN_DFLASH_WINDOW_SPLITS=1-2:16,3-8:8`, `FLAN_CAND_SAMPLE=1`, `FLAN_DFLASH_QROWS=1`); [docs/CONFIGURATION.md](docs/CONFIGURATION.md) lists every switch. With serve-kit, `serve-kit preflight --launcher scripts/serve.sh --profile scripts/profile.json --strict` checks the launcher against the profile before a boot.

## Hardware

Two RTX 5090s (32,607 MiB each, stock power limits of 575 W and 600 W, as the receipts record them) on PCIe 5 x8/x8, a Ryzen 7 9800X3D and 64 GB of DDR5 (61,824 MiB visible to the OS). GPU power draw was not measured.

## Method, caveats and repository map

**Method.** Every number in `## Numbers` comes from the served image's serve-kit qualify receipt and gate report, both taken on one boot on 2026-12-06: `serve-kit gate --replay --strict` first (85 pass, 0 fail, 0 warn), then `serve-kit bench --mode qualify`. serve-kit is the author's serving-qualification harness and is not part of this repository; its outputs are archived raw under [`bench/results/`](bench/results), with the probes that produced the other files and a description of every directory in [bench/README.md](bench/README.md). The image build is reproducible from [`docker/`](docker/README.md): the overlay files are the bytes the measured images were built from, and `python3 scripts/check-overlay.py` repeats the build's checks without Docker.

**Caveats.**

- **Greedy output is not batch-invariant.** vLLM's Gated DeltaNet attention has no batch-invariant mode (`VLLM_BATCH_INVARIANT=1` refuses to boot: "batch_invariant mode is not supported for GDN_ATTN"), so identical greedy requests fork at near-tie tokens with the batch shape. serve-kit's determinism check reports a WARN on every receipt here: two identical greedy requests differed ([`qualify.txt`](bench/results/20261206T171703Z-qwen4-r7/qualify.txt)); the profile's advisory recorded in the same receipt notes that two boots of one Qwen4 recipe diverged on 5 of 6 identity prompts at tokens 12 to 99. A greedy answer can therefore change form between runs, for example `**Canberra**` against `Canberra` (`known-answer-candv.jsonl` in [`qwen4-cand-sample`](bench/results/20261206T1613Z-qwen4-cand-sample)).
- **Speculative decoding is lossless.** The target model verifies every drafted token, so the output follows the target's distribution; the drafter changes speed only. The r6 drafter reads an nvfp4 copy of the lm_head for its candidates, which changes which tokens it proposes and how many are accepted, not what the target accepts.
- **Sampling fast path.** Candidate-exchange sampling (r7) gives the same tokens as the batch-sharded sampler for greedy and top-k rows, bit for bit. Top-p rows apply the image's top-p filter with its fp32 `_tier` formula; on rare rows where the image's filter goes to its fp64 path, the fast path can pick a different cut. In the two-card microbenchmark ([`qwen4-cand-sample`](bench/results/20261206T1613Z-qwen4-cand-sample), 2026-12-06) 102 greedy, 108 top-k, 236 top-p and 112 such fp64-path requests gave 0 mismatches, and 4 × 100,096 seeded draws were equal. On a verify boot of the r7 image (2026-12-06), both sampling paths ran on every eligible step: 847 greedy and 6,712 top-p request-steps (382 + 465 and 3,569 + 3,143 on the two cards), 0 mismatches ([`serverlog-verify.txt`](bench/results/20261206T171703Z-qwen4-r7/serverlog-verify.txt)). `FLAN_CAND_SAMPLE_TOPP=0` routes steps with top-p rows to the batch-sharded sampler. Steps with logprobs, structured output, penalties, logit bias or top-k above 256 always take the batch-sharded sampler.
- **K + 1 draft rows.** The drafter is causal, so its first K drafts do not depend on the rows after them. A check boot that ran both paths on the same inputs found the drafts identical in 99.4 % of cases at 15 running requests and 97.3 % at 16, the differences growing with the draft position, which is the pattern of near-ties from a different GEMM summation order at 80 against 128 rows ([`serverlog-qrc.txt`](bench/results/20261206T1621Z-qwen4-qrows-check/serverlog-qrc.txt)). The target verifies every draft either way.
- **Reasoning history.** Clients must send `reasoning_content` back on every assistant turn ([quick start](#quick-start)).
- **Host RAM.** The pinned n-gram embedding table leaves about 8 GB of the host's 64 GB available ([How the configuration fits](#how-the-configuration-fits)); other large processes on the host can push the vLLM workers into swap or the out-of-memory killer.
- **A long cold prompt slows the streams that decode beside it.** A long prompt prefills in 2,048-token chunks, one chunk per engine step together with the other streams' decode tokens: beside a 61,486-token cold prefill, one decoding stream ran 19.7 steps per second against 192.9 before (gate row `cliff/prefill-contention`, 2026-12-06).
- **Image IDs.** A rebuild from `docker/` gives the same files in the same paths, but not necessarily the same image ID as the measured `sha256:32686201…`, which also covers layer metadata. The Dockerfile's instructions are the measured ones; its comments were rewritten for this repository, so its SHA-256 differs from the one in the bake record.
- **One machine.** All measurements ran on one box on 2026-12-05 and 2026-12-06.

**Repository map.**

| Path | Contents |
| --- | --- |
| [`docker/`](docker/README.md) | Dockerfile (stages r4 to r7), the overlay files and their `SHA256SUMS`, the generators that wrote them |
| [`scripts/`](scripts) | `serve.sh` (launcher), `fetch.sh` and `fetch-dflash2.sh` (downloads at the measured revisions), `host.env.example`, `profile.json` (serve-kit profile), `check-overlay.py`, `check-public-hygiene.sh` |
| [`bench/`](bench/README.md) | the probes and [`results/`](bench/results), the raw measurements behind every number |
| [`docs/`](docs/CONFIGURATION.md) | `CONFIGURATION.md` (switches and rollback images), `img/` (card and charts) |
| [THIRD_PARTY.md](THIRD_PARTY.md) | components, revisions and licences |

## License

Original work in this repository is under the MIT licence ([LICENSE](LICENSE)); third-party components keep their own licences ([THIRD_PARTY.md](THIRD_PARTY.md)).
