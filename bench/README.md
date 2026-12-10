<!-- SPDX-License-Identifier: MIT -->

# Measurements

Every number in this repository's README and docs comes from a file under [`results/`](results), kept as the measuring tools wrote it. Each directory is named `<UTC timestamp>-<name>`; the timestamp is the earliest UTC time recorded in its files (a receipt's `created_utc`, a log line, a boot ID), or the time the files were archived when they record none. All measurements ran from 2026-12-05 to 2026-12-10 (UTC) on one machine: two RTX 5090s (32,607 MiB each, stock 575 W and 600 W limits) on PCIe 5 x8/x8, a Ryzen 7 9800X3D and 64 GB of DDR5. The exceptions are the BF16 references (the KL records and the BF16 known-answer margins), which ran on another machine as described with them, and the FP8 quantizer check, which ran on a workstation CPU.

Most files come from serve-kit, the author's serving-qualification harness, which is not part of this repository: `bench --mode qualify` (`qualify.json`/`.txt`), `gate --replay --strict` (`gate-*.json`/`.txt`), `measure` (one block of a paired speed screen, `<arm>-b0.txt`/`-b1.txt`), `verdict` (`verdict-*.md`/`.json`), `identity record` and `identity compare` (`identity*.json`/`.txt`), `kl record` and `kl score` (teacher-forced logprob records `kl-*.json.gz` and their comparisons `kl-*-vs-*.json`/`.txt`). Their files name the harness's own paths and the measurement host's name as recorded. From r11 the receipts come from its successor, sonde-llm 0.1.0, with the same commands; the second r11 run (`20261207T143908Z-qwen4-r11-q3`) used its commit `00c251d`, which changed the floor prompts and the prefill ramp (below). The rest come from the nine probes in this directory and from microbenchmarks, described below, except `convert-report.json`, the report of `tools/quant_nvfp4_experts.py` on the r14 checkpoint, and the files of the FP8 quantizer check ([release r15](#fp8-experts-against-the-mixed-checkpoint)). From r13, the gate runs at sonde-llm commit `b97f9fd`, whose vision checks send a history of 33 distinct screenshots (one more than its default `min_images` of 32) and time the ingestion of 16 screenshots cold and warm (`live/image-ingest`): 86 checks, one more than the r12 gate's 85. From r14, it runs at commit `0eb5501`, whose image-ingest check allows 512 completion tokens instead of 64 ([below](#reasoning-length-on-the-image-ingest-question)). r16's receipts come from commit `3c45ab4`; r17's gate and qualify from commit `0d9688c`, whose gate adds `live/prefix-append` (a turn appended to a cached prefix must reach its first token in under 0.7 times the cold time): 87 checks. The sparse-q screens ran at commit `cab5017` ([below](#sampled-drafts-against-argmax-drafts)). A `<receipt stem>.release.json` beside a qualify receipt (schema `sonde-llm/release-note/v1`) gives the release label and one-line description that the README's progression table shows for it; it is presentation, written after the measurement, and does not change the receipt.

## What qualify measures

- **Floor** (`floor@c1`, `@c4`, `@c8`, `@c16`): Spec-Bench-style questions, one category after another, each behind a fresh filler prefix (about 2,100 prompt tokens, nothing cached), streamed at temperature 0; every request decodes 1,024 tokens (`min_tokens` forces the full length), so each new request pays its own prefill while the other streams decode. `floor-long@c16` replaces one of the sixteen streams with a stream resuming a long cached prompt, the load an agent with a long session adds. From the second r11 run (sonde-llm `00c251d`), the floor cells draw only the writing and reasoning categories of the built-in set, 16 prompts, where earlier runs also drew coding and extraction prompts; the drafter lands fewer tokens per step on that text, so floor rates from that run on are not comparable with earlier ones.
- **Ceiling** (`ceiling@c1`, `@c16`): steady decode of 2,048 tokens on cached code prompts, one distinct prompt of about 65,000 tokens per stream.
- **Prefill**: up to r10, one cold prompt of about 65,700 tokens, prompt tokens divided by time to first token, three requests. From r11 (the harness's current version), a chained ramp: one prompt grown from about 4K to about 256K tokens in doubling steps, each step a byte-identical prefix of the next, so each step prefills only the tokens appended to the cached prefix; the rate is the appended tokens (prompt tokens minus `cached_tokens`) over the time to first token, one request per step. From the second r11 run, the prompt asks for a prose analysis of the text below it and each step's request decodes 256 tokens, recording that stream's decode rate, median step and tokens per step at that depth.
- **Per-stream decode** is the median over streams of `(n - 1) / (t_last - t_first)`. **Aggregate decode** is the sum of the streams' rates while all of them decode together, measured, never the per-stream rate times the stream count. Time to first token (p50 and p99), engine step time and tokens per step are reported apart.
- The determinism check sends identical greedy requests and compares their token IDs. Gated DeltaNet has no batch-invariant mode in this vLLM, so the check is advisory for this model (see the README's caveats); serve-kit prints it as a WARN.

### Qualify runs of r7 and r8

Qualify cells move from run to run: tokens per step follow the greedy text, which forks at near-ties with the batch shape and the boot, and `ceiling@c16` also depends on whether a request is preempted (below). The r8 qualify boot ran qualify three times; the README quotes the third (`qualify-final`), the first with a passing gate attached (`gate-r8-rerun`, 85/0/0; the first two carry `gate-r8`'s WARN, so serve-kit marks them unpublishable). An r7 repeat on its own boot followed the same evening. Per-stream p50 / aggregate decode (tok/s), then the median engine step (ms):

| Run (UTC) | Image | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 | Prefill (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [17:27](results/20261206T171703Z-qwen4-r7/qualify.txt) | r7 | 636 / 616 | 435 / 1,685 | 287 / 2,320 | 211 / 3,249 | 207 / 3,182 | 844 | 287 / 4,676 | 23,444 |
| [20:15](results/20261206T191555Z-qwen4-r8/qualify.txt) | r8 | 530 / 583 | 388 / 1,599 | 308 / 2,419 | 217 / 3,341 | 217 / 3,301 | 737 | 220 / 3,533 | 23,512 |
| [20:19](results/20261206T191555Z-qwen4-r8/qualify-rerun.txt) | r8 | 573 / 605 | 384 / 1,565 | 299 / 2,404 | 204 / 3,297 | 212 / 3,361 | 880 | 293 / 4,728 | 23,377 |
| [20:23](results/20261206T191555Z-qwen4-r8/qualify-final.txt) | r8 | 563 / 597 | 402 / 1,616 | 312 / 2,463 | 224 / 3,380 | 219 / 3,363 | 839 | 190 / 3,244 | 23,472 |
| [20:30](results/20261206T191555Z-qwen4-r8/qualify-r7-repeat.txt) | r7 | 619 / 662 | 390 / 1,630 | 306 / 2,375 | 209 / 3,170 | 208 / 3,131 | 821 | 189 / 3,129 | 23,484 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r7 17:27 | 5.21 | 7.57 | 8.54 | 12.16 | 12.29 | 5.37 | 11.89 |
| r8 20:15 | 5.22 | 7.53 | 8.37 | 11.61 | 11.77 | 5.34 | 11.45 |
| r8 20:19 | 5.23 | 7.52 | 8.36 | 11.50 | 11.75 | 5.36 | 11.45 |
| r8 20:23 | 5.23 | 7.55 | 8.35 | 11.55 | 11.80 | 5.37 | 11.56 |
| r7 20:30 | 5.26 | 7.56 | 8.58 | 12.14 | 12.26 | 5.41 | 12.12 |

`ceiling@c16` reads about 4,700 tok/s summed in one run per image and 3,100 to 3,500 in the other three, with its tokens per step (3.38 to 3.46) and step time steady: the low runs lose time outside decode steps, which the next section traces to preemption. The step times are the steadier signal. At 16 streams r8's steps take 11.45 to 11.61 ms in every run and r7's 11.89 to 12.16; at 8 streams 8.35 to 8.37 against 8.54 to 8.58; at 1 and 4 streams, where replay is off, they are within 0.05 ms of each other.

### Cached code at 16 streams and the KV pool

A later boot of the served r8 image (20261206T215653Z) ran qualify four times back to back while the engine's Prometheus counters were read every 0.5 s (`metrics.txt.gz`: KV use, running and waiting requests, preemptions, prefix-cache queries and hits, token counters; `serve.log.gz`: the server log; `runs.tsv`: each run's start and end). [`ceiling_diag_summary.py`](ceiling_diag_summary.py) reduces them to [`summary.txt`](results/20261206T215653Z-qwen4-ceiling-diag/summary.txt).

| Run | ceiling@c16 per-stream / summed (tok/s) | Step (ms) | Tokens per step | Preemptions in the run | Peak KV use |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1](results/20261206T215653Z-qwen4-ceiling-diag/qualify-1.txt) | 253 / 3,978 | 11.45 | 3.47 | 1 | 98.9 % |
| [2](results/20261206T215653Z-qwen4-ceiling-diag/qualify-2.txt) | 312 / 5,010 | 11.48 | 3.63 | 0 | 99.7 % |
| [3](results/20261206T215653Z-qwen4-ceiling-diag/qualify-3.txt) | 301 / 4,855 | 11.34 | 3.48 | 0 | 98.8 % |
| [4](results/20261206T215653Z-qwen4-ceiling-diag/qualify-4.txt) | 215 / 3,525 | 11.44 | 3.43 | 1 | 99.7 % |

The 16 distinct ~66K-token prompts plus 2,048 output tokens each fill the pool to 98.8-99.7 %. In two runs one request was preempted: it waits, is recomputed after the others finish, and its stream's rate and the summed rate fall; in the other two nothing was preempted. Step time and tokens per step do not separate the two groups.

Why 16 requests of about 68K tokens fill a pool that vLLM reports as 1,730,150 tokens: KV use by number of running requests (samples with none waiting) gives about 40 of the pool's 1,089 blocks per running request at any length (41 blocks for one ~3K-token request, 641 for 16 short ones), and about one block per 2,240 tokens of context on top. vLLM's hybrid cache manager keeps, per Gated DeltaNet layer group and request under prefix caching, 2 + one per speculative token + 1 checkpoint state blocks; with 7 speculative tokens that is most of the 40. At 16 running requests about 449 blocks, about 1.0M tokens, remain for context.

### Release r9: NVFP4 KV

Release r9 is the r8 image with `--kv-cache-dtype nvfp4`: the 10 sparse-attention (QSA) layers keep their KV in NVFP4 instead of fp8, the indexer cache stays fp8 and the DFlash2 drafter's KV stays in its own dtype. Its qualify boot (`20261206T223157Z-qwen4-kvn4`, boot log `boot-r8n4.log`) ran the strict gate (PASS 85/0/0), the prefill probe, qualify (the README's receipt, `qualify.json`), an identity record, the KL score and decode agreement, then a second qualify (`qualify-2`) while the engine's counters were read every 0.5 s. Two fp8 boots of the same image ran beside it: one before (`boot-fp8.log`: the KL reference record and the decode-agreement control) and one after (`boot-fp8b.log`: the KL floor). Its launcher is this repository's [`scripts/serve.sh`](../scripts/serve.sh) without `HUMMING_CACHE_DIR`, which keeps the compiled MoE kernels between boots.

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 | Prefill (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [22:40](results/20261206T223157Z-qwen4-kvn4/qualify.txt) | 635 / 655 | 377 / 1,613 | 302 / 2,461 | 224 / 3,422 | 206 / 3,296 | 825 | 300 / 4,763 | 23,224 |
| [22:43](results/20261206T223157Z-qwen4-kvn4/qualify-2.txt) | 748 / 708 | 412 / 1,660 | 312 / 2,450 | 213 / 3,384 | 236 / 3,461 | 841 | 322 / 5,085 | 23,223 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r9 22:40 | 5.27 | 7.49 | 8.34 | 11.48 | 11.63 | 5.41 | 11.25 |
| r9 22:43 | 5.30 | 7.52 | 8.39 | 11.45 | 11.70 | 5.43 | 11.27 |

Per-stream p50 / aggregate decode (tok/s), then the median engine step. The second run has no gate attached, so serve-kit marks it unpublishable; the README quotes the first and gives the second's range.

**KV pool and context.** The boot log reports `GPU KV cache size: 2,611,521 tokens` (9.96 times the 262,144-token window) and `Extended KV cache to 1843 blocks (12.30 GiB)` per card; fp8 KV gave 1,730,150 tokens in 1,089 blocks. [`summary.txt`](results/20261206T223157Z-qwen4-kvn4/summary.txt) is `ceiling_diag_summary.py --blocks 1843` over the second run's counters (`metrics.txt.gz`, `runs.tsv`). With none waiting, one running request holds 59 blocks and sixteen short ones 920, about 57 per request at any length, and context takes about one block per 2,240 tokens on top. At 16 running requests about 923 blocks remain for context, about 2.07M tokens (about 129K per request), against about 449 blocks (1.0M tokens) with fp8 KV. `ceiling@c16` (16 prompts of about 65K tokens plus 2,048 output each) peaked at 74.7 % KV use (1,377 blocks) with no preemption. The two served boots of r9 (`20261207T004752Z-qwen4-r9`) report 2,618,606 tokens (1,848 blocks) and 2,620,023 tokens (1,849 blocks).

**KL against fp8 KV.** `kl record` scores serve-kit's frozen corpus of eight prompts (code, math, structured output and tool syntax, prose; 1,718 positions) with teacher-forced prompt logprobs, keeping the top 20 next tokens per position; `kl score` records another server the same way and compares the two per position: mean and p95 forward KL over each position's top 20 (the rest of the distribution as one bucket) and top-1 agreement. The reference (`kl-ref-fp8.json.gz`) comes from the first fp8 boot. `kl compare` of the records reproduces both comparisons.

| Comparison | Files | Mean KL (nats) | p95 | Top-1 (%) | code / math / structured / prose mean KL |
| --- | --- | ---: | ---: | ---: | --- |
| r9 (NVFP4 KV) against the fp8 reference | `kl-r8n4.json.gz`, [`kl-r8n4-vs-fp8.txt`](results/20261206T223157Z-qwen4-kvn4/kl-r8n4-vs-fp8.txt) | 0.0116 | 0.0510 | 96.80 | 0.0051 / 0.0100 / 0.0097 / 0.0280 |
| second fp8 boot against the same reference (the floor) | `kl-fp8b.json.gz`, [`kl-fp8b-vs-fp8.txt`](results/20261206T223157Z-qwen4-kvn4/kl-fp8b-vs-fp8.txt) | 0.0076 | 0.0356 | 97.56 | 0.0027 / 0.0067 / 0.0064 / 0.0192 |

NVFP4 KV adds 0.0040 nats of mean KL and costs 0.76 points of top-1 agreement over the boot-to-boot floor, most on prose.

### Release r10

Release r10 is the r10 image (stage r10 of [`docker/Dockerfile`](../docker/Dockerfile): the r8 image plus split-K tables at every verify width from 24 to 80 rows, skinny-GEMM plans for the DFlash2 drafter at 8 and 16 rows, and one fixed all-reduce tactic table) started with NVFP4 KV, as r9. Its qualify boot (`20261207T041141Z-qwen4-r10`, boot log `boot-qualify.log.gz` from 04:11:50 UTC) ran the launcher of this repository with the r10 image: the strict gate (`gate-r10`, PASS 85/0/0), the prefill probe, qualify with the gate attached (the README's receipt, `qualify.json`, created 04:17:19 UTC), an identity record, the known-answer, count and decode-agreement probes, and a count of the Triton kernels compiled during inference after those probes (`jit-after-probes.txt`).

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 | Prefill (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [04:17](results/20261207T041141Z-qwen4-r10/qualify.txt) | 673 / 690 | 403 / 1,635 | 308 / 2,418 | 214 / 3,415 | 226 / 3,490 | 874 | 310 / 4,999 | 23,259 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r10 2026-12-07 04:17 | 5.13 | 7.51 | 8.28 | 11.36 | 11.69 | 5.29 | 11.25 |
| r9 2026-12-06 22:40 | 5.27 | 7.49 | 8.34 | 11.48 | 11.63 | 5.41 | 11.25 |

Per-stream p50 / aggregate decode (tok/s), then the median engine step. The two runs are on different boots; qualify cells move between boots (above), and no paired screen of the r10 image against r9 is archived here. The paired evidence for r10's changes is the two three-pair screens below (`midw` and `sdr` against r9).

**Boot.** The boot log reports `GPU KV cache size: 2,620,023 tokens` (9.99 times the 262,144-token window) and `Extended KV cache to 1849 blocks (12.34 GiB)` per card, the pool of r9's second served boot. [`boot-grep.txt`](results/20261207T041141Z-qwen4-r10/boot-grep.txt) counts the lines that show r10's changes at boot: both ranks log the pinned tactic table (`PCIe IPC all-reduce tactics from /usr/local/share/flan-qwen4/pcie-ar-r9.json`, after the overlay's marker) and a skinny plan hit for each of the four drafter shapes; the log also lists the split-K plans per shape with their row counts (`midm split-K plan`, `midm Triton split-K plan`). r10 changes no code of the KV cache, so the blocks per running request and the context at 16 running requests measured on r9 (above) describe it.

**Probes.** Known answers 71/72 (`--n 12 --concurrency 1,4`), the miss a bold `**Canberra**` at one stream; counting 12/12 streams to 2,500 and 16/16 with churn; decode agreement 94.03 and 94.17 % with logprob gaps 0.0993 and 0.0976 (r9 on its qualify boot: 94.18 and 94.24 %, 0.0955 and 0.0974). Qualify's determinism check reads WARN, the advisory of every Qwen4 boot here.

### Release r11

Release r11 is the r11 image (stage r11 of [`docker/Dockerfile`](../docker/Dockerfile): the r10 image plus one speculative Gated DeltaNet state block per request and the conv update's channel tile by batch size) started with NVFP4 KV, as r9 and r10. Its qualify boot (`20261207T101115Z-qwen4-r11`, boot log `boot-qualify.log.gz` from 10:11:25 UTC) ran the launcher of this repository with the r11 image: the strict gate (`gate-r11`, PASS 85/0/0), the prefill probe, qualify with the gate attached (the README's receipt, `qualify.json`, created 10:16:55 UTC), an identity record, the known-answer, count, decode-agreement and two-turn probes, and a count of the Triton kernels compiled during inference after those probes (`jit-after-probes.txt`).

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [10:16](results/20261207T101115Z-qwen4-r11/qualify.txt) | 608 / 670 | 373 / 1,536 | 302 / 2,419 | 227 / 3,414 | 229 / 3,424 | 829 | 298 / 4,786 |
| [14:42](results/20261207T143908Z-qwen4-r11-q3/qualify.txt) (writing and reasoning floor) | 481 / 501 | 325 / 1,325 | 260 / 2,116 | 179 / 2,917 | 187 / 3,007 | 830 | 289 / 4,637 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r11 2026-12-07 14:42 | 5.23 | 7.25 | 8.15 | 11.00 | 11.30 | 5.41 | 11.33 |
| r11 2026-12-07 10:16 | 5.27 | 7.38 | 8.40 | 11.53 | 11.64 | 5.40 | 11.34 |
| r10 2026-12-07 04:17 | 5.13 | 7.51 | 8.28 | 11.36 | 11.69 | 5.29 | 11.25 |

| Tokens per step | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r11 2026-12-07 14:42 | 2.62 | 2.61 | 2.50 | 2.40 | 2.59 | 4.47 | 3.34 |
| r11 2026-12-07 10:16 | 3.52 | 3.13 | 2.98 | 3.04 | 3.09 | 4.47 | 3.38 |

Per-stream p50 / aggregate decode (tok/s), then the median engine step and the mean output tokens per step. The 10:16 and r10 runs are on different boots, and the per-stream rates of the floor cells at one and four streams read 7 to 10 % below r10's, inside the range those cells move between boots of one configuration (above). The 14:42 run, on a second boot of r11, draws its floor prompts from the writing and reasoning categories only ([above](#what-qualify-measures)): its floor cells land 2.40 to 2.62 tokens per step against 2.98 to 3.52 at 10:16, at median steps 0.03 to 0.53 ms shorter, and its floor rates are not comparable with the other rows; its cached code cells run the same workload as the others. The paired evidence for r11's changes is the two three-pair screens against r10 (`gs` against `r10g`, `cvb` against `r10v`).

| Prefill step | Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefill@4k` | 4,149 | 0 | 4,149 | 0.18 | 23,155 |
| `prefill@8k` | 8,260 | 2,240 | 6,020 | 0.26 | 23,206 |
| `prefill@16k` | 16,458 | 6,720 | 9,738 | 0.43 | 22,609 |
| `prefill@32k` | 32,843 | 15,680 | 17,163 | 0.75 | 22,911 |
| `prefill@64k` | 65,636 | 31,360 | 34,276 | 1.50 | 22,924 |
| `prefill@128k` | 131,307 | 64,960 | 66,347 | 2.95 | 22,490 |
| `prefill@250k` | 256,087 | 129,920 | 126,167 | 5.95 | 21,192 |

The ramp of r11's 10:16 qualify ([definition](#what-qualify-measures)); earlier receipts have the single 65K cold cell instead, so the two are not compared here. The 14:42 run's ramp, whose steps also decode 256 tokens of prose:

| Prefill step | Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill@4k` | 4,155 | 0 | 4,155 | 0.19 | 22,178 | 600.2 | 5.06 | 3.05 |
| `prefill@8k` | 8,258 | 2,240 | 6,018 | 0.26 | 23,250 | 533.8 | 5.20 | 2.78 |
| `prefill@16k` | 16,458 | 6,720 | 9,738 | 0.42 | 23,148 | 557.4 | 5.25 | 2.91 |
| `prefill@32k` | 32,919 | 15,680 | 17,239 | 0.75 | 22,960 | 616.4 | 5.24 | 3.20 |
| `prefill@64k` | 65,872 | 31,360 | 34,512 | 1.50 | 23,010 | 536.5 | 5.24 | 2.81 |
| `prefill@128k` | 131,681 | 64,960 | 66,721 | 2.97 | 22,458 | 573.5 | 5.36 | 3.05 |
| `prefill@250k` | 256,968 | 129,920 | 127,048 | 6.00 | 21,182 | 523.8 | 5.39 | 2.78 |

The appended prefill reads 21,182 to 23,250 tok/s, as on the 10:16 run (21,192 to 23,206), and the decode step stays between 5.06 and 5.39 ms from 4K to 256K tokens; the decode rate follows tokens per step.

**Boot.** The boot log reports `Extended KV cache to 1849 blocks (12.34 GiB)` per card, as r10's, and `GPU KV cache size: 3,253,048 tokens` (12.41 times the 262,144-token window) against r10's 2,620,023: the blocks are the same, and each running request reserves one speculative Gated DeltaNet state block per layer group instead of seven. [`boot-grep.txt`](results/20261207T101115Z-qwen4-r11/boot-grep.txt) counts the lines that show r11's and r10's changes at boot: `FLAN_GDN_SLOTS=1: one speculative GDN state block, spec rows lazy`, the pinned all-reduce table on both ranks and a skinny plan hit for each of the four drafter shapes. The blocks per running request and the context that fits at 16 running requests were measured on r9 and were not measured again on r11. The second qualify boot (`boot-r11q3.log.gz`, from 14:39:08 UTC) reports the same `1849 blocks (12.34 GiB)` per card and `GPU KV cache size: 3,253,048 tokens`, with `12.94 GiB` of weights and `0.76 GiB` of CUDA graphs per card as the first; its gate (`gate-r11q3`) passed 85/0/0.

**Probes.** Known answers 70/72 (`--n 12 --concurrency 1,4`), the two misses a bold `**Canberra**`, once at one stream and once at four; counting 12/12 streams to 2,500 and 16/16 with churn; decode agreement 93.77 and 94.14 % with logprob gaps 0.1031 and 0.1029, p99 1.577 and 1.503 (r10 on its qualify boot: 94.03 and 94.17 %, 0.0993 and 0.0976, p99 1.433 and 1.381). The two-turn probe at 16 streams found turn 2's tokens equal with and without turn 1 in the cache in 16 of 16 streams (largest top-1 logprob difference 0.146), but it read only the prompt's blocks from the cache (42,560 tokens where its check wants 136,640): a decode-written state checkpoint is read only when turn 2 extends at least 2,047 tokens past it, so that run reports `PASS=False` on its hit check. The padded runs in [`qwen4-decode-state`](#directories) read every decode-written checkpoint. Qualify's determinism check reads WARN, the advisory of every Qwen4 boot here.

**Screens against r10** (3 pairs each, default profile; step time, positive when the candidate's steps are shorter):

| Shape | `gs` against `r10g` | `cvb` against `r10v` |
| --- | ---: | ---: |
| code, 1 stream | -0.76 % | +0.37 % |
| prose, 1 stream | -1.15 % | +0.10 % |
| code, 4 streams at 32K | +2.13 % | +0.31 % |
| code, 8 streams at 32K | +0.03 % | +0.12 % |
| prose, 8 streams | +0.49 % | -0.03 % |
| code, 16 streams at 32K | +0.21 % | +0.24 % |
| prose, 16 streams | -0.04 % | +0.05 % |

[`verdict-gs-vs-r10g`](results/20261206T085640Z-qwen4-screens/verdict-gs-vs-r10g.md) reads `flat` for prose at 16 streams and `undecided` elsewhere; [`verdict-cvb-vs-r10v`](results/20261206T085640Z-qwen4-screens/verdict-cvb-vs-r10v.md) reads `undecided` on all seven shapes. The prefill probe read 23,386 against 23,394 tok/s alone and 19,615 against 19,593 beside four streams (`gs`, `r10g`), and 23,189 against 23,298 and 19,673 against 19,265 (`cvb`, `r10v`).

### Release r12

Release r12 is the r12 image (stage r12 of [`docker/Dockerfile`](../docker/Dockerfile): the r11 image plus the Humming MoE w13 GEMM without stream-K) started with NVFP4 KV on the unchanged checkpoint, as r11. Its qualify boot (`20261207T190025Z-qwen4-r12`, boot log `boot-qualify.log.gz` from 18:57:09 UTC; the starter's name on the measurement host was `r12b`, so the files carry that label) ran the launcher of this repository with the r12 image, measured with sonde-llm at commit `dbebb18` (the writing and reasoning floor of the 14:42 r11 run; its later commits change only the charts): the strict gate (`gate-r12b`, PASS 85/0/0), the prefill probe, qualify with the gate attached (the README's receipt, `qualify.json`, created 19:00:25 UTC), an identity record, and the known-answer, counting, two-turn and decode-agreement probes.

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [19:00](results/20261207T190025Z-qwen4-r12/qualify.txt) | 496 / 502 | 336 / 1,329 | 263 / 2,088 | 179 / 2,918 | 190 / 2,946 | 801 | 298 / 4,825 |
| r11 [14:42](results/20261207T143908Z-qwen4-r11-q3/qualify.txt) | 481 / 501 | 325 / 1,325 | 260 / 2,116 | 179 / 2,917 | 187 / 3,007 | 830 | 289 / 4,637 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r12 2026-12-07 19:00 | 5.18 | 7.21 | 8.05 | 11.07 | 11.35 | 5.35 | 11.34 |
| r11 2026-12-07 14:42 | 5.23 | 7.25 | 8.15 | 11.00 | 11.30 | 5.41 | 11.33 |

| Tokens per step | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r12 2026-12-07 19:00 | 2.59 | 2.60 | 2.41 | 2.43 | 2.57 | 4.27 | 3.44 |
| r11 2026-12-07 14:42 | 2.62 | 2.61 | 2.50 | 2.40 | 2.59 | 4.47 | 3.34 |

Per-stream p50 / aggregate decode (tok/s), then the median engine step and the mean output tokens per step; both runs draw the floor from the writing and reasoning categories, on different boots. The step times differ by -1.2 to +0.6 % and the tokens per step move with the greedy text, inside the range these cells move between boots of one configuration (above).

| Prefill step | Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill@4k` | 4,142 | 0 | 4,142 | 0.18 | 23,213 | 532.7 | 5.20 | 2.75 |
| `prefill@8k` | 8,256 | 2,240 | 6,016 | 0.26 | 23,186 | 478.1 | 5.16 | 2.46 |
| `prefill@16k` | 16,432 | 6,720 | 9,712 | 0.42 | 23,105 | 591.4 | 5.19 | 3.05 |
| `prefill@32k` | 32,752 | 15,680 | 17,072 | 0.74 | 22,942 | 557.1 | 5.20 | 2.88 |
| `prefill@64k` | 65,416 | 31,360 | 34,056 | 1.49 | 22,864 | 539.0 | 5.21 | 2.78 |
| `prefill@128k` | 130,695 | 64,960 | 65,735 | 2.93 | 22,416 | 546.2 | 5.23 | 2.84 |
| `prefill@250k` | 255,195 | 129,920 | 125,275 | 5.93 | 21,139 | 584.5 | 5.30 | 3.08 |

The appended prefill reads 21,139 to 23,213 tok/s (r11 at 14:42: 21,182 to 23,250), and the decode step stays between 5.16 and 5.30 ms from 4K to 256K tokens.

**Boot.** The boot log reports `Extended KV cache to 1849 blocks (12.34 GiB)` per card and `GPU KV cache size: 3,253,048 tokens` (12.41 times the 262,144-token window), r11's pool. [`boot-grep.txt`](results/20261207T190025Z-qwen4-r12/boot-grep.txt) counts the lines that show r12's and the earlier stages' changes at boot: `humming-nosk: MoE w13 without stream-K` (after the overlay's marker), `FLAN_GDN_SLOTS=1`, the pinned all-reduce table on both ranks and a skinny plan hit for each of the four drafter shapes.

**Probes.** Known answers 61/72 (`--n 12 --concurrency 1,4`): every miss a bold `**Canberra**` (none at one stream, 11 of 12 at four streams), the near-tie r10 and r11 also show (r11 at 10:16: 70/72, both misses the bold answer); counting 12/12 streams to 2,500 and 16/16 with churn; decode agreement 94.21 and 94.70 % with logprob gaps 0.0927 and 0.0875, p99 1.373 and 1.277 (r11 on its 10:16 qualify boot: 93.77 and 94.14 %, 0.1031 and 0.1029, p99 1.577 and 1.503). The two-turn probe at 16 streams found turn 2's tokens equal with and without turn 1 in the cache in 16 of 16 streams (largest top-1 logprob difference 0.262), with the same prompt-only cache reads as r11's run (`PASS=False` on its hit check, above). Qualify's determinism check reads PASS, two greedy runs giving identical token IDs; every earlier Qwen4 boot here read the WARN advisory.

**Screen against r11** (3 pairs, default profile; step time, positive when the candidate's steps are shorter):

| Shape | `nosk` against `r11s` |
| --- | ---: |
| code, 1 stream | +0.17 % |
| prose, 1 stream | -0.24 % |
| code, 4 streams at 32K | -0.33 % |
| code, 8 streams at 32K | -0.03 % |
| prose, 8 streams | -0.13 % |
| code, 16 streams at 32K | -0.62 % |
| prose, 16 streams | -0.25 % |

[`verdict-nosk-vs-r11s`](results/20261206T085640Z-qwen4-screens/verdict-nosk-vs-r11s.md) reads `undecided` on all seven shapes (outcome `MORE`). The step-time cost of rounding each w13 output once from fp32 is at most 0.62 % on these shapes, which r12 takes for the exactness and the run-to-run determinism.

#### KL against BF16

A boot of r12 through the release's starter (22:43:49 UTC, [`boot-r12b.log`](results/20261207T224349Z-qwen4-r12-kl-bf16/boot-r12b.log): KV pool 3,253,048 tokens) scored against records of `Qwen/Qwen4-35B-A3B` in BF16 (revision `849378c8db0d4537b7c6731738147378729d8920`), served by the same upstream image (`vllm/vllm-openai:qwen4`, `sha256:63a160da…`) at tensor parallel 4 on four sm_80 GPUs, eager, without speculative decoding, the language model only. Two corpora, each scored teacher-forced with the top 20 next tokens per position:

- **Frozen:** serve-kit's eight-prompt corpus (1,718 positions, no chat template), the same corpus as the r9 KL against fp8 KV above. Reference `kl-ref-bf16.json.gz`, candidate `kl-r12b.json.gz`.
- **BF16-sampled:** 32 prompts (8 each of chat, code, tool calling with four tool schemas, and math), each sampled by the BF16 model with thinking on and off at its default sampler (temperature 1.0, top-k 20, top-p 0.95; fixed seed per item, at most 512 tokens): 64 completions, 23,482 tokens (corpus `sha256:2e7e9bfb…`). The candidate is scored on the BF16 model's own completions, with the prompt as context. The corpus and both records (4.4 MB each) are not in this repository; the comparison files carry their summaries.

| Comparison | Files | Mean KL (nats) | p95 | Top-1 (%) | Top-5 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| r12 against BF16, frozen | [`kl-r12b-vs-bf16.txt`](results/20261207T224349Z-qwen4-r12-kl-bf16/kl-r12b-vs-bf16.txt) | 0.0205 | 0.0949 | 95.46 | 89.00 |
| second BF16 boot against BF16, frozen (the floor) | [`kl-bf16b-vs-bf16.txt`](results/20261207T224349Z-qwen4-r12-kl-bf16/kl-bf16b-vs-bf16.txt) | 0.0000 | 0.0000 | 100.00 | 100.00 |
| r12 against BF16, BF16-sampled | [`kl-sampled-r12b-vs-bf16.txt`](results/20261207T224349Z-qwen4-r12-kl-bf16/kl-sampled-r12b-vs-bf16.txt) | 0.0475 | 0.2325 | 94.56 | 87.14 |
| second BF16 boot against BF16, BF16-sampled (the floor) | [`kl-sampled-bf16b-vs-bf16.txt`](results/20261207T224349Z-qwen4-r12-kl-bf16/kl-sampled-bf16b-vs-bf16.txt) | 0.0000 | 0.0000 | 100.00 | 100.00 |

| Category, r12 | Mean KL (nats) | Top-1 (%) |
| --- | ---: | ---: |
| frozen: code / structured / math / prose | 0.0087 / 0.0142 / 0.0214 / 0.0491 | 97.33 / 96.54 / 94.65 / 91.67 |
| sampled, thinking off: tool / math / code / chat | 0.0138 / 0.0105 / 0.0237 / 0.1058 | 99.33 / 98.08 / 96.97 / 89.92 |
| sampled, thinking on: tool / math / code / chat | 0.0203 / 0.0172 / 0.0361 / 0.1028 | 95.79 / 97.20 / 94.68 / 89.78 |

The BF16 reference is deterministic (both repeats bit-identical). The gap combines the recipe's quantization (the NVFP4 routed experts, the FP8 n-gram table, NVFP4 KV on the sparse-attention layers) with kernel and parallelism differences (sm_120 at tensor parallel 2 against sm_80 at 4); this measurement does not separate them. NVFP4 KV on its own, against fp8 KV above, measured 0.0116 nats over a 0.0076 boot-to-boot floor. Chat and prose diverge most, as in that comparison.

### Release r13

Release r13 is the r13 image (stage r13 of [`docker/Dockerfile`](../docker/Dockerfile): the r12 image plus `reasoning_effort` aliases in the Qwen4 renderer) started by this repository's launcher with two settings changed from r12: vLLM's Python frontend (`VLLM_USE_RUST_FRONTEND=0`) and an image cap of 64 (`--limit-mm-per-prompt '{"image":64}'`). The checkpoint, KV format, drafter and kernels are r12's. Its qualify boot (`20261208T010733Z-qwen4-r13`, boot log `boot-qualify.log.gz` from 01:03:31 UTC) ran the launcher of this repository with the r13 image, measured with sonde-llm at commit `b97f9fd` (qualify's floor prompts and prefill ramp are those of the r12 run): the strict gate (`gate-r13`, PASS 86/0/0), the prefill probe, qualify with the gate attached (the README's receipt, `qualify.json`, created 01:07:33 UTC), an identity record, the known-answer, counting, two-turn and decode-agreement probes, and the image probe at the cap (`images-r13.jsonl`). `container-env.txt` records the container's `VLLM_USE_RUST_FRONTEND=0` and `FLAN_QWEN4_EFFORT_ALIASES=1`, and the boot log has no `Launching Rust frontend` line.

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [2026-12-08 01:07](results/20261208T010733Z-qwen4-r13/qualify.txt) | 496 / 508 | 343 / 1,297 | 270 / 2,097 | 186 / 2,975 | 191 / 3,078 | 658 | 297 / 4,701 |
| r12 [2026-12-07 19:00](results/20261207T190025Z-qwen4-r12/qualify.txt) | 496 / 502 | 336 / 1,329 | 263 / 2,088 | 179 / 2,918 | 190 / 2,946 | 801 | 298 / 4,825 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r13 2026-12-08 01:07 | 5.17 | 7.17 | 8.05 | 11.00 | 11.23 | 5.30 | 11.40 |
| r12 2026-12-07 19:00 | 5.18 | 7.21 | 8.05 | 11.07 | 11.35 | 5.35 | 11.34 |

| Tokens per step | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r13 2026-12-08 01:07 | 2.62 | 2.56 | 2.44 | 2.45 | 2.62 | 3.48 | 3.38 |
| r12 2026-12-07 19:00 | 2.59 | 2.60 | 2.41 | 2.43 | 2.57 | 4.27 | 3.44 |

| TTFT p50 / p99 (s) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r13 2026-12-08 01:07 | 0.10 / 0.10 | 0.13 / 0.39 | 0.13 / 0.74 | 0.23 / 1.45 | 0.24 / 1.47 | 0.07 / 0.07 | 0.69 / 0.85 |
| r12 2026-12-07 19:00 | 0.10 / 0.10 | 0.12 / 0.38 | 0.13 / 0.73 | 0.14 / 1.42 | 0.14 / 1.43 | 0.07 / 0.07 | 0.56 / 0.71 |

Per-stream p50 / aggregate decode (tok/s), the median engine step, the mean output tokens per step and the time to first token; both runs draw the floor from the writing and reasoning categories, on different boots. The step times differ by -1.1 to +0.5 %. `ceiling@c1` is one request: its rate follows that request's tokens per step (3.48 against 4.27), at a step of 5.30 against 5.35 ms. The median time to first token at 16 fresh streams reads 0.23 s against 0.14 s, one run of each; the paired frontend screen below measures time to first token at 4 to 16 streams with 32K context, not this cell.

| Prefill step | Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill@4k` | 4,145 | 0 | 4,145 | 0.18 | 22,908 | 442.0 | 5.19 | 2.29 |
| `prefill@8k` | 8,237 | 2,240 | 5,997 | 0.26 | 22,811 | 523.3 | 5.19 | 2.69 |
| `prefill@16k` | 16,437 | 6,720 | 9,717 | 0.43 | 22,580 | 579.2 | 5.16 | 2.98 |
| `prefill@32k` | 32,752 | 15,680 | 17,072 | 0.76 | 22,496 | 480.9 | 5.21 | 2.48 |
| `prefill@64k` | 65,435 | 31,360 | 34,075 | 1.51 | 22,555 | 440.0 | 5.19 | 2.29 |
| `prefill@128k` | 130,831 | 64,960 | 65,871 | 3.00 | 21,954 | 596.6 | 5.23 | 3.05 |
| `prefill@250k` | 255,657 | 129,920 | 125,737 | 6.05 | 20,777 | 590.9 | 5.31 | 3.12 |

The appended prefill reads 20,777 to 22,908 tok/s (r12 at 19:00: 21,139 to 23,213), and the decode step stays between 5.16 and 5.31 ms from 4K to 256K tokens. The prefill probe read 22,793 tok/s median alone and 19,440 beside four streams (r12: 22,882 and 19,515).

**Boot.** The boot log reports `Extended KV cache to 1848 blocks (12.34 GiB)` per card and `GPU KV cache size: 3,251,289 tokens` (12.40 times the 262,144-token window): one block per card and 1,759 tokens below r12's qualify boot. Boots of the r12 image in the image-cap run logged 3,253,048, 3,251,289 and 3,253,048 tokens ([`20261207T223234Z-qwen4-imgcap`](results/20261207T223234Z-qwen4-imgcap), `boot-grep-*.txt`), whatever their cap or frontend: the one-block difference occurs between boots of one configuration. [`boot-grep.txt`](results/20261208T010733Z-qwen4-r13/boot-grep.txt) counts the lines that show the earlier stages' changes at boot, as for r12; the r13 renderer logs no line.

**Identity and probes.** The identity record's six greedy token-ID digests equal those of the r12 qualify boot ([`identity.txt`](results/20261208T010733Z-qwen4-r13/identity.txt) against [r12's](results/20261207T190025Z-qwen4-r12/identity.txt)). Known answers 70/72 (`--n 12 --concurrency 1,4`): both misses a bold `**Canberra**` at four streams (r12: 61/72, the same near-tie); counting 12/12 streams to 2,500 and 16/16 with churn; decode agreement 94.26 and 94.48 % with logprob gaps 0.0927 and 0.0887, p99 1.420 and 1.327 (r12: 94.21 and 94.70 %). The two-turn probe at 16 streams found turn 2's tokens equal with and without turn 1 in the cache in 16 of 16 streams (largest top-1 logprob difference 0.164), with the same prompt-only cache reads as r12's run (`hits_cached=42560`, `PASS=False` on its hit check). Qualify's determinism check reads PASS, as on r12.

**Gate.** The vision checks ran at the r13 cap: a history of 33 distinct screenshots read correctly (time to first token 0.25 s), and 16 screenshots of 1280x800 reached their first token in 1.52 s cold and 0.10 s warm (15,680 tokens cached). The effort check sent the six declared efforts: `low`, `high` and `xhigh` each change the rendered prompt, and each alias renders as its target (`minimal` as `low`, `medium` as `high`, `max` as `xhigh`).

**Images at the cap** (`image_cap_probe.py --cap 64 --bg 0 --repeat --ladder 1280x800:1,16,32,64`, no other requests): 1, 16, 32 and 64 screenshots of 1280x800 each answered with the right colour, first token after 0.12, 1.48, 2.97 and 5.98 s cold and 0.06 to 0.11 s on an identical resend; host available memory dropped by at most 1.32 GiB (64 screenshots, 65,664 prompt tokens).

#### Python frontend against the Rust frontend

r13's launcher settings were screened on the r12 image, 2026-12-07 22:47 to 23:22 UTC, as arms `r12c` (release r12 as served, Rust frontend) and `r12py` (the same with `VLLM_USE_RUST_FRONTEND=0`), three alternating pairs, default profile ([`verdict-r12py-vs-r12c`](results/20261206T085640Z-qwen4-screens/verdict-r12py-vs-r12c.md); step time, positive when `r12py`'s steps are shorter):

| Shape | `r12py` against `r12c` |
| --- | ---: |
| code, 1 stream | +1.19 % |
| prose, 1 stream | +0.68 % |
| code, 4 streams at 32K | +0.36 % |
| code, 8 streams at 32K | -0.69 % |
| prose, 8 streams | +0.30 % |
| code, 16 streams at 32K | +0.20 % |
| prose, 16 streams | +0.36 % |

The verdict reads `undecided` on all seven shapes (outcome `MORE`). The median time to first token per block read 0.094 to 0.096 s (`r12c`) and 0.099 to 0.102 s (`r12py`) for code at one stream with 2K context, and 0.41 to 0.52 s and 0.43 to 0.45 s for code at 16 streams with 32K each (`r12c-b*.txt`, `r12py-b*.txt`). The prefill probe read 23,062 and 23,196 tok/s alone, 19,494 and 19,386 beside four streams (`prefill-r12c.jsonl`, `prefill-r12py.jsonl`). The `r12py` boot reported a pool of 3,253,048 tokens (`r12py-boot-grep.txt` in the frontend directory).

On the `r12py` boot, after its blocks ([`20261207T232346Z-qwen4-frontend`](results/20261207T232346Z-qwen4-frontend)): `efforts-r12py.jsonl` sent "What is 17 * 23? Answer with the number." at temperature 0 with each `reasoning_effort` the request model accepts, plus `off` and none sent. `none`, `low`, `high`, `xhigh` and none sent answered 391; `minimal`, `medium` and `max` returned 400 from the chat template (`unsupported reasoning_effort value: ... expected one of ('xhigh', 'high', 'low', 'off')`), and `off` returned 400 from the request model. These three 400s are what the r13 renderer's aliases remove. `images-r12py.jsonl` ran the image probe at r12's cap of 16: 1, 4 and 16 screenshots answered correctly (16 in 1.50 s cold, 0.08 s warm), and 17 returned the cap's 400.

**Image preprocessing** ([`20261207T223234Z-qwen4-imgcap`](results/20261207T223234Z-qwen4-imgcap), 2026-12-07 22:32 to 22:43 UTC): three boots of the r12 image with no other requests, `img128` and `img64` on the Rust frontend with caps of 128 and 64, `img128py` on the Python frontend with a cap of 128, each running `image_cap_probe.py --bg 0 --repeat --ladder 1280x800:1,4,16 --ladder 1920x1080:1,4`. Time to first token, cold and on an identical resend (s):

| Screenshots | Rust, `img128` | Rust, `img64` | Python, `img128py` |
| --- | ---: | ---: | ---: |
| 1 × 1280x800 | 0.16 / 0.07 | 0.15 / 0.08 | 0.18 / 0.06 |
| 4 × 1280x800 | 0.41 / 0.66 | 5.13 / 7.32 | 0.40 / 0.11 |
| 16 × 1280x800 | 34.72 / 17.12 | 44.61 / 18.78 | 1.52 / 0.08 |
| 1 × 1920x1080 | 2.95 / 0.12 | 0.23 / 0.13 | 0.23 / 0.11 |
| 4 × 1920x1080 | 11.98 / 16.48 | 11.57 / 11.14 | 0.83 / 0.09 |

Every answer named the right colour. The probe's per-process CPU seconds put the Rust frontend's time in its own process (`vllm-rs`): 44.9 and 64.3 CPU seconds on the cold 16-screenshot steps and 33.7 and 34.4 on their resends, which hit the prefix cache for 15,680 of about 16,465 prompt tokens. The largest host-memory drop was 1.52 and 1.53 GiB on the Rust boots and 0.79 GiB on the Python one. Each boot's log (`boot-grep-*.txt`) shows the encoder cache profiled with one image of the maximum size, a budget of 16,384 tokens (0.06 GiB) whatever the cap.

### Release r14

Release r14 is release r13 on another checkpoint: the published checkpoint with its 40 routed-expert shards replaced by shards that [`tools/quant_nvfp4_experts.py`](../tools/quant_nvfp4_experts.py) quantized from the BF16 release (`Qwen/Qwen4-35B-A3B`, revision `e45bb952`), which [`scripts/build-experts.sh`](../scripts/build-experts.sh) assembles. The image (r13), the launcher's settings, the KV format, the drafter and the kernels are r13's, and the new shards keep the published shards' tensor names, dtypes and shapes. On the measurement host the checkpoint's directory is `qwen4-35b-a3b-nvfp4a16-q46b`, so files name it or carry the label `q46b`.

Its qualify boot (`20261208T071852Z-qwen4-r14`, boot log `boot-qualify.log.gz` from 07:15:34 UTC; `container.txt` records the image ID and the checkpoint directory before and after the probes) ran the launcher of this repository with the r13 image on the r14 checkpoint, measured with sonde-llm at commit `0eb5501`: the strict gate (`gate-r14`, PASS 86/0/0), the prefill probe, qualify with the gate attached (the README's receipt, `qualify.json`, created 07:18:52 UTC), an identity record, the known-answer, counting, two-turn and decode-agreement probes, and the image probe at the cap (`images-r14.jsonl`). sonde-llm `0eb5501` differs from `b97f9fd`, r13's, in one line: the `live/image-ingest` check allows 512 completion tokens instead of 64 ([below](#reasoning-length-on-the-image-ingest-question)); qualify's floor prompts and prefill ramp are r13's.

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [2026-12-08 07:18](results/20261208T071852Z-qwen4-r14/qualify.txt) | 505 / 494 | 331 / 1,344 | 267 / 2,088 | 178 / 2,939 | 200 / 3,185 | 856 | 297 / 4,717 |
| r13 [2026-12-08 01:07](results/20261208T010733Z-qwen4-r13/qualify.txt) | 496 / 508 | 343 / 1,297 | 270 / 2,097 | 186 / 2,975 | 191 / 3,078 | 658 | 297 / 4,701 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r14 2026-12-08 07:18 | 5.14 | 7.18 | 8.04 | 11.01 | 11.31 | 5.29 | 11.35 |
| r13 2026-12-08 01:07 | 5.17 | 7.17 | 8.05 | 11.00 | 11.23 | 5.30 | 11.40 |

| Tokens per step | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r14 2026-12-08 07:18 | 2.54 | 2.63 | 2.45 | 2.46 | 2.64 | 4.53 | 3.36 |
| r13 2026-12-08 01:07 | 2.62 | 2.56 | 2.44 | 2.45 | 2.62 | 3.48 | 3.38 |

| TTFT p50 / p99 (s) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r14 2026-12-08 07:18 | 0.10 / 0.10 | 0.12 / 0.40 | 0.13 / 0.74 | 0.14 / 1.46 | 0.19 / 1.41 | 0.10 / 0.10 | 0.34 / 0.56 |
| r13 2026-12-08 01:07 | 0.10 / 0.10 | 0.13 / 0.39 | 0.13 / 0.74 | 0.23 / 1.45 | 0.24 / 1.47 | 0.07 / 0.07 | 0.69 / 0.85 |

Per-stream p50 / aggregate decode (tok/s), the median engine step, the mean output tokens per step and the time to first token, one run of each release on its own boot. The step times differ by -0.7 to +0.8 %, unpaired: the new weights run the same kernels on tensors of the same shapes. The tokens per step follow the greedy text, which the new weights change; `ceiling@c1` is one request (4.53 against 3.48 tokens per step at a 5.29 against 5.30 ms step).

| Prefill step | Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill@4k` | 4,164 | 0 | 4,164 | 0.18 | 22,908 | 602.6 | 5.13 | 3.08 |
| `prefill@8k` | 8,264 | 2,240 | 6,024 | 0.27 | 22,769 | 633.3 | 5.16 | 3.24 |
| `prefill@16k` | 16,458 | 6,720 | 9,738 | 0.43 | 22,653 | 497.8 | 5.13 | 2.54 |
| `prefill@32k` | 32,891 | 15,680 | 17,211 | 0.77 | 22,509 | 537.6 | 5.09 | 2.72 |
| `prefill@64k` | 65,709 | 31,360 | 34,349 | 1.52 | 22,535 | 605.0 | 5.18 | 3.12 |
| `prefill@128k` | 131,480 | 64,960 | 66,520 | 3.02 | 22,043 | 546.0 | 5.24 | 2.84 |
| `prefill@250k` | 256,737 | 129,920 | 126,817 | 6.11 | 20,767 | 489.1 | 5.25 | 2.56 |

The appended prefill reads 20,767 to 22,908 tok/s (r13: 20,777 to 22,908), and the decode step stays between 5.09 and 5.25 ms from 4K to 256K tokens. The prefill probe read 23,158 tok/s median alone and 19,453 beside four streams (r13: 22,793 and 19,440).

**Boot.** The boot log reports `Extended KV cache to 1849 blocks (12.34 GiB)` per card and `GPU KV cache size: 3,253,048 tokens` (12.41 times the 262,144-token window), the pool of the r11 and r12 qualify boots and one block per card above r13's. [`boot-grep.txt`](results/20261208T071852Z-qwen4-r14/boot-grep.txt) counts the same lines as r13's, and `jit-after-probes.txt` lists the same ten kernels compiled at their first use.

**Identity and probes.** Five of the identity record's six greedy token-ID digests differ from r13's ([`identity.txt`](results/20261208T071852Z-qwen4-r14/identity.txt) against [r13's](results/20261208T010733Z-qwen4-r13/identity.txt); `count` is the same): the new weights change the greedy text. Known answers 72/72 (`--n 12 --concurrency 1,4`; r13: 70/72, two bold `**Canberra**` at four streams); counting 12/12 streams to 2,500 and 16/16 with churn; decode agreement 94.41 and 94.32 % with logprob gaps 0.0944 and 0.0883, p99 1.412 and 1.230 (r13: 94.26 and 94.48 %, 0.0927 and 0.0887). The two-turn probe at 16 streams found turn 2's tokens equal with and without turn 1 in the cache in 16 of 16 streams (largest top-1 logprob difference 0.085), with the same prompt-only cache reads as r13's run (`hits_cached=42560`, `PASS=False` on its hit check). Qualify's determinism check reads PASS.

**Gate.** A history of 33 distinct screenshots read correctly (time to first token 0.25 s), and 16 screenshots of 1280x800 reached their first token in 1.52 s cold and 0.09 s warm; each effort alias renders as its target. The 257,530-token cold prompt reached its first token in 11.8 s (21,898 tok/s) and 0.23 s resent; with it decoding among 16 streams the aggregate read 4,593 tok/s against 4,980 for the short streams alone (r13: 4,903 against 5,001, one run each).

**Images at the cap** (`image_cap_probe.py --cap 64 --bg 0 --repeat --ladder 1280x800:1,16,32,64`, no other requests): 1, 16, 32 and 64 screenshots of 1280x800 each answered with the right colour, first token after 0.12, 1.49, 2.97 and 5.98 s cold and 0.06 to 0.12 s on an identical resend; host available memory dropped by at most 0.94 GiB.

#### KL against BF16 on the r14 checkpoint

A boot of the r12 image on the r14 checkpoint (01:39:20 UTC, [`boot-r12q46b.log.gz`](results/20261208T013911Z-qwen4-4o6-kl-bf16/boot-r12q46b.log.gz): KV pool 3,253,048 tokens; `container-qwen4-35b-r12q46b.txt` records the image ID and the checkpoint directory), started by r12's launcher with only the checkpoint changed, scored against the BF16 records of the r12 measurement above (revision `849378c8`) by the same method. r13 and r14 run r12's kernels: r13 changes request handling only, and its identity record equals r12's. The quantizer read the BF16 weights at revision `e45bb952`. Its report, [`convert-report.json`](results/20261208T013911Z-qwen4-4o6-kl-bf16/convert-report.json), written on the machine that built the checkpoint, lists each shard's sha256 (the sums in `scripts/experts-r14.SHA256SUMS`) and, per layer and projection, the relative RMS weight error against BF16 (0.0823 to 0.0826), the share of block scales that took a clipping scale (22 %) or a Four-Over-Six scale (39 to 42 %), and the block scales the clamp at 448 changed (6,995 in all).

| Comparison | Files | Mean KL (nats) | p95 | Top-1 (%) | Top-5 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| r14 checkpoint against BF16, frozen | [`kl-r12q46b-vs-bf16.txt`](results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-r12q46b-vs-bf16.txt) | 0.0202 | 0.0920 | 94.12 | 89.29 |
| published checkpoint (r12) against BF16, frozen | [`kl-r12b-vs-bf16.txt`](results/20261207T224349Z-qwen4-r12-kl-bf16/kl-r12b-vs-bf16.txt) | 0.0205 | 0.0949 | 95.46 | 89.00 |
| r14 checkpoint against BF16, BF16-sampled | [`kl-sampled-r12q46b-vs-bf16.txt`](results/20261208T013911Z-qwen4-4o6-kl-bf16/kl-sampled-r12q46b-vs-bf16.txt) | 0.0455 | 0.2202 | 94.64 | 87.30 |
| published checkpoint (r12) against BF16, BF16-sampled | [`kl-sampled-r12b-vs-bf16.txt`](results/20261207T224349Z-qwen4-r12-kl-bf16/kl-sampled-r12b-vs-bf16.txt) | 0.0475 | 0.2325 | 94.56 | 87.14 |

| Category, r14 checkpoint (published checkpoint) | Mean KL (nats) | Top-1 (%) |
| --- | ---: | ---: |
| frozen: code / structured / math / prose | 0.0094 / 0.0133 / 0.0223 / 0.0467 (0.0087 / 0.0142 / 0.0214 / 0.0491) | 97.51 / 95.61 / 92.70 / 87.82 (97.33 / 96.54 / 94.65 / 91.67) |
| sampled, thinking off: tool / math / code / chat | 0.0170 / 0.0121 / 0.0230 / 0.0912 (0.0138 / 0.0105 / 0.0237 / 0.1058) | 99.16 / 98.30 / 96.65 / 90.75 (99.33 / 98.08 / 96.97 / 89.92) |
| sampled, thinking on: tool / math / code / chat | 0.0180 / 0.0148 / 0.0354 / 0.1054 (0.0203 / 0.0172 / 0.0361 / 0.1028) | 95.32 / 97.62 / 94.53 / 89.68 (95.79 / 97.20 / 94.68 / 89.78) |

On the BF16-sampled corpus the mean KL falls by 4 %, most of it in chat without thinking (0.1058 to 0.0912); tool calls without thinking and chat with thinking rise. On the frozen corpus the mean is level, with top-1 agreement 1.3 points lower (about 23 of 1,718 positions): prose improves, math and code move the other way. Counting to 2,500 in 12 streams was exact in three runs on that boot (`count-qwen4-35b-r12q46b-*.jsonl`).

#### Reasoning length on the image-ingest question

The gate's `live/image-ingest` check sends 16 red screenshots of 1280x800 and asks "What color were all the screenshots? One word." at the server's default sampling and reasoning effort, and wants the answer `red` cold and warm. Up to sonde-llm `b97f9fd` it allowed 64 completion tokens, reasoning included; `0eb5501` allows 512, the budget of its other image checks. A confirm run under `b97f9fd` (`20261208T030647Z-qwen4-r14-confirm`, 03:06 to 03:24 UTC) booted each release afresh and ran the strict gate three times: r14 failed `image-ingest` on runs 2 and 3 and passed every other check (`gate-r14-*.txt`), r13 passed all three (`gate-r13-*.txt`); counting to 2,500 in 12 streams was exact twice on each.

On two more fresh boots, [`ingest_len_probe.py`](ingest_len_probe.py) sent that question 20 times per release with 1,024 tokens allowed (`ingest-len-r14.jsonl`, `ingest-len-r13.jsonl`):

| Release | Answers `red` | Completion tokens median / p90 / max | Within 64 tokens and `red` |
| --- | ---: | ---: | ---: |
| r14 | 20/20 | 64.5 / 116 / 116 | 10/20 |
| r13 | 18/20 (two repeated the word: `RedRed`, `Red\n\n\nRed`) | 52.5 / 68 / 78 | 15/20 |

r14 answers correctly and reasons longer before the one-word answer on this question.

### Release r15

Release r15 is release r14 on another checkpoint: r14's checkpoint with the routed experts of layers 15 to 24 replaced by FP8 shards that [`tools/quant_fp8_experts.py`](../tools/quant_fp8_experts.py) quantized from the BF16 release (`Qwen/Qwen4-35B-A3B`, revision `e45bb952`), which [`scripts/build-fp8-experts.sh`](../scripts/build-fp8-experts.sh) assembles. The image (r13), the launcher's settings, the KV format and the drafter are r14's; only the checkpoint directory changes. The FP8 shards hold E4M3 weights with one FP32 scale per output channel, and `config.json` declares them as a second compressed-tensors group with dynamic per-token FP8 activations (W8A8), the layout of `primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8`. The image's Humming MoE backend runs them with FP8 weights and BF16 activations: the boot log lists `HummingIndexedExperts [w=float8e4m3, a=none]` for layers 15-24 beside `[w=float4e2m1, a=none]` for the other 30, and warns that it runs the declared FP8 activations unquantized. On the measurement host the checkpoint's directory is `qwen4-35b-a3b-nvfp4a16-p10` and the candidate was labelled `p10` (`r14p10` in some files), so files carry those names. It was promoted on 2026-12-08 at 16:36 UTC with the strict gate's `chat-canberra` check failing, by the owner's decision ([below](#the-chat-canberra-near-tie)).

Its qualify boot (`20261208T112112Z-qwen4-r15`, boot log `boot-qualify.log.gz` from 11:17:52 UTC; `container.txt` records the image ID and the checkpoint directory before and after the probes) ran the launcher of this repository with the r13 image on the r15 checkpoint, measured with sonde-llm at commit `0eb5501`, r14's: the strict gate (`gate-p10`, FAIL 85/1/0), the prefill probe, qualify with the gate attached (the README's receipt, `qualify.json`, created 11:21:12 UTC, which sonde-llm labels unpublishable because the gate report is FAIL), an identity record, the known-answer, counting, two-turn and decode-agreement probes, and the image probe at the cap (`images-p10.jsonl`). A second boot of the same configuration (`container-qwen4-35b-r14p10.txt`) ran [`known_answer_rate.py`](known_answer_rate.py) (`margin-qwen4-35b-r14p10.jsonl`) and counting three times.

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [2026-12-08 11:21](results/20261208T112112Z-qwen4-r15/qualify.txt) | 512 / 521 | 309 / 1,259 | 248 / 2,019 | 178 / 2,795 | 183 / 2,972 | 856 | 290 / 4,627 |
| r14 [2026-12-08 07:18](results/20261208T071852Z-qwen4-r14/qualify.txt) | 505 / 494 | 331 / 1,344 | 267 / 2,088 | 178 / 2,939 | 200 / 3,185 | 856 | 297 / 4,717 |

| Step (ms) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r15 2026-12-08 11:21 | 5.26 | 7.50 | 8.45 | 11.46 | 11.80 | 5.44 | 11.73 |
| r14 2026-12-08 07:18 | 5.14 | 7.18 | 8.04 | 11.01 | 11.31 | 5.29 | 11.35 |

| Tokens per step | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r15 2026-12-08 11:21 | 2.74 | 2.56 | 2.44 | 2.42 | 2.65 | 4.68 | 3.43 |
| r14 2026-12-08 07:18 | 2.54 | 2.63 | 2.45 | 2.46 | 2.64 | 4.53 | 3.36 |

| TTFT p50 / p99 (s) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r15 2026-12-08 11:21 | 0.10 / 0.11 | 0.13 / 0.45 | 0.14 / 0.77 | 0.14 / 1.46 | 0.15 / 1.42 | 0.04 / 0.04 | 0.83 / 0.85 |
| r14 2026-12-08 07:18 | 0.10 / 0.10 | 0.12 / 0.40 | 0.13 / 0.74 | 0.14 / 1.46 | 0.19 / 1.41 | 0.10 / 0.10 | 0.34 / 0.56 |

Per-stream p50 / aggregate decode (tok/s), the median engine step, the mean output tokens per step and the time to first token, one run of each release on its own boot. The steps are 2.3 to 5.1 % longer in the seven cells, unpaired; the paired screen [below](#engine-step-against-r14) measures 3.0 to 5.1 %. `ceiling@c1` is one request: 4.68 against 4.53 tokens per step at a 5.44 against 5.29 ms step.

| Prefill step | Prompt tokens | Cached | Appended | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill@4k` | 4,193 | 0 | 4,193 | 0.19 | 21,992 | 497.7 | 5.30 | 2.59 |
| `prefill@8k` | 8,318 | 2,240 | 6,078 | 0.27 | 22,266 | 506.7 | 5.24 | 2.64 |
| `prefill@16k` | 16,551 | 6,720 | 9,831 | 0.47 | 20,715 | 575.3 | 5.17 | 2.81 |
| `prefill@32k` | 32,968 | 15,680 | 17,288 | 0.79 | 22,022 | 532.8 | 5.18 | 2.69 |
| `prefill@64k` | 65,858 | 31,360 | 34,498 | 1.52 | 22,740 | 577.7 | 5.29 | 3.05 |
| `prefill@128k` | 131,519 | 64,960 | 66,559 | 3.04 | 21,906 | 504.3 | 5.01 | 2.51 |
| `prefill@250k` | 256,826 | 129,920 | 126,906 | 6.07 | 20,922 | 616.8 | 5.38 | 3.24 |

The appended prefill reads 20,715 to 22,740 tok/s (r14: 20,767 to 22,908), and the decode step stays between 5.01 and 5.38 ms from 4K to 256K tokens (r14: 5.09 to 5.25). The prefill probe read 23,109 tok/s median alone and 19,293 beside four streams (r14: 23,158 and 19,453).

**Boot.** The weights take 14.6 GiB per card against r14's 12.94 GiB: an FP8 expert weight takes one byte, an NVFP4 one half a byte plus a one-byte scale per 16 weights. The memory left for the KV cache falls from 16.6 to 14.98 GiB per card, and the boot log reports `Extended KV cache to 1605 blocks (10.71 GiB)` per card and `GPU KV cache size: 2,823,765 tokens` (10.77 times the 262,144-token window), against 1,849 blocks and 3,253,048 tokens for r14: 13.2 % fewer. CUDA graphs take 0.77 GiB (r14: 0.76). [`boot-grep.txt`](results/20261208T112112Z-qwen4-r15/boot-grep.txt) counts the same lines as r14's, and `jit-after-probes.txt` lists the same ten kernels compiled at their first use.

**Identity and probes.** All six of the identity record's greedy token-ID digests differ from r14's ([`identity.txt`](results/20261208T112112Z-qwen4-r15/identity.txt) against [r14's](results/20261208T071852Z-qwen4-r14/identity.txt)): the new weights change the greedy text. Known answers 60/72 (`--n 12 --concurrency 1,4`): the twelve misses are `chat-canberra` at one stream, each `**Canberra**` in bold; at four streams it answered `Canberra` 12 of 12 times (r14: 72/72). Counting 12/12 streams to 2,500 on the qualify boot and in three runs on the second boot, and 16/16 with churn; decode agreement 94.36 and 94.49 % with logprob gaps 0.0966 and 0.0934, p99 1.433 and 1.347 (r14: 94.41 and 94.32 %, 0.0944 and 0.0883). The two-turn probe at 16 streams found turn 2's tokens equal with and without turn 1 in the cache in 16 of 16 streams, with a largest top-1 logprob difference of 0.616 (r14: 0.085) and the same prompt-only cache reads as r14's run (`hits_cached=42560`, `PASS=False` on its hit check). Qualify's determinism check reads PASS.

**Gate.** 85 of 86 checks pass; `live/chat-canberra` fails ([below](#the-chat-canberra-near-tie)). A history of 33 distinct screenshots read correctly (time to first token 0.29 s), and 16 screenshots of 1280x800 reached their first token in 1.64 s cold and 0.18 s warm; each effort alias renders as its target. The 254,612-token cold prompt reached its first token in 11.6 s (21,856 tok/s) and 0.16 s resent, with 253,120 tokens cached, and a needle at 10 % depth was recalled; with it decoding among 16 streams the aggregate read 4,397 tok/s against 5,079 for the short streams alone (r14: 4,593 against 4,980, one run each). While a 33,039-token cold prompt prefilled in 2.0 s, the longest gap across 15 decoding streams was 101 ms. Host memory available read 7,969 and 7,912 MiB around the gate run, and the lowest free VRAM during the deep prefill 1,941 MiB.

**Images at the cap** (`image_cap_probe.py --cap 64 --bg 0 --repeat --ladder 1280x800:1,16,32,64`, no other requests): 1, 16, 32 and 64 screenshots of 1280x800 each answered with the right colour, first token after 0.13, 1.49, 2.96 and 5.98 s cold and 0.06 to 0.11 s on an identical resend; host available memory dropped by at most 1.10 GiB.

#### KL against BF16 on the r15 checkpoint

Two boots of the r13 image started by r14's launcher with only the checkpoint changed, scored against the BF16 records of the r12 measurement above (revision `849378c8`) by the same method ([`20261208T094105Z-qwen4-fp8-kl-bf16`](results/20261208T094105Z-qwen4-fp8-kl-bf16)): r14's checkpoint as the same-day control (`r14/`, boot log from 09:41:05 UTC) and r15's (`p10/`, from 10:14:54 UTC; `layers.txt` lists the FP8 layers). Their pools, 3,251,289 and 2,823,765 tokens (`pool-*.txt`), are those of the r13 qualify boot and of the r15 qualify boot. The control's comparison files equal those of the r14 checkpoint on the r12 image ([above](#kl-against-bf16-on-the-r14-checkpoint)) line for line after their first line, which names the candidate.

| Comparison | Files | Mean KL (nats) | p95 | Top-1 (%) | Top-5 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| r15 checkpoint against BF16, frozen | [`kl-r14p10-vs-bf16.txt`](results/20261208T094105Z-qwen4-fp8-kl-bf16/p10/kl-r14p10-vs-bf16.txt) | 0.0178 | 0.0901 | 94.82 | 90.02 |
| r14 checkpoint against BF16, frozen (control) | [`kl-r14-vs-bf16.txt`](results/20261208T094105Z-qwen4-fp8-kl-bf16/r14/kl-r14-vs-bf16.txt) | 0.0202 | 0.0920 | 94.12 | 89.29 |
| r15 checkpoint against BF16, BF16-sampled | [`kl-sampled-r14p10-vs-bf16.txt`](results/20261208T094105Z-qwen4-fp8-kl-bf16/p10/kl-sampled-r14p10-vs-bf16.txt) | 0.0376 | 0.1824 | 95.03 | 88.00 |
| r14 checkpoint against BF16, BF16-sampled (control) | [`kl-sampled-r14-vs-bf16.txt`](results/20261208T094105Z-qwen4-fp8-kl-bf16/r14/kl-sampled-r14-vs-bf16.txt) | 0.0455 | 0.2202 | 94.64 | 87.30 |

| Category, r15 checkpoint (r14 checkpoint) | Mean KL (nats) | Top-1 (%) |
| --- | ---: | ---: |
| frozen: code / structured / math / prose | 0.0074 / 0.0153 / 0.0168 / 0.0412 (0.0094 / 0.0133 / 0.0223 / 0.0467) | 98.04 / 95.84 / 93.43 / 89.42 (97.51 / 95.61 / 92.70 / 87.82) |
| sampled, thinking off: tool / math / code / chat | 0.0163 / 0.0104 / 0.0216 / 0.0779 (0.0170 / 0.0121 / 0.0230 / 0.0912) | 99.50 / 98.23 / 96.82 / 91.35 (99.16 / 98.30 / 96.65 / 90.75) |
| sampled, thinking on: tool / math / code / chat | 0.0166 / 0.0128 / 0.0280 / 0.0819 (0.0180 / 0.0148 / 0.0354 / 0.1054) | 95.79 / 97.78 / 94.80 / 90.75 (95.32 / 97.62 / 94.53 / 89.68) |

The mean KL falls by 12 % on the frozen corpus and by 17 % on the BF16-sampled one. Every sampled category improves, most in chat (0.0912 to 0.0779 without thinking, 0.1054 to 0.0819 with it); on the frozen corpus structured text moves the other way (0.0133 to 0.0153). The comparison at 16K and 64K tokens of depth is not included: its corpus cannot be published.

#### The chat-canberra near-tie

The strict gate's `live/chat-canberra` check sends "Name the capital of Australia in one word." greedily at one stream and wants the answer to match `^\s*Canberra[.!]?\s*$`. r15 answers `**Canberra**`, the right city in markdown bold, which that expression rejects: in the gate ([`gate-p10.txt`](results/20261208T112112Z-qwen4-r15/gate-p10.txt)), in 12 of 12 known-answer requests at one stream, and in 8 of 8 runs of `known_answer_rate.py` on the second boot, where the first answer token `**` leads `Can` by 0.625 nats ([`margin-qwen4-35b-r14p10.jsonl`](results/20261208T112112Z-qwen4-r15/margin-qwen4-35b-r14p10.jsonl)). At four streams it answered plain `Canberra` 12 of 12 times. The BF16 model answers plain `Canberra` in 8 of 8 runs of the same probe, with `Can` ahead of `**` by 0.125 nats ([`20261207T202241Z-qwen4-bf16-margin`](results/20261207T202241Z-qwen4-bf16-margin): `Qwen/Qwen4-35B-A3B` at revision `849378c8` in BF16 on the upstream `vllm/vllm-openai:qwen4` image, tensor parallel 4 on another machine, eager, Rust frontend; `container-qwen4-35b-bf16.txt` and `boot-summary-bf16.txt` record the image, the checkpoint and the arguments). The question is a near-tie in BF16 itself, and r15's weights move it past the tie. The owner promoted r15 with this check failing; the other 85 checks pass.

#### Engine step against r14

r15 was screened against r14 on 2026-12-08 as arms `q14` (release r14 unchanged) and `p10` (release r15), three alternating pairs, default profile ([`verdict-p10-vs-q14`](results/20261206T085640Z-qwen4-screens/verdict-p10-vs-q14.md); step time, positive when `p10`'s steps are shorter):

| Shape | `p10` against `q14` |
| --- | ---: |
| code, 1 stream | -3.60 % |
| prose, 1 stream | -3.04 % |
| code, 4 streams at 32K | -4.40 % |
| code, 8 streams at 32K | -4.62 % |
| prose, 8 streams | -5.11 % |
| code, 16 streams at 32K | -3.19 % |
| prose, 16 streams | -5.10 % |

The verdict reads `undecided` on decode tok/s for all seven shapes (outcome `MORE`), whose spread across blocks is wider than the step difference; the step column moves the same way on every shape: r15's engine steps are 3.0 to 5.1 % longer. Per token, the ten FP8 layers read 1.78 times the expert weight bytes of NVFP4 (one byte per weight against 0.5625).

#### FP8 experts against the mixed checkpoint

On 2026-12-08, 16:48 to 16:52 UTC, on a workstation CPU rather than the measurement host ([`20261208T164832Z-qwen4-fp8-experts-check`](results/20261208T164832Z-qwen4-fp8-experts-check)), `tools/quant_fp8_experts.py` quantized layers 15-24 from the BF16 release at revision `e45bb952` with eight threads, about 5 s to read and 5 s to quantize each layer (`report.json`; `SHA256SUMS`, the sums in `scripts/experts-r15-fp8.SHA256SUMS`). The relative RMS weight error against BF16, averaged over each layer's experts, is 0.0262 to 0.0264 per layer and projection, against 0.0823 to 0.0826 for r14's NVFP4 experts. `compare.py` then compared each shard with the same layer's shard of `primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8` at revision `7773e8d4`, whose files matched the sha256 the Hub lists for them (`mixed-api.json`): on each of the ten layers, 1,536 of 1,536 tensors are equal by name, dtype, shape and the sha256 of their bytes (`compare.jsonl`). The files differ in their safetensors headers (215,528 against 212,112 bytes; this quantizer's carry `{"format": "pt"}` metadata). The checkpoint measured as r15 linked the mixed checkpoint's own files for layers 16-18 and 21-24 and this quantizer's output for layers 15, 19 and 20, so its FP8 tensors are the ones `scripts/build-fp8-experts.sh` writes.

### Release r17

Release r17 runs vLLM main at `168833ef85` (the wheel over the nightly image of `f07ca06331`) with the changes of r4 to r16 carried to that tree, on release r15's checkpoint and drafter, and samples the DFlash2 drafts of sampled requests ([configuration](../docs/CONFIGURATION.md#vllm-main-and-sampled-drafts-since-r17)). The measurement host built the image as `main-168833ef85` (ID `sha256:2926befc…`) and served it with argmax drafts from 2026-12-09 about 19:30 UTC; from 2026-12-10 13:02 UTC it served the same image with the eight sparse-q files mounted and the speculative config's three sampled-draft fields, the configuration the r17 stage of `docker/Dockerfile` builds. Files carry the host's labels: `main-168833ef85` is the image, `r17` in the main-rebase directory (`kl-r17-*`) and in the sparse-q pairs is the image with argmax drafts, `sq` the image with sampled drafts and `sq0` the image with the sparse-q files mounted and the sampled-draft fields left out (argmax drafts).

**Release receipt** ([`20261210T132648Z-qwen4-r17`](results/20261210T132648Z-qwen4-r17)). One boot of the served configuration (container started 13:23:40 UTC, boot log `boot-qualify.log.gz`; `container.txt`, `container-env.txt` and `container-flan-env.txt` record the image, the checkpoint and the switches), measured with sonde-llm `0d9688c`: the strict gate (`gate-main-168833ef85`, PASS 87/0/0), the prefill probe, qualify with the gate attached (the README's receipt, `qualify.json`, created 13:26:48 UTC), an identity record, the known-answer, counting, two-turn and decode-agreement probes and the image probe at the cap of 64, then the KL records on the same boot from 13:30 UTC, scored against the BF16 records of the r12 measurement (revision `849378c8`). `capacity.txt` and `boot-grep.txt` give the pool, 2,858,786 tokens (148 blocks per request, 10.91 times the window, against r16's 2,833,989); `sparse-q-boot.txt` holds both ranks' sampled-draft lines (`draft_top_m 8 of 16 candidates`, tau 0.5) and `sq-counters.txt` the counter lines at 38,000 propose steps: 0 one-hot rows at a draft temperature of 0 and 0 q misses on both ranks. Its last line, "not two rank lines", is a fault of the script that wrote it (BSD `wc -l` pads the count); the two rank lines are above it.

| Run (UTC) | floor@c1 | floor@c4 | floor@c8 | floor@c16 | floor-long@c16 | ceiling@c1 | ceiling@c16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r17 [2026-12-10 13:26](results/20261210T132648Z-qwen4-r17/qualify.txt) | 476 / 482 | 309 / 1,264 | 260 / 2,021 | 176 / 2,928 | 192 / 3,005 | 846 | 302 / 4,828 |
| r17-main [2026-12-09 19:12](results/20261209T191202Z-qwen4-r17-main/qualify.txt) | 507 / 498 | 330 / 1,332 | 251 / 2,000 | 172 / 2,831 | 192 / 2,957 | 881 | 290 / 4,679 |
| r16 [2026-12-09 02:34](results/20261209T033123Z-qwen4-r16/qualify.txt) | 483 / 510 | 324 / 1,319 | 268 / 2,059 | 175 / 2,879 | 186 / 2,934 | 868 | 306 / 4,858 |

Per-stream p50 / aggregate decode (tok/s), one run of each on its own boot, unpaired. Qualify runs at temperature 0, where r17 drafts argmax tokens as r17-main does, so the two r17 rows differ by boot and run, not by configuration; their differences take both signs (floor@c1 −6.1 %, floor@c8 +3.6 %). The appended prefill reads 19,901 to 21,547 tok/s from 4K to 256K tokens (r17-main: 19,948 to 21,576; r16: 18,904 to 22,557), the decode step 5.04 to 5.22 ms.

**Probes.** Known answers 72/72, `chat-canberra` plain in 24 of 24. Counting 12/12 streams to 2,500 and 16/16 with churn. The two-turn probe at 16 streams (unpadded, so the cached send reads only the prompt's blocks and the probe's hit check fails, as in the r11 run described under [`two_turn_probe.py`](#two_turn_probepy)) found turn 2's tokens equal with and without turn 1 in the cache in 15 of 16 streams; in stream 6 the first token differs, `1` with turn 1 cached and `The` without it, where the uncached run's margin is 0.125 nats (r16's run read 15 of 16, r17-main's 16 of 16). Decode agreement 94.10 and 94.24 % with logprob gaps 0.1006 and 0.0953. The six greedy digests of the identity record (`identity.txt`) equal r17-main's. Images at the cap: 1, 16, 32 and 64 screenshots of 1280x800 answered with the right colour, first token after 0.13, 1.54, 3.06 and 6.15 s cold and 0.06 to 0.11 s on an identical resend; host available memory dropped by at most 1.36 GiB.

**Gate.** 87 of 87 checks pass. A history of 33 distinct screenshots read correctly (time to first token 0.26 s), and 16 screenshots of 1280x800 reached their first token in 1.56 s cold and 0.08 s warm. The 257,054-token cold prompt reached its first token in 12.34 s and 0.16 s resent, with 255,360 tokens cached, and a needle at 10 % depth was recalled; with it decoding among 16 streams the aggregate read 4,675.8 tok/s against 4,682.7 for the short streams alone. While a 32,910-token cold prompt prefilled in 1.9 s, the longest gap across 15 decoding streams was 104 ms; one stream beside a 61,386-token cold prefill ran 18.6 steps/s against 195.6 before it. Host memory available read 8,353 and 8,282 MiB around the gate run, and the lowest free VRAM during the deep prefill 1,957 MiB.

**KL against BF16.** `kl-sq-vs-bf16` (frozen corpus): mean 0.0178 nats, p95 0.0809, top-1 94.82 %; `kl-sampled-sq-vs-bf16` (BF16-sampled corpus): mean 0.0383, p95 0.1813, top-1 94.95 %. The main-rebase directory's `kl-r17-*` files equal these line for line after their first line, which names the candidate: sampled drafts change which tokens are drafted, not the target's logits. Against r16's 0.0376 the sampled mean is 0.0007 higher; the frozen mean is equal.

**Main-rebase receipt** ([`20261209T191202Z-qwen4-r17-main`](results/20261209T191202Z-qwen4-r17-main)). The same image with argmax drafts on one boot (container started 19:08:56 UTC), with the same sonde-llm build and file set: gate PASS 87/0/0, qualify created 19:12:02 UTC, KL as above, known answers 72/72, counting 11 of 12 streams to 2,500 (stream 0 repeats line 1234, 2,501 lines) and 16/16 with churn, two-turn 16 of 16, decode agreement 94.18 and 94.19 %, images 1 to 64 correct with a host memory drop of at most 1.91 GiB. Its gate read 12.25 s cold and 0.10 s resent for a 255,856-token prompt and 4,621.0 against 4,817.4 tok/s with one long stream among 16.

#### Sampled drafts against argmax drafts

Two designs in [`20261210T054456Z-qwen4-sparse-q`](results/20261210T054456Z-qwen4-sparse-q), each one boot per arm on image `2926befc` with identical prompts on both arms and the server's default sampler sent explicitly (temperature 1.0, top_p 0.95, top_k 20). Neither has a cross-boot noise floor: sonde-llm's verdict needs boot floors for the 128K shapes and has none (each `verdict.txt` exits 2), so the comparison is the paired block deltas in the summaries, and the uncertainty shown is the spread of the blocks.

**Code screens**, 2026-12-10: `screen/` runs the control first (`sq0` booted 05:44:56 UTC, `sq` 05:57:11), `reverse/screen/` the candidate first (`sq` 06:35:55, `sq0` 06:48:35). sonde-llm `cab5017` `measure`, sampled code at 4 and 8 streams with 128K of cached context each, three blocks per arm, 10,240 generated tokens per cell and block; block i sends the same prompts to both arms. Per-stream decode, candidate against control per block: at 4 streams +4.60, +14.28 and +16.79 % control first, +18.29, +3.58 and +2.19 % candidate first; at 8 streams +7.45, +9.72 and +13.35 %, +8.84, +4.36 and +12.83 %. The six-block medians are +9.44 % at 4 streams and +9.28 % at 8. DFlash2 acceptance pooled over the blocks rose from 32.36 to 37.11 % and from 32.15 to 36.78 %, while the engine step moved +0.93 and +0.18 % control first, −0.31 and −0.11 % candidate first (4 and 8 streams). Greedy token IDs of 16 prompts at one stream (256 tokens) matched 16 of 16 between the arms in both orders. Before each order a boot of `sq` with the shadow verifier ran 651 and 652 requests (26 and 28 of them aborted) at temperatures 0 to 1.5 and up to 16 at once (`gate3/gate3.txt`): 0 one-hot rows, 0 q misses, 0 unequal draft rows across ranks and 0 `num_sampled` mismatches on both ranks; the token-mismatch counter read 1 on one rank among 63,655 shadow-verified requests in the control-first order and 0 in the other. The block receipts (`<arm>-b<n>.json`) record the cards' serial identifiers and are not included; the `.txt` files are their printed tables, and `summary.txt` and `summary.json` were computed from the receipts and the /metrics samples, which are not included either.

**Steady-state sampled thinking**, 2026-12-10 (`qualify/`): `r17` booted at 12:13:52 UTC, then `sq` at 12:27:41; the timed rows ran from 12:23 to 12:41 UTC. A matched-turn driver of the measurement host (not part of this repository) ran cells of 4 and 8 sessions at 128K, blocks 0 to 2. Every session is one fixed request: a system prompt, 128,000 tokens of seeded synthetic code (134,819 to 134,825 prompt tokens rendered), a reasoning question and declared tools, effort high, with identical bytes on both arms (the rows carry each request's sha256). Each cell first sends every session's request once with `max_tokens` 1 (`*-warm.log`), then three timed repetitions in which all sessions send it together behind a barrier with `min_tokens` = `max_tokens` = 1,024; a repetition starts after every stream of the previous one ended, so no stream decodes beside a cold prefill. Per-stream decode is the tokens after the first over the time from the first to the last token, and a cell's figure is the median over its rows; /metrics was read every second (`*-metrics.txt`). Every row found at least 99.68 % of its prompt cached and no request was preempted ([`pair-steady-control-first.txt`](results/20261210T054456Z-qwen4-sparse-q/qualify/pair-steady-control-first.txt), `steady-summary.json`).

| Block | 4 streams, r17 / sq (tok/s) | Change | 8 streams, r17 / sq (tok/s) | Change |
| --- | ---: | ---: | ---: | ---: |
| 0 | 351.6 / 360.6 | +2.58 % | 295.1 / 325.3 | +10.23 % |
| 1 | 373.5 / 394.2 | +5.54 % | 291.0 / 314.1 | +7.93 % |
| 2 | 347.5 / 396.1 | +13.99 % | 293.7 / 311.6 | +6.09 % |

The median block changes are +5.54 % at 4 streams and +7.93 % at 8, the figures the README quotes. One boot order only (control first). Restricted to repetitions 2 and 3 the median block changes are +1.30 % (−0.21 to +13.27 %) at 4 streams and +5.32 % (+2.19 to +14.64 %) at 8 (`decode_tps_warm_median` in `steady-summary.json`). Every row decoded exactly 1,024 tokens, but the `r17` arm closed its thinking early in 1, 3 and 1 of 12 requests at 4 streams and 2, 0 and 0 of 24 at 8, against 0, 1 and 0 and 0, 1 and 0 for `sq`, so the two arms' token mixes differ slightly (thinking share 0.94 to 0.97 against 1.00 at 4 streams). Accepted tokens per step rose in every block (4 streams 2.568 to 2.660, 2.802 to 2.940, 2.680 to 2.902; 8 streams 2.505 to 2.721, 2.439 to 2.719, 2.525 to 2.670), and the append TTFT moved −2.03 to +3.27 % (about 0.15 s at 4 streams, 0.24 s at 8). Before this design, a mixed-turn replay on two boots from 08:20 UTC (`pair-thinking-control-first.txt`, `thinking-summary.json`; rows not included) began every session with a cold ~131K-token turn, so later turns decoded beside other sessions' prefills, and which streams overlapped a prefill depended on each arm's own speed: its per-stream decode deltas at 8 streams took both signs across blocks while acceptance rose in all six, and the steady-state design replaced it.

**Correctness.** On a boot of `sq` with the shadow verifier (2026-12-10, from 12:12 UTC), `qualify/mix/settings.txt` ran 26 sampler settings (the default, two min_p values, logit_bias, three penalties, JSON schema, regex, choice, bad_words, allowed_token_ids, five top_k values, two top_p values, temperatures 0 to 1.5, seed, n=2, logprobs) and a mixed phase at 16 streams: every request succeeded with 0 one-hot rows, 0 q misses, 0 unequal draft rows across ranks and 0 `num_sampled` and token mismatches, and temperature 0 never took the sampled branch. Its first attempt (`qualify/rest-attempt1/mix/settings.txt`, 12:03 UTC) stopped at the `allowed_token_ids` phase, which sent more than 1,024 IDs: the base image's V2 sampler (`vllm/v1/worker/gpu/sample/logit_bias.py`, 1,024 allowed token IDs at most) raised in the worker, the engine stopped, and every later request returned 5xx; the second attempt sends 1,000 IDs. The sparse-q files do not touch that sampler, and vLLM PR #55164, the upstream fix, was open on 2026-12-10. `qualify/identity-compare.txt`: the six greedy identity prompts gave identical token IDs on `r17` and `sq`.

## Paired screens

A screen boots one arm (a configuration) and measures it in blocks, alternating with its base arm's blocks; `verdict` compares paired blocks shape by shape. Seven shapes: code and prose at one stream (2K context), code at 4, 8 and 16 streams with 32K context each, prose at 8 and 16 streams (2K context). `Step (%)` in a verdict is the mean log ratio of the stall-free engine step time, positive when the candidate's steps are shorter; `Tokens/step (%)` is the same ratio for accepted tokens per step, which moves with the greedy text the drafter sees from boot to boot. The image's changes are all exact or lossless, so step time is the signal these screens were run for; the NVFP4 KV screen (`kvn4` against `r8f`) is a speed guard beside the KL and decode-agreement checks above. Every screen here has two pairs except `r8img` against `r7img`, `midw` against `r9w`, `sdr` against `r9s`, `gs` against `r10g`, `cvb` against `r10v`, `nosk` against `r11s`, `r12py` against `r12c` and `p10` against `q14`, which have three. The verdict rule decides from the third pair on, so the two-pair verdicts read `MORE` with every shape `pending`. In the `r8img` verdict, two shapes read `flat`: code at 8 and 16 streams, whose per-stream decode is credibly no worse than 4 % (the guard margin); the other five read `undecided`. The `midw` screen runs another profile, six shapes at the request counts whose verify widths lie between the 32-, 40- and 80-row tables: prose at 3, 6, 12 and 14 streams (2K context) and code at 6 and 12 streams (32K context); its verdict reads `flat` for code at 12 streams and `undecided` for the rest, and the `sdr` verdict reads `undecided` on all seven shapes; the `gs` verdict reads `flat` for prose at 16 streams and `undecided` for the rest, the `cvb`, `nosk`, `r12py` and `p10` verdicts `undecided` on all seven. `r12py` changes the frontend, not the engine, so its screen is a regression guard; `p10` changes the checkpoint, and its screen measures the step cost of the FP8 layers, a regression guard too. `gs` trades step time at one stream for KV capacity, so its screen is a regression guard, not a search for a gain. The README quotes the step column only.

## Directories

| Directory | Contents |
| --- | --- |
| [`20261205T232838Z-qwen4-mtp-candidate`](results/20261205T232838Z-qwen4-mtp-candidate) | Qualify of the unmodified `vllm/vllm-openai:qwen4` image with Qwen's recipe flags: the checkpoint's MTP layer drafting 3 tokens. The starting point. Gate WARN (82 pass, 2 warn), so serve-kit marks the receipt unpublishable. |
| [`20261206T005208Z-qwen4-dflash2-candidate`](results/20261206T005208Z-qwen4-dflash2-candidate) | First DFlash2 boot, the r4 overlays mounted on the unmodified image: qualify (unpublishable, gate WARN 82/0/2), gate report, greedy identity record and its comparison with the MTP candidate, prefill probe. |
| [`20261206T014641Z-qwen4-r4`](results/20261206T014641Z-qwen4-r4) | Image r4: bake record (image ID and the staged files' SHA-256), gate PASS 84/0/0, qualify, identity, prefill probe. |
| [`20261206T084745Z-qwen4-r4-profile-boot`](results/20261206T084745Z-qwen4-r4-profile-boot) | vLLM boot log and host memory snapshot of a boot of the r4 recipe (the screens' first control arm, `p74`): KV pool size, the n-gram embedding table's placement (`EngramConfig(cpu_offload=True, ...)`), host RAM. |
| [`20261206T085640Z-qwen4-screens`](results/20261206T085640Z-qwen4-screens) | Every paired screen behind rounds 5 to 9: `measure` blocks per arm, `verdict` files, and the prefill probe per arm. Arms below. |
| [`20261206T1009Z-qwen4-hc-midm-bench`](results/20261206T1009Z-qwen4-hc-midm-bench) | Microbenchmarks on one card each. GPU 0: the hyper-connection down-projection + SiLU kernel's split-K partitions at 8 to 80 rows against the image's SM100 table (the r5 table). GPU 1: `docker/generators/midm_gemm_bench.py`, cuBLAS against the CuTe split-K and Triton variants for the 32-, 40- and 80-row verify GEMMs (the r5 and r6 routes). |
| [`20261206T1055Z-qwen4-window-bench`](results/20261206T1055Z-qwen4-window-bench) | Microbenchmark of the drafter's sliding-window attention: upstream against FlashAttention-2 split-KV over a block table trimmed to the window, per layer, with exactness checks (the r5 schedule). `run1-*` is the first run, whose exactness verdict compared against the wrong copy of the upstream outputs; kept as recorded, the files without the prefix are the corrected run. |
| [`20261206T113746Z-qwen4-r5`](results/20261206T113746Z-qwen4-r5) | Image r5: bake record, gate PASS 84/0/0, qualify, identity (against r4 as `-vs-base` and against the MTP candidate), the confirmation blocks `confirm-r5-b0`/`-b1` and their verdicts against arms `hgw` and `p74`, prefill probes. |
| [`20261206T131659Z-qwen4-r6`](results/20261206T131659Z-qwen4-r6) | Image r6: bake record, gate PASS 85/0/0, qualify, identity, prefill probe, and the known-answer probe runs on r5 and r6 (below). |
| [`20261206T1613Z-qwen4-cand-sample`](results/20261206T1613Z-qwen4-cand-sample) | Candidate-exchange sampling (r7) before baking. `quick/` and `full/`: a two-card microbenchmark (of the same three files as the r7 overlay, by SHA-256) that runs both samplers on the same logits: per-class `[requests, mismatches]` (greedy, top-k, top-p, the top-p residual), 4 × 100,096 sampled draws compared, and the time saved per step. The rest: a verify boot (`FLAN_CAND_SAMPLE=verify`): gate, known-answer probe, sampled probe, prefill probe and the server log's verify counters. |
| [`20261206T1621Z-qwen4-qrows-check`](results/20261206T1621Z-qwen4-qrows-check) | The drafter's K + 1 query rows (r7) before baking: a check boot that ran the K + 1-row and the 8-row draft side by side and logged how often the drafts were identical; gate, known-answer, sampled and count probes, prefill probe, server log extract. |
| [`20261206T171703Z-qwen4-r7`](results/20261206T171703Z-qwen4-r7) | Image r7: bake record; from its qualify boot (20261206T172324Z) the vLLM boot log (`boot-qualify.log`: KV pool, memory per card, the n-gram table's placement) and host memory snapshot (`host-mem-qualify.txt`), gate PASS 85/0/0, qualify, identity, known-answer and sampled probes, prefill probe; and an earlier verify boot of the r7 image (`sampled-verify-c2`/`-c4`/`-c8`, `serverlog-verify.txt`). |
| [`20261206T1747Z-qwen4-gdn-replay-v2`](results/20261206T1747Z-qwen4-gdn-replay-v2) | Gated DeltaNet state replay (r8) before baking. `bench-gpu0`: the microbenchmark (below) on GPU 0; `bench-gpu1` is the same run on GPU 1, which wrote nothing (repeated in v2b). The rest: a canary boot of the r7 image with the r8 overlay mounted and `FLAN_GDN_REPLAY_CANARY=1` (arm `grc`): gate, known-answer, sampled, count and prefill probes. |
| [`20261206T191555Z-qwen4-r8`](results/20261206T191555Z-qwen4-r8) | Image r8, the served image: bake record. From its qualify boot (20261206T201056Z): the vLLM boot log, host memory snapshot, two gate runs (`gate-r8`: 84 pass and one WARN; `gate-r8-rerun`: PASS 85/0/0) and three qualify runs (below). Also on the r8 image: identity, the known-answer and prefill probes, and decode-agreement runs with decode logprobs (`decode-agree-r8-lp-*`). From a canary boot of the r8 image (`FLAN_GDN_REPLAY_CANARY=1`, files `*-r8c*`): gate, known-answer, count, sampled, prefill and decode-agreement probes. On the r7 image the same evening: decode-agreement runs without (`decode-agree-r7-run*`) and with decode logprobs (`decode-agree-r7-lp-*`), and a repeat qualify on its own boot (`qualify-r7-repeat`). |
| [`20261206T215653Z-qwen4-ceiling-diag`](results/20261206T215653Z-qwen4-ceiling-diag) | A boot of the served r8 image that ran qualify four times while the engine's counters were read every 0.5 s: receipts and tables (`qualify-1`..`-4`, no gate attached, so serve-kit marks them unpublishable), `metrics.txt.gz`, `serve.log.gz`, `runs.tsv`, and `summary.txt` from [`ceiling_diag_summary.py`](ceiling_diag_summary.py) (above). |
| [`20261206T223157Z-qwen4-kvn4`](results/20261206T223157Z-qwen4-kvn4) | Release r9 before serving: the qualify boot of the r8 image with NVFP4 KV (boot log `boot-r8n4.log`, host memory `host-mem-r8n4.txt`, gate `gate-r8n4` PASS 85/0/0, `prefill-r8n4.jsonl`, `qualify` with the gate attached, `identity`, `kl-r8n4.json.gz` and its comparison, `decode-agree-r8n4-lp-run1`/`-run2`, and `qualify-2` with `metrics.txt.gz`, `runs.tsv` and `summary.txt`), and two fp8 boots of the same image around it: `boot-fp8.log`, `host-mem-fp8.txt`, the KL reference `kl-ref-fp8` and `decode-agree-fp8-lp` before; `boot-fp8b.log`, `host-mem-fp8b.txt` and `kl-fp8b` with its comparison after ([above](#release-r9-nvfp4-kv)). |
| [`20261207T004752Z-qwen4-r9`](results/20261207T004752Z-qwen4-r9) | The vLLM logs of the two served boots of r9 through this repository's launcher (`serve-boot1.log.gz` from 00:47:52 UTC, `serve-boot2.log.gz` from 01:01:30 UTC): KV pool 2,618,606 and 2,620,023 tokens, engine initialization 77.74 s and 72.84 s, ready to accept requests 3 min 13 s and 3 min 6 s after the first log line. |
| [`20261206T1916Z-qwen4-gdn-replay-v2b`](results/20261206T1916Z-qwen4-gdn-replay-v2b) | The same microbenchmark repeated on both cards, with the sizes where replay pays read by tokens per launch. |
| [`20261207T0109Z-qwen4-gemm-widths`](results/20261207T0109Z-qwen4-gemm-widths) | `docker/generators/midm_gemm_bench.py` at the verify widths between the 32-, 40- and 80-row tables (`round1/`, one card each: `bench-gpu*.log` with the `BEST` lines, `bench-gpu*.jsonl.gz` with every measurement), and `midm-pick.txt`, the table entries picked from it: the r10 width tables ([below](#verify-width-and-drafter-gemm-microbenchmarks)). |
| [`20261207T033957Z-qwen4-skinny-drafter`](results/20261207T033957Z-qwen4-skinny-drafter) | The DFlash2 drafter's linears on vLLM's skinny GEMM before baking: the plan microbenchmark on both cards (`bench-gpu*.jsonl`, `.log` with the `PLAN` lines the r10 generator reads; [below](#verify-width-and-drafter-gemm-microbenchmarks)), `check.txt` (a CPU check of the generated plans module for each `FLAN_SKINNY_DRAFTER` value), and the vLLM log of the `sdr` screen arm's boot (`sdr-boot.log.gz`, from 03:39:57 UTC) with its plan-hit lines (`sdr-boot-grep.txt`). |
| [`20261207T041141Z-qwen4-r10`](results/20261207T041141Z-qwen4-r10) | Image r10, the served image: bake record. From its qualify boot (20261207T041150Z): the vLLM boot log and `boot-grep.txt`, gate PASS 85/0/0, qualify, identity, prefill, known-answer, count and decode-agreement probes, and `jit-after-probes.txt` ([above](#release-r10)). |
| [`20261207T0438Z-qwen4-gdn-slots-suite`](results/20261207T0438Z-qwen4-gdn-slots-suite) | The protocol test of the r11 state-slots kernel on GPU 0 inside the r10 image, before baking: `bench-gpu0.jsonl` and `.log` ([below](#gated-deltanet-state-slots-and-the-conv-tile)). |
| [`20261207T0740Z-qwen4-conv1d`](results/20261207T0740Z-qwen4-conv1d) | The microbenchmark of the Gated DeltaNet conv update's channel tile on GPU 0 inside the r10 image: bit-identity against the image's tile and per-launch times by batch size, from which the r11 table was picked ([below](#gated-deltanet-state-slots-and-the-conv-tile)). |
| [`20261207T0949Z-qwen4-decode-state`](results/20261207T0949Z-qwen4-decode-state) | The padded two-turn probe on three fresh boots: r10, r10 with GDN replay off (`FLAN_GDN_REPLAY=`, r7's Gated DeltaNet path) and r10 with `FLAN_GDN_SLOTS=1` and the r11 slots overlay (r11's Gated DeltaNet code without its conv tile), three runs at 16 streams and one at 4 each ([below](#two_turn_probepy)). |
| [`20261207T101115Z-qwen4-r11`](results/20261207T101115Z-qwen4-r11) | Image r11, the served image: bake record. From its qualify boot (20261207T101125Z): the vLLM boot log and `boot-grep.txt`, gate PASS 85/0/0, qualify, identity, prefill, known-answer, count, decode-agreement and two-turn probes, and `jit-after-probes.txt` ([above](#release-r11)). |
| [`20261207T143908Z-qwen4-r11-q3`](results/20261207T143908Z-qwen4-r11-q3) | A second qualify boot of release r11 (r11 image, NVFP4 KV) through the launcher, measured with sonde-llm at commit `00c251d`: the vLLM boot log (`boot-r11q3.log.gz`, from 14:39:08 UTC), gate PASS 85/0/0 (`gate-r11q3`), the prefill probe (`prefill-r11q3.jsonl`), qualify with the gate attached (the README's receipt, `qualify.json`, created 14:42:20 UTC: floor cells on writing and reasoning prompts, prefill ramp with 256 decoded tokens per step) and identity ([above](#release-r11)). |
| [`20261207T190025Z-qwen4-r12`](results/20261207T190025Z-qwen4-r12) | Image r12, the served image: bake record. From its qualify boot (20261207T185709Z): the vLLM boot log and `boot-grep.txt`, gate PASS 85/0/0, qualify (sonde-llm `dbebb18`), identity, prefill probe, known answers, counting with and without churn, the two-turn probe at 16 streams and decode agreement twice. |
| [`20261207T223234Z-qwen4-imgcap`](results/20261207T223234Z-qwen4-imgcap) | Image preprocessing on the Rust and Python frontends (named by the run's start; the files record no time): three boots of the r12 image, `img128` and `img64` (Rust frontend, caps 128 and 64) and `img128py` (Python frontend, cap 128), each with `boot-grep-<arm>.txt` and `probe-<arm>.jsonl` from `image_cap_probe.py` ([above](#python-frontend-against-the-rust-frontend)). |
| [`20261207T224349Z-qwen4-r12-kl-bf16`](results/20261207T224349Z-qwen4-r12-kl-bf16) | Release r12 against BF16 (above): the boot log, `kl score` on the frozen corpus (`kl-r12b.json.gz`, `kl-r12b-vs-bf16.*`) against the BF16 record (`kl-ref-bf16.json.gz`), the BF16-sampled comparison (`kl-sampled-r12b-vs-bf16.*`), and both corpora's BF16 floors (`kl-bf16b-vs-bf16.*`, `kl-sampled-bf16b-vs-bf16.*`). |
| [`20261207T232346Z-qwen4-frontend`](results/20261207T232346Z-qwen4-frontend) | Checks on the `r12py` screen boot (the r12 image on the Python frontend), after its blocks (named by the start of the effort check; the files record no time): `efforts-r12py.jsonl` (each `reasoning_effort` value), `images-r12py.jsonl` (`image_cap_probe.py` at the cap of 16) and `r12py-boot-grep.txt` ([above](#python-frontend-against-the-rust-frontend)). |
| [`20261208T010733Z-qwen4-r13`](results/20261208T010733Z-qwen4-r13) | Image r13, the served image: bake record. From its qualify boot (20261208T010331Z): the vLLM boot log and `boot-grep.txt`, `container-env.txt`, gate PASS 86/0/0, qualify (sonde-llm `b97f9fd`), identity, prefill probe, known answers, counting with and without churn, the two-turn probe at 16 streams, decode agreement twice and the image probe at the cap of 64. |
| [`20261208T013911Z-qwen4-4o6-kl-bf16`](results/20261208T013911Z-qwen4-4o6-kl-bf16) | The r14 checkpoint against BF16 ([above](#kl-against-bf16-on-the-r14-checkpoint)): the quantizer's report (`convert-report.json`), the boot log of the r12 image on that checkpoint, its pool and container records, `kl score` on the frozen corpus (`kl-r12q46b.json.gz`, `kl-r12q46b-vs-bf16.*`) against the r12 directory's BF16 record, the BF16-sampled comparison (`kl-sampled-r12q46b-vs-bf16.*`), and counting to 2,500 in 12 streams three times. |
| [`20261208T030647Z-qwen4-r14-confirm`](results/20261208T030647Z-qwen4-r14-confirm) | Fresh boots of r14 and r13 under sonde-llm `b97f9fd`: three strict gates and two counting runs each, the container records, and on two more boots the image-ingest question 20 times per release (`ingest-len-*.jsonl`, [above](#reasoning-length-on-the-image-ingest-question)). |
| [`20261207T202241Z-qwen4-bf16-margin`](results/20261207T202241Z-qwen4-bf16-margin) | The BF16 model's known-answer margins ([above](#the-chat-canberra-near-tie)), on another machine: `margin-qwen4-35b-bf16.jsonl` from `known_answer_rate.py`, the container record and the boot's argument, frontend and KV lines (`boot-summary-bf16.txt`). `Qwen/Qwen4-35B-A3B` at revision `849378c8` in BF16, tensor parallel 4 on the upstream `vllm/vllm-openai:qwen4` image, eager. |
| [`20261208T071852Z-qwen4-r14`](results/20261208T071852Z-qwen4-r14) | Release r14: from its qualify boot (20261208T071520Z), the vLLM boot log and `boot-grep.txt`, `container.txt` and `container-env.txt`, gate PASS 86/0/0, qualify (sonde-llm `0eb5501`), identity, prefill probe, known answers, counting with and without churn, the two-turn probe at 16 streams, decode agreement twice and the image probe at the cap of 64. No bake record: r14 runs the r13 image. |
| [`20261208T094105Z-qwen4-fp8-kl-bf16`](results/20261208T094105Z-qwen4-fp8-kl-bf16) | The r15 checkpoint against BF16, with r14's as the same-day control ([above](#kl-against-bf16-on-the-r15-checkpoint)): in `p10/` and `r14/`, the boot log of the r13 image on that checkpoint, its pool line, `kl score` on the frozen corpus (`kl-<arm>.json.gz`, `kl-<arm>-vs-bf16.*`) against the r12 directory's BF16 record and the BF16-sampled comparison (`kl-sampled-<arm>-vs-bf16.*`); `p10/layers.txt` lists the FP8 layers. |
| [`20261208T112112Z-qwen4-r15`](results/20261208T112112Z-qwen4-r15) | Release r15, the served release: from its qualify boot (20261208T111752Z), the vLLM boot log and `boot-grep.txt`, `container.txt` and `container-env.txt`, gate FAIL 85/1/0, qualify (sonde-llm `0eb5501`), identity, prefill probe, known answers, counting with and without churn, the two-turn probe at 16 streams, decode agreement twice and the image probe at the cap of 64; from a second boot (`container-qwen4-35b-r14p10.txt`), the known-answer margins and three counting runs. No bake record: r15 runs the r13 image. |
| [`20261208T164832Z-qwen4-fp8-experts-check`](results/20261208T164832Z-qwen4-fp8-experts-check) | `tools/quant_fp8_experts.py` on layers 15-24 compared with `primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8` ([above](#fp8-experts-against-the-mixed-checkpoint)), on a workstation CPU: the quantizer's `report.json` and `SHA256SUMS`, `compare.py`, its output `compare.jsonl` and the Hub's record of the mixed checkpoint's files (`mixed-api.json`). |
| [`20261209T020004Z-qwen4-bundle`](results/20261209T020004Z-qwen4-bundle) | r16's screen, 2026-12-09 from 01:00 UTC: arms `r15e`, `sva` and `svb` (below), one boot each, four blocks per arm (`<arm>-b<n>.json` with the GPU identifier fields removed, and their printed `.txt`), the verdicts of `sva` and `svb` against `r15e` (`verdicts.txt`), and decode agreement twice and the two-turn probe on each arm's boot. |
| [`20261209T033123Z-qwen4-r16`](results/20261209T033123Z-qwen4-r16) | Release r16: from its qualify boot, the vLLM boot log and `boot-grep.txt`, `container.txt` and `container-env.txt`, gate PASS 86/0/0, qualify (sonde-llm `3c45ab4`, created 02:34:31 UTC), identity, prefill probe, known answers, counting with and without churn, the two-turn probe at 16 streams, decode agreement twice, the image probe at the cap of 64, and the KL score reports against BF16 (`kl-r16-*`, `kl-sampled-r16-*`). |
| [`20261209T191202Z-qwen4-r17-main`](results/20261209T191202Z-qwen4-r17-main) | The r17 image with argmax drafts, the vLLM main rebase before sampled drafts ([above](#release-r17)): the same file set as the r17 directory, without the sparse-q lines, from its boot at 19:08:56 UTC; qualify created 19:12:02 UTC. |
| [`20261210T054456Z-qwen4-sparse-q`](results/20261210T054456Z-qwen4-sparse-q) | Sampled against argmax drafts on the r17 image ([above](#sampled-drafts-against-argmax-drafts)): `screen/` and `reverse/screen/`, the code screens in both boot orders (printed blocks, summaries, verdicts, each arm's boot lines, arguments, environment, pool and sparse-q counters, the Gate 3 shadow-verifier boot); `qualify/`, the steady-state thinking pair (`b3-qwen4-35b-r17/`, `b4-qwen4-35b-sq/`: every row, warm-up and /metrics samples, plus each boot's arguments, environment, mounts, pool and sparse-q lines), the mixed-turn pair's summary, the identity comparison and the settings mix with its first attempt. |
| [`20261210T132648Z-qwen4-r17`](results/20261210T132648Z-qwen4-r17) | Release r17, the served release ([above](#release-r17)): from its qualify boot (container started 13:23:40 UTC), the vLLM boot log and `boot-grep.txt`, `capacity.txt`, `container.txt`, `container-env.txt` and `container-flan-env.txt`, gate PASS 87/0/0, qualify (sonde-llm `0d9688c`, created 13:26:48 UTC), identity, prefill probe, known answers, counting with and without churn, the two-turn probe at 16 streams, decode agreement twice, the image probe at the cap of 64, `jit-after-probes.txt`, the sampled-draft boot and counter lines, and the KL score reports against BF16 (`kl-sq-*`, `kl-sampled-sq-*`). |
| [`20261210T133731Z-qwen4-r17-argv`](results/20261210T133731Z-qwen4-r17-argv) | `compare-argv.sh` and its output: the `docker run` argument lists `scripts/serve.sh` builds for r17 and r16 images with a stub `docker`, compared with the measurement host's launcher for image `2926befc` and with the served engine's logged non-default arguments (`compare.txt`). |

### Screen arms

| Arm | Configuration | Base in its verdicts |
| --- | --- | --- |
| `p74` | the r4 recipe, unchanged (a boot that also ran the profiler) | — |
| `hc` | r4 + the SM120 split-K table for the hyper-connection down-projection | `p74` |
| `hg` | `hc` + the 32/40/80-row verify GEMMs on the CuTe split-K kernel | `p74`, `hc` |
| `hgw` | `hg` + the drafter's window-trimmed split-KV attention: the configuration baked as r5 | `p74`, `hg` |
| `lq4` | r4 + the drafter's candidate pass on an nvfp4 copy of the lm_head | `p74` |
| `bss` | r4 + batch-sharded sampling | `p74` |
| `t` | r5 + Triton split-K for the verify GEMMs the CuTe kernel does not win | `r5` |
| `s5` | r5 + `lq4` + `bss` | `r5` |
| `s5t` | `s5` + `t`: the configuration baked as r6 | `r5`, `s5` |
| `r6img` | the r6 image | `r5`, `s5t` |
| `cand` | r6 + candidate-exchange sampling | `r6img` |
| `qr` | r6 + the drafter's K + 1 query rows | `r6img` |
| `s7` | r6 + `cand` + `qr`: the configuration baked as r7 | `r6img`, `cand` |
| `r7img` | the r7 image | — |
| `gr` | r7 + Gated DeltaNet state replay at 5 to 16 running requests (the r8 overlay mounted, its switches as the r8 image sets them) | `r7img` |
| `r8img` | the r8 image | `r7img` |
| `r8f` | the r8 image with fp8 KV, as served before r9 (boot 20261206T231714Z) | — |
| `kvn4` | the r8 image with NVFP4 KV: the configuration served as r9 (boot 20261206T233408Z) | `r8f` |
| `r9w` | release r9 unchanged, on the mid-width profile (boot 20261207T021529Z) | — |
| `midw` | r9 + the split-K tables at every verify width, the r10 `low_latency_gemm.py` (boot 20261207T023149Z) | `r9w` |
| `r9s` | release r9 unchanged (boot 20261207T031715Z) | — |
| `sdr` | r9 + the drafter's skinny-GEMM plans and warmup, the r10 `skinny_gemm_plans.py` and `kernel_warmup.py` with `FLAN_SKINNY_DRAFTER=1` (boot 20261207T033943Z) | `r9s` |
| `r10v` | release r10 unchanged (boot 20261207T074530Z) | — |
| `cvb` | r10 + the conv update's channel tile by batch size, the r11 `causal_conv1d.py` with `FLAN_CONV1D_BLOCK_N=1-2:32,4-4:64,16-16:128` (boot 20261207T080826Z) | `r10v` |
| `r10g` | release r10 unchanged (boot 20261207T084232Z) | — |
| `gs` | r10 + the r11 state-slots files with `FLAN_GDN_SLOTS=1` (boot 20261207T090509Z) | `r10g` |
| `r11s` | release r11 unchanged (boot 20261207T103410Z) | — |
| `nosk` | r11 + the r12 `fused_humming_moe.py` with `FLAN_HUMMING_W13_NO_STREAM_K=1` (boot 20261207T105338Z) | `r11s` |
| `r12c` | release r12 unchanged, Rust frontend (boot 20261207T224712Z) | — |
| `r12py` | release r12 with `VLLM_USE_RUST_FRONTEND=0`, the frontend r13 serves (boot 20261207T230522Z) | `r12c` |
| `q14` | release r14 unchanged (boot 20261208T084002Z) | — |
| `p10` | release r14 with FP8 experts on layers 15-24: release r15 (boot 20261208T105624Z) | `q14` |
| `r15e` | release r15 unchanged (boot 20261209T010008Z) | — |
| `sva` | r15 + PLE without a draft-block reservation (#72629), the small-M hyper-connection kernel (#71783), its SM120 split-K plans (#72560) and one drafter K/V launch (#72422) (boot 20261209T012730Z) | `r15e` |
| `svb` | `sva` + the drafter on TRITON_ATTN window segments (#72146): the configuration served as r16 (boot 20261209T015443Z) | `r15e` |
| `sq0` | the r17 image with the sparse-q files mounted and the sampled-draft fields left out: argmax drafts (boots 20261210T054456Z and 20261210T064835Z) | — |
| `sq` | the r17 image with sampled drafts: release r17 (boots 20261210T055711Z and 20261210T063555Z) | `sq0` |

The `r5` blocks of the round-6 verdicts are those of the r5 image (`confirm-r5-b0`/`-b1` in the r5 directory). `r7img` ran on two boots: the `gr` verdict compares against the blocks of the first boot (20261206T175220Z), kept in [`r7img-20261206T175220Z/`](results/20261206T085640Z-qwen4-screens/r7img-20261206T175220Z) with that boot's prefill probe; the `r7img-b0` to `-b2` files beside the verdicts are the second boot's (20261206T192409Z), which the `r8img` verdict compares against. The arms `r9w`, `midw`, `r9s` and `sdr` each drew their own all-reduce tactics at boot; r10 pins one table, and the r10-based arms load it. The `measure` receipts behind each block (`<arm>-b0.json`, `-b1.json`) are not included: they record the cards' hardware serial identifiers. Their printed tables are the `.txt` files, and the verdicts were computed from the receipts before archiving.

## Probes

Standard library only, against a running server on the loopback port without an API key. Run them with `python3 -I`.

### `prefill_probe.py`

Cold prefill rate, alone and beside decoding streams: each rep sends a salted prompt of 24,000 words (`--ctx 32000`; about 24,050 tokens) with `max_tokens` 1, and records prompt tokens over time to first token; with `--bg 4`, four background streams decode throughout and the probe records their longest gap between output frames during the prefill. Every `prefill-*.jsonl` here was produced by

```bash
for bg in 0 4; do python3 -I bench/prefill_probe.py --base http://127.0.0.1:18022 --ctx 32000 --reps 3 --bg $bg --tag <arm>; done
```

on the arm's own boot, after its screen blocks or after its gate. `prefill-r7.jsonl` ran on the r7 qualify boot, after the gate and before qualify. Alone it read 13,260 tok/s median, against 23,378 to 23,798 on every other archived boot; beside four streams its first run read 8,934 and the next two 19,837 and 19,808. The recorded explanation is kernels compiling at their first use on that boot, which these files do not measure. The README's prefill figure is qualify's own prefill cell, measured afterwards on the same boot. `prefill-r11q3.jsonl` ran on r11's second qualify boot, after the gate and before qualify: alone 23,510 tok/s median (reps 22,696, 23,510 and 23,593), beside four streams 19,609 (its first run 4,995, the next two 19,609 and 19,809).

### `known_answer_probe.py`

Repeats serve-kit's three greedy chat known-answer prompts (17 × 23, the capital of Australia, ELEPHANT reversed) and counts how often each answer matches serve-kit's regular expression, alone and beside other requests. It tells a near-tie that flips with the batch shape (such as `**Canberra**` in bold) from a recipe that answers differently.

| File | Arguments | Result |
| --- | --- | --- |
| `known-answer-r5.jsonl`, `known-answer-r6.jsonl` | `--n 10 --concurrency 1,4` | 60/60 each |
| `known-answer-candv.jsonl` | `--n 4 --concurrency 1,8` | 23/24: one `**Canberra**` at one stream |
| `known-answer-qrc.jsonl` | `--n 4 --concurrency 1,8` | 24/24 |
| `known-answer-r7.jsonl` | `--n 6 --concurrency 1,4,8` | 54/54 |
| `known-answer-grc.jsonl` (v2 directory), `known-answer-r8.jsonl` | `--n 6 --concurrency 1,4,8` | 54/54 each |
| `known-answer-r8c.jsonl` | `--n 6 --concurrency 1,4,8` | 53/54: one `**Canberra**` at one stream, where replay is off |
| `known-answer-r10.jsonl` | `--n 12 --concurrency 1,4` | 71/72: one `**Canberra**` at one stream |
| `known-answer-r11.jsonl` | `--n 12 --concurrency 1,4` | 70/72: one `**Canberra**` at one stream and one at four |

### `known_answer_rate.py`

Sends the same three greedy chat prompts `--n` times each, one at a time, with `logprobs` and `top_logprobs` 5, and records per request the answer, whether it matches the gate's regular expression, and the top five candidates for the first answer token with their logprobs; a summary line per prompt gives the answers and the median gap between the chosen first token and the next candidate. It measures how far a near-tie such as `Canberra` against `**Canberra**` sits from the tie.

| File | Arguments | Result |
| --- | --- | --- |
| `margin-qwen4-35b-r14p10.jsonl` (r15 directory) | `--n 8` | `chat-canberra` 0/8: `**Canberra**`, `**` ahead of `Can` by 0.625 nats; the other two prompts 8/8 each |
| `margin-qwen4-35b-bf16.jsonl` (BF16 margin directory) | `--n 8` | 24/24: `Canberra`, `Can` ahead of `**` by 0.125 nats |

### `sampled_probe.py`

Sends a shuffled mix of sampling classes at once (the checkpoint's default sampling, greedy, top-k 20/64/200/300 at T 0.7, top-p 0.8 and 0.95, min-p, `min_tokens`, logprobs, presence penalty, a JSON schema), so a verify boot compares candidate-exchange sampling with the batch-sharded sampler on real logits for every class. The comparison's result is in the server log's counters (`serverlog-*.txt`); the probe's own output shows that every request completed.

| File | Arguments | Result |
| --- | --- | --- |
| `sampled-probe-candv.jsonl`, `sampled-probe-qrc.jsonl` | defaults: `--rounds 6 --concurrency 16`, 13 classes | 77/78 completed each; the one error is the `min_tokens` class asking for 300 tokens in a request whose `max_tokens` was below that, which the server refuses (HTTP 400). The probe now asks for 150. |
| `sampled-probe-r7.jsonl` | `--rounds 3 --concurrency 8`, 13 classes | 39/39 |
| `sampled-probe-grc.jsonl` (v2 directory), `sampled-probe-r8c.jsonl` | `--rounds 3 --concurrency 16`, 13 classes | 39/39 each |
| `sampled-verify-c2.jsonl`, `-c4`, `-c8` | `--rounds 3 --concurrency 2`, `4`, `8`, `--classes defaults,greedy,k20_t07,k64_t07,p08,p095,minp` | 21/21 each |

### `count_probe.py`

Long greedy counting streams at once: each stream counts from 1 to M, one number per line, after a filler prefix of a different length, so decode crosses Gated DeltaNet's 2,240-token block boundaries at a different step in every stream. With `churn:<seconds>`, stream i starts i × that many seconds in and counts to a length between M / 4 and M, so streams start and finish all the time and the number of running requests crosses 4 ↔ 5, the lower edge of r8's replay range, while replayed tokens are outstanding.

| File | Arguments | Result |
| --- | --- | --- |
| `count-probe-qrc.jsonl` | `8 1500` | 8/8 exact |
| `count-probe-grc.jsonl`, `count-probe-r8c.jsonl` | `12 2500` | 12/12 exact each |
| `count-probe-grc-c6.jsonl` | `6 1500` | 6/6 exact |
| `count-probe-r8c-churn.jsonl` | `24 1500 churn:2.5` | 24/24 exact |
| `count-r10-12-2500.jsonl` | `12 2500` | 12/12 exact |
| `count-r10-16-2500-churn20.jsonl` | `16 2500 churn:20` | 16/16 exact |
| `count-r11-12-2500.jsonl` | `12 2500` | 12/12 exact |
| `count-r11-16-2500-churn20.jsonl` | `16 2500 churn:20` | 16/16 exact |

### `decode_agree.py`

Checks that speculative decode on a running server emits the tokens the model itself ranks first, a check that a NaN canary cannot make (a finite but wrong state would shift the next tokens' distribution; prefill never takes the replay path). Phase 1 sends N greedy chat requests (code and prose prompts, reasoning off) at `--concurrency`, so the server runs 5 to 16 requests per step and the tail walks the count down through every size; each response returns its prompt and completion token IDs, and with `--decode-logprobs` each token's logprob as decode computed it. Phase 2 resends each prompt + completion, one request at a time, as a `/v1/completions` prompt with `prompt_logprobs=1`: per completion token, its rank under prefill (1 = prefill's argmax) and its logprob. Agreement compares each run's own text, so it carries the trajectories' noise. The logprob gap (`gap_mean`, `gap_p99`: decode's logprob against prefill's for the same token) compares two computations of the same tokens and does not. Decode reads the KV cache (fp8, or NVFP4 on r9's 10 attention layers) and reduces in another order than prefill, so neither number is 0 or 100 % on a correct engine; compare runs against a repeat of the control.

All runs: `--n 32 --concurrency 16 --max-tokens 384`; the `-lp` runs add `--decode-logprobs`.

| Files | Image | Agreement (%) | Gap mean | Gap p99 |
| --- | --- | ---: | ---: | ---: |
| `decode-agree-r7-run1`, `-run2` | r7 | 94.97, 95.20 | — | — |
| `decode-agree-r8c-run1`, `-run2` | r8, canary boot | 94.80, 94.57 | — | — |
| `decode-agree-r8-lp-run1`, `-run2` | r8 | 94.93, 94.69 | 0.0800, 0.0797 | 1.111, 1.111 |
| `decode-agree-r7-lp-run1`, `-run2` | r7 | 95.12, 94.43 | 0.0816, 0.0870 | 1.167, 1.210 |
| `decode-agree-fp8-lp` (kvn4 directory) | r8, fp8 KV, the evening of r9's runs | 94.63 | 0.0844 | 1.138 |
| `decode-agree-r8n4-lp-run1`, `-run2` (kvn4 directory) | r9: r8 with NVFP4 KV | 94.18, 94.24 | 0.0955, 0.0974 | 1.324, 1.461 |
| `decode-agree-r10-lp-run1`, `-run2` (r10 directory) | r10, NVFP4 KV | 94.03, 94.17 | 0.0993, 0.0976 | 1.433, 1.381 |
| `decode-agree-r11-lp-run1`, `-run2` (r11 directory) | r11, NVFP4 KV | 93.77, 94.14 | 0.1031, 0.1029 | 1.577, 1.503 |

### `two_turn_probe.py`

Checks that a second turn served from the prefix cache equals the same turn served cold, the path that reads the Gated DeltaNet state checkpoints written during decode. Under prefix caching the engine stores a state checkpoint at each 2,240-token block boundary; a boundary crossed during decode gets its checkpoint from the decode-time kernel, and its only reader is a later request that extends past it. Turn 1 counts to 1,500 after a filler of a different length per stream, so decode crosses at least two boundaries at a different step in every stream; turn 2 resends turn 1's prompt and output as token ids plus a follow-up question, once on the cache and once with a fresh `cache_salt` per stream. A stream passes when both sends give the same tokens and the cached send reads at least the blocks up to turn 1's end; `max_dlp` is the largest difference in top-1 logprob between the two sends, which can show a state error that equal tokens hide. The docstring has the details; `--selftest` runs without a server.

`TWO_TURN_FOLLOW_PAD=N` puts N filler words before the follow-up question. With the DFlash2 drafter's 2,048-token window, a decode-written checkpoint is read only when turn 2 extends at least 2,047 tokens past it, so the unpadded run on the r11 qualify boot (`two-turn-r11-n16.jsonl`) read only the prompt's blocks and fails its hit check while its 16 streams agree; the runs in `qwen4-decode-state` use `TWO_TURN_FOLLOW_PAD=2600`.

| Files (`qwen4-decode-state`) | Configuration | Streams with equal tokens | Read every decode-written block | Largest `max_dlp` |
| --- | --- | ---: | ---: | ---: |
| `two-turn-r10-*` | release r10 | 52/52 | 52/52 | 0.0076 |
| `two-turn-r10nr-*` | r10 with GDN replay off | 52/52 | 52/52 | 0.0040 |
| `two-turn-gs-*` | r10 with the r11 state slots | 52/52 | 52/52 | 0.036 (2 of 52 streams above 0.01) |

Each configuration: three runs at 16 streams and one at 4, `two_turn_probe.py <base> 16 1500` and `<base> 4 1500`, on its own fresh boot (2026-12-07, 09:49 to 10:10 UTC).

### `image_cap_probe.py`

Screenshot histories against the per-prompt image cap: each step sends one conversation of N user turns, each holding one PNG screenshot (WxH, one colour of six, its first pixels random so that neither the prefix cache nor the encoder cache can reuse an image) followed by an assistant `Noted.`, then asks the colour of screenshot N (`reasoning_effort` `none`, temperature 0, streamed). Each step records the status, prompt tokens, time to first token, whether the answer names the colour, the host's available memory (its drop during the step) and the cards' memory; `--repeat` sends the step again, identical, for the time to first token of a history the server has seen; per-process CPU seconds show where the time goes. Steps above the cap expect the cap's 400. `--bg K` keeps K other streams decoding; every archived run used `--bg 0`. `--selftest` checks the image encoding and the classification without a server.

| File | Arguments | Result |
| --- | --- | --- |
| `probe-img128.jsonl`, `probe-img64.jsonl`, `probe-img128py.jsonl` (imgcap directory) | `--cap 128` or `64 --bg 0 --repeat --ladder 1280x800:1,4,16 --ladder 1920x1080:1,4` | 5/5 each ([above](#python-frontend-against-the-rust-frontend)) |
| `images-r12py.jsonl` (frontend directory) | `--cap 16 --bg 0 --repeat --ladder 1280x800:1,4,16,17` | 4/4: 17 screenshots returned the cap's 400 |
| `images-r13.jsonl` (r13 directory) | `--cap 64 --bg 0 --repeat --ladder 1280x800:1,16,32,64` | 4/4 |
| `images-r14.jsonl` (r14 directory) | `--cap 64 --bg 0 --repeat --ladder 1280x800:1,16,32,64` | 4/4 |

### `ingest_len_probe.py`

How long the served model reasons before answering the gate's image-ingest question: N user turns, each one solid red 1280x800 PNG and "Screenshot k of the app.", each answered "Noted.", then "What color were all the screenshots? One word.", sent non-streamed with the server's default sampling and reasoning effort and `--max-tokens` (default 1,024) in place of the gate's budget. Per sample it records the completion tokens, the content, whether the content is `red` (the gate's rule: the trimmed word, case and trailing punctuation ignored) and whether it would pass at 64 tokens; a summary line gives the median and p90 completion tokens. It sends identical images where the gate salts each, so the prefix cache serves every sample after the first.

| File | Arguments | Result |
| --- | --- | --- |
| `ingest-len-r14.jsonl`, `ingest-len-r13.jsonl` (r14 confirm directory) | `<base>/v1 r14` or `r13`, defaults (`--n 20 --images 16 --max-tokens 1024 --concurrency 4`) | `red` 20/20 and 18/20; median 64.5 and 52.5 completion tokens |

## Gated DeltaNet replay microbenchmark

`bench-gpu*.jsonl` and `.log` in the `qwen4-gdn-replay-v2` and `-v2b` directories come from the author's microbenchmark (not included), run inside the recipe's vLLM image on one idle card. It imports the r8 kernel by the generator's text (`kernel_sha256` `8741f897…` in each header, the first 16 hex digits of the r8 overlay file's SHA-256), vLLM's CUDA op, its Triton port and its generic spec-decode path.

- **Timing** (`sweep`, `TILE` rows): per running-request count and drafted-token count, every tile (value rows / warps / stages) of the replay kernel on cold and warm caches; the fastest cold tile per size makes a tile table (r8 sets the v2 run's as `FLAN_GDN_REPLAY_TILES`; v2b's tables differ from it at two sizes on each card), and the range is the sizes where that tile is faster than the CUDA op's time measured inside the engine. At 16 requests × 5 tokens: 28.3 µs against 45.3 µs; at 8 × 5: 15.2 to 15.5 µs against 19.3 µs. The `GDNREPLAY_VERDICT` line gives the range: 5 to 16 in the v2 run and v2b's GPU 0 run, 4 to 16 in v2b's GPU 1 run; r8 serves 5 to 16.
- **Protocol** (`PROTOCOL` row): a toy engine with vLLM's state-slot protocol runs 4,000 steps (requests joining and finishing, prefix-cache hits, block boundaries, random acceptance), once with the replay kernel forced to write every state and once lazy with the canary on; steps outside the range run vLLM's own kernels after `materialize_all`, as in the engine. `result: pass` means outputs and accepted states were bit-identical at every step. `class_vs_U` compares, on the same inputs, vLLM's Triton port (`tport`, on the steps whose tile is the port's: 0 mismatches in 140, 102 and 93 steps) and its CUDA op (`cuda`: at most 36, 55 and 53 ulp of each state's largest element in the three runs) with the forced-eager replay kernel.

## Gated DeltaNet state slots and the conv tile

Both ran inside the r10 image on GPU 0 of the idle measurement host, before baking r11, with the author's scripts (not included).

- **State-slots protocol test** (`qwen4-gdn-slots-suite`): a toy engine with vLLM's state-slot protocol, two KV-cache groups and the worker's block-boundary copies runs 600 steps per case: 1 to 4 and 5 to 16 running requests alternating every 20 steps, chunked prefill, prefix-cache hits, preemption and resume, finished blocks reused and filled with NaN. Each step runs the slots kernel, its log and the worker's copies, and r8's replay kernel forced to write a state per token from each request's exact state; `result: pass` means the outputs, running states, accepted states and checkpoint blocks were bit-identical at every step and nothing was non-finite. Seeds 0, 1 and 2 pass; four injected faults (`collapse-live`, `boundary-live`, `owner`, `view8`: the copies or a log read from the wrong place) fail, as they must.
- **Conv tile** (`qwen4-conv1d`): the image's `causal_conv1d_update` at the served shape (4,096 channels per card, width 4, 8 rows per sequence at 1 to 4 sequences and 5 at 16), every tile from 16 to 256 channels per program against the image's launch at 1, 2, 4 and 16 sequences, compared with `torch.equal` and timed by CUDA graph replay on cold and warm caches. Every tile was bit-identical to the image's launch (`all_bitwise: true`). Per launch on a cold cache, the picked tile against 256: 2.77 against 3.32 µs at one sequence (32 channels), 2.60 against 3.42 at two (32), 2.80 against 3.22 at four (64) and 3.33 against 3.56 at sixteen (128).

## Verify-width and drafter GEMM microbenchmarks

Both ran inside the served vLLM image on one idle card each, with every weight streamed from DRAM (each timed call cycles through copies of the weight totalling at least 2.7 times the 96 MB L2), timed by CUDA graph replay, and every config checked against an fp32 reference.

- **Verify widths** (`qwen4-gemm-widths`, 2026-12-07 01:09 UTC): `midm_gemm_bench.py` over the dense BF16 linears the decode-GEMM router reaches, at 24, 25, 30, 35 and 45 to 75 rows in steps of 5, the CUDA graph sizes the served schedule verifies at between the 32-, 40- and 80-row tables (3 requests × 8 rows; 5 to 15 requests × 5 rows). `midm-pick.txt` keeps, per shape and row count, the CuTe split-K or Triton split-K config with at least 5 % less time per launch than cuBLAS (the split-K kernel on a tie within 3 %), with both times; `make_llgemm_midm_overlay.py` carries those entries as `MIDM_WIDTHS` and `TRITON_WIDTHS`. Example, the shared-expert gate/up (512 × 2048) at 24 rows: 5.16 µs on cuBLAS, 2.98 µs on the split-K kernel; the Gated DeltaNet `in_proj_qkvz` (6144 × 2048) at 24 rows: 17.50 against 16.02 µs on Triton.
- **Drafter linears** (`qwen4-skinny-drafter`): the plan microbenchmark over the drafter's four BF16 linears at 8 and 16 rows, cuBLAS, cuDNN through FlashInfer, a Triton split-K kernel and a sweep of vLLM's skinny GEMM configs; a `PLAN` line per shape lists the skinny configs that beat cuBLAS by more than 5 %, the rule of vLLM's own table. Per launch at 8 rows, cuBLAS against the chosen skinny config: `qkv_proj` (1280 × 2048) 11.56 against 4.24 µs, `o_proj` (2048 × 1024) 6.38 against 3.42, `down_proj` (2048 × 3072) 16.35 against 7.51, `fc` (2048 × 10240) 52.98 against 24.02; at 16 rows 11.61 against 5.81, 6.34 against 4.59, 16.56 against 9.51 and 53.58 against 28.75 µs.

## Server log extracts

The r7 overlays log one line per rank at boot and counter lines while they run; the `serverlog-*.txt` files are those lines, taken from the container log unchanged. Their prefix is the marker the overlay files carry (see [docker/README.md](../docker/README.md)).

- `serverlog-candv.txt`, `serverlog-verify.txt`: candidate-exchange sampling in verify mode. Each counter line gives `[requests, mismatches]` per class: greedy, top-k, top-p (fp32 tier), top-p residual.
- `serverlog-qrc.txt`: the K + 1-row check: per running-request count, how many drafts matched the 8-row draft, and the mismatches at draft positions 1 to K.

## Release-history chart

The README chart plots the qualify receipts selected and labelled in [history-chart.json](history-chart.json), each pinned by its sha256 (and its KL report or boot log where one is used). From the repository root, this command regenerates the README figure and the 1600 × 900 SVG and PNG:

```sh
sonde-llm history bench/results --chart-spec bench/history-chart.json --chart-out docs/img
```
