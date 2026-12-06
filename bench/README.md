<!-- SPDX-License-Identifier: MIT -->

# Measurements

Every number in this repository's README and docs comes from a file under [`results/`](results), kept as the measuring tools wrote it. Each directory is named `<UTC timestamp>-<name>`; the timestamp is the earliest UTC time recorded in its files (a receipt's `created_utc`, a log line, a boot ID), or the time the files were archived when they record none. All measurements ran on 2026-12-05 and 2026-12-06 on one machine: two RTX 5090s (32,607 MiB each, stock 575 W and 600 W limits) on PCIe 5 x8/x8, a Ryzen 7 9800X3D and 64 GB of DDR5.

Most files come from serve-kit, the author's serving-qualification harness, which is not part of this repository: `bench --mode qualify` (`qualify.json`/`.txt`), `gate --replay --strict` (`gate-*.json`/`.txt`), `measure` (one block of a paired speed screen, `<arm>-b0.txt`/`-b1.txt`), `verdict` (`verdict-*.md`/`.json`), `identity record` and `identity compare` (`identity*.json`/`.txt`). Their files name the harness's own paths and the measurement host's name as recorded. The rest come from the four probes in this directory and from microbenchmarks, described below.

## What qualify measures

- **Floor** (`floor@c1`, `@c4`, `@c8`, `@c16`): Spec-Bench-style questions, one category after another, each behind a fresh filler prefix (about 2,100 prompt tokens, nothing cached), streamed at temperature 0; every request decodes 1,024 tokens (`min_tokens` forces the full length), so each new request pays its own prefill while the other streams decode. `floor-long@c16` replaces one of the sixteen streams with a stream resuming a long cached prompt, the load an agent with a long session adds.
- **Ceiling** (`ceiling@c1`, `@c16`): steady decode of 2,048 tokens on cached code prompts, one distinct prompt of about 65,000 tokens per stream.
- **Prefill**: one cold prompt of about 65,700 tokens, prompt tokens divided by time to first token, three requests.
- **Per-stream decode** is the median over streams of `(n - 1) / (t_last - t_first)`. **Aggregate decode** is the sum of the streams' rates while all of them decode together, measured, never the per-stream rate times the stream count. Time to first token (p50 and p99), engine step time and tokens per step are reported apart.
- The determinism check sends identical greedy requests and compares their token IDs. Gated DeltaNet has no batch-invariant mode in this vLLM, so the check is advisory for this model (see the README's caveats); serve-kit prints it as a WARN.

## Paired screens

A screen boots one arm (a configuration) and measures it in blocks, alternating with its base arm's blocks; `verdict` compares paired blocks shape by shape. Seven shapes: code and prose at one stream (2K context), code at 4, 8 and 16 streams with 32K context each, prose at 8 and 16 streams (2K context). `Step (%)` in a verdict is the mean log ratio of the stall-free engine step time, positive when the candidate's steps are shorter; `Tokens/step (%)` is the same ratio for accepted tokens per step, which moves with the greedy text the drafter sees from boot to boot. The served changes are all exact or lossless, so step time is the signal these screens were run for. Every screen here has two pairs; the verdict rule decides at three, so each verdict reads `MORE` and each shape `pending`. The README quotes the step column only.

## Directories

| Directory | Contents |
| --- | --- |
| [`20261205T232838Z-qwen4-mtp-candidate`](results/20261205T232838Z-qwen4-mtp-candidate) | Qualify of the unmodified `vllm/vllm-openai:qwen4` image with Qwen's recipe flags: the checkpoint's MTP layer drafting 3 tokens. The starting point. Gate WARN (82 pass, 2 warn), so serve-kit marks the receipt unpublishable. |
| [`20261206T005208Z-qwen4-dflash2-candidate`](results/20261206T005208Z-qwen4-dflash2-candidate) | First DFlash2 boot, the r4 overlays mounted on the unmodified image: qualify (unpublishable, gate WARN 82/0/2), gate report, greedy identity record and its comparison with the MTP candidate, prefill probe. |
| [`20261206T014641Z-qwen4-r4`](results/20261206T014641Z-qwen4-r4) | Image r4: bake record (image ID and the staged files' SHA-256), gate PASS 84/0/0, qualify, identity, prefill probe. |
| [`20261206T084745Z-qwen4-r4-profile-boot`](results/20261206T084745Z-qwen4-r4-profile-boot) | vLLM boot log and host memory snapshot of a boot of the r4 recipe (the screens' first control arm, `p74`): KV pool size, the n-gram embedding table's placement (`EngramConfig(cpu_offload=True, ...)`), host RAM. |
| [`20261206T085640Z-qwen4-screens`](results/20261206T085640Z-qwen4-screens) | Every paired screen behind rounds 5 to 7: `measure` blocks per arm, `verdict` files, and the prefill probe per arm. Arms below. |
| [`20261206T1009Z-qwen4-hc-midm-bench`](results/20261206T1009Z-qwen4-hc-midm-bench) | Microbenchmarks on one card each. GPU 0: the hyper-connection down-projection + SiLU kernel's split-K partitions at 8 to 80 rows against the image's SM100 table (the r5 table). GPU 1: `docker/generators/midm_gemm_bench.py`, cuBLAS against the CuTe split-K and Triton variants for the 32-, 40- and 80-row verify GEMMs (the r5 and r6 routes). |
| [`20261206T1055Z-qwen4-window-bench`](results/20261206T1055Z-qwen4-window-bench) | Microbenchmark of the drafter's sliding-window attention: upstream against FlashAttention-2 split-KV over a block table trimmed to the window, per layer, with exactness checks (the r5 schedule). `run1-*` is the first run, whose exactness verdict compared against the wrong copy of the upstream outputs; kept as recorded, the files without the prefix are the corrected run. |
| [`20261206T113746Z-qwen4-r5`](results/20261206T113746Z-qwen4-r5) | Image r5: bake record, gate PASS 84/0/0, qualify, identity (against r4 as `-vs-base` and against the MTP candidate), the confirmation blocks `confirm-r5-b0`/`-b1` and their verdicts against arms `hgw` and `p74`, prefill probes. |
| [`20261206T131659Z-qwen4-r6`](results/20261206T131659Z-qwen4-r6) | Image r6: bake record, gate PASS 85/0/0, qualify, identity, prefill probe, and the known-answer probe runs on r5 and r6 (below). |
| [`20261206T1613Z-qwen4-cand-sample`](results/20261206T1613Z-qwen4-cand-sample) | Candidate-exchange sampling (r7) before baking. `quick/` and `full/`: a two-card microbenchmark (of the same three files as the r7 overlay, by SHA-256) that runs both samplers on the same logits: per-class `[requests, mismatches]` (greedy, top-k, top-p, the top-p residual), 4 × 100,096 sampled draws compared, and the time saved per step. The rest: a verify boot (`FLAN_CAND_SAMPLE=verify`): gate, known-answer probe, sampled probe, prefill probe and the server log's verify counters. |
| [`20261206T1621Z-qwen4-qrows-check`](results/20261206T1621Z-qwen4-qrows-check) | The drafter's K + 1 query rows (r7) before baking: a check boot that ran the K + 1-row and the 8-row draft side by side and logged how often the drafts were identical; gate, known-answer, sampled and count probes, prefill probe, server log extract. |
| [`20261206T171703Z-qwen4-r7`](results/20261206T171703Z-qwen4-r7) | Image r7, the served image: bake record; from its qualify boot (20261206T172324Z) the vLLM boot log (`boot-qualify.log`: KV pool, memory per card, the n-gram table's placement) and host memory snapshot (`host-mem-qualify.txt`), gate PASS 85/0/0, qualify, identity, known-answer and sampled probes, prefill probe; and an earlier verify boot of the r7 image (`sampled-verify-c2`/`-c4`/`-c8`, `serverlog-verify.txt`). |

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

The `r5` blocks of the round-6 verdicts are those of the r5 image (`confirm-r5-b0`/`-b1` in the r5 directory). The `measure` receipts behind each block (`<arm>-b0.json`, `-b1.json`) are not included: they record the cards' hardware serial identifiers. Their printed tables are the `.txt` files, and the verdicts were computed from the receipts before archiving.

## Probes

Standard library only, against a running server on the loopback port without an API key. Run them with `python3 -I`.

### `prefill_probe.py`

Cold prefill rate, alone and beside decoding streams: each rep sends a salted prompt of 24,000 words (`--ctx 32000`; about 24,050 tokens) with `max_tokens` 1, and records prompt tokens over time to first token; with `--bg 4`, four background streams decode throughout and the probe records their longest gap between output frames during the prefill. Every `prefill-*.jsonl` here was produced by

```bash
for bg in 0 4; do python3 -I bench/prefill_probe.py --base http://127.0.0.1:18022 --ctx 32000 --reps 3 --bg $bg --tag <arm>; done
```

on the arm's own boot, after its screen blocks or after its gate. `prefill-r7.jsonl` ran on the r7 qualify boot, after the gate and before qualify. Alone it read 13,260 tok/s median, against 23,378 to 23,798 on every other archived boot; beside four streams its first run read 8,934 and the next two 19,837 and 19,808. The recorded explanation is kernels compiling at their first use on that boot, which these files do not measure. The README's prefill figure is qualify's own prefill cell, measured afterwards on the same boot.

### `known_answer_probe.py`

Repeats serve-kit's three greedy chat known-answer prompts (17 × 23, the capital of Australia, ELEPHANT reversed) and counts how often each answer matches serve-kit's regular expression, alone and beside other requests. It tells a near-tie that flips with the batch shape (such as `**Canberra**` in bold) from a recipe that answers differently.

| File | Arguments | Result |
| --- | --- | --- |
| `known-answer-r5.jsonl`, `known-answer-r6.jsonl` | `--n 10 --concurrency 1,4` | 60/60 each |
| `known-answer-candv.jsonl` | `--n 4 --concurrency 1,8` | 23/24: one `**Canberra**` at one stream |
| `known-answer-qrc.jsonl` | `--n 4 --concurrency 1,8` | 24/24 |
| `known-answer-r7.jsonl` | `--n 6 --concurrency 1,4,8` | 54/54 |

### `sampled_probe.py`

Sends a shuffled mix of sampling classes at once (the checkpoint's default sampling, greedy, top-k 20/64/200/300 at T 0.7, top-p 0.8 and 0.95, min-p, `min_tokens`, logprobs, presence penalty, a JSON schema), so a verify boot compares candidate-exchange sampling with the batch-sharded sampler on real logits for every class. The comparison's result is in the server log's counters (`serverlog-*.txt`); the probe's own output shows that every request completed.

| File | Arguments | Result |
| --- | --- | --- |
| `sampled-probe-candv.jsonl`, `sampled-probe-qrc.jsonl` | defaults: `--rounds 6 --concurrency 16`, 13 classes | 77/78 completed each; the one error is the `min_tokens` class asking for 300 tokens in a request whose `max_tokens` was below that, which the server refuses (HTTP 400). The probe now asks for 150. |
| `sampled-probe-r7.jsonl` | `--rounds 3 --concurrency 8`, 13 classes | 39/39 |
| `sampled-verify-c2.jsonl`, `-c4`, `-c8` | `--rounds 3 --concurrency 2`, `4`, `8`, `--classes defaults,greedy,k20_t07,k64_t07,p08,p095,minp` | 21/21 each |

### `count_probe.py`

Long greedy counting streams at once: each stream counts from 1 to M, one number per line, after a filler prefix of a different length, so decode crosses Gated DeltaNet's 2,240-token block boundaries at a different step in every stream. `count-probe-qrc.jsonl`: 8 streams counting to 1,500, all exact.

## Server log extracts

The r7 overlays log one line per rank at boot and counter lines while they run; the `serverlog-*.txt` files are those lines, taken from the container log unchanged. Their prefix is the marker the overlay files carry (see [docker/README.md](../docker/README.md)).

- `serverlog-candv.txt`, `serverlog-verify.txt`: candidate-exchange sampling in verify mode. Each counter line gives `[requests, mismatches]` per class: greedy, top-k, top-p (fp32 tier), top-p residual.
- `serverlog-qrc.txt`: the K + 1-row check: per running-request count, how many drafts matched the 8-row draft, and the mismatches at draft positions 1 to K.
