<!-- SPDX-License-Identifier: MIT -->

# Image and overlays

The served image is the public `vllm/vllm-openai:qwen4` image (index digest `sha256:63a160da…`, pulled 2026-12-04) with 22 Python files replaced or added under `/usr/local/lib/python3.14/dist-packages/vllm`, from 31 overlay files in seven stages (a later stage can replace an earlier stage's file), and one all-reduce tactic table under `/usr/local/share/flan-qwen4`. [`Dockerfile`](Dockerfile) builds them; each stage copies its files, checks them against the stage's `SHA256SUMS`, parses them, greps for the marker each overlay carries and imports vLLM.

```bash
docker build --target r11 -t qwen4-35b-a3b-dflash2:r11 docker/
```

The build context is this directory: every `COPY` source lies under [`overlay/`](overlay). The measured r11 image has the ID `sha256:2418721148e2b9f8cd579eb289b8f31af5a84722f768f097c5e81a483792b5e9` ([bake record](../bench/results/20261207T101115Z-qwen4-r11/bake.json)); its 39 staged files are the files in `overlay/`, byte for byte. Release r9 has no stage: it is the r8 image started with NVFP4 KV ([configuration](../docs/CONFIGURATION.md)). A rebuild from the same files and base digest is not guaranteed to reproduce that ID, because the ID also covers layer metadata.

`scripts/check-overlay.py` repeats the build-time checks without Docker: it replays each stage's `COPY` lines into a scratch tree and runs the stage's `sha256sum -c`, `ast.parse` and `grep -q` checks there, including r10's inline hash of the tactic table.

## Stages

| Stage | Files (path under the vllm package) | What it changes | Switch at run time |
| --- | --- | --- | --- |
| r4 | `models/qwen4_exp/nvidia/model.py`, `model_executor/models/config.py`, `models/qwen4_exp/common/qsa_indexer.py` | Qwen4's decoder hands the DFlash2 drafter the attention-branch input of layers 20, 24, 28, 32 and 36 (the drafter's `target_layer_ids` plus one, as vLLM numbers them); the speculative-method guard admits `dflash`; the QSA indexer's raw-key ring rounds up to a size that divides the 2,240-token attention block, so 5 to 8 drafted tokens boot | none: the launcher's speculative config selects DFlash2 |
| r4 | `models/qwen4_exp/nvidia/low_latency_gemm.py`, `model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py` | an SM120 entry in Qwen4's decode-GEMM table (vLLM pull request #71869's table, with configs from the author's cold-L2 microbench replacing or adding token counts) and SM120 plans for vLLM's CuTe skinny GEMM | none |
| r5 | `models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` | the fused hyper-connection down-projection + SiLU picks its split-K partition from an SM120 table instead of the SM100 one; the kernel and its bf16 epilogue are unchanged | `FLAN_HC_SM120_TABLE=0` |
| r5 | `models/qwen4_exp/nvidia/low_latency_gemm.py` | the 32-, 40- and 80-row verify GEMMs on the image's CuTe split-K kernel | `FLAN_LLGEMM_MIDM=0` |
| r5 | `v1/attention/backends/flash_attn.py`, `v1/attention/backends/flan_window_split.py`, `v1/worker/gpu/spec_decode/dflash/speculator.py` | the drafter's sliding-window attention runs as FlashAttention-2 split-KV over a block table trimmed to the 2,048-token window; schedule `FLAN_DFLASH_WINDOW_SPLITS=1-2:16,3-8:8` (16 KV splits at 1 to 2 running requests, 8 at 3 to 8, upstream attention above) | `FLAN_DFLASH_WINDOW_SPLITS=0` |
| r6 | `models/qwen4_exp/nvidia/low_latency_gemm.py` | Triton split-K for the verify GEMMs the CuTe kernel does not win | `FLAN_LLGEMM_MIDM_TRITON=0` |
| r6 | `v1/worker/gpu/spec_decode/dflash/config.py`, `v1/worker/gpu/spec_decode/dflash/utils.py` | the drafter's top-16 candidate pass reads an nvfp4 copy of the shared lm_head (`"draft_lm_head_quantization":"nvfp4"`); the target verifies with its own BF16 head | the launcher adds the option only for images labelled r6 or later |
| r6 | `models/qwen4_exp/nvidia/model.py` | adds `compute_logits_local`, which `--enable-batch-sharded-sampling` needs: each card samples half of the requests from vocabulary shards | the launcher adds the flag only for images labelled r6 or later |
| r7 | `v1/worker/gpu/sample/cand_exchange.py`, `v1/worker/gpu/model_runner.py`, `v1/sample/ops/topk_topp_sampler.py` | candidate-exchange sampling: each card sends its peer the top-K candidates of its vocabulary shard for the rows the peer samples, instead of half of every logit row (the docstring of `cand_exchange.py` has the mechanism and the exactness argument) | `FLAN_CAND_SAMPLE=0`; `FLAN_CAND_SAMPLE_TOPP=0` makes steps with top-p rows take the r6 path |
| r7 | `v1/worker/gpu/spec_decode/dflash/speculator.py` | the drafter computes K + 1 query rows when the scheduler drafts K < 7 (5 rows at 5 to 16 running requests), instead of 8 | `FLAN_DFLASH_QROWS=` (empty) |
| r8 | `third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py` (new), `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, `v1/attention/backends/gdn_attn.py` | Gated DeltaNet state replay: on a pure speculative-decode step of 5 to 16 requests each GDN layer stores one fp32 state per request, instead of one per drafted token, and logs each later token's update terms; the next step replays the accepted tokens from that state before its own (the docstring of the new kernel file has the mechanism and why the replayed state has the same bits). Schedule `FLAN_GDN_REPLAY=5-16` with the tile table `FLAN_GDN_REPLAY_TILES` | `FLAN_GDN_REPLAY=` (empty) |
| r10 | `models/qwen4_exp/nvidia/low_latency_gemm.py` | split-K tables at every verify width the served schedule runs between 24 and 80 rows (3 requests × 8 rows, 5 to 15 requests × 5 rows), added to the 32-, 40- and 80-row tables of r5 and r6: the image's CuTe split-K kernel for the shared-expert gate/up, the MoE router gate and the Gated DeltaNet `in_proj_ba`, Triton split-K for `out_proj`/`o_proj`, `in_proj_qkvz` and the merged QSA projection, each entry where the microbenchmark measured at least 5 % less time per launch than cuBLAS | `FLAN_LLGEMM_MIDM_WIDTHS=0` keeps only the 32-, 40- and 80-row entries |
| r10 | `model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py`, `model_executor/warmup/kernel_warmup.py` | SM120 skinny-GEMM plans for the DFlash2 drafter's `qkv_proj`, `o_proj`, `down_proj` and `fc` at 8 and 16 rows (1 and 2 running requests), which ran on cuBLAS before; the kernel warmup also walks the drafter, so the new configs compile at boot rather than during CUDA graph capture. The drafter's tokens are proposals the target verifies, so the plans can change the acceptance rate, not the emitted tokens | `FLAN_SKINNY_DRAFTER=0` |
| r10 | `distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py`, `/usr/local/share/flan-qwen4/pcie-ar-r9.json` | one fixed tactic table for FlashInfer's PCIe IPC all-reduce: vLLM tunes the all-reduce at boot into a file keyed by a hash of the engine configuration, so every configuration drew its own kernel variants; with `FLAN_PCIE_AR_TUNE` set, TP rank 0 copies the given table over that file before the workspace loads it. The table is the one the tuner wrote on the first boot of the served r9 configuration (2026-12-07 00:54 UTC) | `FLAN_PCIE_AR_TUNE=` (empty) |
| r11 | `third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py`, `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, `v1/attention/backends/gdn_attn.py`, `model_executor/layers/mamba/abstract.py`, `v1/worker/mamba_utils.py` | Gated DeltaNet state slots: under prefix caching vLLM reserves, per running request and Gated DeltaNet layer group, one speculative state block per drafted token (seven) besides its other state blocks; with `FLAN_GDN_SLOTS=1`, `get_mamba_num_speculative_blocks` returns one. Every speculative-decode row, at every running-request count, runs r8's replay kernel on a two-column view (the running state and one log block that records the drafted tokens' update terms) and rebuilds the accepted state from the log; the worker's state copies at block boundaries replay the log the same way. A log carries an owner word, and a read that finds another request's log computes NaN rather than a wrong state. The KV pool the boot log reports grows from 2,620,023 tokens (r10) to 3,253,048 (r11; both qualify boots, 2026-12-07). At 1 to 4 running requests, where r10 ran vLLM's CUDA kernel, the replay kernel now runs, a difference in rounding order (see r8) | `FLAN_GDN_SLOTS=0` or unset |
| r11 | `model_executor/layers/mamba/ops/causal_conv1d.py` | the Gated DeltaNet conv update's channel tile by batch size, `FLAN_CONV1D_BLOCK_N=1-2:32,4-4:64,16-16:128` (the image hard-codes 256 channels per program, 16 programs per sequence on a TP2 rank); a program owns its channels and nothing is reduced across them, so the output keeps its bits | `FLAN_CONV1D_BLOCK_N=` (empty) |

The `FLAN_` prefix of the switches and the marker comments and log lines inside the files are what the measured image carries; they are kept as built. `FLAN_CAND_SAMPLE=verify` runs both sampling paths on every eligible step, serves the r6 path's tokens and logs mismatch counters; it is the mode of the verification boots in `bench/results/`.

## Generators

[`generators/`](generators) holds the scripts that wrote the generated overlays from the base image's own files. Each one asserts every edit against the upstream text and fails when an anchor is missing. Get the base image's package directory with:

```bash
docker create --name qwen4-base vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
docker cp qwen4-base:/usr/local/lib/python3.14/dist-packages/vllm ./vllm-base
docker rm qwen4-base
```

| Overlay file | Generator and inputs |
| --- | --- |
| r4 `model.py` | `make_dflash_overlay.py vllm-base/models/qwen4_exp/nvidia/model.py out.py` |
| r4 `config.py` | `make_dflash_overlay.py --config vllm-base/model_executor/models/config.py out.py` |
| r4 `qsa_indexer.py` | `make_dflash_overlay.py --qsa-ring vllm-base/models/qwen4_exp/common/qsa_indexer.py out.py` |
| r4 `low_latency_gemm.py` | `make_llgemm_overlay.py <upstream file> <pr71869.diff> out.py <bench.jsonl>...`: needs the diff of vLLM pull request #71869 and the skinny-GEMM microbench outputs, which this repository does not include; the overlay carries the resulting table and each config's measured speed-up inline |
| r4 `skinny_gemm_plans.py` | `make_skinny_overlay.py <upstream file> out.py <boot.log> <bench.jsonl>...`: needs a boot log of the shape-logging overlay and the same microbench outputs, not included; the overlay carries its table inline |
| r5 `hc_down_silu.py` | `make_hc_table_overlay.py vllm-base/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py out.py` |
| r5 `low_latency_gemm.py` | an earlier revision of `make_llgemm_midm_overlay.py`, before the Triton routes, which this repository does not include |
| r5 `flash_attn.py` | `make_dflash_window_overlay.py --flash-attn vllm-base/v1/attention/backends/flash_attn.py out.py` |
| r5 `speculator.py` | `make_dflash_window_overlay.py --speculator vllm-base/v1/worker/gpu/spec_decode/dflash/speculator.py out.py` |
| r5 `flan_window_split.py` | `make_dflash_window_overlay.py --helper out.py` |
| r6 `low_latency_gemm.py` | the revision of `make_llgemm_midm_overlay.py` before r10 (in this repository's history), `make_llgemm_midm_overlay.py overlay/low_latency_gemm.py out.py` (from r4's file; it reads the Triton kernels from `midm_gemm_bench.py` beside it) |
| r6 `config.py`, `utils.py` | `make_dflash_lmq_overlay.py --config vllm-base/v1/worker/gpu/spec_decode/dflash/config.py out.py` and `--utils vllm-base/v1/worker/gpu/spec_decode/dflash/utils.py out.py` |
| r6 `model.py` | `make_bss_overlay.py overlay/model.py out.py` (from r4's file) |
| r7 `model_runner.py`, `topk_topp_sampler.py` | `make_cand_overlay.py vllm-base out-dir` |
| r7 `cand_exchange.py` | hand-written |
| r7 `speculator.py` | `make_dflash_qrows_overlay.py overlay/r5/speculator.py out-dir` |
| r8 `fused_gdn_decode_post_conv_replay.py`, `qwen_gdn_linear_attn.py`, `gdn_attn.py` | `make_gdn_replay_overlay.py vllm-base out-dir` (it checks the three image files it reads by SHA-256 and writes their hashes to `out-dir/SOURCES.sha256`) |
| r10 `low_latency_gemm.py` | `make_llgemm_midm_overlay.py overlay/low_latency_gemm.py out.py` (from r4's file; the width tables `MIDM_WIDTHS` and `TRITON_WIDTHS` inside it come from the microbenchmark in [`qwen4-gemm-widths`](../bench/results/20261207T0109Z-qwen4-gemm-widths), whose `midm-pick.txt` lists the picks) |
| r10 `skinny_gemm_plans.py`, `kernel_warmup.py` | `make_skinny_drafter_overlay.py vllm-base ../bench/results/20261207T033957Z-qwen4-skinny-drafter/bench-gpu0.log ../bench/results/20261207T033957Z-qwen4-skinny-drafter/bench-gpu1.log --out out-dir` (it reads r4's `overlay/skinny_gemm_plans.py` and the image's `kernel_warmup.py`, both checked by SHA-256, and the microbenchmark's `PLAN` lines) |
| r10 `flashinfer_pcie_ipc_all_reduce.py` | `make_arpin_overlay.py vllm-base --out out-dir` (it checks the image file by SHA-256); `pcie-ar-r9.json` is the tuner's own output, copied unchanged |
| r11 `fused_gdn_decode_post_conv_replay.py`, `qwen_gdn_linear_attn.py`, `gdn_attn.py`, `abstract.py`, `mamba_utils.py` | `make_gdn_slots_overlay.py vllm-base overlay/r8 out-dir` (it edits r8's three files, checked by SHA-256 against r8's `SHA256SUMS`, and two image files, also checked by SHA-256; it imports `make_gdn_replay_overlay.py` beside it and asserts that r8's kernel file equals that generator's text) |
| r11 `causal_conv1d.py` | `make_conv1d_blockn_overlay.py vllm-base --out out-dir` (it checks the image file by SHA-256); `--check vllm-base --out out-dir` repeats the render, confirms that removing the two edits gives back the image's bytes, and loads the file with stubbed imports to check each flag value's launches, without torch |

Run them with `python3 -I` from this directory. On 2026-12-06 five of them were re-run from this checkout, and their outputs equal the files in `overlay/` byte for byte: r6 `model.py`, r6 `low_latency_gemm.py`, r7 `speculator.py` and r5 `flan_window_split.py` from files in this repository, and the three r8 files from a copy of the base image's `vllm` package. On 2026-12-07 the three r10 generators were re-run from this checkout and their four outputs equal the r10 files byte for byte: `low_latency_gemm.py` from r4's file, and the other three from the two image files they read, `flashinfer_pcie_ipc_all_reduce.py` and `kernel_warmup.py`, recovered by removing the generators' marked edits from the r10 files (their SHA-256 equal the hashes the generators pin). On 2026-12-07 the two r11 generators were re-run from this checkout and their six outputs equal the r11 files byte for byte, from r8's files in `overlay/r8/` and three image files (`abstract.py`, `mamba_utils.py`, `causal_conv1d.py`) recovered by removing the generators' marked edits from the r11 files (their SHA-256 equal the hashes the generators pin); `make_conv1d_blockn_overlay.py --check` passed 29 of 29. The others read the base image's files and were not re-run here.

## Credits

The upstream code, pull requests and ideas each overlay builds on are listed in [THIRD_PARTY.md](../THIRD_PARTY.md).
