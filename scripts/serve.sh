#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Starts the served recipe, release r15: Qwen4-35B-A3B with the DFlash2 drafter in one detached vLLM container, tensor
# parallel 2 on two RTX 5090s, image r13 built from docker/, on the checkpoint scripts/build-fp8-experts.sh assembles.
# Each setting carries the reason it is on. This machine's paths come from the environment (scripts/host.env.example
# lists them; copy it to scripts/host.env and `. scripts/host.env`):
#   MODEL_DIR    the checkpoint (scripts/build-fp8-experts.sh; R14_MODEL_DIR, from scripts/build-experts.sh, is release
#                r14's, and BASE_MODEL_DIR, from scripts/fetch.sh, release r13's), mounted read-only
#   DRAFT_DIR    the DFlash2 drafter (scripts/fetch-dflash2.sh), mounted read-only
#   CACHE_ROOT   compile and kernel caches, one directory per image ID below it
#   QWEN4_IMAGE  the image ID (sha256:...); default: the ID of the tag docker/README.md builds
# The server listens on 127.0.0.1:18022, the port of the archived measurements.
# With serve-kit, check the launcher before every boot:
#   serve-kit preflight --launcher scripts/serve.sh --profile scripts/profile.json --strict
# Left out on purpose: --enforce-eager (no CUDA graphs) and a CUDA graph capture size below --max-num-seqs (mixed
# steps would run uncaptured).
set -euo pipefail

NAME=qwen4-35b-a3b
PORT=18022
# The recipe image, resolved to its image ID: the cache below is keyed by the ID, and a tag can move under a measured
# recipe. QWEN4_IMAGE overrides it; serve-kit preflight reads it from the profile's env, since it does not run the $(...).
IMAGE=${QWEN4_IMAGE:-$(docker image inspect -f '{{.Id}}' qwen4-35b-a3b-dflash2:r13)}
[[ $IMAGE =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "QWEN4_IMAGE=$IMAGE: not an image ID (sha256:...)" >&2; exit 1; }
IMAGE_SHA256=${IMAGE#sha256:}
# One cache per image: a compile cache shared across images can load a stale ahead-of-time artifact.
CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache/qwen4-35b-a3b}
CACHE_DIR=$CACHE_ROOT/vllm-$IMAGE_SHA256
# The checkpoint, mounted read-only. Release r15 (2026-12-08): release r14's checkpoint with the routed experts of layers
# 15 to 24 in FP8 (E4M3 weights, one FP32 scale per output channel), quantized from the BF16 release (Qwen/Qwen4-35B-A3B,
# revision e45bb952) by tools/quant_fp8_experts.py, and r14's Four-Over-Six NVFP4 experts on the other 30 layers.
# config.json declares the FP8 group W8A8 (dynamic per-token FP8 activations); the Humming MoE backend runs it with FP8
# weights and unquantized activations, as its boot log states. Mean KL to BF16 0.0178 and 0.0376 nats against r14's
# 0.0202 and 0.0455, for a KV pool of 2,823,765 tokens against 3,253,048 (-13.2 %) and engine steps 3.0 to 5.1 % longer;
# greedy decoding answers one of the strict gate's known-answer prompts in bold (the README's Numbers).
# scripts/build-fp8-experts.sh assembles it from r14's checkpoint.
# Release r14: primitive-ai/Qwen4-35B-A3B-NVFP4A16 (revision 038c3e15) with its 40 routed-expert shards quantized from the
# BF16 release by tools/quant_nvfp4_experts.py (Four-Over-Six block scales with a clipping search, gate and up on one
# global scale), assembled by scripts/build-experts.sh: MODEL_DIR=$R14_MODEL_DIR serves it again. MODEL_DIR set to the
# published checkpoint (scripts/fetch.sh, BASE_MODEL_DIR) serves release r13.
MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24}
# RadixArk's DFlash2 drafter for this model (revision cb9d9b21, scripts/fetch-dflash2.sh), mounted read-only at
# /qwen4-dflash2: vLLM picks the DFlash2 speculator only when the drafter path it is given contains "dflash".
DRAFT_DIR=${DRAFT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}
mkdir -p "$CACHE_DIR"
# Round 6 (image r6 and later): the drafter's top-16 candidate pass reads an nvfp4 copy of the shared lm_head
# (draft_lm_head_quantization; the target still verifies with its own BF16 head, so the output stays the target's) and
# each TP rank samples half the requests from vocabulary shards instead of both ranks all-gathering every verify logit
# (--enable-batch-sharded-sampling; exact). Together they trade a little KV pool for shorter steps. Both need r6's
# overlays, so they follow the image's version label: an r5 or r4 image (a rollback) boots without them.
# QWEN4_IMAGE_VERSION overrides the label, for serve-kit preflight (profile env), as QWEN4_IMAGE does the image.
# Round 7 (image r7) needs no flag here. Two changes are on through the image's ENV, both exact:
# - candidate-exchange sampling (FLAN_CAND_SAMPLE=1) replaces the sharded sampler's all-to-all;
# - the drafter runs K + 1 query rows when it drafts K < 7 (FLAN_DFLASH_QROWS=1).
# To turn one off, add -e FLAN_CAND_SAMPLE=0 or -e FLAN_DFLASH_QROWS= to the docker args. FLAN_CAND_SAMPLE_TOPP=0 makes
# top-p requests take the sharded sampler.
# Round 8 (image r8) needs no flag either: GDN (Gated DeltaNet) state replay is on through the image's ENV
# (FLAN_GDN_REPLAY=5-16 and its tile table). At 5-16 running requests each GDN layer writes one fp32 state per request
# per step and replays the accepted drafted tokens at the next step, instead of writing a state per drafted token.
# -e FLAN_GDN_REPLAY= turns it off (r7's path).
# Round 9 (image r10) needs no flag either; three changes are on through the image's ENV: split-K tables at every
# verify width from 24 to 80 rows, skinny-GEMM plans for the drafter's linears at 8 and 16 rows (FLAN_SKINNY_DRAFTER=1)
# and one fixed PCIe IPC all-reduce tactic table (FLAN_PCIE_AR_TUNE). -e FLAN_LLGEMM_MIDM_WIDTHS=0,
# -e FLAN_SKINNY_DRAFTER=0 or -e FLAN_PCIE_AR_TUNE= turns one off (r8's path).
# Image r11 needs no flag either; two changes are on through the image's ENV: one speculative GDN state block per
# request instead of seven, every speculative-decode row on the replay kernel (FLAN_GDN_SLOTS=1; the KV pool grows by
# about a quarter for about 1 % longer steps at one stream), and the GDN conv update's channel tile by batch size
# (FLAN_CONV1D_BLOCK_N, same output bits). -e FLAN_GDN_SLOTS=0 or -e FLAN_CONV1D_BLOCK_N= turns one off (r10's path).
# Image r12 needs no flag either; one change is on through the image's ENV: the Humming MoE w13 GEMM without stream-K
# (FLAN_HUMMING_W13_NO_STREAM_K=1; each output rounded once from fp32, the same on every run).
# -e FLAN_HUMMING_W13_NO_STREAM_K=0 turns it off (r11's path).
# Image r13 needs no flag either; one change is on through the image's ENV: the Qwen4 renderer maps reasoning_effort
# minimal, medium and max onto low, high and xhigh (FLAN_QWEN4_EFFORT_ALIASES=1), which the Python frontend below needs.
# -e FLAN_QWEN4_EFFORT_ALIASES=0 turns it off (r12's renderer).
DFLASH_SPEC='{"method":"dflash","model":"/qwen4-dflash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,4,7],[5,16,4]]}'
R6_FLAGS=()
VERSION=${QWEN4_IMAGE_VERSION:-$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.version"}}' "$IMAGE")}
if [[ $VERSION =~ ^r([6-9]|[1-9][0-9])$ ]]; then
  DFLASH_SPEC='{"method":"dflash","model":"/qwen4-dflash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,4,7],[5,16,4]],"draft_lm_head_quantization":"nvfp4"}'
  R6_FLAGS=(--enable-batch-sharded-sampling)
fi

DOCKER=(
  -d --name "$NAME"
  # The GPUs the tensor-parallel size uses.
  --gpus 2
  # PyTorch passes tensors between the engine's processes through shared memory.
  --ipc host
  # Loopback only: the server has no API key, so expose it through an authenticating gateway.
  -p "127.0.0.1:$PORT:$PORT"
  # Compiled graphs and JIT-built kernels (torch.compile, Inductor, FlashInfer) persist across boots of this image.
  -v "$CACHE_DIR:/root/.cache"
  # Triton defaults to ~/.triton, outside the mounted cache: every boot would recompile its kernels.
  -e TRITON_CACHE_DIR=/root/.cache/triton
  # Humming (the NVFP4 MoE kernels) defaults to ~/.humming/cache, also outside it: every boot would recompile every MoE
  # kernel. Its cubins are keyed by the full kernel source, compiler flags and header mtimes (humming/jit/compiler.py).
  -e HUMMING_CACHE_DIR=/root/.cache/humming
  # vLLM's Python frontend (release r13) in place of the Qwen4 recipe's Rust frontend: on 2026-12-07 the Rust frontend
  # took 35-45 s cold and 17-19 s warm to preprocess 16 screenshots of 1280x800 and the Python frontend 1.5 s and
  # 0.08 s, with the engine step unchanged in a three-pair screen. Its encoder rejects reasoning_effort minimal, medium
  # and max, which the r13 image's renderer maps onto low, high and xhigh (see above). -e VLLM_USE_RUST_FRONTEND=1 is
  # r12's frontend.
  -e VLLM_USE_RUST_FRONTEND=0
  # TP all-reduce over FlashInfer's PCIe IPC kernel: RTX 5090s have no NVLink, and on the Inkling-2-Mini day-0 image
  # vLLM's custom all-reduce had no sm_120 code and this kernel beat NCCL.
  -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
  # The first boot of a new image compiles every kernel into its fresh cache (CuTeDSL, torch.compile, the DFlash2
  # graphs) and outlasts the engine's default 600 s startup budget (seen on the r4 image's first boot, 2026-12-06).
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800
  -v "$MODEL_DIR:/model:ro"
  # The DFlash2 drafter. The image carries the overlays it needs (Qwen4's aux hidden states, the dflash method, the
  # widened QSA key ring) and the SM120 decode-GEMM tables; see docker/README.md.
  -v "$DRAFT_DIR:/qwen4-dflash2:ro"
)
VLLM=(
  /model
  --served-model-name qwen4-35b-a3b
  # The checkpoint ships Qwen4's tokenizer/processor code (tokenization_qwen4.py, processing_qwen4.py); the recipe sets it.
  --trust-remote-code
  --port "$PORT"
  --max-model-len 262144
  # The agents served at once; the profile measures up to 16 concurrent streams.
  --max-num-seqs 16
  --tensor-parallel-size 2
  # NVFP4 KV cache on the 10 QSA layers, the format Qwen4 was trained for (vLLM's Qwen4 recipe). Release r9: a pool of
  # 2,611,521 tokens instead of fp8's 1,730,150 (+51 %), about 2.1M tokens of context at 16 running requests instead
  # of 1.0M. Not lossless: KL to an fp8 reference is 0.004 nats above the fp8 boot-to-boot floor (the README's
  # Numbers). The indexer cache stays fp8 (next flag) and the DFlash2 drafter keeps its own dtype ("kv_cache_dtype":
  # "auto" in DFLASH_SPEC). --kv-cache-dtype fp8 serves release r8 as measured.
  --kv-cache-dtype nvfp4
  # The sparse-attention indexer's own cache, 8-bit as in Qwen's recipe.
  --attention-config.indexer_kv_dtype fp8
  # Qwen's recipe setting, kept from the starter: the checkpoint's MTP layer drafting 3 tokens per step. The DFlash2
  # --speculative-config below replaces it: vLLM keeps the last value and logs "Found duplicate keys
  # --speculative-config".
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
  # See VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC above.
  --disable-custom-all-reduce
  # Agents resend their whole history: a cached prefix skips its prefill.
  --enable-prefix-caching
  # usage.prompt_tokens_details.cached_tokens shows clients (and serve-kit) the prefix cache at work.
  --enable-prompt-tokens-details
  # The next step is scheduled while the GPU runs this one: no idle gap between steps.
  --async-scheduling
  # A long prompt prefills in chunks between decode steps instead of stalling every stream.
  --enable-chunked-prefill
  # Agents resend every screenshot in the history: the cap must exceed the profile's min_images (sonde-llm's preflight:
  # 32). 64 (r13; 16 before) costs no KV pool: vLLM profiles the encoder cache with one maximum-size image whatever the
  # cap.
  --limit-mm-per-prompt '{"image":64}'
  # Reasoning is returned in reasoning_content, apart from the answer.
  --reasoning-parser qwen4
  # Tool calls come back structured, and the model decides when to call one.
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  # The DFlash2 drafter proposes 7 tokens per request at 1-4 running requests and 4 at 5-16 (each count captures its
  # own draft graphs); the target verifies every drafted token, so the output is the target's. Its own KV cache stays
  # in the drafter's dtype. DFLASH_SPEC and R6_FLAGS: see above.
  --speculative-config
  "$DFLASH_SPEC"
  "${R6_FLAGS[@]}"
  --max-num-batched-tokens
  8192
  # A long prompt prefills in 2,048-token chunks while other requests run, so decoding streams see short gaps, and
  # in 8,192-token chunks when it is alone.
  --long-prefill-token-threshold
  2048
  --model-loader-extra-config
  '{"enable_multithread_load":true,"num_threads":8}'
  # Humming's MoE kernels for the routed experts, in place of the default Marlin kernels: NVFP4 weights on 30 layers and,
  # since r15, FP8 weights on layers 15-24, both with BF16 activations.
  --moe-backend
  humming
)
docker run "${DOCKER[@]}" "$IMAGE" "${VLLM[@]}"
echo "$NAME: starting on http://127.0.0.1:$PORT (logs: docker logs -f $NAME)" >&2
