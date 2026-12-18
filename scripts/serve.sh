#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Launch Qwen4-35B-A3B with DFlash2 speculative decoding in vLLM (TP2 on 2x RTX 5090).
#
# Paths come from scripts/host.env (copy scripts/host.env.example and source it):
#   MODEL_DIR    checkpoint dir, mounted read-only (default: r19 Swift-Qwen4 mixed FP8/NVFP4)
#   DRAFT_DIR    RadixArk DFlash2 drafter dir, mounted read-only
#   CACHE_ROOT   per-image compile & kernel cache root
#   KV_TIER_DIR  NVMe KV-cache offload directory (default: under $CACHE_ROOT/kv-tier)
#   QWEN4_IMAGE  image ID (sha256:...); defaults to local qwen4-35b-a3b-dflash2:r17
#
# All overlay env switches and rollbacks are documented in docs/CONFIGURATION.md.
# Validate before booting:
#   sonde-llm preflight --launcher scripts/serve.sh --profile scripts/profile.json --strict

set -euo pipefail

NAME=qwen4-35b-a3b
PORT=18022

# Resolve image to an immutable sha256 ID so the compile cache is strictly per-image.
IMAGE=${QWEN4_IMAGE:-$(docker image inspect -f '{{.Id}}' qwen4-35b-a3b-dflash2:r25)}
[[ $IMAGE =~ ^sha256:[0-9a-f]{64}$ ]] || {
  echo "QWEN4_IMAGE=$IMAGE: not an image ID (sha256:...)" >&2
  exit 1
}
IMAGE_SHA256=${IMAGE#sha256:}

CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache/qwen4-35b-a3b}
CACHE_DIR=$CACHE_ROOT/vllm-$IMAGE_SHA256
MODEL_DIR=${MODEL_DIR:-$HOME/models/Swift-Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24}
DRAFT_DIR=${DRAFT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}
KV_TIER_DIR=${KV_TIER_DIR:-$CACHE_ROOT/kv-tier/r19-${IMAGE_SHA256:0:12}-e1}

mkdir -p "$CACHE_DIR" "$KV_TIER_DIR"
chmod 700 "$KV_TIER_DIR"

# DFlash2 drafter (7 tokens at 1-4 streams, 4 at 5-16); r6+ images add NVFP4 draft lm_head + batch-sharded sampling.
DFLASH_SPEC='{"method":"dflash","model":"/qwen4-dflash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,4,7],[5,16,4]]}'
R6_FLAGS=()
VERSION=${QWEN4_IMAGE_VERSION:-$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.version"}}' "$IMAGE")}

if [[ $VERSION =~ ^r([6-9]|[1-9][0-9])$ ]]; then
  DFLASH_SPEC='{"method":"dflash","model":"/qwen4-dflash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,4,7],[5,16,4]],"draft_lm_head_quantization":"nvfp4"}'
  R6_FLAGS=(--enable-batch-sharded-sampling)
fi
# r16 runs the drafter on TRITON_ATTN window segments (FLAN_TRITON_WINDOW_SEG, vllm#72146): the draft spec must
# name that backend; r15 and older keep the image's FA2 window split.
if [[ $VERSION =~ ^r16$ ]]; then
  DFLASH_SPEC='{"method":"dflash","model":"/qwen4-dflash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,4,7],[5,16,4]],"draft_lm_head_quantization":"nvfp4","attention_backend":"TRITON_ATTN"}'
fi
# r17 and later (vLLM main 168833ef85): TRITON_ATTN + drafts sampled from the top 8 of their 16 candidates at half the
# request's temperature and verified against that distribution (sparse-q); greedy requests keep the argmax drafts.
# The switches below select the image's overlays, which are off by default on this tree (docs/CONFIGURATION.md).
R17_ENV=()
if [[ $VERSION =~ ^r(1[7-9]|[2-9][0-9])$ ]]; then
  DFLASH_SPEC='{"method":"dflash","model":"/qwen4-dflash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","num_speculative_tokens_per_batch_size":[[1,4,7],[5,16,4]],"draft_lm_head_quantization":"nvfp4","attention_backend":"TRITON_ATTN","draft_sample_method":"sparse","draft_temperature_scale":0.5,"draft_top_m":8}'
  R17_ENV=(
    -e FLAN_GDN_SLOTS=1
    -e FLAN_GDN_REPLAY=5-16
    -e FLAN_GDN_REPLAY_TILES=2=8/1/1,3=8/1/1,4=8/1/1,5=8/1/1,6=8/1/1,8=8/1/1,10=8/1/1,12=8/1/1,16=8/1/3
    -e FLAN_MAMBA_WAIT_INFLIGHT=1
    -e FLAN_TRITON_WINDOW_SEG=1
    -e FLAN_DFLASH_BATCH_KV=1
    -e FLAN_DFLASH_WINDOW_SPLITS=1-2:16,3-8:8
    -e FLAN_MAIN_VERIFY_GEMM=1
    -e FLAN_PLE_NOSPEC=1
    -e FLAN_QWEN4_PARSER_FIXES=1
    -e FLAN_HC_SM120_TABLE=0
  )
fi
if [[ $VERSION =~ ^r(2[1-9]|[3-9][0-9])$ ]]; then
  R17_ENV+=(
    -e FLAN_QSA_BOUNDED_TOPK=1
    -e FLAN_QSA_PERSISTENT_PROGS=2048
    -e FLAN_COMPACT_VERIFY=1
  )
fi
if [[ $VERSION =~ ^r(2[2-9]|[3-9][0-9])$ ]]; then
  R17_ENV+=(
    -e FLAN_COMPACT_FUSED=1
    -e FLAN_R22_MIDM=1
  )
fi
if [[ $VERSION =~ ^r(2[3-9]|[3-9][0-9])$ ]]; then
  R17_ENV+=(
    -e FLAN_FUSED_SHARED_GATE=1
  )
fi
if [[ $VERSION =~ ^r(2[4-9]|[3-9][0-9])$ ]]; then
  R17_ENV+=(
    -e FLAN_MOE_ALIGN_256=1
    -e FLAN_R24_M8_TRITON=1
  )
fi

DOCKER=(
  -d
  --name "$NAME"
  --gpus 2
  --ipc host
  -p "127.0.0.1:$PORT:$PORT" # loopback only (no API key); front with an auth gateway

  # Per-image persistent kernel caches (torch.compile, Inductor, FlashInfer, Triton, Humming)
  -v "$CACHE_DIR:/root/.cache"
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e HUMMING_CACHE_DIR=/root/.cache/humming

  # Python frontend avoids Rust frontend's 35-45 s multi-screenshot preprocessing bottleneck
  -e VLLM_USE_RUST_FRONTEND=0

  # FlashInfer PCIe IPC all-reduce (5090s have no NVLink) and cold-compile startup timeout
  -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800

  # Model, DFlash2 drafter (path must contain "dflash"), and NVMe KV offload tier
  -v "$MODEL_DIR:/model:ro"
  -v "$DRAFT_DIR:/qwen4-dflash2:ro"
  -v "$KV_TIER_DIR:/kv-tier"
  "${R17_ENV[@]}"
)

VLLM=(
  /model
  --served-model-name qwen4-35b-a3b
  --trust-remote-code
  --port "$PORT"

  # Window (512K), concurrency, and parallelism
  --max-model-len 524288
  --max-num-seqs 16
  --tensor-parallel-size 2
  --disable-custom-all-reduce

  # NVFP4 KV cache on the 10 QSA layers, FP8 sparse-attention indexer cache
  --kv-cache-dtype nvfp4
  --attention-config.indexer_kv_dtype fp8

  # Prefix caching, async scheduling, and chunked prefill (2,048 chunks beside decodes; 8,192 solo)
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --async-scheduling
  --enable-chunked-prefill
  --max-num-batched-tokens 8192
  --long-prefill-token-threshold 2048

  # Vision (up to 256 images/prompt), reasoning, and tool calling
  --limit-mm-per-prompt '{"image":256}'
  --reasoning-parser qwen4
  --enable-auto-tool-choice
  --tool-call-parser qwen4

  # Speculative decoding (DFlash2 overrides the starter MTP flag; see DFLASH_SPEC / R6_FLAGS above)
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
  --speculative-config "$DFLASH_SPEC"
  "${R6_FLAGS[@]}"

  # NVMe KV-cache offload tier (2 GiB pinned host staging tier + filesystem backend)
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":2147483648,"eviction_policy":"lru","secondary_tiers":[{"type":"fs","root_dir":"/kv-tier","n_read_threads":8,"n_write_threads":4}]}}'

  # Fast multithreaded load and Humming MoE backend
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}'
  --moe-backend humming
)

docker run "${DOCKER[@]}" "$IMAGE" "${VLLM[@]}"
echo "$NAME: starting on http://127.0.0.1:$PORT (logs: docker logs -f $NAME)" >&2
