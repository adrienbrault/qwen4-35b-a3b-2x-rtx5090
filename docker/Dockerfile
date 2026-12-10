# SPDX-License-Identifier: MIT
# Qwen4-35B-A3B on vLLM for two RTX 5090s (TP2): the qwen4 vLLM image plus generated file overlays.
# Build the served release from the repository root with this directory as the context, so the COPY sources resolve
# to docker/overlay/:  docker build --target r13 -t qwen4-35b-a3b-dflash2:r13 docker/
# Stages:
#   r4  2026-12-06  DFlash2 speculative decoding (model.py, config.py, qsa_indexer.py from generators/make_dflash_overlay.py)
#                   and the SM120 decode-GEMM tables (low_latency_gemm.py, skinny_gemm_plans.py). The drafter weights,
#                   the checkpoint and the compile caches stay runtime mounts (scripts/serve.sh).
#   r5  2026-12-06  round 5 (README.md, progression): the fused hyper-connection down+SiLU on an SM120 split-K table
#                   (hc_down_silu.py, generators/make_hc_table_overlay.py); the 32/40/80-row verify GEMMs on the CuTe
#                   split-K kernel (low_latency_gemm.py from generators/make_llgemm_midm_overlay.py, over r4's own copy);
#                   the drafter's sliding-window attention as FA2 split-KV over a window-trimmed block table
#                   (flash_attn.py, speculator.py, flan_window_split.py from generators/make_dflash_window_overlay.py) with
#                   its per-batch split schedule set below.
#   r6  2026-12-06  round 6: Triton split-K for the 32/40/80-row verify GEMMs the CuTe kernel does not win
#                   (low_latency_gemm.py, the extended generators/make_llgemm_midm_overlay.py, over r4's copy); the
#                   drafter's top-16 candidate pass on an nvfp4 copy of the shared lm_head (dflash config.py and utils.py
#                   from generators/make_dflash_lmq_overlay.py; on with "draft_lm_head_quantization":"nvfp4" in the
#                   speculative config); batch-sharded sampling (model.py, r4's copy plus compute_logits_local from
#                   generators/make_bss_overlay.py; on with --enable-batch-sharded-sampling). The two flags live in the
#                   launcher (scripts/serve.sh), which adds them when the image's version label is r6 or later.
#   r7  2026-12-06  round 7: candidate-exchange sampling (cand_exchange.py, hand-written; model_runner.py and
#                   topk_topp_sampler.py from generators/make_cand_overlay.py) and the drafter's K + 1 query rows
#                   (speculator.py from generators/make_dflash_qrows_overlay.py, over r5's copy), both on through ENV.
#   r8  2026-12-06  round 8: Gated DeltaNet state replay (fused_gdn_decode_post_conv_replay.py, qwen_gdn_linear_attn.py
#                   and gdn_attn.py from generators/make_gdn_replay_overlay.py), on through ENV at 5-16 running
#                   requests. Release r9 is the r8 image with NVFP4 KV, a launcher change with no stage of its own.
#   r10 2026-12-07  round 9: split-K tables at every verify width from 24 to 80 rows (low_latency_gemm.py from
#                   generators/make_llgemm_midm_overlay.py, over r4's copy), skinny-GEMM plans for the DFlash2
#                   drafter's linears at 8 and 16 rows with a boot warmup that walks the drafter (skinny_gemm_plans.py
#                   and kernel_warmup.py from generators/make_skinny_drafter_overlay.py), and one fixed PCIe IPC
#                   all-reduce tactic table (flashinfer_pcie_ipc_all_reduce.py from generators/make_arpin_overlay.py,
#                   and the table pcie-ar-r9.json), on through ENV.
#   r11 2026-12-07  one speculative Gated DeltaNet state block per request instead of seven, every speculative-decode
#                   row on r8's replay kernel over a two-column view of (running state, log), the accepted state rebuilt
#                   from the log (fused_gdn_decode_post_conv_replay.py, qwen_gdn_linear_attn.py and gdn_attn.py over r8's
#                   files, abstract.py and mamba_utils.py from generators/make_gdn_slots_overlay.py), and the Gated
#                   DeltaNet conv update's channel tile by batch size (causal_conv1d.py from
#                   generators/make_conv1d_blockn_overlay.py), both on through ENV.
#   r12 2026-12-07  the Humming MoE w13 GEMM without stream-K: each output rounded once from fp32 instead of bf16
#                   slice adds with unordered atomics (fused_humming_moe.py from generators/make_humming_nosk_overlay.py),
#                   on through ENV.
#   r13 2026-12-08  reasoning_effort aliases for vLLM's Python frontend: the Qwen4 renderer maps minimal, medium and
#                   max onto low, high and xhigh (renderers/qwen4.py from generators/make_effort_alias_overlay.py), on
#                   through ENV. The Python frontend and the image cap are launcher settings (scripts/serve.sh). The
#                   last stage is the served release.
# Every overlay was generated from this base image's own copy of the file (hashes checked against the image), so the
# base digest below is the only image they fit.

# vllm/vllm-openai:qwen4, pulled 2026-12-04 (index digest).
FROM vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 AS r4
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/low_latency_gemm.py ${V}/models/qwen4_exp/nvidia/low_latency_gemm.py
COPY overlay/skinny_gemm_plans.py ${V}/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py
COPY overlay/model.py ${V}/models/qwen4_exp/nvidia/model.py
COPY overlay/config.py ${V}/model_executor/models/config.py
COPY overlay/qsa_indexer.py ${V}/models/qwen4_exp/common/qsa_indexer.py
COPY overlay/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS
# The copies landed byte for byte, parse, carry their overlay markers, and the engine still imports.
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        models/qwen4_exp/nvidia/low_latency_gemm.py model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py \
        models/qwen4_exp/nvidia/model.py model_executor/models/config.py models/qwen4_exp/common/qsa_indexer.py \
    && grep -q "class Qwen4ExpModel(nn.Module, EagleModelMixin)" models/qwen4_exp/nvidia/model.py \
    && grep -q '"dflash",' model_executor/models/config.py \
    && grep -q "capacity += self.compress_ratio" models/qwen4_exp/common/qsa_indexer.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r4 AS r5
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r5/hc_down_silu.py ${V}/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py
COPY overlay/r5/low_latency_gemm.py ${V}/models/qwen4_exp/nvidia/low_latency_gemm.py
COPY overlay/r5/flash_attn.py ${V}/v1/attention/backends/flash_attn.py
COPY overlay/r5/flan_window_split.py ${V}/v1/attention/backends/flan_window_split.py
COPY overlay/r5/speculator.py ${V}/v1/worker/gpu/spec_decode/dflash/speculator.py
COPY overlay/r5/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r5
# The drafter's split schedule (window bench, round 5): 16 KV splits at 1-2 running requests, 8 at 3-8, upstream
# attention at 9-16. FLAN_HC_SM120_TABLE=0 / FLAN_LLGEMM_MIDM=0 / FLAN_DFLASH_WINDOW_SPLITS=0 at run time give back
# r4's dispatch for each change.
ENV FLAN_DFLASH_WINDOW_SPLITS=1-2:16,3-8:8
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r5 \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py models/qwen4_exp/nvidia/low_latency_gemm.py \
        v1/attention/backends/flash_attn.py v1/attention/backends/flan_window_split.py \
        v1/worker/gpu/spec_decode/dflash/speculator.py \
    && grep -q "make_hc_table_overlay.py" models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py \
    && grep -q "make_llgemm_midm_overlay.py" models/qwen4_exp/nvidia/low_latency_gemm.py \
    && grep -q "make_llgemm_overlay.py" models/qwen4_exp/nvidia/low_latency_gemm.py \
    && grep -q "def flan_enable_window_split" v1/attention/backends/flash_attn.py \
    && grep -q "flan_enable_window_split(self.vllm_config" v1/worker/gpu/spec_decode/dflash/speculator.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r5" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r5 AS r6
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r6/low_latency_gemm.py ${V}/models/qwen4_exp/nvidia/low_latency_gemm.py
COPY overlay/r6/model.py ${V}/models/qwen4_exp/nvidia/model.py
COPY overlay/r6/config.py ${V}/v1/worker/gpu/spec_decode/dflash/config.py
COPY overlay/r6/utils.py ${V}/v1/worker/gpu/spec_decode/dflash/utils.py
COPY overlay/r6/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r6
# FLAN_LLGEMM_MIDM_TRITON=0 at run time gives back r5's GEMM dispatch; the lm_head copy and the sharded sampler are off
# unless the launcher's flags ask for them.
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r6 \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        models/qwen4_exp/nvidia/low_latency_gemm.py models/qwen4_exp/nvidia/model.py \
        v1/worker/gpu/spec_decode/dflash/config.py v1/worker/gpu/spec_decode/dflash/utils.py \
    && grep -q "FLAN_LLGEMM_MIDM_TRITON" models/qwen4_exp/nvidia/low_latency_gemm.py \
    && grep -q "make_llgemm_midm_overlay.py" models/qwen4_exp/nvidia/low_latency_gemm.py \
    && grep -q "make_bss_overlay.py" models/qwen4_exp/nvidia/model.py \
    && grep -q "class Qwen4ExpModel(nn.Module, EagleModelMixin)" models/qwen4_exp/nvidia/model.py \
    && grep -q "make_dflash_lmq_overlay.py" v1/worker/gpu/spec_decode/dflash/config.py \
    && grep -q "make_dflash_lmq_overlay.py" v1/worker/gpu/spec_decode/dflash/utils.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r6" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r6 AS r7
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r7/cand_exchange.py ${V}/v1/worker/gpu/sample/cand_exchange.py
COPY overlay/r7/model_runner.py ${V}/v1/worker/gpu/model_runner.py
COPY overlay/r7/topk_topp_sampler.py ${V}/v1/sample/ops/topk_topp_sampler.py
COPY overlay/r7/speculator.py ${V}/v1/worker/gpu/spec_decode/dflash/speculator.py
COPY overlay/r7/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r7
# Candidate-exchange sampling (generators/make_cand_overlay.py) and the drafter's K + 1 query rows
# (generators/make_dflash_qrows_overlay.py), on by default like the window split; FLAN_CAND_SAMPLE=0 and an empty
# FLAN_DFLASH_QROWS at run time give back r6's paths.
ENV FLAN_CAND_SAMPLE=1 FLAN_DFLASH_QROWS=1
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r7 \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        v1/worker/gpu/sample/cand_exchange.py v1/worker/gpu/model_runner.py v1/sample/ops/topk_topp_sampler.py \
        v1/worker/gpu/spec_decode/dflash/speculator.py \
    && grep -q "make_cand_overlay.py" v1/worker/gpu/model_runner.py \
    && grep -q "make_cand_overlay.py" v1/sample/ops/topk_topp_sampler.py \
    && grep -q "^class CandExchange" v1/worker/gpu/sample/cand_exchange.py \
    && grep -q "make_dflash_qrows_overlay.py" v1/worker/gpu/spec_decode/dflash/speculator.py \
    && grep -q "flan_enable_window_split(self.vllm_config" v1/worker/gpu/spec_decode/dflash/speculator.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r7" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r7 AS r8
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r8/fused_gdn_decode_post_conv_replay.py ${V}/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py
COPY overlay/r8/qwen_gdn_linear_attn.py ${V}/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py
COPY overlay/r8/gdn_attn.py ${V}/v1/attention/backends/gdn_attn.py
COPY overlay/r8/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r8
# GDN state replay (generators/make_gdn_replay_overlay.py): pure speculative-decode steps of 5-16 requests write one
# fp32 state per request per GDN layer and replay the accepted drafted tokens at the next step, with the per-size tile
# table the microbenchmark chose (bench/results/, qwen4-gdn-replay-v2). An empty FLAN_GDN_REPLAY at run time gives back
# r7's path.
ENV FLAN_GDN_REPLAY=5-16 FLAN_GDN_REPLAY_TILES=2=8/1/1,3=8/1/1,4=8/1/1,5=8/1/1,6=8/1/1,8=8/1/1,10=8/1/1,12=8/1/1,16=8/1/3
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r8 \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py \
        model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py v1/attention/backends/gdn_attn.py \
    && grep -q "make_gdn_replay_overlay.py" model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py \
    && grep -q "make_gdn_replay_overlay.py" v1/attention/backends/gdn_attn.py \
    && grep -q "^def fused_gdn_decode_post_conv_replay" third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r8" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r8 AS r10
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r10/low_latency_gemm.py ${V}/models/qwen4_exp/nvidia/low_latency_gemm.py
COPY overlay/r10/flashinfer_pcie_ipc_all_reduce.py ${V}/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py
COPY overlay/r10/pcie-ar-r9.json /usr/local/share/flan-qwen4/pcie-ar-r9.json
COPY overlay/r10/skinny_gemm_plans.py ${V}/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py
COPY overlay/r10/kernel_warmup.py ${V}/model_executor/warmup/kernel_warmup.py
COPY overlay/r10/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r10
# The split-K tables at every verify width 24-80 (generators/make_llgemm_midm_overlay.py; FLAN_LLGEMM_MIDM_WIDTHS=0 at
# run time keeps r8's 32/40/80-row tables), one fixed PCIe IPC all-reduce tactic table, the one the served r9
# configuration's first boot wrote (generators/make_arpin_overlay.py; an empty FLAN_PCIE_AR_TUNE gives back the
# per-config tuning at boot), and skinny-GEMM plans for the DFlash2 drafter's qkv/o/down/fc at 8 and 16 rows with their
# boot warmup (generators/make_skinny_drafter_overlay.py; FLAN_SKINNY_DRAFTER=0 gives back r8's table).
ENV FLAN_PCIE_AR_TUNE=/usr/local/share/flan-qwen4/pcie-ar-r9.json FLAN_SKINNY_DRAFTER=1
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r10 \
    && echo "caf0ff490c7b66d384b21cab51f622090af35e9421083f22c11f334a3b757b54  /usr/local/share/flan-qwen4/pcie-ar-r9.json" | sha256sum -c \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        models/qwen4_exp/nvidia/low_latency_gemm.py distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py \
        model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py model_executor/warmup/kernel_warmup.py \
    && grep -q "FLAN_LLGEMM_MIDM_WIDTHS" models/qwen4_exp/nvidia/low_latency_gemm.py \
    && grep -q "make_arpin_overlay.py" distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py \
    && grep -q "^SM120_DRAFTER_SKINNY_GEMM_PLANS" model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py \
    && grep -q "_warmup_skinny_gemm(worker.get_draft_model())" model_executor/warmup/kernel_warmup.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r10" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r10 AS r11
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r11/fused_gdn_decode_post_conv_replay.py ${V}/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py
COPY overlay/r11/qwen_gdn_linear_attn.py ${V}/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py
COPY overlay/r11/gdn_attn.py ${V}/v1/attention/backends/gdn_attn.py
COPY overlay/r11/abstract.py ${V}/model_executor/layers/mamba/abstract.py
COPY overlay/r11/mamba_utils.py ${V}/v1/worker/mamba_utils.py
COPY overlay/r11/causal_conv1d.py ${V}/model_executor/layers/mamba/ops/causal_conv1d.py
COPY overlay/r11/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r11
# One speculative Gated DeltaNet state block per request instead of seven (generators/make_gdn_slots_overlay.py over
# r8's replay files; KV pool +24.2 %, one-stream steps about 1 % longer; FLAN_GDN_SLOTS=0 gives back r10's allocation),
# and the conv update's channel tile by batch size (generators/make_conv1d_blockn_overlay.py, bit-identical output; an
# empty FLAN_CONV1D_BLOCK_N gives back 256 at every batch).
ENV FLAN_GDN_SLOTS=1 FLAN_CONV1D_BLOCK_N=1-2:32,4-4:64,16-16:128
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r11 \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py \
        model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py v1/attention/backends/gdn_attn.py \
        model_executor/layers/mamba/abstract.py v1/worker/mamba_utils.py model_executor/layers/mamba/ops/causal_conv1d.py \
    && grep -q "make_gdn_slots_overlay.py" v1/worker/mamba_utils.py \
    && grep -q "make_gdn_slots_overlay.py" model_executor/layers/mamba/abstract.py \
    && grep -q "_flan_conv1d_block_n(batch)" model_executor/layers/mamba/ops/causal_conv1d.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r11" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r11 AS r12
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r12/fused_humming_moe.py ${V}/model_executor/layers/fused_moe/experts/fused_humming_moe.py
COPY overlay/r12/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r12
# The Humming MoE w13 GEMM without stream-K (generators/make_humming_nosk_overlay.py): each w13 output is rounded once
# from the fp32 accumulator instead of bf16 slice adds with unordered atomics, so the output is closer to fp32 and the
# same on every run; step time within 0.6 % of r11 at every measured cell. FLAN_HUMMING_W13_NO_STREAM_K=0 gives back
# r11's stream-K.
ENV FLAN_HUMMING_W13_NO_STREAM_K=1
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r12 \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" \
        model_executor/layers/fused_moe/experts/fused_humming_moe.py \
    && grep -q "make_humming_nosk_overlay.py" model_executor/layers/fused_moe/experts/fused_humming_moe.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r12" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r12 AS r13
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY overlay/r13/qwen4.py ${V}/renderers/qwen4.py
COPY overlay/r13/SHA256SUMS /usr/local/share/flan-qwen4/SHA256SUMS-r13
# reasoning_effort aliases on the Python frontend (generators/make_effort_alias_overlay.py): the checkpoint's encoder
# accepts low, high, xhigh and off, so minimal, medium and max returned a 400 there; the renderer now maps them onto low,
# high and xhigh after its own none -> off. The frontend and the image cap are launcher settings (scripts/serve.sh).
# FLAN_QWEN4_EFFORT_ALIASES=0 gives back r12's renderer.
ENV FLAN_QWEN4_EFFORT_ALIASES=1
RUN cd "${V}" && sha256sum -c /usr/local/share/flan-qwen4/SHA256SUMS-r13 \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" renderers/qwen4.py \
    && grep -q "make_effort_alias_overlay.py" renderers/qwen4.py \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r13" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"

FROM r13 AS r16
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
# The 2026-12-08 survey bundle, measured together on r15 (four paired blocks per arm, `bench/results/20261205/` screen):
# vllm#72629 the PLE short convolution reserves no draft block (ple-nospec, +0.36 % KV pool), #71783 the fused small-M
# hyper-connection up at <= 32 rows, #72560 SM120 split-K plans for the hyper-connection down + SiLU at 5-48 rows,
# #72422 one launch for the DFlash2 drafter's five layers' context K/V (bitwise identical), and #72146 the drafter on
# TRITON_ATTN window segments (launcher: the speculative config's attention_backend). Every file is generated from this
# image's own file by docker/generators/make_*_overlay.py and keeps its default-off flag, so an image with these ENV
# cleared serves r13. Step time +1.6 to +3.1 % against r15 at every measured shape (docs/CONFIGURATION.md).
COPY overlay/r16/ /usr/local/share/flan-qwen4/r16/
RUN cd "${V}" && S=/usr/local/share/flan-qwen4/r16 \
    && while read -r h p; do install -m 0644 "$S/$p" "$p"; done < "$S/SHA256SUMS" \
    && sha256sum -c "$S/SHA256SUMS" \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" $(awk '{print $2}' "$S/SHA256SUMS") \
    && for g in make_ple_nospec_overlay.py make_gdn_slots_overlay.py make_hc_smallm_overlay.py make_hc_plans_overlay.py \
                make_dflash_upstream_overlay.py; do grep -rq "$g" /usr/local/share/flan-qwen4/r16/ || exit 1; done \
    && python3 -c "import vllm; print('vllm', vllm.__version__)"
ENV FLAN_PLE_NOSPEC=1 \
    FLAN_HC_UP_SMALLM=1 \
    FLAN_HC_SM120_PLANS=5-16:2,5,8;17-48:2,4,16 \
    FLAN_DFLASH_BATCH_KV=1 \
    FLAN_TRITON_WINDOW_SEG=1
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2" \
      org.opencontainers.image.version="r16" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
