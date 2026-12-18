# syntax=docker/dockerfile:1.7
# SPDX-License-Identifier: MIT
# Qwen4-35B-A3B on vLLM for two RTX 5090s (TP2): vLLM images plus generated file overlays, linux/amd64.
# Build the served release from the repository root with this directory as the context, so the COPY sources resolve
# to docker/overlay/:  docker build --target r17 -t qwen4-35b-a3b-dflash2:r17 docker/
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
#                   through ENV. The Python frontend and the image cap are launcher settings (scripts/serve.sh).
#   r16 2026-12-09  the 2026-12-08 upstream survey bundle (overlay/r16/, five generators), behind flags in the image ENV.
#   r17 2026-12-10  vLLM main 168833ef85 on the nightly f07ca06331 image: r4 to r16's changes carried to that tree
#                   (overlay/r17/, 21 groups installed in order) and sampled DFlash2 drafts verified against their sparse
#                   proposal distribution (overlay/r17-sparse-q/, generators/make_sparse_q_overlay.py). The served
#                   release, last.
# r4 to r16 were generated from the qwen4 base image's own copy of each file (hashes checked against the image), so its
# digest is the only image they fit; r17's files were generated from the pinned wheel's files
# (overlay/r17/target-inputs.sha256).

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

# r17: vLLM main at 168833ef85 (wheel 0.35.0rc1.dev571+g168833ef8, added by checksum) over the published nightly image
# of f07ca06331, linux/amd64 manifest (vLLM's base for that wheel). r4 to r16's changes are carried to that tree as the
# 21 overlay groups in overlay/r17/ (each payload with its full hash in overlay/r17/SHA256SUMS; the per-group upstream
# pull requests are in THIRD_PARTY.md). The image is the measured main-168833ef85 image with the sparse-q files that the
# measurement host mounted over it baked in (overlay/r17-sparse-q/).
FROM scratch AS r17-wheel
ARG WHEEL=vllm-0.35.0rc1.dev571+g168833ef8-cp38-abi3-manylinux_2_28_x86_64.whl
ADD --checksum=sha256:b855fb468bc3e24cb7dde5ff01a956d72e3f8829dbf02bcba585966c15d85f59 https://wheels.vllm.ai/168833ef852b30f3538f66f1fe6db8e7be633713/vllm-0.35.0rc1.dev571%2Bg168833ef8-cp38-abi3-manylinux_2_28_x86_64.whl /${WHEEL}

FROM scratch AS r17-inputs
COPY overlay/r17/ /staged/

# vllm/vllm-openai:nightly-f07ca06331e194be6b7ef56504f38a0f258535ee, linux/amd64 manifest (index digest 7678c1f0).
FROM vllm/vllm-openai@sha256:ad8a31ae5f661762bac846071dbb57cdc42a2b090b6adf3b3f470005031d41ca AS r17-engine
RUN --mount=from=r17-wheel,target=/wheel,ro uv pip install --system --no-cache --reinstall --no-deps /wheel/*.whl
ENV VLLM_BUILD_COMMIT=168833ef852b30f3538f66f1fe6db8e7be633713
# The wheel and the runtime are the pinned ones, every active vLLM requirement is met, and the 45 wheel files the
# overlays were generated from have the hashes the generators read (overlay/r17/target-inputs.sha256).
RUN --mount=from=r17-inputs,target=/inputs,ro python3 -I - <<'PY'
import hashlib, os, sys
from pathlib import Path
from importlib.metadata import distribution, version
from packaging.requirements import Requirement
assert version("vllm") == '0.35.0rc1.dev571+g168833ef8'
assert sys.version_info[:2] == (3, 14) and os.environ['CUDA_VERSION'] == '13.2.1'
for name, expected in [('torch','2.14.0'), ('triton','3.8.0'), ('flashinfer-python','0.7.6.post1'), ('humming-kernels','0.1.20')]:
    assert version(name).split('+')[0] == expected, (name, version(name))
for raw in distribution('vllm').requires or ():
    req = Requirement(raw)
    if req.marker is None or req.marker.evaluate():
        assert req.specifier.contains(version(req.name), prereleases=True), raw
v = Path(distribution("vllm").locate_file("vllm"))
for entry in Path('/inputs/staged/target-inputs.sha256').read_text().splitlines():
    digest, rel = entry.split()
    if digest == 'absent':
        assert not (v / rel).exists(), rel
    else:
        assert hashlib.sha256((v / rel).read_bytes()).hexdigest() == digest, rel
PY

FROM r17-engine AS r17
# The installer of the measured image, with its six optional groups fixed: each group's files go to their paths in
# the order below (a later group replaces an earlier group's file), checked by sha256 and compiled; FlashInfer's Cake
# QSA sources (v0.7.6, ebf047a4) go into the installed flashinfer package after its manifest's hash is checked; vLLM
# pull request #72427's bounded top-k is compiled for sm_120a with this image's torch and CUDA
# (overlay/r17/bounded-topk-src/compile_topk.py). The installed files must equal the measured image's record
# (overlay/r17/SHA256SUMS-main), the compiled library excepted: its hash is printed, a build output.
RUN --mount=from=r17-inputs,target=/inputs,ro <<'SH'
set -eu
cd /inputs/staged
sha256sum --quiet -c SHA256SUMS
python3 -I - <<'PY'
import hashlib, os, shutil
from importlib.metadata import distribution
from pathlib import Path
v = Path(distribution("vllm").locate_file("vllm"))
share = Path('/usr/local/share/flan-qwen4')
share.mkdir(exist_ok=True, parents=True)
base = ['r4','r5','r6','r7','r10','r11','r12','r13','qrows-check','p10-audit','gdn-slots','gdn-crossover','dflash-upstream','verify-gemm','dflash-fa2']
optional = ['ple-nospec','qsa-cake','qsa-bounded-topk','dflash-hotvocab','mamba-wait','qwen4-tool-args']
entries = [line.split() for line in Path('SHA256SUMS').read_text().splitlines()]
modules = set()
installed = {}
for group in [*base, *optional]:
    for digest, path in entries:
        stage, rel = path.split('/', 1)
        if stage != group:
            continue
        dest = (share if rel == 'pcie-ar-r9.json' else v) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest, path
        installed[dest] = digest
        if rel.endswith('.py'):
            compile(dest.read_bytes(), str(dest), 'exec')
            modules.add('vllm.' + rel[:-3].replace('/', '.'))
(share / 'SHA256SUMS-main').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(installed.items())))
if 'qsa-cake' in optional:
    import json
    package = Path(distribution('flashinfer-python').locate_file('flashinfer/experimental/cake_qsa_nvfp4'))
    manifest = (package / 'build.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == 'cadc70a26b5e796a29d71d4cd20e3132ab3a34d79312d24acf355a8e44668d2a'
    required = {'csrc/cake_ffi_checks.h': 'd2a086d2a519b04a4593f7e7a802dc2e5e6b6bdd74c531afb8d019727eae4272'}
    for lib in json.loads(manifest)['libraries']:
        if lib['arch'] == 'sm_120a':
            required.update(lib['sha256'])
    assert len(required) == 9
    for rel, digest in required.items():
        dest = package / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path('cake-csrc') / rel, dest)
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest
        with (share / 'SHA256SUMS-main').open('a') as sums:
            sums.write(f"{digest}  {dest}\n")
if 'qsa-bounded-topk' in optional:
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as out:
        ext = Path(out) / "src"
        for digest, path in entries:
            group, rel = path.split("/", 1)
            if group == "bounded-topk-src":
                target = ext / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        # -I drops the script's local build.py, so add only the verified input directory.
        subprocess.run(["python3", "-IB", "-c",
                        "import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); "
                        "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')",
                        str(ext), str(ext / "compile_topk.py"), out],
                       check=True)
        so = v / "models/qwen4_exp/nvidia/ops/flan_bounded_topk.so"
        shutil.copyfile(Path(out) / so.name, so)
        shutil.copyfile(Path(out) / "build-info.json", share / "bounded-topk-build.json")
        with (share / 'SHA256SUMS-main').open('a') as sums:
            sums.write(f"{hashlib.sha256(so.read_bytes()).hexdigest()}  {so}\n")
for marker, rel in [('EagleModelMixin','models/qwen4_exp/nvidia/model.py'),
                    ('FLAN_CAND_CUT','v1/sample/ops/topk_topp_sampler.py'),
                    ('FLAN_HC_SM120_TABLE','models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py'),
                    ('get_block_size_alignment','models/qwen4_exp/common/qsa_indexer.py')]:
    assert marker in (v / rel).read_text(), rel
# The operator imports these in the running, GPU-equipped container.
(share / 'import-modules').write_text('\n'.join(sorted(modules)) + '\n')
lib = '/flan_bounded_topk.so'
built = (share / 'SHA256SUMS-main').read_text().splitlines()
measured = Path('SHA256SUMS-main').read_text().splitlines()
assert [l for l in built if not l.endswith(lib)] == [l for l in measured if not l.endswith(lib)], 'differs from SHA256SUMS-main'
print('r17: the installed files equal SHA256SUMS-main;', *[l.split()[0] for l in built if l.endswith(lib)],
      'built,', *[l.split()[0] for l in measured if l.endswith(lib)], 'measured for flan_bounded_topk.so')
PY
SH
ENV FLAN_HC_SM120_TABLE=1 FLAN_CAND_SAMPLE=1 FLAN_DFLASH_QROWS=1 \
    FLAN_SKINNY_DRAFTER=1 \
    FLAN_CONV1D_BLOCK_N=1-2:32,4-4:64,16-16:128 FLAN_HUMMING_W13_NO_STREAM_K=1 FLAN_QWEN4_EFFORT_ALIASES=1
# Sampled DFlash2 drafts (generators/make_sparse_q_overlay.py, rendered from this stage's files: the 26 it read are
# checked first, IMAGE.sha256): the drafter samples each draft from the top draft_top_m of its candidates at
# draft_temperature_scale times the request's temperature, and the image's rejection sampler verifies it against that
# same distribution, so sampled output keeps the target's distribution; greedy requests keep the argmax drafts. Off
# unless the speculative config sets "draft_sample_method":"sparse" (scripts/serve.sh does for r17 and later).
COPY overlay/r17-sparse-q/ /usr/local/share/flan-qwen4/r17-sparse-q/
RUN cd /usr/local/lib/python3.14/dist-packages && S=/usr/local/share/flan-qwen4/r17-sparse-q \
    && sha256sum --quiet -c "$S/IMAGE.sha256" \
    && while read -r h p; do install -m 0644 "$S/$p" "$p"; done < "$S/SHA256SUMS" \
    && sha256sum -c "$S/SHA256SUMS" \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" $(awk '{print $2}' "$S/SHA256SUMS") \
    && grep -q "make_sparse_q_overlay.py" vllm/v1/worker/gpu/spec_decode/flan_sparse_q.py \
    && grep -q '"sparse"' vllm/config/speculative.py \
    && python3 -B -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2-main" \
      org.opencontainers.image.version="r17" \
      org.opencontainers.image.revision="168833ef852b30f3538f66f1fe6db8e7be633713" \
      org.opencontainers.image.base.name="vllm/vllm-openai:nightly-f07ca06331e194be6b7ef56504f38a0f258535ee" \
      org.opencontainers.image.base.digest="sha256:ad8a31ae5f661762bac846071dbb57cdc42a2b090b6adf3b3f470005031d41ca" \
      qwen4-35b-a3b.optional-overlays="ple-nospec qsa-cake qsa-bounded-topk dflash-hotvocab mamba-wait qwen4-tool-args"

FROM r17 AS r21
# r21 lossless overlay (generators/make_r21_overlay.py):
#   1. FULL-CUDA-graph-safe SM-bounded persistent QSA 512K indexer + launch_pdl=True (FLAN_QSA_PERSISTENT_PROGS=2048)
#      paired with the baked bounded top-k kernel (FLAN_QSA_BOUNDED_TOPK=1).
#   2. Compact cand_exchange -> sparse_verifier fast path (FLAN_COMPACT_VERIFY=1), bypassing dense [n_own, 248320]
#      bf16/fp32 rebuilds and O(V) rejection/residual scans while preserving exact murmur3 Gumbel noise and min_tokens.
COPY overlay/r21/ /usr/local/share/flan-qwen4/r21/
RUN cd /usr/local/lib/python3.14/dist-packages && S=/usr/local/share/flan-qwen4/r21 \
    && while read -r h p; do install -m 0644 "$S/$p" "$p"; done < "$S/SHA256SUMS" \
    && sha256sum -c "$S/SHA256SUMS" \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" $(awk '{print $2}' "$S/SHA256SUMS") \
    && grep -q "FLAN_QSA_PERSISTENT_PROGS" vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py \
    && grep -q "FLAN_COMPACT_VERIFY" vllm/v1/worker/gpu/sample/cand_exchange.py \
    && python3 -B -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2-main" \
      org.opencontainers.image.version="r21" \
      org.opencontainers.image.revision="168833ef852b30f3538f66f1fe6db8e7be633713" \
      org.opencontainers.image.base.name="vllm/vllm-openai:nightly-f07ca06331e194be6b7ef56504f38a0f258535ee" \
      org.opencontainers.image.base.digest="sha256:ad8a31ae5f661762bac846071dbb57cdc42a2b090b6adf3b3f470005031d41ca" \
      qwen4-35b-a3b.optional-overlays="ple-nospec qsa-cake qsa-bounded-topk dflash-hotvocab mamba-wait qwen4-tool-args r21-qsa-pdl r21-compact-verify"

FROM r21 AS r22
# r22 lossless overlay (generators/make_r22_overlay.py):
#   1. Target & DFlash2 drafter mid-M Triton split-K plans (FLAN_R22_MIDM=1) for hc_up, sh_dn, gdn_qkvz,
#      out_proj, qsa_qkv, sh_gu, and drafter linears at M=24..80 (preserving M=8/16 skinny plans).
#   2. Zero-alloc fused cand_exchange (FLAN_COMPACT_FUSED=1): pre-allocated scratch buffers + inlined
#      gather_draft_sampled, tail -1 fill, and get_num_sampled_and_rejected + launch_pdl=True.
COPY overlay/r22/ /usr/local/share/flan-qwen4/r22/
RUN cd /usr/local/lib/python3.14/dist-packages && S=/usr/local/share/flan-qwen4/r22 \
    && while read -r h p; do install -m 0644 "$S/$p" "$p"; done < "$S/SHA256SUMS" \
    && sha256sum -c "$S/SHA256SUMS" \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" $(awk '{print $2}' "$S/SHA256SUMS") \
    && grep -q "FLAN_R22_MIDM" vllm/models/qwen4_exp/nvidia/low_latency_gemm.py \
    && grep -q "FLAN_COMPACT_FUSED" vllm/v1/worker/gpu/sample/cand_exchange.py \
    && python3 -B -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2-main" \
      org.opencontainers.image.version="r22" \
      org.opencontainers.image.revision="168833ef852b30f3538f66f1fe6db8e7be633713" \
      org.opencontainers.image.base.name="vllm/vllm-openai:nightly-f07ca06331e194be6b7ef56504f38a0f258535ee" \
      org.opencontainers.image.base.digest="sha256:ad8a31ae5f661762bac846071dbb57cdc42a2b090b6adf3b3f470005031d41ca" \
      qwen4-35b-a3b.optional-overlays="ple-nospec qsa-cake qsa-bounded-topk dflash-hotvocab mamba-wait qwen4-tool-args r21-qsa-pdl r21-compact-verify r22-midm r22-compact-fused"

FROM r22 AS r23
# r23 lossless overlay (generators/make_r23_overlay.py):
#   Fused 1-launch bit-exact Triton shared_expert_gate sigmoid-mul (FLAN_FUSED_SHARED_GATE=1) across all 40 MoE layers.
COPY overlay/r23/ /usr/local/share/flan-qwen4/r23/
RUN cd /usr/local/lib/python3.14/dist-packages && S=/usr/local/share/flan-qwen4/r23 \
    && while read -r h p; do install -m 0644 "$S/$p" "$p"; done < "$S/SHA256SUMS" \
    && sha256sum -c "$S/SHA256SUMS" \
    && python3 -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]" $(awk '{print $2}' "$S/SHA256SUMS") \
    && grep -q "FLAN_FUSED_SHARED_GATE" vllm/model_executor/models/qwen3_moe.py \
    && python3 -B -c "import vllm; print('vllm', vllm.__version__)"
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2-main" \
      org.opencontainers.image.version="r23" \
      org.opencontainers.image.revision="168833ef852b30f3538f66f1fe6db8e7be633713" \
      org.opencontainers.image.base.name="vllm/vllm-openai:nightly-f07ca06331e194be6b7ef56504f38a0f258535ee" \
      org.opencontainers.image.base.digest="sha256:ad8a31ae5f661762bac846071dbb57cdc42a2b090b6adf3b3f470005031d41ca" \
      qwen4-35b-a3b.optional-overlays="ple-nospec qsa-cake qsa-bounded-topk dflash-hotvocab mamba-wait qwen4-tool-args r21-qsa-pdl r21-compact-verify r22-midm r22-compact-fused r23-shared-gate"

# r25: vLLM main bbeefbde4d rebase (vllm 0.36.0rc1, flashinfer 0.7.7, humming-kernels 0.1.21.post1)
# with all r4..r24 + sparse-q overlays baked in (self-contained, zero external mounts).
FROM vllm/vllm-openai@sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e AS r25
COPY overlay/r25/ /usr/local/share/flan-qwen4/r25/
COPY overlay/r17/r10/pcie-ar-r9.json /usr/local/share/flan-qwen4/pcie-ar-r9.json
COPY overlay/r17/bounded-topk-src/ /usr/local/share/flan-qwen4/bounded-topk-src/
RUN S=/usr/local/share/flan-qwen4/r25 \
    && (cd "$S" && sha256sum --quiet -c SHA256SUMS) \
    && cp -a "$S/vllm/." /usr/local/lib/python3.14/dist-packages/vllm/ \
    && python3 -IB -c "import sys,runpy; sys.path.insert(0,'/usr/local/share/flan-qwen4/bounded-topk-src'); sys.argv=['compile_topk.py','/tmp/btk']; runpy.run_path('/usr/local/share/flan-qwen4/bounded-topk-src/compile_topk.py',run_name='__main__')" \
    && install -m 0755 /tmp/btk/flan_bounded_topk.so /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/flan_bounded_topk.so \
    && rm -rf /tmp/btk \
    && python3 -c "from torch.utils.cpp_extension import load; load(name='_flan_moe_align_256', sources=['$S/_flan_moe_align_256.cu'], extra_cuda_cflags=['-O3', '--use_fast_math', '-gencode=arch=compute_120a,code=sm_120a'], build_directory='/tmp/ma256', verbose=False)" \
    && install -m 0755 /tmp/ma256/_flan_moe_align_256.so /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/_flan_moe_align_256.so \
    && rm -rf /tmp/ma256 \
    && grep -q "FLAN_MOE_ALIGN_256" /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/moe_align_block_size.py \
    && python3 -B -c "import vllm; print('vllm', vllm.__version__)"
ENV FLAN_HC_SM120_TABLE=0 \
    FLAN_CAND_SAMPLE=1 \
    FLAN_DFLASH_QROWS=1 \
    FLAN_SKINNY_DRAFTER=1 \
    FLAN_CONV1D_BLOCK_N=1-2:32,4-4:64,16-16:128 \
    FLAN_HUMMING_W13_NO_STREAM_K=1 \
    FLAN_QWEN4_EFFORT_ALIASES=1 \
    FLAN_QSA_BOUNDED_TOPK=1 \
    FLAN_QSA_PERSISTENT_PROGS=2048 \
    FLAN_COMPACT_VERIFY=1 \
    FLAN_COMPACT_FUSED=1 \
    FLAN_R22_MIDM=1 \
    FLAN_FUSED_SHARED_GATE=1 \
    FLAN_MOE_ALIGN_256=1 \
    FLAN_R24_M8_TRITON=1 \
    FLAN_GDN_SLOTS=1 \
    FLAN_GDN_REPLAY=5-16 \
    FLAN_GDN_REPLAY_TILES=2=8/1/1,3=8/1/1,4=8/1/1,5=8/1/1,6=8/1/1,8=8/1/1,10=8/1/1,12=8/1/1,16=8/1/3 \
    FLAN_MAMBA_WAIT_INFLIGHT=1 \
    FLAN_TRITON_WINDOW_SEG=1 \
    FLAN_DFLASH_BATCH_KV=1 \
    FLAN_DFLASH_WINDOW_SPLITS=1-2:16,3-8:8 \
    FLAN_MAIN_VERIFY_GEMM=1 \
    FLAN_PLE_NOSPEC=1 \
    FLAN_QWEN4_PARSER_FIXES=1
LABEL org.opencontainers.image.title="qwen4-35b-a3b-dflash2-main" \
      org.opencontainers.image.version="r25" \
      org.opencontainers.image.revision="bbeefbde4d0914d96e92674cce4458e0bcce4b22" \
      org.opencontainers.image.base.name="vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22" \
      org.opencontainers.image.base.digest="sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e"
