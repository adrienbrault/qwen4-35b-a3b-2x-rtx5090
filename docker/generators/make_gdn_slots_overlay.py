#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's gdn-slots overlay: with FLAN_GDN_SLOTS=1 every running request reserves 1 speculative Mamba state
block instead of 7, and every Gated-DeltaNet spec-decode row runs r8's lazy kernel on a 2-column view.

    python3 -I make_gdn_slots_overlay.py <image vllm package dir> <r8 overlay dir> [<out dir>, default ./gdn-slots]

Before this overlay was written, the author's test (not included) drove the image's MambaManager at 1 speculative
block. Inputs: r8's baked files (docker/overlay/r8, = make_gdn_replay_overlay.py's output, hashes from its SHA256SUMS)
and two image files. Writes, under <out dir> (docker/overlay/r11/ holds the same five files flat), the r8 files with
these edits and two more image files:
  * third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py: SLOTS, a compile-time constant of the
    lazy kernel (unset: r8's kernel), the owner word, fused_gdn_decode_post_conv_slots (r8's wrapper is untouched),
    slots_generic (no norm epilogue, for _forward_core's spec rows), the worker's replay-aware align copy kernel
    (slots_copy) and the boot checks; materialize_all raises in slots mode.
  * model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py: a GDN layer registers or refuses to boot; the fused spec
    path and _forward_core's spec branch run the slots kernel; the conv update's max_query_len is 1 + drafts.
  * v1/attention/backends/gdn_attn.py: the staged spec-index buffer is the 2-column view's width.
  * model_executor/layers/mamba/abstract.py: get_mamba_num_speculative_blocks returns 1 (the one decider).
  * v1/worker/mamba_utils.py: the collapse before the align pre-copy (on _mamba_src_off_gpu, the pre-reset count) and
    the boundary replay after the post-copy kernel (on accepted_snapshot); upstream's temporal copies take
    ZERO_TEMPORAL_TOKEN_BIAS / SKIP_TEMPORAL_STATE_COPY; every temporal state must be a slots GDN layer's.
  * SOURCES.sha256: the five inputs.
FLAN_GDN_SLOTS unset, empty or 0: no edit changes a branch, the kernel compiles to r8's (SLOTS=False), and the
reservation is r8's. Each input must hash to the file read for this design; each edit is asserted against it and
carries a flan marker.
"""
import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("make_gdn_replay_overlay", os.path.join(HERE, "make_gdn_replay_overlay.py"))
GR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GR)  # r8's generator: its KERNEL must be r8's baked kernel, its paths are r8's

MARK = "flan overlay (flan/qwen4-35b/tools/make_gdn_slots_overlay.py)"
ABSTRACT_REL = "model_executor/layers/mamba/abstract.py"
UTILS_REL = "v1/worker/mamba_utils.py"
R8 = {GR.KERNEL_REL: "8741f897816351b1398179b138dad2877597e22220d8b859b0cd1449ef7b4927",
      GR.LAYER_REL: "d0c3b5a40717c01ca5291e2aa7141779bb30d8e17b6b5196d4f0c360088f402c",
      GR.BUILDER_REL: "59c31fb428580beacf9a8146731942c26cadfab0d85e0a2e28c4631485286803"}
IMAGE = {ABSTRACT_REL: "04feaa35b398a2998a05878d4725a676a3d0e6d36b20a96becb5e7142a18780c",  # vLLM 0.1.dev26393+gf247de72b
         UTILS_REL: "e5d06119b18cca8ae7f6e14f7425b630884ee4ad6a67c5810b54df27b5bda56a"}   # (r4-r8 leave both alone)


def indent(text, n=4):
    return "".join(" " * n + line if line.strip() else line for line in text.splitlines(True))


# ---- the kernel module (r8's) ----
K_DOC = 'columns 2..T-1 (blocks upstream writes in that step) with NaN.\n"""\n'
K_DOC_NEW = f'''columns 2..T-1 (blocks upstream writes in that step) with NaN.

FLAN_GDN_SLOTS=1 ({MARK}): one speculative
block per request, so a spec row's view is (running state, log) and every row is lazy at
every request count (SLOTS, a compile-time constant: unset compiles to the kernel above).
Only p_idx + 0 and + 1 load; the log head also holds an owner word (column 0's block id),
and a reader that finds no marker or another owner computes NaN. The worker's align copies
replay the log (slots_copy): the collapse before the pre-copy, the boundary after the post.
"""
'''
K_FLAGS = 'CANARY = _CANARY_FLAG == "1"\n'
K_FLAGS_NEW = K_FLAGS + '''SLOTS = os.environ.get("FLAN_GDN_SLOTS", "") == "1"  # validated by abstract.py
_OWNER = tl.constexpr(1)  # slots: sub-tile head offset of the owner word
'''
K_SIG = "    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,\n    BV: tl.constexpr,\n):\n"
K_SIG_NEW = "    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,\n    BV: tl.constexpr, SLOTS: tl.constexpr = False,\n):\n"
K_START = "    start = tl.where(rep, idx0, src)\n"
K_START_NEW = K_START + """\
    if SLOTS:  # flan gdn-slots: the view is (running state, log); replaces rep, n_rep, start
        rep = (accepted >= 2) & (idx0 > 0) & (idx1 > 0)
        mark = tl.load(p_log + s0, mask=rep, other=0.0).to(tl.int32, bitcast=True)
        own = tl.load(p_log + s0 + _OWNER, mask=rep, other=0.0).to(tl.int32, bitcast=True)
        bad = rep & ((mark != _MARKER) | (own != idx0.to(tl.int32)))
        n_rep = tl.where(rep, accepted - 1, 0)
        start = idx0
"""
K_REPLAY = "    b_h = _replay(state, stride_state_slot, start, p_log, s0, o_d, n_rep, p_state, BV, K)\n"
K_REPLAY_NEW = """\
    if SLOTS:
        if (idx1 <= 0) & (num_tokens >= 2):  # a live row has its log column: never eager
            for t in range(num_tokens):
                tl.store(p_out + t * HV * V, tl.full([BV], float("nan"), out.dtype.element_ty))
                tl.store(p_sum_sq + t * HV * NV, float("nan"))
            return
""" + K_REPLAY + """\
    if SLOTS:  # no marker, or another block's log: poison all this row computes
        b_h = tl.where(bad, float("nan"), b_h)
"""
K_WINDOW = "    lazy = (force_eager == 0) & (near == 0) & (idx0 > 0) & (idx1 > 0)\n"
K_WINDOW_NEW = K_WINDOW + "    if SLOTS:  # no eager window\n        lazy = idx1 > 0\n"
K_MARK_R8 = """\
            for jj in range(2, num_tokens):
                dj = tl.load(p_idx + jj).to(tl.int64)
                if dj > 0:
                    tl.store(state + dj * stride_state_slot + p_state, nan)
"""
K_MARK = "        tl.store(p_log + o_s, tl.full([NS], _MARKER, tl.int32).to(tl.float32, bitcast=True))\n"
K_MARK_NEW = K_MARK + """\
        if SLOTS:  # the owner word: the column-0 block this log extends
            own0 = tl.zeros([NS], dtype=tl.int32) + idx0.to(tl.int32)
            tl.store(p_log + o_s + _OWNER, own0.to(tl.float32, bitcast=True))
"""
K_CANARY_NEW = "            if not SLOTS:  # slots: no column past the log is this row's\n" + indent(K_MARK_R8)
K_MAT = '    writes before that layer runs), the others check it ran in this forward."""\n'
K_MAT_NEW = K_MAT + '''    if SLOTS:
        raise RuntimeError("FLAN_GDN_SLOTS=1: an upstream spec-decode path was reached")
'''
K_END = """\
    materialize_layers(_PLAN["table"], _PLAN["shape"], indices,
                       lead.spec_query_start_loc[: n + 1], lead.num_accepted_tokens[:n])
"""
K_END_NEW = K_END + f'''

# ---- {MARK} ----
_SLOTS_SHAPE = []  # (HV, V, K) of the slots GDN layers' temporal state


def register_slots(layer, shape):
    assert _SLOTS_SHAPE in ([], [tuple(shape)]), f"FLAN_GDN_SLOTS=1: GDN state shapes {{_SLOTS_SHAPE}}, {{shape}}"
    _SLOTS_SHAPE[:1] = [tuple(shape)]
    layer._flan_gdn_slots = True


def check_temporal(layer, state):
    """mamba_utils, at bind: each temporal state is a slots GDN layer's, laid out as slots_copy reads it."""
    if not getattr(layer, "_flan_gdn_slots", False):
        raise RuntimeError(f"FLAN_GDN_SLOTS=1: {{type(layer).__name__}} has a temporal state and no replay")
    assert state.dtype == torch.float32 and tuple(state.shape[1:]) == _SLOTS_SHAPE[0]
    assert state.stride()[1:] == (state.shape[2] * state.shape[3], state.shape[3], 1)


def fused_gdn_decode_post_conv_slots(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
                                     num_accepted_tokens, state, out, scale, max_query_len,
                                     output_gate=None, norm_weight=None, norm_eps=0.0,
                                     output_gate_activation="silu", canary=None, config=None):
    """The lazy kernel (SLOTS) on the 2-column view; max_query_len (1 + drafts) bounds the
    epilogue. Without output_gate, no epilogue: out holds the pre-norm output."""
    HV, V = out.shape[-2:]
    K = state.shape[-1]
    H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
    num_tokens, num_requests = mixed_qkv.shape[0], cu_seqlens.numel() - 1
    assert unsupported_reason(state.dtype, K, V, 2) is None and 1 <= max_query_len <= MAX_WIDTH
    assert state_indices.shape == (num_requests, 2) and state_indices.stride(1) == 1, "a 2-column view"
    assert H > 0 and HV % H == 0 and mixed_qkv.shape[-1] == 2 * H * K + HV * V and mixed_qkv.dim() == 2
    assert mixed_qkv.stride(1) == 1 and mixed_qkv.dtype == torch.bfloat16 and A_log.is_contiguous()
    assert a.shape == b.shape == (num_tokens, HV) and a.stride(1) == b.stride(1) == 1 and dt_bias.is_contiguous()
    assert num_accepted_tokens.is_contiguous() and num_accepted_tokens.numel() == num_requests
    assert out.shape == (num_tokens, HV, V) and out.is_contiguous() and state.stride()[1:] == (V * K, K, 1)
    BV, warps, stages = config or _config(num_requests, HV, V, out.device)
    sum_sq = torch.empty((num_tokens, HV, V // BV), dtype=torch.float32, device=out.device)
    _gdn_replay_kernel[(V // BV, num_requests, HV)](
        mixed_qkv, b, a, A_log, dt_bias, state, state_indices, cu_seqlens,
        num_accepted_tokens, cu_seqlens, out, sum_sq,
        mixed_qkv.stride(0), b.stride(0), a.stride(0), state.stride(0), state_indices.stride(0),
        2, scale, 0, 0, int(CANARY if canary is None else bool(canary)),
        H=H, HV=HV, K=K, V=V, BV=BV, SLOTS=True, num_warps=warps, num_stages=stages,
    )
    if output_gate is not None:
        assert output_gate.shape == out.shape and output_gate.stride()[1:] == (V, 1) and norm_weight.numel() == V
        _gdn_mtp_gated_rmsnorm_kernel[(num_requests, HV, max_query_len)](
            out, sum_sq, output_gate, norm_weight, cu_seqlens, output_gate.stride(0),
            norm_eps, HV=HV, V=V, NV=V // BV,
            SIGMOID_GATE=output_gate_activation == "sigmoid", num_warps=2,
        )
    return out


def slots_generic(layer, mixed_qkv, *, A_log, a, b, dt_bias, initial_state, cu_seqlens,
                  ssm_state_indices, num_accepted_tokens, beta_scale=1.0, **kw):
    """_forward_core's spec rows (mixed steps): fused_sigmoid_gating_delta_rule_update's
    keywords and result (q, k, v come packed in mixed_qkv), the lazy kernel without epilogue."""
    n = cu_seqlens.numel() - 1
    assert beta_scale == 1.0 and kw.get("use_qk_l2norm_in_kernel") and kw.get("inplace_final_state")
    out = mixed_qkv.new_empty((mixed_qkv.shape[0], *initial_state.shape[1:3]))
    fused_gdn_decode_post_conv_slots(mixed_qkv, a, b, A_log, dt_bias, ssm_state_indices[:n], cu_seqlens,
                                     num_accepted_tokens[:n], initial_state, out,
                                     layer.head_k_dim ** -0.5, layer.num_spec + 1)
    return out.unsqueeze(0), None


@triton.jit(do_not_specialize=["num_reqs"])
def _gdn_slots_copy_kernel(
    idx_mapping, cols, gate, counts, new_computed, dst_cols, block_tables, bt_stride,
    base_addrs, block_strides, conv_widths, group_indices, num_reqs,
    BLOCK: tl.constexpr, BOUNDARY: tl.constexpr, HAS_IDX_MAPPING: tl.constexpr,
    HAS_DST: tl.constexpr, HV: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
):
    """Program (batch row, state, 32-row tile): temporal states only. Collapse: a row whose
    running column moved (cols -> gate) replays counts = a - 1 (pre-reset) log entries onto
    column cols in place (HAS_DST: into dst_cols). Boundary: the block mamba_state_copy_boundary
    names gets column cols plus its bias entries (counts: the accepted snapshot). Reads columns
    cols, cols + 1 and the destination only, all before it stores."""
    i_b, i_s, i_t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if i_b >= num_reqs:
        return
    req = tl.load(idx_mapping + i_b) if HAS_IDX_MAPPING else i_b
    if (req < 0) | (tl.load(conv_widths + i_s) > 0):
        return
    src = tl.load(cols + req).to(tl.int64)
    if BOUNDARY:  # mamba_state_copy_boundary, with upstream's self-copy skip
        new = tl.load(new_computed + req).to(tl.int64)
        run = new - tl.load(counts + req).to(tl.int64) + 1
        aligned = new // BLOCK * BLOCK
        n = aligned - run
        dst = aligned // BLOCK - 1
        if (aligned < run) | ((dst == src) & (n == 0)):
            return
    else:
        n = tl.load(counts + req).to(tl.int64)
        if (src < 0) | (src == tl.load(gate + req)) | (n < 1):
            return
        dst = tl.load(dst_cols + req).to(tl.int64) if HAS_DST else src
    bt = tl.load(block_tables + tl.load(group_indices + i_s)).to(tl.pointer_type(tl.int32)) + req * bt_stride
    b_src = tl.load(bt + src).to(tl.int64)
    b_log = tl.load(bt + src + 1).to(tl.int64)
    b_dst = tl.load(bt + dst).to(tl.int64)
    if (b_src <= 0) | (b_dst <= 0):
        return
    state = tl.load(base_addrs + i_s).to(tl.pointer_type(tl.float32))
    slot = tl.load(block_strides + i_s) // 4
    i_hv, i_v = i_t // (V // 32), i_t % (V // 32)
    o_v = i_v * 32 + tl.arange(0, 32)
    p_state = i_hv * V * K + o_v[:, None] * K + tl.arange(0, K)[None, :]
    s0 = (i_hv * V + i_v * 32) * K
    o_d = (i_hv * V + o_v - o_v % _SUB) * K + _D + o_v % _SUB
    p_log = state + b_log * slot
    rep = (n >= 1) & (b_log > 0)
    mark = tl.load(p_log + s0, mask=rep, other=0.0).to(tl.int32, bitcast=True)
    own = tl.load(p_log + s0 + _OWNER, mask=rep, other=0.0).to(tl.int32, bitcast=True)
    bad = (n >= 1) & ((b_log <= 0) | (mark != _MARKER) | (own != b_src.to(tl.int32)))
    b_h = _replay(state, slot, b_src, p_log, s0, o_d, tl.where(rep, n, 0), p_state, 32, K)
    tl.debug_barrier()
    tl.store(state + b_dst * slot + p_state, tl.where(bad, float("nan"), b_h))


def slots_copy(ctx, num_reqs, idx_mapping, cols, gate, counts, new_computed=None, dst_cols=None):
    """mamba_utils (ctx: MambaSpecDecodeGPUContext): the collapse (cols _mamba_src_col_gpu, gate
    _mamba_state_idx_gpu, counts _mamba_src_off_gpu), or the boundary (cols state_idx_gpu,
    counts accepted_snapshot, new_computed)."""
    if num_reqs == 0:
        return
    HV, V, K = _SLOTS_SHAPE[0]
    _gdn_slots_copy_kernel[(num_reqs, ctx.num_states, HV * V // 32)](
        cols if idx_mapping is None else idx_mapping, cols, cols if gate is None else gate, counts,
        counts if new_computed is None else new_computed, cols if dst_cols is None else dst_cols,
        ctx.block_table_ptrs, ctx.block_table_stride_req, ctx.state_base_addrs,
        ctx.state_block_strides, ctx.state_conv_widths, ctx.state_group_indices, num_reqs,
        BLOCK=ctx.block_size, BOUNDARY=new_computed is not None,
        HAS_IDX_MAPPING=idx_mapping is not None, HAS_DST=dst_cols is not None,
        HV=HV, V=V, K=K, num_warps=4,
    )
'''

# ---- the GDN layer (r8's) ----
TAG = "# flan gdn-slots"
L_IMPORT = 'if os.environ.get("FLAN_GDN_REPLAY", ""):\n    from vllm.third_party'
L_IMPORT_NEW = f'''# {MARK}: or FLAN_GDN_SLOTS=1.
if os.environ.get("FLAN_GDN_REPLAY", "") or os.environ.get("FLAN_GDN_SLOTS", "") == "1":
    from vllm.third_party'''
L_INIT = '''                "lazy GDN states" if reason is None else f"upstream path ({reason})",
            )
'''
L_INIT_NEW = L_INIT + f'''        # {MARK}: FLAN_GDN_SLOTS=1, every spec
        # row of this layer is lazy on a 2-column view; a layer that cannot refuses to boot.
        self._flan_gdn_slots = _flan_gdn_replay is not None and _flan_gdn_replay.SLOTS
        if self._flan_gdn_slots:
            dims = (self.get_state_dtype()[1], self.head_k_dim, self.head_v_dim, 2)
            reason = _flan_gdn_replay.unsupported_reason(*dims)
            if self.speculative_config is not None and (
                reason or self.beta_scale != 1.0 or self.num_spec >= _flan_gdn_replay.MAX_WIDTH
            ):
                raise ValueError(f"FLAN_GDN_SLOTS=1: {{self.prefix}}: {{reason}}, {{self.num_spec}} drafts")
            # The align copies' slots path lives only in the overlay's mamba_utils.py: without it upstream's biased
            # copies would read the log block or another request's block as state (gate review P1-1).
            from vllm.v1.worker import mamba_utils as _flan_mu
            if getattr(_flan_mu, "_flan_gdn_slots", None) is None:
                raise RuntimeError("FLAN_GDN_SLOTS=1: v1/worker/mamba_utils.py is not the gdn-slots overlay's")
            _flan_gdn_replay.register_slots(self, self.get_state_shape()[1])
            logger.info_once("FLAN_GDN_SLOTS=1: one speculative GDN state block, spec rows lazy")
'''
L_CONV1 = "                max_query_len=spec_state_indices_tensor.size(-1),\n"
L_CONV1_NEW = f'''                max_query_len=self.num_spec + 1  {TAG}: the view is 2 wide
                if self._flan_gdn_slots
                else spec_state_indices_tensor.size(-1),
'''
L_CONV2 = "            max_query_len=state_indices.size(1),\n"
L_CONV2_NEW = f'''            max_query_len=self.num_spec + 1  {TAG}: the view is 2 wide
            if self._flan_gdn_slots
            else state_indices.size(1),
'''
L_FUSED = '''        replay = getattr(self, "_flan_gdn_replay", None)
        if replay is not None:
            if (
                replay.takes(num_requests)
'''
L_FUSED_NEW = f'''        if self._flan_gdn_slots:  {TAG}
            _flan_gdn_replay.fused_gdn_decode_post_conv_slots(
                mixed_qkv, a, b, self.A_log, self.dt_bias, state_indices[:num_requests],
                cu_seqlens[: num_requests + 1], num_accepted_tokens[:num_requests],
                self.kv_cache[1], core_attn_out, self.head_k_dim**-0.5, self.num_spec + 1,
                output_gate, self.norm.weight, self.layer_norm_epsilon, self.norm.activation,
            )
            return
''' + L_FUSED
L_GENERIC = '''            if replay is not None:
                replay.materialize_all(self, forward_context.attn_metadata)
            core_attn_out_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
'''
L_GENERIC_NEW = f'''            spec_update = fused_sigmoid_gating_delta_rule_update
            if self._flan_gdn_slots:  {TAG}: the lazy kernel, no epilogue
                spec_update = functools.partial(_flan_gdn_replay.slots_generic, self, mixed_qkv_spec)
            elif replay is not None:
                replay.materialize_all(self, forward_context.attn_metadata)
            core_attn_out_spec, last_recurrent_state = (
                spec_update(
'''

# ---- the GDN metadata builder (r8's) ----
B_FLAG = '_FLAN_GDN_REPLAY = bool(os.environ.get("FLAN_GDN_REPLAY", ""))\n'
B_FLAG_NEW = B_FLAG + f'_FLAN_GDN_SLOTS = os.environ.get("FLAN_GDN_SLOTS", "") == "1"  # {MARK}\n'
B_BUF = """\
        self.spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs, self.num_spec + 1),
"""
B_BUF_NEW = f"""\
        flan_slots = _FLAN_GDN_SLOTS and self.num_spec > 0  {TAG}: the 2-column view
        assert not flan_slots or self.num_speculative_blocks == 1, "FLAN_GDN_SLOTS=1: not 1 block"
        self.spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs, 2 if flan_slots else self.num_spec + 1),
"""

# ---- abstract.py (image) ----
A_IMPORT = "from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MambaSpec\n"
A_IMPORT_NEW = A_IMPORT + f'''import os  # noqa: E402  {MARK}

_FLAN_GDN_SLOTS = os.environ.get("FLAN_GDN_SLOTS", "")
if _FLAN_GDN_SLOTS not in ("", "0", "1"):
    raise ValueError(f"FLAN_GDN_SLOTS must be 0 or 1, not {{_FLAN_GDN_SLOTS!r}}")
'''
A_DECIDE = "        return 0\n    return vllm_config.num_speculative_tokens\n"
A_DECIDE_NEW = f'''        return 0
    if _FLAN_GDN_SLOTS == "1":  {TAG}: the lazy GDN kernel logs drafted tokens in one block
        return min(vllm_config.num_speculative_tokens, 1)
    return vllm_config.num_speculative_tokens
'''

# ---- mamba_utils.py (image) ----
U_IMPORT = "logger = init_logger(__name__)\n"
U_IMPORT_NEW = f'''import os  # noqa: E402  {MARK}

_flan_gdn_slots = None  # FLAN_GDN_SLOTS=1: the align copies replay the lazy GDN kernel's log
if os.environ.get("FLAN_GDN_SLOTS", "") == "1":
    from vllm.third_party.flash_linear_attention.ops import (
        fused_gdn_decode_post_conv_replay as _flan_gdn_slots,
    )
''' + U_IMPORT
U_CHECK = "                        self.state_conv_widths[idx] = 0\n"
U_CHECK_NEW = U_CHECK + f"""\
                        if _flan_gdn_slots is not None:  {TAG}
                            _flan_gdn_slots.check_temporal(attention, state)
"""
U_PRE = """\
        if num_reqs == 0 or not self.is_initialized:
            return
        total_states = self.num_states
        grid = (num_reqs, total_states, _TEMPORAL_TILES)
        precopy_mamba_align_fused_kernel[grid](
"""
U_PRE_NEW = f"""\
        if num_reqs == 0 or not self.is_initialized:
            return
        if _flan_gdn_slots is not None:  {TAG}: the collapse, on the pre-reset counts
            _flan_gdn_slots.slots_copy(self, num_reqs, idx_mapping, src_col_gpu, state_idx_gpu, token_bias_gpu)
        total_states = self.num_states
        grid = (num_reqs, total_states, _TEMPORAL_TILES)
        precopy_mamba_align_fused_kernel[grid](
"""
U_ZERO = "            ZERO_TEMPORAL_TOKEN_BIAS=self.replayssm is not None,\n"
U_ZERO_NEW = "            ZERO_TEMPORAL_TOKEN_BIAS=self.replayssm is not None or _flan_gdn_slots is not None,\n"
U_POST = """\
            SKIP_TEMPORAL_STATE_COPY=self.replayssm is not None,
            TEMPORAL_TILES=_TEMPORAL_TILES,
        )
"""
U_POST_NEW = f"""\
            SKIP_TEMPORAL_STATE_COPY=self.replayssm is not None or _flan_gdn_slots is not None,
            TEMPORAL_TILES=_TEMPORAL_TILES,
        )
        if _flan_gdn_slots is not None:  {TAG}: the boundary block, on the snapshot
            _flan_gdn_slots.slots_copy(self, num_reqs, idx_mapping, state_idx_gpu, None,
                                       accepted_snapshot, new_num_computed_tokens_gpu)
"""

EDITS = {
    GR.KERNEL_REL: [(K_DOC, K_DOC_NEW), (K_FLAGS, K_FLAGS_NEW), (K_SIG, K_SIG_NEW), (K_START, K_START_NEW),
                    (K_REPLAY, K_REPLAY_NEW), (K_WINDOW, K_WINDOW_NEW), (K_MARK, K_MARK_NEW),
                    (K_MARK_R8, K_CANARY_NEW), (K_MAT, K_MAT_NEW), (K_END, K_END_NEW)],
    GR.LAYER_REL: [(L_IMPORT, L_IMPORT_NEW), (L_INIT, L_INIT_NEW), (L_CONV1, L_CONV1_NEW), (L_CONV2, L_CONV2_NEW),
                   (L_FUSED, L_FUSED_NEW), (L_GENERIC, L_GENERIC_NEW)],
    GR.BUILDER_REL: [(B_FLAG, B_FLAG_NEW), (B_BUF, B_BUF_NEW)],
    ABSTRACT_REL: [(A_IMPORT, A_IMPORT_NEW), (A_DECIDE, A_DECIDE_NEW)],
    UTILS_REL: [(U_IMPORT, U_IMPORT_NEW), (U_CHECK, U_CHECK_NEW), (U_PRE, U_PRE_NEW), (U_ZERO, U_ZERO_NEW),
                (U_POST, U_POST_NEW)],
}


def read(path, want):
    data = open(path, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    assert got == want, f"{path}: sha256 {got}, not the file this overlay is written for ({want})"
    text = data.decode()
    assert "make_gdn_slots_overlay.py" not in text, f"{path}: already patched"
    return text


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    root, r8 = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) == 4 else "gdn-slots"
    texts = {rel: read(os.path.join(r8, os.path.basename(rel)), sha) for rel, sha in R8.items()}
    texts.update({rel: read(os.path.join(root, rel), sha) for rel, sha in IMAGE.items()})
    assert texts[GR.KERNEL_REL] == GR.KERNEL, "r8's baked kernel is not make_gdn_replay_overlay.py's KERNEL"
    for line in open(os.path.join(r8, "SHA256SUMS")):
        sha, rel = line.split()
        assert R8.get(rel) == sha, f"r8 SHA256SUMS: {rel} {sha}"
    outputs = {}
    for rel, edits in EDITS.items():
        s = texts[rel]
        for old, new in edits:
            assert s.count(old) == 1, f"{rel}: input changed: {old[:70]!r}"
            s = s.replace(old, new)
        assert s.count(MARK) >= 1
        compile(s, rel, "exec")
        outputs[rel] = s
    for rel, s in outputs.items():
        path = os.path.join(out, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".new", "w") as f:
            f.write(s)
        os.replace(path + ".new", path)
    with open(os.path.join(out, "SOURCES.sha256"), "w") as f:
        f.writelines(f"{sha}  {rel}\n" for rel, sha in {**R8, **IMAGE}.items())
    added = sum(len(new.splitlines()) - len(old.splitlines()) for e in EDITS.values() for old, new in e)
    print(f"gdn-slots overlay: {len(outputs)} files under {out}, {added} lines added")


if __name__ == "__main__":
    main()
