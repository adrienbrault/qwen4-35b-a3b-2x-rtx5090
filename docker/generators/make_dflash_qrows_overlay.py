#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's dflash-qrows overlay: the DFlash2 drafter runs K + 1 query rows per request when the scheduler drafts
K < num_speculative_tokens (5 rows at 5-16 running requests on the served schedule [[1,4,7],[5,16,4]]), not 8.

    python3 -I make_dflash_qrows_overlay.py [<served speculator.py> [<out dir>]]
    defaults: ../overlay/r5/speculator.py (the r5 stage, baked into the r6 image) and ./dflash-qrows

Writes <out dir>/speculator.py (image path vllm/v1/worker/gpu/spec_decode/dflash/speculator.py): the served file,
byte for byte, plus one appended, marked block (BLOCK below) behind FLAN_DFLASH_QROWS; and <out dir>/SOURCES.sha256.
flan_qrows_check.py beside it is hand-written (FLAN_DFLASH_QROWS_CHECK, mounted by the qrc arm only).
Why: at 5-16 requests the drafter computes 8 rows per request and samples 7 while the step verifies 4: 3 of 8 rows are
wasted in every drafter GEMM, all-reduce (11 per step) and the nvfp4 lm_head candidate pass. Expected (drafter-q5
notes/phase0.md (c)): about 275 us of the 12.14 ms c16 step (2.3 %), 115 us at c8 (1.3 %), nothing at c1-c4.
Design: drafter-q5 DESIGN.md as revised by REVIEW-design.md (decisions R1-R7). Tests: tools/test_dflash_qrows.py.
The input must hash to the served copy (SOURCE_SHA256); every anchor the block depends on is asserted (count 1).
"""
import hashlib
import os
import sys

MARK = "flan overlay (flan/qwen4-35b/tools/make_dflash_qrows_overlay.py)"
REL = "v1/worker/gpu/spec_decode/dflash/speculator.py"
SOURCE_SHA256 = "fbea37a7778b2cf31adb88a52d71f7a966501380934f99db67b082ef370bebda"  # docker/overlay/r5/SHA256SUMS
ANCHORS = [  # what the block relies on in the served text
    "class DFlashSpeculator(DraftModelSpeculator):\n",  # the class it wraps
    "            decode_query_lens={self.num_query_per_req: self.max_num_reqs},\n",  # the one manager it re-keys
    "            self._generate_draft,\n            self.input_buffers,\n",  # capture() calls self._generate_draft
    "        return min(num_reqs * (self.num_speculative_steps + 1), self.max_num_tokens)\n",  # the context rows pinned
    "            uniform_token_count=self.num_query_per_req,\n",  # the dispatch key follows the swapped int
    "                self.num_query_per_req,\n                self.num_speculative_steps,\n",  # prep kernel arguments
    "        return self.draft_tokens[:num_reqs]\n\n\n# Extra programs",  # propose returns the real draft buffer
]
TAIL = "        NUM_PAD_PROGRAMS=_NUM_PAD_PROGRAMS,\n    )\n"

BLOCK = r'''

# ---------------------------------------------------------------------------------------------------------------------
# flan overlay (flan/qwen4-35b/tools/make_dflash_qrows_overlay.py): FLAN_DFLASH_QROWS, the DFlash2 drafter with K + 1
# query rows per request (anchor + K masks) when the scheduler drafts K < num_speculative_tokens, instead of 8.
#   unset or empty  the served class above, untouched: nothing below runs but the parse.
#   1               every request count whose scheduled K is below num_speculative_tokens;
#   lo-hi[,lo-hi]   only those request counts (e.g. 9-16): the others keep the 8-row path and its graphs.
#   anything else   raises here, at import.
# Drafts 1..K are the 8-row path's first K: every draft layer is causal (checked at init), the conv looks back one row
# inside a request, edge scores read step s-1, the walk is forward-greedy (drafter-q5 notes/phase0.md). Bits can differ
# only where a kernel's reduction order follows the row count. The target verifies every draft either way.
#  - init_cudagraph_manager: the one draft graph manager keys its FULL decode graphs by query length,
#    {K + 1: widest request count drafting K} from build_dynamic_sd_schedule_lookup, as the target keys its verify
#    graphs ({8: 4, 5: 16} for [[1,4,7],[5,16,4]]). A dispatch only reaches graphs of its own query length.
#  - propose: when the scheduler's K (the num_speculative_tokens argument) is below 7 at an enabled request count, the
#    served body runs with num_query_per_req = K + 1 and num_speculative_steps = K, host ints it reads for the prep and
#    pad kernels, the dispatch key and eager metadata. A replay reads nothing else from Python.
#  - _generate_draft (captured, or eager): with K + 1 rows it also sets the 10 convs' block_size, the walk's num_steps
#    and draft_tokens -> a [max_reqs, K] scratch the walk fills at row stride K, then copies the scratch into columns
#    :K of the real draft buffer (a reference kept at init, never self.draft_tokens, which is the scratch meanwhile).
#  - _num_graph_context_tokens stays num_reqs x 8: the context step and the drafter's context K/V are the served ones.
# A boot that is not eligible (another speculator, eager draft, probabilistic drafts, DP/DCP/PCP/LoRA, a non-causal
# layer, a compiled drafter, no schedule) logs one line and keeps the served path. FLAN_DFLASH_QROWS_CHECK=N[:M]
# (diagnostic, needs flan_qrows_check.py mounted beside this file): see that file.
import os as _flan_os


def _flan_qrows_parse(value: str, check: str) -> list[tuple[int, int]] | None:
    """FLAN_DFLASH_QROWS -> inclusive request-count ranges, or None for the served path."""
    value = value.strip()
    if not value:
        if check.strip():
            raise ValueError("FLAN_DFLASH_QROWS_CHECK is set without FLAN_DFLASH_QROWS")
        return None
    if value == "1":
        return [(1, 1 << 30)]
    ranges = []
    for part in value.split(","):
        lo, sep, hi = part.strip().partition("-")
        if not (sep and lo.isdecimal() and hi.isdecimal() and 1 <= int(lo) <= int(hi)):
            raise ValueError(f"FLAN_DFLASH_QROWS={value!r}: expected 1 or lo-hi[,lo-hi] request counts")
        ranges.append((int(lo), int(hi)))
    return ranges


def _flan_qrows_query_lens(
    lookup: list[int], reqs: set[int], steps: int, keep_served: bool
) -> tuple[dict[int, int], list[int]]:
    """lookup: build_dynamic_sd_schedule_lookup's dense batch size -> K. Returns the draft graphs' {query length:
    widest request count} and the request counts that may run K + 1 rows: those in reqs whose K is in 1..steps-1.
    Other drafting counts keep steps + 1 rows (so a partial range keeps their 8-row graphs); counts drafting 0 run no
    query pass. VllmConfig.get_decode_cudagraph_query_lens's comprehension; keep_served (check mode) adds the 8-row
    graphs at every count for the shadow."""
    qlens: dict[int, int] = {}
    kreqs = []
    for n in range(1, len(lookup)):
        k = lookup[n]
        if 0 < k < steps and n in reqs:
            kreqs.append(n)
        elif k:
            k = steps
        if k:
            qlens[k + 1] = n  # ascending n: each query length keeps its widest batch
    if keep_served:
        qlens[steps + 1] = len(lookup) - 1
    return qlens, kreqs


class _FlanQrowsSwap:
    """Set (obj, name, value) triples on entry; restore them in reverse on exit, also after an exception or a set
    that failed part way."""

    def __init__(self, triples):
        self.triples, self.saved = triples, []

    def __enter__(self):
        try:
            for obj, name, value in self.triples:
                old = getattr(obj, name)
                setattr(obj, name, value)
                self.saved.append((obj, name, old))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        while self.saved:
            obj, name, old = self.saved.pop()
            setattr(obj, name, old)
        return False


def _flan_qrows_ineligible(self, convs) -> str | None:
    """Why this drafter must stay on the served path, or None (R7: every draft layer causal)."""
    from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule

    causal = self._group_causal
    causal = causal.values() if isinstance(causal, dict) else [causal]
    checks = (
        (type(self).__name__ == "DFlash2Speculator" and hasattr(self, "candidate_sampler"), "not DFlash2"),
        (self.query_cudagraph_manager.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY, "draft not in FULL graphs"),
        (self.speculative_config.uses_dynamic_speculative_decoding(), "no num_speculative_tokens_per_batch_size"),
        (not self.sample_from_anchor and self.num_query_per_req == self.num_speculative_steps + 1, "not fill-in"),
        (
            self.draft_logits is None
            and self.draft_watermarker is None
            and not self.enable_adaptive_verification
            and not self.context_kv_only,
            "probabilistic drafts, watermarking, adaptive verification or context_kv_only",
        ),
        (
            self.dp_size == 1
            and self.dcp_size == 1
            and self.pcp_manager is None
            and self.vllm_config.lora_config is None,
            "DP, DCP, PCP or LoRA",
        ),
        (not self.requires_non_causal and all(causal), "a non-causal draft layer"),
        (not has_compiled_submodule(self.model), "a compiled drafter"),
        (bool(convs) and all(c.block_size == self.num_query_per_req for c in convs), "no conv at the served rows"),
    )
    return next((why for ok, why in checks if not ok), None)


def _flan_qrows_init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
    # Runs after set_attn, twice per boot (memory profiling, then the real KV cache): rebuilt from scratch each time.
    _flan_qrows_served_init_cg(self, cudagraph_mode)
    for name in ("propose", "_generate_draft", "_num_graph_context_tokens"):
        self.__dict__.pop(name, None)
    self._flan_qrows = None
    convs = [m for m in self.model.modules() if type(m).__name__ == "DFlashGroupedConv"]
    why = _flan_qrows_ineligible(self, convs)
    if why is None:
        from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

        lookup = build_dynamic_sd_schedule_lookup(
            self.speculative_config.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=self.max_num_reqs,
            vllm_num_speculative_tokens=self.num_speculative_steps,
        )
        reqs = {n for n in range(1, self.max_num_reqs + 1) for lo, hi in _FLAN_QROWS if lo <= n <= hi}
        st = _flan_qrows_enable(self, lookup, reqs, convs, _FLAN_QROWS_CHECK)
        if st is None:
            why = "no request count in FLAN_DFLASH_QROWS drafts fewer than num_speculative_tokens"
    if why is not None:
        logger.warning_once("flan qrows: the drafter keeps its served 8-row path: %s", why)
        return
    logger.info_once(
        "flan qrows: K + 1 query rows per request, K by running requests %s; draft graphs {query length: widest "
        "batch} %s; check %s",
        str({n: lookup[n] for n in sorted(st.reqs)}),
        str(st.qlens),
        "off" if st.check is None else f"every {st.check.every} K-row steps",
    )


def _flan_qrows_enable(self, lookup, reqs, convs, check_cls):
    import types

    steps = self.num_speculative_steps
    qlens, kreqs = _flan_qrows_query_lens(lookup, reqs, steps, check_cls is not None)
    if not kreqs:
        return None
    mgr = self.query_cudagraph_manager  # R1: one manager, its decode graphs keyed by query length
    self.query_cudagraph_manager = type(mgr)(
        self.vllm_config, self.device, mgr.cudagraph_mode, decode_query_lens=qlens
    )
    cls = type(self)
    self._flan_qrows = st = types.SimpleNamespace(
        steps=steps,
        q=steps + 1,
        reqs=frozenset(kreqs),
        qlens=qlens,
        convs=convs,
        draft_tokens=self.draft_tokens,  # R3/P2-2: the real buffer, saved while nothing is swapped
        scratch=torch.zeros(self.max_num_reqs * (steps - 1), dtype=self.draft_tokens.dtype, device=self.device),
        generate=cls._generate_draft,
        propose=cls.propose,
        check=None if check_cls is None else check_cls(self.draft_tokens),
    )
    # Instance attributes: DFlash2Speculator overrides _generate_draft, and an ineligible boot keeps the class's.
    self._generate_draft = types.MethodType(_flan_qrows_generate_draft, self)
    self.propose = types.MethodType(_flan_qrows_propose, self)
    self._num_graph_context_tokens = types.MethodType(_flan_qrows_context_tokens, self)
    return st


def _flan_qrows_context_tokens(self, num_reqs: int) -> int:
    # R4: the context step keeps the served steps + 1 rows per request, whatever K this step drafts.
    return min(num_reqs * self._flan_qrows.q, self.max_num_tokens)


def _flan_qrows_generate_draft(self, num_reqs: int, num_tokens_padded: int, *args, **kwargs) -> None:
    st = self._flan_qrows
    q = num_tokens_padded // num_reqs  # the layout this forward runs: a captured descriptor's, or the eager batch's
    if q == st.q:
        return st.generate(self, num_reqs, num_tokens_padded, *args, **kwargs)
    k = q - 1
    max_reqs = self.max_num_reqs
    swap = [
        (self, "num_query_per_req", q),
        (self, "num_speculative_steps", k),
        (self.candidate_sampler, "num_steps", k),  # the walk's constexpr; its [max_reqs, 7, 16] buffer is enough
        (self, "draft_tokens", st.scratch[: max_reqs * k].view(max_reqs, k)),
    ] + [(conv, "block_size", q) for conv in st.convs]
    with _FlanQrowsSwap(swap):
        st.generate(self, num_reqs, num_tokens_padded, *args, **kwargs)
    # R3: inside the graph, the walk's [n, K] rows into columns :K of the real buffer the runner reads.
    st.draft_tokens[:num_reqs, :k].copy_(st.scratch[: num_reqs * k].view(num_reqs, k))


@torch.inference_mode()
def _flan_qrows_propose(self, *args, **kwargs) -> torch.Tensor:
    st = self._flan_qrows
    k = kwargs.get("num_speculative_tokens")
    num_reqs = (args[0] if args else kwargs["input_batch"]).num_reqs
    if not k or k >= st.steps or num_reqs not in st.reqs or kwargs.get("dummy_run"):
        return st.propose(self, *args, **kwargs)

    def k_rows() -> torch.Tensor:
        with _FlanQrowsSwap([(self, "num_query_per_req", k + 1), (self, "num_speculative_steps", k)]):
            return st.propose(self, *args, **kwargs)

    if st.check is None:
        return k_rows()
    return st.check.step(self, num_reqs, k, lambda: st.propose(self, *args, **kwargs), k_rows)


_FLAN_QROWS = _flan_qrows_parse(
    _flan_os.environ.get("FLAN_DFLASH_QROWS", ""), _flan_os.environ.get("FLAN_DFLASH_QROWS_CHECK", "")
)
if _FLAN_QROWS is not None:
    _FLAN_QROWS_CHECK = None
    if _flan_os.environ.get("FLAN_DFLASH_QROWS_CHECK", "").strip():
        from vllm.v1.worker.gpu.spec_decode.dflash.flan_qrows_check import QrowsCheck as _FLAN_QROWS_CHECK
    _flan_qrows_served_init_cg = DFlashSpeculator.init_cudagraph_manager
    DFlashSpeculator.init_cudagraph_manager = _flan_qrows_init_cudagraph_manager
'''


def generate(served: str) -> str:
    """The overlay text from the served speculator's text (asserted against SOURCE_SHA256 by main)."""
    assert MARK not in served, "already patched"
    for anchor in ANCHORS:
        assert served.count(anchor) == 1, f"served speculator changed: {anchor[:70]!r}"
    assert served.endswith(TAIL), "served speculator changed: not the prepare_dflash_inputs launch at the end"
    return served + BLOCK


def main():
    if len(sys.argv) > 3:
        sys.exit(__doc__)
    q = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(q, "overlay", "r5", "speculator.py")
    out = sys.argv[2] if len(sys.argv) > 2 else "dflash-qrows"
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    assert got == SOURCE_SHA256, f"{src}: sha256 {got}, not the served speculator ({SOURCE_SHA256})"
    text = generate(data.decode())
    compile(text, REL, "exec")
    os.makedirs(out, exist_ok=True)
    for name, body in (("speculator.py", text), ("SOURCES.sha256", f"{SOURCE_SHA256}  {REL}\n")):
        path = os.path.join(out, name)
        with open(path + ".new", "w") as f:
            f.write(body)
        os.replace(path + ".new", path)


if __name__ == "__main__":
    main()
