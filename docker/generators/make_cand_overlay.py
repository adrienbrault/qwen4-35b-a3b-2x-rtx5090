#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's cand-sample overlays of vLLM's GPU model runner and of the top-k/top-p dispatcher.

    python3 -I make_cand_overlay.py <image vllm dir> <out dir>     (writes model_runner.py, topk_topp_sampler.py,
                                                                     SOURCES.sha256 into <out dir>)

Mounts (vllm = /usr/local/lib/python3.14/dist-packages/vllm), all three together:
  <out>/model_runner.py       over vllm/v1/worker/gpu/model_runner.py
  <out>/topk_topp_sampler.py  over vllm/v1/sample/ops/topk_topp_sampler.py
  overlay/cand/cand_exchange.py  as  vllm/v1/worker/gpu/sample/cand_exchange.py (hand-written, not generated)

Why: batch-sharded sampling (r6) sends each peer half of every verify row, an NCCL all-to-all of 409 us per c16 step
(round-6 profile). cand_exchange.py exchanges the top-K candidates of each shard instead (its docstring has the
mechanism and the exactness argument). The model runner gains an import, a None field, the field set from
FLAN_CAND_SAMPLE after the samplers are built, and in sample() a plan from the global batch before sharding, a call
that replaces all_to_all_vocab_shards on planned steps and a disarm after the owner's sampler; the dispatcher gains a
None field and a None check that hand a planned step's top-k/top-p cut to cand_exchange. FLAN_CAND_SAMPLE unset or 0:
the field stays None and every new line is a None check, so the path is upstream's. Both inputs must hash to the
image's files these edits are written for (r6 overlays neither); every edit is asserted against the upstream text and
carries the flan marker.
"""
import hashlib
import os
import sys

MARK = "flan overlay (flan/qwen4-35b/tools/make_cand_overlay.py)"
SOURCES = {
    "v1/worker/gpu/model_runner.py": "522842542a8246ef2eff9cd8fbf7b90de2a17fc8a05babb6c7fec1a93dd4249d",
    "v1/sample/ops/topk_topp_sampler.py": "1833b7baa7ee07e0ee779ebbd46bd1830c4040d1b5660ea6216b2ccf0590bc1e",
}
A2A = (
    "            logits = all_to_all_vocab_shards(\n"
    "                local_logits,\n"
    "                shard_metadata.num_logits_per_rank,\n"
    "                shard_metadata.num_local_logits,\n"
    "            )\n"
)
STRUCT = (
    "            self.structured_outputs_worker = StructuredOutputsWorker(\n"
    "                max_num_logits=self.max_num_reqs * self.decode_query_len,\n"
    "                vocab_size=self.vocab_size,\n"
    "                device=self.device,\n"
    "                mask_stride=self.decode_query_len,\n"
    "            )\n"
)
GATHER = (
    "        if shard_metadata is not None:\n"
    "            # Gather the sharded sampler outputs from the TP ranks into a single\n"
)
EDITS = {
    "v1/worker/gpu/model_runner.py": [
        ("from vllm.v1.worker.gpu.sample.sampler import Sampler\n",
         "from vllm.v1.worker.gpu.sample.sampler import Sampler\n"
         f"from vllm.v1.worker.gpu.sample import cand_exchange as _flan_cand  # {MARK}\n"),
        ("        self.batch_sharder: BatchSharder | None = None\n",
         "        self.batch_sharder: BatchSharder | None = None\n"
         f"        # {MARK}: cand-sample, None unless FLAN_CAND_SAMPLE.\n"
         "        self.cand_exchange: \"_flan_cand.CandExchange | None\" = None\n"),
        (STRUCT,
         STRUCT + f"            # {MARK}: after the samplers.\n"
         "            self.cand_exchange = _flan_cand.from_env(self)\n"),
        ("        shard_metadata = None\n        global_input_batch = input_batch\n",
         "        shard_metadata = None\n        global_input_batch = input_batch\n"
         f"        # {MARK}: K of a cand-sample\n"
         "        # step, from the global batch's replicated host state; None: upstream's path.\n"
         "        flan_cand_k = (\n"
         "            None\n"
         "            if self.cand_exchange is None\n"
         "            else self.cand_exchange.plan(input_batch, grammar_output)\n"
         "        )\n"),
        (A2A,
         f"            if flan_cand_k is not None:  # {MARK}\n"
         "                logits = self.cand_exchange.exchange(\n"
         "                    local_logits, shard_metadata, flan_cand_k\n"
         "                )\n"
         "            else:\n" + "".join("    " + line for line in A2A.splitlines(keepends=True))),
        (GATHER,
         f"        if flan_cand_k is not None:  # {MARK}: disarm\n"
         "            self.cand_exchange.after_sample(logits, input_batch, sampler_output)\n\n" + GATHER),
    ],
    "v1/sample/ops/topk_topp_sampler.py": [
        ("logger = init_logger(__name__)\n",
         "logger = init_logger(__name__)\n\n"
         f"# {MARK}: set by\n"
         "# vllm/v1/worker/gpu/sample/cand_exchange.py only while a cand-sample step's owner samples.\n"
         "_FLAN_CAND_CUT = None\n"),
        ("    if p is None and k is None:\n        return logits\n\n"
         "    if HAS_TRITON and topk_topp_triton.is_supported(logits.shape[-1]):\n",
         "    if p is None and k is None:\n        return logits\n\n"
         f"    # {MARK}: a cand-sample\n"
         "    # step's cut from its candidates; None: upstream's dispatch below.\n"
         "    if _FLAN_CAND_CUT is not None:\n"
         "        return _FLAN_CAND_CUT(logits, k, p)\n\n"
         "    if HAS_TRITON and topk_topp_triton.is_supported(logits.shape[-1]):\n"),
    ],
}


def generate(vllm_dir: str, out_dir: str) -> dict[str, str]:
    """Write the overlays and SOURCES.sha256 into out_dir; returns {relpath: input sha256}."""
    hashes = {}
    os.makedirs(out_dir, exist_ok=True)
    for rel, edits in EDITS.items():
        data = open(os.path.join(vllm_dir, rel), "rb").read()
        sha = hashlib.sha256(data).hexdigest()
        assert sha == SOURCES[rel], f"{rel}: sha256 {sha}, not the image file these edits are written for"
        s = data.decode()
        assert "make_cand_overlay.py" not in s, f"{rel}: already patched"
        for old, new in edits:
            assert s.count(old) == 1, f"{rel}: upstream changed: {old[:70]!r}"
            s = s.replace(old, new)
        compile(s, rel, "exec")
        with open(os.path.join(out_dir, os.path.basename(rel)), "w") as f:
            f.write(s)
        hashes[rel] = sha
    with open(os.path.join(out_dir, "SOURCES.sha256"), "w") as f:
        f.writelines(f"{sha}  {rel}\n" for rel, sha in hashes.items())
    return hashes


if __name__ == "__main__":
    generate(*sys.argv[1:3])
