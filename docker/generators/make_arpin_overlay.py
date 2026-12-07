#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the arpin overlay: one fixed PCIe IPC all-reduce tactic table for every engine config, default off.

    python3 -I make_arpin_overlay.py <image vllm tree> [--out <out dir>, default ./arpin]

vLLM tunes FlashInfer's PCIe IPC all-reduce at boot against a file under the FlashInfer autotune cache, in a directory
keyed by a hash of the engine config (model_executor/warmup/flashinfer_autotune_cache.py). Every screen arm and every
launcher change therefore draws its own tactics: 49 candidates per row count, timed once on a hot L2, winners about
0.5 % apart, while in the c1 graph the two kernel variants differ by about 10 % (2.27 against 2.03-2.13 us per launch in
the author's c1 traces, not included). With FLAN_PCIE_AR_TUNE=<file>, TP rank 0 copies that file over the config's own before the
workspace loads it, the group waits on a CPU barrier, and tune() then finds every capture size cached (no profiling;
rank 0 rewrites the same table). Unset: the image's file exactly. The table is data the tuner wrote itself
(docker/overlay/r10/pcie-ar-r9.json: the served r9 configuration's, written on its first boot, 2026-12-07 00:54 UTC).
"""
import argparse
import hashlib
from pathlib import Path

REL = "distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
SHA = "8b67b0fc356a565095f56b475cc89c513e3a5eff051ab1c52e5beb0c1a79e9f2"  # the base image's (no stage replaces it)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vllm")
    ap.add_argument("--out", default="arpin")
    a = ap.parse_args()
    b = (Path(a.vllm) / REL).read_bytes()
    got = hashlib.sha256(b).hexdigest()
    assert got == SHA, f"{REL}: sha256 {got} != pinned {SHA}"
    s = b.decode()
    edits = [
        ("from pathlib import Path\n", "import os\nimport shutil\nfrom pathlib import Path\n"),
        ('    tune_cache = base_cache.with_name(f"pcie_ipc_allreduce_tp_{ranks}.json")\n',
         '    tune_cache = base_cache.with_name(f"pcie_ipc_allreduce_tp_{ranks}.json")\n'
         "    # flan overlay (arpin, flan/qwen4-35b/tools/make_arpin_overlay.py): one fixed tactic table for every\n"
         "    # engine config instead of each config's own tuning draw. Rank 0 copies it over this config's file, the\n"
         "    # group waits, and setup() then loads it with every capture size cached.\n"
         '    pinned = os.environ.get("FLAN_PCIE_AR_TUNE")\n'
         "    if pinned:\n"
         "        if tp_group.rank_in_group == 0:\n"
         "            shutil.copyfile(pinned, tune_cache)\n"
         "        tp_group.barrier()\n"
         '        logger.info("flan arpin: PCIe IPC all-reduce tactics from %s", pinned)\n'),
    ]
    for old, new in edits:
        assert s.count(old) == 1, f"anchor not found exactly once: {old[:70]!r}"
        s = s.replace(old, new, 1)
    compile(s, REL, "exec")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "flashinfer_pcie_ipc_all_reduce.py").write_text(s)
    (out / "SHA256SUMS").write_text(f"{hashlib.sha256(s.encode()).hexdigest()}  {REL}\n")
    print(f"wrote {out / 'flashinfer_pcie_ipc_all_reduce.py'}")


if __name__ == "__main__":
    main()
