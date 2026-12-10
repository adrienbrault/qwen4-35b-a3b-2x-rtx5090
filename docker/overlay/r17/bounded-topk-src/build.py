#!/usr/bin/env python3
"""Build torch.ops.flan_topk.bounded_topk (vllm#72427's bounded radix top-k) for sm_120a with the image's own torch.

    python3 -I build.py --probe                 exit 0 when this container can compile CUDA (nvcc, cuda_runtime.h,
                                                cub, ninja), 3 otherwise; prints what it found as one JSON line
    python3 -I build.py <ext dir> <out dir>     verify csrc/ against SOURCES.sha256, build, check the kernels' resources

Run by build.sh inside the served qwen4 image (vllm/vllm-openai:qwen4 + flan's overlays: Python 3.14, torch 2.14.0,
CUDA 13.2.1 with cuda-nvcc-13-2 installed for FlashInfer's runtime JIT), with no GPU. torch.utils.cpp_extension.load
compiles csrc/flan_bounded_topk_kernels.cu (the PR's kernel, TopK 512/1024/2048 x fp32/bf16 x VecSize 1/2/4) with the
flags vLLM's CMake gives its topk sources (torch's COMMON_NVCC_FLAGS without the __CUDA_NO_HALF* defines,
-DENABLE_FP8, no fast math) for 12.0a only, and csrc/flan_bounded_topk_op.cpp (the op), into <out dir>/build/; then
copies the library to <out dir>/flan_bounded_topk.so and writes <out dir>/build-info.json (torch, CUDA, nvcc, the
sources' and the library's sha256, per-kernel resource usage).
Resource check (cuobjdump -res-usage on the library): every bounded_radix_topk_kernel instantiation must fit a
1,024-thread block on SM120 (REG <= 64: 65,536 registers per SM; static SHARED <= 48 KiB, no opt-in). The PR's kernel
has no __launch_bounds__, so a compiler that spends more registers would build a kernel that fails every launch with
"too many resources requested"; the build fails here instead. Spills (LOCAL > 0) are reported, not fatal.
"""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

NAME = "flan_bounded_topk"
ARCH = "12.0a"
NVCC_FLAGS = [
    "-O3",
    # vLLM's CMake removes torch's four __CUDA_NO_HALF* defines for CUDA >= 12 (cmake/utils.cmake,
    # get_torch_gpu_compiler_flags); cpp_extension adds them first, so undefine them after.
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-DENABLE_FP8",
]
CXX_FLAGS = ["-O3"]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def toolchain():
    """What this container offers for a CUDA extension build."""
    import torch
    from torch.utils import cpp_extension

    home = cpp_extension.CUDA_HOME or ""
    nvcc = os.path.join(home, "bin", "nvcc") if home else ""
    inc = os.path.join(home, "include") if home else ""
    info = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "cuda_home": home,
        "nvcc": os.access(nvcc, os.X_OK) if nvcc else False,
        "cuda_runtime_h": os.path.isfile(os.path.join(inc, "cuda_runtime.h")) if inc else False,
        # CUDA 13 keeps CCCL under include/cccl (nvcc adds it); older toolkits under include/.
        "cub": any(os.path.isfile(os.path.join(inc, d, "cub/block/block_scan.cuh")) for d in ("", "cccl"))
        if inc else False,
        "ninja": cpp_extension.is_ninja_available(),
        "cuobjdump": bool(shutil.which("cuobjdump") or (home and os.access(os.path.join(home, "bin", "cuobjdump"),
                                                                               os.X_OK))),
    }
    if info["nvcc"]:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
        m = re.search(r"release (\d+\.\d+), V([\d.]+)", out)
        info["nvcc_version"] = m.group(2) if m else out.strip().splitlines()[-1:]
    info["ok"] = all(info[k] for k in ("cuda_home", "nvcc", "cuda_runtime_h", "cub", "ninja"))
    return info


def verify_sources(ext):
    sums = os.path.join(ext, "SOURCES.sha256")
    bad, listed = [], set()
    for line in open(sums):
        want, rel = line.split()
        listed.add(rel)
        got = sha256(os.path.join(ext, rel))
        if got != want:
            bad.append(f"{rel}: {got} != {want}")
    present = {os.path.relpath(p, ext) for p in glob.glob(os.path.join(ext, "csrc", "**", "*"), recursive=True)
               if os.path.isfile(p)}
    unlisted = sorted(present - listed)
    assert not bad and not unlisted, f"SOURCES.sha256: {bad} unlisted {unlisted}"
    return {rel: sha256(os.path.join(ext, rel)) for rel in sorted(listed)}


def resource_usage(so):
    tool = shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin",
                                                     "cuobjdump")
    out = subprocess.run([tool, "-res-usage", so], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    print(out.stdout, flush=True)  # the raw report, so a format this parser misses is in the build log
    kernels = {}
    for m in re.finditer(r"Function ([^\s:]+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", out.stdout):
        name, reg, stack, shared, local = m.group(1), *map(int, m.group(2, 3, 4, 5))
        if "bounded_radix_topk_kernel" in name:
            kernels[name] = {"reg": reg, "stack": stack, "shared": shared, "local": local}
    return kernels, re.findall(r"arch = (sm_\w+)", out.stdout)


def build(ext, out):
    import torch
    from torch.utils import cpp_extension

    tc = toolchain()
    print(json.dumps({"toolchain": tc}), flush=True)
    assert tc["ok"], "this container cannot build CUDA extensions; rerun build.sh with DEVEL=1"
    sources = verify_sources(ext)
    os.environ["TORCH_CUDA_ARCH_LIST"] = ARCH  # the image's ENV lists 7.5 ... 12.0
    os.environ.setdefault("MAX_JOBS", "4")
    bdir = os.path.join(out, "build")
    os.makedirs(bdir, exist_ok=True)
    csrc = os.path.join(ext, "csrc")
    path = cpp_extension.load(
        name=NAME,
        sources=[os.path.join(csrc, "flan_bounded_topk_kernels.cu"), os.path.join(csrc, "flan_bounded_topk_op.cpp")],
        extra_include_paths=[csrc],
        extra_cflags=CXX_FLAGS,
        extra_cuda_cflags=NVCC_FLAGS,
        build_directory=bdir,
        is_python_module=False,
        verbose=True,
    )
    assert hasattr(torch.ops.flan_topk, "bounded_topk"), "the library loaded without registering flan_topk::bounded_topk"
    kernels, archs = resource_usage(path)
    assert len(kernels) == 18, (f"expected 18 bounded_radix_topk_kernel instantiations (3 TopK x 2 dtypes x 3 VecSize) "
                                f"in cuobjdump -res-usage, parsed {len(kernels)}: {sorted(kernels)}")
    assert archs and all(a.startswith("sm_120") for a in archs), f"cubin archs {sorted(set(archs))}, expected sm_120a"
    too_big = {k: v for k, v in kernels.items() if v["reg"] > 64 or v["shared"] > 48 * 1024}
    assert not too_big, f"kernels that cannot launch 1,024 threads on SM120: {too_big}"
    spills = {k: v["local"] for k, v in kernels.items() if v["local"]}
    dst = os.path.join(out, NAME + ".so")
    shutil.copyfile(path, dst + ".new")
    os.replace(dst + ".new", dst)
    info = {"toolchain": tc, "arch": ARCH, "nvcc_flags": NVCC_FLAGS, "sources": sources,
            "library": {"path": dst, "sha256": sha256(dst)},
            "kernels": kernels, "max_reg": max(v["reg"] for v in kernels.values()),
            "max_shared": max(v["shared"] for v in kernels.values()), "spills": spills,
            "upstream": "vllm#72427 head aa7f0df21fa50e2a8397e0a9b5ba9800fc7fe535"}
    with open(os.path.join(out, "build-info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({"built": dst, "sha256": info["library"]["sha256"], "max_reg": info["max_reg"],
                      "max_shared": info["max_shared"], "spills": spills}))


def main():
    if sys.argv[1:] == ["--probe"]:
        info = toolchain()
        print(json.dumps(info))
        sys.exit(0 if info["ok"] else 3)
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]))


if __name__ == "__main__":
    main()
