"""Compile the optional SM120 extension using the candidate torch ABI, without a GPU."""
import json
import os
from importlib.metadata import distribution
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

# build.py, staged alongside this file, is the checked-in PR #72427 source verifier
# and cuobjdump parser. Neither helper loads the library.
from build import NVCC_FLAGS, resource_usage, sha256, verify_sources

def compile_topk(src, out, torch_root, abi):
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    cxx = os.environ.get("CXX", "c++")
    out.mkdir(parents=True, exist_ok=True)
    sources = verify_sources(str(src))
    kernel, binding = out / "kernel.o", out / "binding.o"
    nvcc = str(cuda / "bin/nvcc")
    subprocess.run([nvcc, "-std=c++17", "-arch=sm_120a", "-Xcompiler=-fPIC", *NVCC_FLAGS,
                    "-I" + str(cuda / "include/cccl"), "-c", src / "csrc/flan_bounded_topk_kernels.cu",
                    "-o", kernel], check=True)
    subprocess.run([cxx, "-std=c++20", "-O3", "-fPIC", f"-D_GLIBCXX_USE_CXX11_ABI={int(abi)}",
                    "-I" + str(torch_root / "include"), "-I" + str(cuda / "include"),
                    "-I" + str(cuda / "include/cccl"), "-c", src / "csrc/flan_bounded_topk_op.cpp",
                    "-o", binding], check=True)
    so = out / "flan_bounded_topk.so"
    subprocess.run([cxx, "-shared", "-Wl,-z,defs", kernel, binding,
                    "-L" + str(torch_root / "lib"), "-L" + str(cuda / "lib64"), "-L" + str(cuda / "lib"),
                    "-ltorch_cpu", "-lc10_cuda", "-lc10", "-lcudart", "-o", so], check=True)
    kernels, arches = resource_usage(str(so))
    if len(kernels) != 18 or not arches or any(not a.startswith("sm_120") for a in arches):
        raise ValueError(f"unexpected SM120 kernel inventory: {len(kernels)}, {arches}")
    if any(v["reg"] > 64 or v["shared"] > 48 * 1024 for v in kernels.values()):
        raise ValueError("bounded radix kernel exceeds the SM120 resources for a 1,024-thread CTA")
    info = {"sha256": sha256(so), "sources": sources, "resources": kernels,
            "arches": arches, "nvcc": subprocess.check_output([nvcc, "--version"], text=True).strip()}
    (out / "build-info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"PASS bounded_topk link, {len(kernels)} kernels, max regs {max(v['reg'] for v in kernels.values())}, "
          f"max shared {max(v['shared'] for v in kernels.values())}, SHA256 {info['sha256']}")

if __name__ == "__main__":
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    for tool in (os.environ.get("CXX", "c++"), "nm", "cuobjdump", str(cuda / "bin/nvcc")):
        if not shutil.which(tool):
            sys.exit(f"bounded top-k build requires {tool} in the nightly build stage")
    for header in ("cuda.h", "cuda_runtime.h", "cuda_runtime_api.h", "cuda_bf16.h", "cuda_fp16.h"):
        if not (cuda / "include" / header).is_file():
            sys.exit(f"bounded top-k build requires the CUDA dev header {cuda}/include/{header}")
    cub = Path("cub/block/block_scan.cuh")
    if not any((cuda / "include" / subdir / cub).is_file() for subdir in ("", "cccl")):
        sys.exit(f"bounded top-k build requires the CUDA dev header {cub} in the toolkit or CCCL include path")
    if not any((cuda / lib / "libcudart.so").is_file() for lib in ("lib64", "lib")):
        sys.exit(f"bounded top-k build requires linkable libcudart.so under {cuda}")
    torch_root = Path(distribution("torch").locate_file("torch"))
    version = runpy.run_path(str(torch_root / "version.py"))
    if (version["__version__"], version["cuda"]) != ("2.14.0+cu130", "13.0"):
        raise RuntimeError("expected the pinned 2.14.0+cu130 torch build")
    # Verify the exported std::string overload in the installed library without loading torch.
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", "-C", torch_root / "lib/libc10.so"], text=True)
    if not any("c10::detail::torchCheckFail(" in row and "std::__cxx11::basic_string" in row
               for row in symbols.splitlines()):
        raise RuntimeError("expected the libstdc++ C++11 ABI in libc10")
    print(f"verified torch {version['__version__']}, C++11 ABI=1", flush=True)
    compile_topk(Path(__file__).resolve().parent, Path(sys.argv[1]), torch_root, True)
