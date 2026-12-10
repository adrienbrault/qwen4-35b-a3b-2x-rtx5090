// flan: the three TopK instantiations of vllm#72427's bounded radix top-k (head aa7f0df2), as the PR's CMake
// generates them (bounded_radix_topk_gen/bounded_radix_topk_k<K>.cu, one per VLLM_BOUNDED_TOPK_VARIANT of
// bounded_radix_topk.h), here in one translation unit. Every other file in this directory except
// flan_bounded_topk_op.cpp is the PR head's, byte for byte (SOURCES.sha256). No torch headers in this unit: nvcc
// compiles it with vLLM's own flags (build.py), the op binding lives in flan_bounded_topk_op.cpp.
#include "bounded_radix_topk.cuh"

VLLM_DEFINE_BOUNDED_RADIX_TOPK(512);
VLLM_DEFINE_BOUNDED_RADIX_TOPK(1024);
VLLM_DEFINE_BOUNDED_RADIX_TOPK(2048);
