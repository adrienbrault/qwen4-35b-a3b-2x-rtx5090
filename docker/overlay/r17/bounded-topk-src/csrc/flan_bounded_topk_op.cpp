// flan: torch.ops.flan_topk.bounded_topk, vllm#72427's bounded radix top-k (one 1,024-thread CTA per row, 41,108 B of
// static shared memory, no workspace) outside vLLM's _C, so the served image can run it without a vLLM rebuild.
// The schema is torch.ops._C.persistent_topk's (csrc/torch_bindings.cpp):
//   bounded_topk(Tensor logits, Tensor lengths, Tensor! output, Tensor workspace, int k, int max_seq_len) -> ()
// and so are the semantics of the PR's bounded branch of launch_persistent_topk (csrc/attention/dsa/topk/topk.cu at
// the PR head): row r selects the k largest of logits[r, 0:min(max(lengths[r], 0), max_seq_len, logits.size(1))]
// (unordered; a row of n <= k columns gets 0..n-1 then -1), with max_cols = min(max(max_seq_len, 0), logits.size(1)).
// The workspace is accepted and unused. The PR routes logits with a non-unit column stride to top_k_per_row_decode;
// this op refuses them instead. Which calls take this op is the caller's choice (flan's qsa-bounded-topk overlay).
#include <algorithm>
#include <cstdint>

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include "bounded_radix_topk.h"

namespace {

template <int TopK>
void launch(const at::Tensor& logits, const int32_t* lengths, int32_t* output, int64_t num_rows, int64_t stride,
            uint32_t max_cols, cudaStream_t stream) {
  if (logits.scalar_type() == at::kBFloat16) {
    vllm::bounded_radix_topk::launch_bounded_radix_topk<TopK, __nv_bfloat16>(
        reinterpret_cast<const __nv_bfloat16*>(logits.const_data_ptr()), lengths, output, num_rows, stride, max_cols,
        stream);
  } else {
    vllm::bounded_radix_topk::launch_bounded_radix_topk<TopK, float>(logits.const_data_ptr<float>(), lengths, output,
                                                                     num_rows, stride, max_cols, stream);
  }
}

void bounded_topk(const at::Tensor& logits, const at::Tensor& lengths, at::Tensor& output, const at::Tensor& workspace,
                  int64_t k, int64_t max_seq_len) {
  (void)workspace;
  TORCH_CHECK(logits.is_cuda() && lengths.is_cuda() && output.is_cuda(), "bounded_topk: CUDA tensors only");
  TORCH_CHECK(logits.get_device() == lengths.get_device() && logits.get_device() == output.get_device(),
              "bounded_topk: tensors on different devices");
  TORCH_CHECK(logits.dim() == 2, "bounded_topk: logits must be 2D");
  TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16,
              "bounded_topk: logits must be float32 or bfloat16");
  TORCH_CHECK(logits.size(1) == 0 || logits.stride(1) == 1,
              "bounded_topk: logits columns must be contiguous (vllm#72427 sends strided rows to top_k_per_row_decode)");
  TORCH_CHECK(lengths.scalar_type() == at::kInt, "bounded_topk: lengths must be int32");
  TORCH_CHECK(lengths.dim() == 1 || lengths.dim() == 2, "bounded_topk: lengths must be 1D or 2D");
  TORCH_CHECK(lengths.is_contiguous(), "bounded_topk: lengths must be contiguous");
  TORCH_CHECK(k == 512 || k == 1024 || k == 2048, "bounded_topk supports k=512, 1024 or 2048, got k=", k);
  const int64_t num_rows = logits.size(0);
  TORCH_CHECK(lengths.numel() == num_rows, "bounded_topk: lengths size mismatch");
  TORCH_CHECK(output.scalar_type() == at::kInt && output.dim() == 2, "bounded_topk: output must be 2D int32");
  TORCH_CHECK(output.size(0) == num_rows && output.size(1) == k, "bounded_topk: output size mismatch");
  // The kernel writes row r at output + r * k.
  TORCH_CHECK(output.stride(1) == 1 && (num_rows <= 1 || output.stride(0) == k),
              "bounded_topk: output rows must be contiguous");
  if (num_rows == 0) return;
  const c10::cuda::CUDAGuard device_guard(logits.device());
  const uint32_t max_cols =
      static_cast<uint32_t>(std::min<int64_t>(std::max<int64_t>(max_seq_len, 0), logits.size(1)));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.device().index()).stream();
  const int32_t* lens = lengths.const_data_ptr<int32_t>();
  int32_t* out = output.mutable_data_ptr<int32_t>();
  const int64_t stride = logits.stride(0);
  if (k == 512) {
    launch<512>(logits, lens, out, num_rows, stride, max_cols, stream);
  } else if (k == 1024) {
    launch<1024>(logits, lens, out, num_rows, stride, max_cols, stream);
  } else {
    launch<2048>(logits, lens, out, num_rows, stride, max_cols, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Nothing to compute for a fake/meta tensor: the op only writes `output` in place.
void bounded_topk_meta(const at::Tensor&, const at::Tensor&, at::Tensor&, const at::Tensor&, int64_t, int64_t) {}

}  // namespace

TORCH_LIBRARY(flan_topk, m) {
  m.def("bounded_topk(Tensor logits, Tensor lengths, Tensor! output, Tensor workspace, int k, int max_seq_len) -> ()");
}

TORCH_LIBRARY_IMPL(flan_topk, CUDA, m) { m.impl("bounded_topk", &bounded_topk); }

TORCH_LIBRARY_IMPL(flan_topk, Meta, m) { m.impl("bounded_topk", &bounded_topk_meta); }
