// SPDX-License-Identifier: MIT
// flan r24 overlay (make_r24_overlay.py): 1-CTA 256-thread SMEM warp-scan CUDA
// moe_align_block_size with PDL for num_experts=256, numel<=1024, expert_map=None.
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>

template <typename scalar_t, bool UsePdl>
__global__ void flan_moe_align_256_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t numel,
    int32_t max_num_tokens_padded,
    int32_t block_size
) {
#if __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        asm volatile("griddepcontrol.wait;");
    }
#endif
    const int tid = threadIdx.x;  // 0..255 (1 thread per expert)
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[257];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_warp[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < numel; i += 256) {
        int32_t e = static_cast<int32_t>(topk_ids[i]);
        if (e >= 0 && e < 256) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    int32_t c = s_cnt[tid];
    int32_t padded = (c + block_size - 1) / block_size * block_size;

    // 8-warp inclusive prefix sum in registers + 8-element warp-0 scan
    int32_t val = padded;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffffu, val, offset);
        if (lane >= offset) val += n;
    }
    if (lane == 31) {
        s_warp[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t wv = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffffu, wv, offset);
            if (lane >= offset) wv += n;
        }
        if (lane < 8) {
            s_warp[lane] = wv;
        }
    }
    __syncthreads();

    int32_t warp_base = (warp == 0) ? 0 : s_warp[warp - 1];
    int32_t incl = warp_base + val;
    int32_t excl = incl - padded;
    s_off[tid] = excl;
    s_cur[tid] = excl;
    if (tid == 255) {
        s_off[256] = incl;
        total_tokens_post_pad[0] = incl;
    }
    __syncthreads();

    // Fill full sorted_token_ids buffer with numel sentinel (matches upstream)
    for (int j = tid; j < max_num_tokens_padded; j += 256) {
        sorted_token_ids[j] = numel;
    }
    int32_t b_start = excl / block_size;
    int32_t b_end = incl / block_size;
    for (int b = b_start; b < b_end; ++b) {
        expert_ids[b] = tid;
    }
    __syncthreads();

    for (int i = tid; i < numel; i += 256) {
        int32_t e = static_cast<int32_t>(topk_ids[i]);
        if (e >= 0 && e < 256) {
            int32_t pos = atomicAdd(&s_cur[e], 1);
            sorted_token_ids[pos] = i;
        }
    }

#if __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        __syncthreads();
        asm volatile("griddepcontrol.launch_dependents;");
    }
#endif
}

void flan_moe_align_256(
    torch::Tensor topk_ids,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t block_size,
    bool enable_pdl
) {
    const int32_t numel = static_cast<int32_t>(topk_ids.numel());
    const int32_t max_pad = static_cast<int32_t>(sorted_token_ids.numel());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto dummy_t) {
        using scalar_t = decltype(dummy_t);
        const scalar_t* tk = topk_ids.data_ptr<scalar_t>();
        int32_t* st = sorted_token_ids.data_ptr<int32_t>();
        int32_t* ex = expert_ids.data_ptr<int32_t>();
        int32_t* nt = num_tokens_post_pad.data_ptr<int32_t>();
        if (enable_pdl) {
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(1);
            cfg.blockDim = dim3(256);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = stream;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            cudaLaunchKernelEx(&cfg, flan_moe_align_256_kernel<scalar_t, true>,
                tk, st, ex, nt, numel, max_pad, static_cast<int32_t>(block_size));
        } else {
            flan_moe_align_256_kernel<scalar_t, false><<<1, 256, 0, stream>>>(
                tk, st, ex, nt, numel, max_pad, static_cast<int32_t>(block_size));
        }
    };

    if (topk_ids.scalar_type() == torch::kInt32) {
        launch(int32_t{});
    } else if (topk_ids.scalar_type() == torch::kInt64) {
        launch(int64_t{});
    } else {
        TORCH_CHECK(false, "flan_moe_align_256: unsupported topk_ids dtype");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flan_moe_align_256", &flan_moe_align_256);
}
