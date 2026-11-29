#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace radix_kv {
namespace cuda {

// Writes projected K and V tensors [num_tokens, num_kv_heads, head_dim] into
// paged KV storage [num_blocks, 2, page_size, num_kv_heads, head_dim] via slot_mapping.
// Requires head_dim divisible by 8 (128-bit vectorized BF16 copy).
__global__ void reshape_and_cache_bf16_kernel(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ slot_mapping,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size) {
    const int32_t token_idx = blockIdx.x;
    if (token_idx >= num_tokens) {
        return;
    }
    const int32_t slot = slot_mapping[token_idx];
    if (slot < 0) {
        // Padding token inside a static CUDA Graph batch.
        return;
    }

    const int32_t block_idx = slot / page_size;
    const int32_t page_offset = slot % page_size;
    const int32_t vec_stride = head_dim / 8;
    const int32_t total_vecs = num_kv_heads * vec_stride;

    const int64_t src_token_base = static_cast<int64_t>(token_idx) * num_kv_heads * head_dim;
    const int64_t page_elems = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;
    const int64_t dst_k_base = (static_cast<int64_t>(block_idx) * 2 + 0) * page_elems +
                               static_cast<int64_t>(page_offset) * num_kv_heads * head_dim;
    const int64_t dst_v_base = (static_cast<int64_t>(block_idx) * 2 + 1) * page_elems +
                               static_cast<int64_t>(page_offset) * num_kv_heads * head_dim;

    const uint4* __restrict__ k_src = reinterpret_cast<const uint4*>(key + src_token_base);
    const uint4* __restrict__ v_src = reinterpret_cast<const uint4*>(value + src_token_base);
    uint4* __restrict__ k_dst = reinterpret_cast<uint4*>(kv_cache + dst_k_base);
    uint4* __restrict__ v_dst = reinterpret_cast<uint4*>(kv_cache + dst_v_base);

    for (int32_t idx = threadIdx.x; idx < total_vecs; idx += blockDim.x) {
        k_dst[idx] = k_src[idx];
        v_dst[idx] = v_src[idx];
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Single-pass per-token RMSNorm followed by NeoX-style rotary position embedding on Q or K.
// Layout: x [num_tokens, hidden_size], weight [hidden_size], cos_sin [max_pos, rotary_dim].
__global__ void fused_rmsnorm_rope_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ cos_sin_table,
    const int32_t* __restrict__ positions,
    int32_t hidden_size,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float eps) {
    __shared__ float shared_warp_sums[32];
    __shared__ float s_inv_rms;

    const int32_t token_idx = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp_id = tid >> 5;
    const int32_t num_warps = blockDim.x >> 5;

    const __nv_bfloat16* row = x + static_cast<int64_t>(token_idx) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(token_idx) * hidden_size;

    float sum_sq = 0.0f;
    for (int32_t i = tid; i < hidden_size; i += blockDim.x) {
        const float v = __bfloat162float(row[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        shared_warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < num_warps) ? shared_warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            s_inv_rms = rsqrtf(block_sum / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const int32_t pos = positions[token_idx];
    const int32_t half_rot = rotary_dim / 2;
    const float* cos_ptr = cos_sin_table + static_cast<int64_t>(pos) * rotary_dim;
    const float* sin_ptr = cos_ptr + half_rot;

    // Pairwise update for rotary dimensions, scalar update for pass-through dimensions.
    const int32_t total_head_pairs = num_heads * half_rot;
    for (int32_t pair_idx = tid; pair_idx < total_head_pairs; pair_idx += blockDim.x) {
        const int32_t h = pair_idx / half_rot;
        const int32_t d = pair_idx % half_rot;
        const int32_t idx0 = h * head_dim + d;
        const int32_t idx1 = idx0 + half_rot;

        const float x0 = __bfloat162float(row[idx0]) * inv_rms * __bfloat162float(weight[idx0]);
        const float x1 = __bfloat162float(row[idx1]) * inv_rms * __bfloat162float(weight[idx1]);
        const float c = cos_ptr[d];
        const float s = sin_ptr[d];

        out_row[idx0] = __float2bfloat16(x0 * c - x1 * s);
        out_row[idx1] = __float2bfloat16(x1 * c + x0 * s);
    }

    if (rotary_dim < head_dim) {
        const int32_t tail_per_head = head_dim - rotary_dim;
        const int32_t total_tail = num_heads * tail_per_head;
        for (int32_t t = tid; t < total_tail; t += blockDim.x) {
            const int32_t h = t / tail_per_head;
            const int32_t d = rotary_dim + (t % tail_per_head);
            const int32_t idx = h * head_dim + d;
            const float val = __bfloat162float(row[idx]) * inv_rms * __bfloat162float(weight[idx]);
            out_row[idx] = __float2bfloat16(val);
        }
    }
}

extern "C" cudaError_t launch_reshape_and_cache_bf16(
    const void* key,
    const void* value,
    void* kv_cache,
    const int32_t* slot_mapping,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    cudaStream_t stream) {
    if (num_tokens <= 0 || head_dim % 8 != 0) {
        return cudaErrorInvalidValue;
    }
    const int threads = 128;
    reshape_and_cache_bf16_kernel<<<num_tokens, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(key),
        static_cast<const __nv_bfloat16*>(value),
        static_cast<__nv_bfloat16*>(kv_cache),
        slot_mapping,
        num_tokens,
        num_kv_heads,
        head_dim,
        page_size);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace radix_kv
