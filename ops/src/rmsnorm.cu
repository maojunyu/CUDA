// 算子优化库 —— RMSNorm（按行归一化，最优版本）。
//
// 语义（与 mini_llama::RmsNorm 一致，并推广到按行批量）：
//   对每一行 r 独立计算：
//     mean_sq = (1/cols) * Σ_c x[r,c]²
//     scale   = 1 / sqrt(mean_sq + eps)
//     y[r,c]  = x[r,c] * scale * w[c]        （权重 w[cols] 所有行共享）
//
// 结构是典型"归约 + 逐元素"两段式算子（对应 study/RmsNorm 的学习结论）：
//   ① 归约：块内 Σ x²（grid-stride 累加 → warp shuffle 归约）
//   ② 逐元素：y = x * scale * w（scale 只算一次，缩放用乘法，不逐元素除法）
//
// 每个 block 负责一行：块内归约该行 cols 维即可，无需跨块归约。
// 这对应 study/RmsNorm 的 V1（单块 + warp shuffle）：hidden dim 规模下单块
// 单 kernel 最快；②段在 cols%4==0 时用 float4 向量化（V4 思路，16B 访存）。

#include <cuda_runtime.h>

#include "cuda_ops/cuda_ops.h"

namespace {

constexpr int kThreads = 256;

// 块内归约：先 warp 内 shuffle 归约，再由 warp0 归约各 warp 的部分和。
// 返回值仅在 tid==0（warp0/lane0）处有效，其余线程返回 0。
__device__ __forceinline__ float BlockReduceSum(float val, float* warp_sums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int kWarps = kThreads / 32;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) {
        warp_sums[warp] = val;
    }
    __syncthreads();

    float total = 0.0f;
    if (warp == 0) {
        total = (lane < kWarps) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
    }
    return total;
}

// float4 向量化路径：要求 cols % 4 == 0（cudaMalloc 保证 16B 对齐，
// 且 row*cols 为 4 的倍数，行首地址保持 16B 对齐）。
__global__ void rmsnorm_vec4_kernel(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ y,
                                    int cols, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * cols;
    float* yr = y + static_cast<size_t>(row) * cols;
    const int tid = threadIdx.x;

    __shared__ float warp_sums[kThreads / 32];
    __shared__ float s_scale;

    // ① 归约：Σ x²（标量 grid-stride 累加）
    float ss = 0.0f;
    for (int i = tid; i < cols; i += kThreads) {
        const float v = xr[i];
        ss += v * v;
    }
    const float total = BlockReduceSum(ss, warp_sums);
    if (tid == 0) {
        s_scale = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    // ② 逐元素缩放：读 float4，每分量乘对应权重
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(yr);
    const int n4 = cols / 4;
    for (int i = tid; i < n4; i += kThreads) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        float4 out;
        out.x = xv.x * scale * wv.x;
        out.y = xv.y * scale * wv.y;
        out.z = xv.z * scale * wv.z;
        out.w = xv.w * scale * wv.w;
        y4[i] = out;
    }
}

// 标量回退：任意 cols。
__global__ void rmsnorm_scalar_kernel(const float* __restrict__ x,
                                      const float* __restrict__ w,
                                      float* __restrict__ y,
                                      int cols, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * cols;
    float* yr = y + static_cast<size_t>(row) * cols;
    const int tid = threadIdx.x;

    __shared__ float warp_sums[kThreads / 32];
    __shared__ float s_scale;

    float ss = 0.0f;
    for (int i = tid; i < cols; i += kThreads) {
        const float v = xr[i];
        ss += v * v;
    }
    const float total = BlockReduceSum(ss, warp_sums);
    if (tid == 0) {
        s_scale = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    for (int i = tid; i < cols; i += kThreads) {
        yr[i] = xr[i] * scale * w[i];
    }
}

}  // namespace

int cuda_ops_rmsnorm(const float* d_x, const float* d_w, float* d_y,
                     int rows, int cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0 || d_x == nullptr || d_w == nullptr || d_y == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 block(kThreads);
    const dim3 grid(rows);

    if (cols % 4 == 0) {
        rmsnorm_vec4_kernel<<<grid, block, 0, s>>>(d_x, d_w, d_y, cols, eps);
    } else {
        rmsnorm_scalar_kernel<<<grid, block, 0, s>>>(d_x, d_w, d_y, cols, eps);
    }
    return static_cast<int>(cudaGetLastError());
}
