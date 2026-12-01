// 算子优化库 —— GEMV（矩阵 × 向量，F32）。
//
// y[M] = W[M×K] · x[K]，W 行主序。这是 LLM 解码（单 token 自回归）的核心算子：
// 每层的 Linear(x, W) 与 lm_head 都是 batch=1 的 GEMV。
//
// GEMV 访存受限，瓶颈是显存带宽。采用 study/Gemv 的最优版本：
//   - warp-per-row：一个 warp 算一行，lane l 取 k = l, l+32, ...（交错切片），
//     使 W 合并访存，最后 __shfl_down_sync 归约（省共享内存）；
//   - K % 4 == 0 时走 float4（16B 事务），否则标量回退（任意 K 都正确）。

#include <cuda_runtime.h>

#include "cuda_ops/cuda_ops.h"

namespace {

constexpr int kThreads = 256;

// warp-per-row 标量版：任意 K。
__global__ void gemv_warp_per_row(const float* __restrict__ W,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int M, int K) {
    const int warps_per_block = blockDim.x / 32;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (row >= M) return;

    const int lane = threadIdx.x & 31;
    const float* wrow = W + static_cast<size_t>(row) * K;

    float sum = 0.0f;
    for (int k = lane; k < K; k += 32) {
        sum += wrow[k] * x[k];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) y[row] = sum;
}

// warp-per-row + float4 版：要求 K % 4 == 0（16B 对齐）。
__global__ void gemv_warp_per_row_vec4(const float4* __restrict__ W,
                                       const float4* __restrict__ x,
                                       float* __restrict__ y, int M, int K4) {
    const int warps_per_block = blockDim.x / 32;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (row >= M) return;

    const int lane = threadIdx.x & 31;
    const float4* wrow = W + static_cast<size_t>(row) * K4;

    float sum = 0.0f;
    for (int k = lane; k < K4; k += 32) {
        const float4 w = wrow[k];
        const float4 xv = x[k];
        sum += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) y[row] = sum;
}

}  // namespace

int cuda_ops_gemv(const float* d_W, const float* d_x, float* d_y,
                  int M, int K, void* stream) {
    if (M <= 0 || K <= 0 || d_W == nullptr || d_x == nullptr || d_y == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 block(kThreads);
    const int warps_per_block = kThreads / 32;
    const dim3 grid((M + warps_per_block - 1) / warps_per_block);

    if (K % 4 == 0) {
        gemv_warp_per_row_vec4<<<grid, block, 0, s>>>(
            reinterpret_cast<const float4*>(d_W),
            reinterpret_cast<const float4*>(d_x),
            d_y, M, K / 4);
    } else {
        gemv_warp_per_row<<<grid, block, 0, s>>>(d_W, d_x, d_y, M, K);
    }
    return static_cast<int>(cudaGetLastError());
}
