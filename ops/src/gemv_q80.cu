// 算子优化库 —— GEMV（Q8_0 量化权重，矩阵 × 向量）。
//
// y[M] = W[M×K] · x[K]，W 以 Q8_0 存储。
// Q8_0 布局（与 mini_llama 的 BlockQ80 完全一致）：
//   每 32 个权重一个 block = 2 字节 FP16 scale(d) + 32 个 int8 量化值 qs，共 34 字节。
//   反量化：w = fp16_to_float(d) * qs[i]，d = max_abs / 127。
//   W 按行连续排布，共 M * ceil(K/32) 个 block。
//
// 采用 study/Gemv 的 V3（warp-per-row + 边算边反量化）：
//   - 一个 warp 算一行，lane l 取 k = l, l+32, ...（交错切片），使 x 合并访存；
//   - W 按字节读：每 lane 读 1 个 int8（32B 合并）+ 广播 2B scale；
//   - 反量化在寄存器里完成（d * q），不物化 F32 权重。

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "cuda_ops/cuda_ops.h"

namespace {

constexpr int kThreads = 256;
constexpr int kQ80BlockSize = 32;
constexpr int kQ80BlockBytes = 2 + kQ80BlockSize;   // 34 bytes

__global__ void gemv_q80_kernel(const uint8_t* __restrict__ W,
                                const float* __restrict__ x,
                                float* __restrict__ y, int M, int K) {
    const int warps_per_block = blockDim.x / 32;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (row >= M) return;

    const int lane = threadIdx.x & 31;
    const int nblocks = (K + kQ80BlockSize - 1) / kQ80BlockSize;
    const uint8_t* wrow = W + static_cast<size_t>(row) * nblocks * kQ80BlockBytes;

    float sum = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const int k = b * kQ80BlockSize + lane;
        if (k < K) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * kQ80BlockBytes;
            const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
            const float q = static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            sum += d * q * x[k];
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) y[row] = sum;
}

}  // namespace

int cuda_ops_gemv_q80(const void* d_W, const float* d_x, float* d_y,
                      int M, int K, void* stream) {
    if (M <= 0 || K <= 0 || d_W == nullptr || d_x == nullptr || d_y == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 block(kThreads);
    const int warps_per_block = kThreads / 32;
    const dim3 grid((M + warps_per_block - 1) / warps_per_block);

    gemv_q80_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<const uint8_t*>(d_W), d_x, d_y, M, K);
    return static_cast<int>(cudaGetLastError());
}
