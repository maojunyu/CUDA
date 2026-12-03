//GEMV = GEneral Matrix-Vector multiplication，标准定义是「矩阵 × 向量」
//y = A · x     A 是 [M × K] 矩阵 x 是 [K] 向量 结果 y 是 [M] 向量
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

constexpr int kThreads = 256;        // 每 block 线程数
constexpr double kPeakGbps = 896.0;  // RTX 5070 Ti 显存带宽参考值

// ---------------------------------------------------------------------------
// CPU 参考实现（F32，作为"真值"用来比对）
// ---------------------------------------------------------------------------
void cpu_gemv(const float* W, const float* x, float* y, int M, int K) {
    for (int i = 0; i < M; ++i) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            s += W[static_cast<size_t>(i) * K + k] * x[k];
        }
        y[i] = s;
    }
}

//针对v0的性能分析：
// 1. 每个线程算一行，访问 x 的模式是连续的，访问 w 的模式是 strided（跨行），导致 w 的全局读效率低
// 线程i访问w中第i行的一个元素，然后线程i+1访问w中第i+1行的一个元素，两个元素之间间隔K个元素，因此访存不能合并
// 2. 每个线程都要访问 x，导致 x 的全局读重复，浪费带宽
__global__ void gemv_v0(const float* __restrict__ W, const float* __restrict__ x,
                        float* __restrict__ y, int M, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const float* wrow = W + static_cast<size_t>(row) * K;
    float sum = 0.0f;

    for (int k = 0; k < K; ++k) {
        sum += wrow[k] * x[k];
    }
    y[row] = sum;
}

// V1 warp-per-row：一个 warp 算一行。

__global__ void gemv_v1(const float* __restrict__ W, const float* __restrict__ x,
                        float* __restrict__ y, int M, int K) {
    const int warps_per_block = blockDim.x / 32;            //Block 中 warp 数量
    const int row = blockIdx.x * warps_per_block + (threadIdx.x / 32);// 当前 warp 在全局Warp中的ID，也就是负责计算的行号（一行一个warp）
    if (row >= M) return;

    const int lane = threadIdx.x & 31;                      //Warp 内线程的 lane ID（0~31）
    const float* wrow = W + static_cast<size_t>(row) * K;   // 当前 warp 负责的行的起始地址

    float sum = 0.0f;
    for (int k = lane; k < K; k += 32) {
        sum += wrow[k] * x[k];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) 
        y[row] = sum;
}

__global__ void gemv_v2(const float4* __restrict__ W, const float4* __restrict__ x,
                        float* __restrict__ y, int M, int K4) {
    const int warps_per_block = blockDim.x / 32;            //Block 中 warp 数量
    const int row = blockIdx.x * warps_per_block + (threadIdx.x / 32);// 当前 warp 在全局Warp中的ID，也就是负责计算的行号（一行一个warp）
    if (row >= M) return;

    const int lane = threadIdx.x & 31;                      //Warp 内线程的 lane ID（0~31）
    const float4* wrow = W + static_cast<size_t>(row) * K4;   // 当前 warp 负责的行的起始地址

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = lane; k < K4; k += 32) {
        sum.x += wrow[k].x * x[k].x;
        sum.y += wrow[k].y * x[k].y;
        sum.z += wrow[k].z * x[k].z;
        sum.w += wrow[k].w * x[k].w;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum.x += __shfl_down_sync(0xffffffffu, sum.x, off);
        sum.y += __shfl_down_sync(0xffffffffu, sum.y, off);
        sum.z += __shfl_down_sync(0xffffffffu, sum.z, off);
        sum.w += __shfl_down_sync(0xffffffffu, sum.w, off);
    }
    if (lane == 0) 
        y[row] = sum.x + sum.y + sum.z + sum.w;
}

// ---------------------------------------------------------------------------
// V3 Q8_0 反量化融合：warp-per-row + 边算边反量化。
// 权重以 Q8_0 存储（与 mini_llama 的 BlockQ80 布局一致）：
//   每 32 个权重一个块 = 2 字节 FP16 scale(d) + 32 个 int8 量化值 qs，共 34 字节。
//   反量化：w = fp16_to_float(d) * qs[i]，d = max_abs / 127。
// 因为 GEMV 访存受限，权重从 4B/元素 降到 ~1B/元素 → 等效 ~4 倍带宽。
// 反量化在寄存器里完成，永远不物化 F32 权重。
// 合并访问技巧：按原始字节访问，每个 lane 读 1 个 int8（32B 合并）+ 广播 2B scale。
// ---------------------------------------------------------------------------
constexpr int kQ80BlockSize = 32;
constexpr int kQ80BlockBytes = 2 + kQ80BlockSize;   // 34 bytes

// host 端量化（与 mini_llama::QuantizeToQ80 语义一致）
void quantize_q80_host(const float* W, int M, int K, std::vector<uint8_t>& out) {
    const int nblocks = (K + kQ80BlockSize - 1) / kQ80BlockSize;
    out.assign(static_cast<size_t>(M) * nblocks * kQ80BlockBytes, 0);
    for (int i = 0; i < M; ++i) {
        for (int b = 0; b < nblocks; ++b) {
            const int base = b * kQ80BlockSize;
            const int len = std::min(kQ80BlockSize, K - base);

            float max_abs = 0.0f;
            for (int k = base; k < base + len; ++k) {
                max_abs = std::fmax(max_abs, std::fabs(W[static_cast<size_t>(i) * K + k]));
            }

            uint8_t* blk = out.data() + (static_cast<size_t>(i) * nblocks + b) * kQ80BlockBytes;
            if (max_abs > 0.0f) {
                const float d = max_abs / 127.0f;
                const uint16_t dbits = __half_as_ushort(__float2half_rn(d));
                std::memcpy(blk, &dbits, sizeof(dbits));
                for (int k = base; k < base + len; ++k) {
                    int q = static_cast<int>(
                        std::lround(W[static_cast<size_t>(i) * K + k] / max_abs * 127.0f));
                    q = std::max(-127, std::min(127, q));
                    blk[2 + (k - base)] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
    }
}

__global__ void gemv_q80(const uint8_t* __restrict__ W, const float* __restrict__ x,
                         float* __restrict__ y, int M, int K) {
    const int warps_per_block = blockDim.x / 32;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (row >= M) return;

    const int lane = threadIdx.x & 31;
    const int nblocks = (K + kQ80BlockSize - 1) / kQ80BlockSize;                    //W中一行包括多少个量化块
    const uint8_t* wrow = W + static_cast<size_t>(row) * nblocks * kQ80BlockBytes;

    float sum = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const int k = b * kQ80BlockSize + lane;
        if (k < K) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * kQ80BlockBytes;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
            //__ushort_as_half相当于reinterpret_cast<half>,把uint16_t当作half类型处理
            //__half2float相当于把half类型转换成float类型
            const float d = __half2float(__ushort_as_half(d_bits));                 //存成 2 字节 FP16 的 scale"还原成"32 位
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

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    print_device_info();


    std::printf("\n========== 正确性验证 ==========\n");
    {
        struct Case { int M, K; };
        const Case cases[] = {{256, 64}, {130, 100}, {77, 95}};
        for (const Case& c : cases) {
            const int M = c.M, K = c.K;
            const size_t n_w = static_cast<size_t>(M) * K;

            std::vector<float> hW(n_w), hx(K), hy(M), href(M);
            fill_random(hW, 7u);
            fill_random(hx, 9u);
            cpu_gemv(hW.data(), hx.data(), href.data(), M, K);

            float *dW = nullptr, *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dW), n_w * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), K * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dW, hW.data(), n_w * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

            // V0：一个线程算一行 → grid 按线程数分
            const dim3 grid_v0((M + kThreads - 1) / kThreads);
            // V1：一个 warp 算一行 → grid 按 warp 数分（每个 block 有 kThreads/32 个 warp）
            const dim3 grid_w((M + kThreads / 32 - 1) / (kThreads / 32));
            const dim3 block(kThreads);

            gemv_v0<<<grid_v0, block>>>(dW, dx, dy, M, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));
            const float err0 = max_abs_diff(hy, href);
            std::printf("  [V0 M=%4d K=%4d] max_abs_diff = %.6g  %s\n",
                        M, K, err0, err0 < 1e-4f ? "PASS" : "FAIL");

            gemv_v1<<<grid_w, block>>>(dW, dx, dy, M, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));
            const float err1 = max_abs_diff(hy, href);
            std::printf("  [V1 M=%4d K=%4d] max_abs_diff = %.6g  %s\n",
                        M, K, err1, err1 < 1e-4f ? "PASS" : "FAIL");

            // V2 需要 K % 4 == 0（float4 的 16B 对齐），dy 仍是 float*
            if (K % 4 == 0) {
                gemv_v2<<<grid_w, block>>>(
                    reinterpret_cast<const float4*>(dW),
                    reinterpret_cast<const float4*>(dx),
                    dy, M, K / 4);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(hy.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));
                const float err2 = max_abs_diff(hy, href);
                std::printf("  [V2 M=%4d K=%4d] max_abs_diff = %.6g  %s\n",
                            M, K, err2, err2 < 1e-4f ? "PASS" : "FAIL");
            }

            // V3 Q8_0：量化后与 CPU(F32) 参考比对，误差来自 int8 量化（累加后 <0.2）
            {
                std::vector<uint8_t> qbytes;
                quantize_q80_host(hW.data(), M, K, qbytes);
                uint8_t* dWq = nullptr;
                CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dWq), qbytes.size()));
                CUDA_CHECK(cudaMemcpy(dWq, qbytes.data(), qbytes.size(), cudaMemcpyHostToDevice));

                gemv_q80<<<grid_w, block>>>(dWq, dx, dy, M, K);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(hy.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));
                const float err3 = max_abs_diff(hy, href);
                std::printf("  [Q8_0      M=%4d K=%4d] max_abs_diff = %.6g  %s\n",
                            M, K, err3, err3 < 2e-1f ? "PASS" : "FAIL");

#if 0  // TODO: gemv_q80_v2（packed Q8_0）kernel 尚未定义，写完 v2 后恢复这段
                gemv_q80_v2<<<grid_w, block>>>(dWq, dx, dy, M, K);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(hy.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));
                const float err4 = max_abs_diff(hy, href);
                std::printf("  [Q8_0 v2   M=%4d K=%4d] max_abs_diff = %.6g  %s\n",
                            M, K, err4, err4 < 2e-1f ? "PASS" : "FAIL");
#endif
                CUDA_CHECK(cudaFree(dWq));
            }

            CUDA_CHECK(cudaFree(dW));
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    std::printf("\n========== 性能基准 ==========\n");
    {
        struct Case { int M, K; const char* note; };
        const Case cases[] = {
            {4096, 4096, "hidden 投影规模"},   // 64MB
            {16384, 4096, "lm_head 规模"},     // 256MB
        };
        for (const Case& c : cases) {
            const int M = c.M, K = c.K;
            const size_t n_w = static_cast<size_t>(M) * K;
            const size_t bytes = n_w * sizeof(float) + (K + M) * sizeof(float);

            std::vector<float> hW(n_w), hx(K), hy(M);
            fill_random(hW, 11u);
            fill_random(hx, 13u);

            float *dW = nullptr, *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dW), n_w * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), K * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dW, hW.data(), n_w * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

            const dim3 grid_v0((M + kThreads - 1) / kThreads);
            const dim3 grid_w((M + kThreads / 32 - 1) / (kThreads / 32));
            const dim3 block(kThreads);

            std::printf("\n[M=%d, K=%d]  %s\n", M, K, c.note);

            const float ms0 = time_avg_ms([&] { gemv_v0<<<grid_v0, block>>>(dW, dx, dy, M, K); }, 20);
            print_bandwidth("V0 baseline", bytes, ms0, kPeakGbps);

            const float ms1 = time_avg_ms([&] { gemv_v1<<<grid_w, block>>>(dW, dx, dy, M, K); }, 20);
            print_bandwidth("V1 warp-per-row", bytes, ms1, kPeakGbps);

            // 基准里的 K 固定为 4096（4 的倍数），直接走 float4
            const float ms2 = time_avg_ms([&] {
                gemv_v2<<<grid_w, block>>>(
                    reinterpret_cast<const float4*>(dW),
                    reinterpret_cast<const float4*>(dx),
                    dy, M, K / 4);
            }, 20);
            print_bandwidth("V2 float4", bytes, ms2, kPeakGbps);

            // V3 Q8_0：权重 int8 量化（~1B/元素），有效字节数按压缩后算
            {
                const int nblocks = (K + kQ80BlockSize - 1) / kQ80BlockSize;
                const size_t q80_bytes = static_cast<size_t>(M) * nblocks * kQ80BlockBytes +
                                         (K + M) * sizeof(float);
                std::vector<uint8_t> qbytes;
                quantize_q80_host(hW.data(), M, K, qbytes);
                uint8_t* dWq = nullptr;
                CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dWq), qbytes.size()));
                CUDA_CHECK(cudaMemcpy(dWq, qbytes.data(), qbytes.size(), cudaMemcpyHostToDevice));

                const float ms3 = time_avg_ms([&] { gemv_q80<<<grid_w, block>>>(dWq, dx, dy, M, K); }, 20);
                print_bandwidth("V3 Q8_0 dequant", q80_bytes, ms3, kPeakGbps);

#if 0  // TODO: gemv_q80_v2 未实现
                const float ms4 = time_avg_ms([&] { gemv_q80_v2<<<grid_w, block>>>(dWq, dx, dy, M, K); }, 20);
                print_bandwidth("V3.5 Q8_0 packed", q80_bytes, ms4, kPeakGbps);
#endif
                CUDA_CHECK(cudaFree(dWq));
            }

            CUDA_CHECK(cudaFree(dW));
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    return 0;
}
