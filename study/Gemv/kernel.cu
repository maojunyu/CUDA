// ===========================================================================
// GEMV（矩阵 × 向量）学习基准 —— LLM 解码（单 token 自回归）的核心算子
// ===========================================================================
//
// 问题：y[M] = W[M×K] · x[K]，W 行主序。等价于 Linear(x, W) = x @ W^T。
// LLM 解码里"矩阵乘法"其实是 GEMV（batch=1）：
//   - 每层 7 个投影（wq/wk/wv/wo/w_gate/w_up/w_down）都是 GEMV
//   - lm_head 是 [vocab, dim] 的 GEMV（单次最大）
//
// 与 SGEMM 的本质区别：
//   - SGEMM 计算受限（compute-bound），拼 FLOPs；
//   - GEMV  访存受限（memory-bound），拼带宽：理想情况只读 W 一遍 + 写 y 一遍。
//   所以 GEMV 的优化目标不是"算得更快"，而是"把带宽吃满"。
//
// 版本演进：
//   V0 baseline      一个线程算一行（W 跨线程 strided 读，x 被反复读）
//   V1 warp-per-row  一个 warp 算一行（W 合并访存 + warp shuffle 归约）
//   V2 float4 + smem 在 V1 基础上 float4 向量化 + x 载入共享内存（F32 带宽最优）
//   V3 Q8_0 融合      权重 int8 量化，边算边反量化（权重访存降到 ~1/4）
//
// 参考：mini_llama 的 Linear（src/matmul_dispatch.cpp 的 LinearThreadedSimd）
// 和 LinearQ80（src/quant.cpp）。本目录是它们的 CUDA 版学习/基准。

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>
#include <windows.h>

#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

constexpr int kThreads = 256;        // 每 block 线程数 = 8 warps
constexpr double kPeakGbps = 896.0;  // RTX 5070 Ti 显存带宽参考值

// ---------------------------------------------------------------------------
// Q8_0 量化块布局（与 mini_llama 的 BlockQ80 完全一致）：
//   2 字节 FP16 scale(d) + 32 个 int8 量化值 qs。
//   反量化：w = fp16_to_float(d) * qs[i]，d = max_abs / 127。
// 为方便在 kernel 里做"合并访存"，本目录按原始字节访问（不按 struct）。
// ---------------------------------------------------------------------------
constexpr int kQ80BlockSize = 32;
constexpr int kQ80BlockBytes = 2 + kQ80BlockSize;   // 34 bytes

// ---- CPU 参考（F32）----
void cpu_gemv_f32(const float* W, const float* x, float* y, int M, int K) {
    for (int i = 0; i < M; ++i) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            s += W[static_cast<size_t>(i) * K + k] * x[k];
        }
        y[i] = s;
    }
}

// ---- Q8_0 量化（host 端，生成基准数据用；与 mini_llama::QuantizeToQ80 语义一致）----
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

// ---------------------------------------------------------------------------
// V0 baseline：一个线程算一行。
// 缺点：① 同一 warp 内相邻线程读相邻行 → W 访问 stride=K，完全不合并；
//       ② x 被 M 个线程各读一遍（重复 M 次）。
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// V1 warp-per-row：一个 warp 算一行。
// 关键：lane l 负责 W[row, l]、W[row, l+32]、...（stride 32）。
//   - 同一 warp 内相邻 lane 读相邻元素 → W 合并访存（128B 事务）；
//   - 最后用 __shfl_down_sync 把 32 个部分和归约成 1 个，省去共享内存。
// ---------------------------------------------------------------------------
__global__ void gemv_v1(const float* __restrict__ W, const float* __restrict__ x,
                        float* __restrict__ y, int M, int K) {
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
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

// ---------------------------------------------------------------------------
// V2 warp-per-row + float4 + x 入共享内存（F32 带宽最优）。
// 在 V1 基础上：
//   - x 由 block 一次性载入共享内存，避免每个 warp 都重读 x；
//   - W 与 x 都用 float4 读（16B 事务），把访存指令降到 1/4。
// 要求 K % 4 == 0（保证 float4 的 16B 对齐）。
// ---------------------------------------------------------------------------
__global__ void gemv_v2(const float* __restrict__ W, const float* __restrict__ x,
                        float* __restrict__ y, int M, int K) {
    extern __shared__ float sx[];   // 大小 = K * sizeof(float)，由 launch 指定

    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) {
        sx[i] = x[i];
    }
    __syncthreads();

    const int row = blockIdx.x * (blockDim.x / 32) + (tid / 32);
    if (row >= M) return;

    const int lane = tid & 31;
    const float* wrow = W + static_cast<size_t>(row) * K;

    float sum = 0.0f;
    const int k4 = K / 4;
    const float4* wrow4 = reinterpret_cast<const float4*>(wrow);
    const float4* sx4 = reinterpret_cast<const float4*>(sx);
    for (int i = lane; i < k4; i += 32) {
        const float4 wv = wrow4[i];
        const float4 xv = sx4[i];
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    // 尾部（K % 4 != 0 时），正常 benchmark 下 K 为 4 的倍数，不会走到
    for (int k = k4 * 4 + lane; k < K; k += 32) {
        sum += wrow[k] * sx[k];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0) y[row] = sum;
}

// ---------------------------------------------------------------------------
// V3 Q8_0 反量化融合：warp-per-row + 边算边反量化。
// 权重以 Q8_0 存储（34B/块），反量化发生在寄存器里，永远不物化 F32 权重，
// 因此权重访存从 4B/元素 降到 ~1B/元素，正好踩中 GEMV 的"访存受限"痛点。
// 每个 lane 读 1 个 int8（32 个 lane 合并读 32B）+ 广播读 2B scale。
// ---------------------------------------------------------------------------
__global__ void gemv_q80(const uint8_t* __restrict__ W, const float* __restrict__ x,
                         float* __restrict__ y, int M, int K) {
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= M) return;

    const int lane = threadIdx.x & 31;
    const int nblocks = (K + kQ80BlockSize - 1) / kQ80BlockSize;
    const uint8_t* wrow = W + static_cast<size_t>(row) * nblocks * kQ80BlockBytes;

    float sum = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const int k = b * kQ80BlockSize + lane;
        if (k < K) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * kQ80BlockBytes;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
            const float d = __half2float(__ushort_as_half(d_bits));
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

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    print_device_info();

    // ========================= 正确性验证 =========================
    std::printf("\n========== 正确性验证 ==========\n");
    {
        struct Case { int M, K; };
        const Case cases[] = {{256, 64}, {130, 100}, {77, 95}};  // 覆盖 K%4==0/!=0、K%32==0/!=0
        for (const Case& c : cases) {
            const int M = c.M, K = c.K;
            const size_t n_w = static_cast<size_t>(M) * K;

            std::vector<float> hW(n_w), hx(K), hy(M), href(M);
            fill_random(hW, 7u);
            fill_random(hx, 9u);
            cpu_gemv_f32(hW.data(), hx.data(), href.data(), M, K);

            float *dW = nullptr, *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dW), n_w * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), K * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dW, hW.data(), n_w * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

            auto check = [&](const char* name, const std::function<void()>& launch, float tol) {
                CUDA_CHECK(cudaMemset(dy, 0, M * sizeof(float)));
                launch();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(hy.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));
                const float err = max_abs_diff(hy, href);
                std::printf("  [%-8s M=%4d K=%4d] max_abs_diff = %.6g  %s\n",
                            name, M, K, err, err < tol ? "PASS" : "FAIL");
            };

            const dim3 grid_v0((M + kThreads - 1) / kThreads);
            const dim3 block_v0(kThreads);
            check("V0", [&] { gemv_v0<<<grid_v0, block_v0>>>(dW, dx, dy, M, K); }, 1e-4f);

            const dim3 grid_w((M + kThreads / 32 - 1) / (kThreads / 32));
            const dim3 block_w(kThreads);
            check("V1", [&] { gemv_v1<<<grid_w, block_w>>>(dW, dx, dy, M, K); }, 1e-4f);

            if (K % 4 == 0) {
                check("V2", [&] {
                    gemv_v2<<<grid_w, block_w, K * sizeof(float)>>>(dW, dx, dy, M, K);
                }, 1e-4f);
            }

            // Q8_0：量化后与 CPU(F32) 参考比对，误差来自量化（~1e-2 量级）
            std::vector<uint8_t> qbytes;
            quantize_q80_host(hW.data(), M, K, qbytes);
            uint8_t* dWq = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dWq), qbytes.size()));
            CUDA_CHECK(cudaMemcpy(dWq, qbytes.data(), qbytes.size(), cudaMemcpyHostToDevice));
            check("Q8_0", [&] { gemv_q80<<<grid_w, block_w>>>(dWq, dx, dy, M, K); }, 5e-2f);
            CUDA_CHECK(cudaFree(dWq));

            CUDA_CHECK(cudaFree(dW));
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    // ========================= 性能基准（LLM 规模） =========================
    std::printf("\n========== 性能基准 ==========\n");
    {
        struct Case { int M, K; const char* note; };
        const Case cases[] = {
            {4096, 4096, "hidden 投影规模"},       // 64MB F32 / ~17MB Q8_0
            {16384, 4096, "lm_head 规模"},         // 256MB F32 / ~68MB Q8_0
        };
        for (const Case& c : cases) {
            const int M = c.M, K = c.K;
            const size_t n_w = static_cast<size_t>(M) * K;
            const size_t f32_bytes = n_w * sizeof(float) + (K + M) * sizeof(float);
            const int nblocks = (K + kQ80BlockSize - 1) / kQ80BlockSize;
            const size_t q80_bytes = static_cast<size_t>(M) * nblocks * kQ80BlockBytes +
                                     (K + M) * sizeof(float);

            std::vector<float> hW(n_w), hx(K), hy(M);
            fill_random(hW, 11u);
            fill_random(hx, 13u);

            float *dW = nullptr, *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dW), n_w * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), K * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dW, hW.data(), n_w * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

            std::vector<uint8_t> qbytes;
            quantize_q80_host(hW.data(), M, K, qbytes);
            uint8_t* dWq = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dWq), qbytes.size()));
            CUDA_CHECK(cudaMemcpy(dWq, qbytes.data(), qbytes.size(), cudaMemcpyHostToDevice));

            const dim3 grid_v0((M + kThreads - 1) / kThreads);
            const dim3 block_v0(kThreads);
            const dim3 grid_w((M + kThreads / 32 - 1) / (kThreads / 32));
            const dim3 block_w(kThreads);

            std::printf("\n[M=%d, K=%d]  %s\n", M, K, c.note);

            auto bench = [&](const char* name, size_t bytes, const std::function<void()>& launch) {
                const float ms = time_avg_ms(launch, 20);
                print_bandwidth(name, bytes, ms, kPeakGbps);
            };

            bench("V0 baseline", f32_bytes, [&] { gemv_v0<<<grid_v0, block_v0>>>(dW, dx, dy, M, K); });
            bench("V1 warp-per-row", f32_bytes, [&] { gemv_v1<<<grid_w, block_w>>>(dW, dx, dy, M, K); });
            bench("V2 float4+smem", f32_bytes, [&] {
                gemv_v2<<<grid_w, block_w, K * sizeof(float)>>>(dW, dx, dy, M, K);
            });
            bench("V3 Q8_0 dequant", q80_bytes, [&] { gemv_q80<<<grid_w, block_w>>>(dWq, dx, dy, M, K); });

            CUDA_CHECK(cudaFree(dW));
            CUDA_CHECK(cudaFree(dWq));
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    return 0;
}
