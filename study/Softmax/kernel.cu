// ===========================================================================
// Softmax 学习 · 第 1 步：naive baseline（LeetGPU 1D softmax）
// ===========================================================================
//
// 题目（LeetGPU）：对一维数组 x[N] 做 softmax：
//   y[i] = exp(x[i] - max) / Σ_j exp(x[j] - max)
//   其中 max = max_j x[j]（"max trick"，防止 exp 溢出）
//   签名：void solve(const float* input, float* output, int N)
//
// 这是 attention 里 softmax 的 1D 基础版（attention 是对 [rows, cols] 逐行做，
// 即 rows 个这样的 1D softmax）。
//
// 结构：两个归约（max + sum）+ 逐元素 exp，和 RmsNorm 的"归约 + 逐元素"类似：
//   ① 归约 max：先求全数组最大值（max trick，必须先做）
//   ② 逐元素 exp(x - max)
//   ③ 归约 sum：求 exp 之和
//   ④ 逐元素除以 sum
//
// 路线图：
//   V0 多块两遍式 + atomic —— 当前版本：
//     GetMax（块内归约 → atomicMax 合成全局 max）
//     GetSum（块内归约 → atomicAdd 合成全局 sum）
//     softmax_v0（逐元素 exp(x-max)/sum）
//   V1 warp shuffle 归约（块内归约更快）、V2 单 kernel 等后续再优化。

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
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
// CPU 参考实现（1D softmax，作为"真值"用来比对）
// ---------------------------------------------------------------------------
void cpu_softmax(const float* input, float* output, int N) {
    // ① 找最大值（max trick）
    float mx = -INFINITY;
    for (int i = 0; i < N; ++i) {
        mx = std::fmax(mx, input[i]);
    }
    // ② exp(x - max) 并累加和
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float e = std::exp(input[i] - mx);
        output[i] = e;
        sum += e;
    }
    // ③ 归一化
    for (int i = 0; i < N; ++i) {
        output[i] /= sum;
    }
}

// ---------------------------------------------------------------------------
// float 版 atomicMax：CUDA 没有内置 float 的 atomicMax，用 atomicCAS 循环实现。
//  atomicCAS(address, compare, val)原子地执行： 
// old = *address;            // 1. 读取地址处的当前值 (old)
// if (old == compare) {      // 2. 比较：当前值是否等于预期值 (compare)
//     *address = val;        // 3. 相等则替换为新值 (val)
// }
// return old;                // 4. 返回操作前的旧值
//   如果地址里的值，还是我之前读到的那个 compare，
//        说明「从我读到现在，没人动过它」→ 可以放心写入 val
//    否则
//        说明「有人抢先改了」→ 不写，返回真实值让我重新算
// ---------------------------------------------------------------------------
// ：A、B 各自带 block 内 max 来抢

//  设初始 *max_out = -inf，A 带 5.0，B 带 7.0。

//  ### 时序①：B 在 A 写之前就读了旧值（最典型、最需要循环的情况）

//  ```
//    A: old = -inf（读）
//    B: old = -inf（读）            ← B 读到了过期的 -inf

//    A: 第1轮 assumed=-inf
//       CAS(addr, -inf, max(5,-inf)=5)  → 地址里还是 -inf，成功！写入 5，返回 -inf
//       判断：assumed(-inf) == old(-inf) → 退出循环，A 完事。  此时 *addr = 5

//    B: 第1轮 assumed=-inf
//       CAS(addr, -inf, max(7,-inf)=7)  → 地址里已经是 5 了！≠ -inf，失败，不写，返回 5
//       判断：assumed(-inf) != old(5)   → 继续循环！          ← 循环在这时起作用了

//    B: 第2轮 assumed=5（失败时拿回来的新值）
//       CAS(addr, 5, max(7,5)=7)        → 地址里是 5，成功！写入 7，返回 5
//       判断：assumed(5) == old(5)      → 退出，B 完事。      最终 *addr = 7 
//  ```
__device__ __forceinline__ void atomicMaxFloat(float* addr, float value) {
    int* addr_as_int = reinterpret_cast<int*>(addr);
    int old = *addr_as_int;
    int assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_as_int, assumed,
                        __float_as_int(fmaxf(value, __int_as_float(assumed))));
    } while (assumed != old);
}

// ---------------------------------------------------------------------------
// V0 第 1 遍：求全局最大值（多 block，块内归约 + atomicMax 合成）。
// ---------------------------------------------------------------------------
template <unsigned int BLOCK_SIZE>
__global__ void GetMax(const float* __restrict__ input, float* __restrict__ max_out, int N) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int step = blockDim.x * gridDim.x;
    __shared__ float shared_max[BLOCK_SIZE];

    // ① 每线程 grid-stride 求部分 max
    float local_max = -INFINITY;
    for (int i = idx; i < N; i += step) {
        local_max = fmaxf(local_max, input[i]);
    }
    shared_max[tid] = local_max;
    __syncthreads();

    // ② 树归约到 32 个部分和（注意 if(tid < s) 防止越界）
    for (int s = BLOCK_SIZE / 2; s >= 32; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    // ③ warp 0 用 shuffle 归约 32 个部分和
    if (tid < 32) {
        float v = shared_max[tid];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        if (tid == 0) {
            atomicMaxFloat(max_out, v);
        }
    }
}

// ---------------------------------------------------------------------------
// V0 第 2 遍：求全局 exp 之和（读第 1 遍的 max，块内归约 + atomicAdd 合成）。
// ---------------------------------------------------------------------------
template <unsigned int BLOCK_SIZE>
__global__ void GetSum(const float* __restrict__ input, const float* __restrict__ max_out,
                       float* __restrict__ sum_out, int N) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int step = blockDim.x * gridDim.x;
    __shared__ float shared_sum[BLOCK_SIZE];

    // 广播读全局 max
    const float mx = *max_out;

    // ① 每线程 grid-stride 求部分 sum
    float local_sum = 0.0f;
    for (int i = idx; i < N; i += step) {
        local_sum += expf(input[i] - mx);
    }
    shared_sum[tid] = local_sum;
    __syncthreads();

    // ② 树归约到 32 个部分和
    for (int s = BLOCK_SIZE / 2; s >= 32; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    // ③ warp 0 用 shuffle 归约 32 个部分和
    if (tid < 32) {
        float v = shared_sum[tid];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (tid == 0) {
            atomicAdd(sum_out, v);
        }
    }
}

// ---------------------------------------------------------------------------
// V0 第 3 遍：逐元素归一化 output[i] = exp(x[i]-max) / sum。
// ---------------------------------------------------------------------------
__global__ void softmax_v0(const float* __restrict__ input, float* __restrict__ output,
                           const float* __restrict__ max_out,
                           const float* __restrict__ sum_out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = blockDim.x * gridDim.x;

    // 只算一次 1/sum（和 RmsNorm 一样，逐元素用乘法而不是除法）
    const float mx = *max_out;
    const float inv_sum = 1.0f / *sum_out;

    for (int i = idx; i < N; i += step) {
        output[i] = expf(input[i] - mx) * inv_sum;
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    print_device_info();

    // ========================= 正确性验证 =========================
    std::printf("\n========== 正确性验证 ==========\n");
    {
        const int Ns[] = {1, 8, 64, 1000, 100000};
        for (int N : Ns) {
            std::vector<float> hx(N), hy(N), href(N);
            fill_random(hx, 7u);
            cpu_softmax(hx.data(), href.data(), N);

            float *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), N * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dy, 0, N * sizeof(float)));

            // 分配 max/sum 两个标量，并初始化
            float *d_max = nullptr, *d_sum = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_max), sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sum), sizeof(float)));
            const float neg_inf = -INFINITY;
            CUDA_CHECK(cudaMemcpy(d_max, &neg_inf, sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));

            const dim3 grid((N + kThreads - 1) / kThreads);
            const dim3 block(kThreads);

            GetMax<kThreads><<<grid, block>>>(dx, d_max, N);
            GetSum<kThreads><<<grid, block>>>(dx, d_max, d_sum, N);
            softmax_v0<<<grid, block>>>(dx, dy, d_max, d_sum, N);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, N * sizeof(float), cudaMemcpyDeviceToHost));

            const float err = max_abs_diff(hy, href);
            std::printf("  [V0 N=%6d] max_abs_diff = %.6g  %s\n",
                        N, err, err < 1e-4f ? "PASS" : "FAIL");

            CUDA_CHECK(cudaFree(d_max));
            CUDA_CHECK(cudaFree(d_sum));
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    // ========================= 性能基准（LeetGPU 规模） =========================
    std::printf("\n========== 性能基准 ==========\n");
    {
        const int Ns[] = {100000, 1 << 22};   // LeetGPU 规模 + 更大规模
        for (int N : Ns) {
            // softmax 读 input + 写 output = 2 遍
            const size_t bytes = 2ull * N * sizeof(float);

            std::vector<float> hx(N);
            fill_random(hx, 11u);

            float *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), N * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));

            float *d_max = nullptr, *d_sum = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_max), sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sum), sizeof(float)));

            const dim3 grid((N + kThreads - 1) / kThreads);
            const dim3 block(kThreads);

            const float ms = time_avg_ms([&] {
                const float neg_inf = -INFINITY;
                CUDA_CHECK(cudaMemcpy(d_max, &neg_inf, sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));
                GetMax<kThreads><<<grid, block>>>(dx, d_max, N);
                GetSum<kThreads><<<grid, block>>>(dx, d_max, d_sum, N);
                softmax_v0<<<grid, block>>>(dx, dy, d_max, d_sum, N);
            }, 20);
            std::printf("\n[N=%d]\n", N);
            print_bandwidth("V0 多块两遍", bytes, ms, kPeakGbps);

            CUDA_CHECK(cudaFree(d_max));
            CUDA_CHECK(cudaFree(d_sum));
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    return 0;
}
