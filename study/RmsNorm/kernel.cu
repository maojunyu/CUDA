// RMS Normalization（LeetGPU Medium）
//
// 题目（https://leetgpu.com/challenges/rms-normalization）：
//   对一维向量 x[N] 做 RMS 归一化：
//       rms = sqrt( (1/N) * Σ x_i² + ε )，   ε = 1e-5（固定，题目未作为参数传入）
//       y_i = γ * x_i / rms + β
//   约束：1 ≤ N ≤ 100,000；性能测试在 N = 100,000。
//   签名：void solve(const float* input, float* output, int N, float gamma, float beta)
//
// 与 LayerNorm 的区别：省去"减均值"，只做"除以 RMS"。这是 LLaMA / Mistral / Qwen
// 每个 block 都用的归一化层，属于典型的"归约 + 逐元素"两段式算子：
//   ① 归约：Σ x_i²（块内树归约 → warp shuffle → 多块两遍式）
//   ② 逐元素：y = γ·x/rms + β（内存受限，可向量化）
// 一个关键技巧：只算一次 1/rms，逐元素阶段用乘法 + FMA，而不是每个元素都除一次。
//
// 学习路线：
//   V0 单块 + 共享内存树归约（LeetGPU 参考写法）
//   V1 单块 + warp shuffle 归约（块内归约更快：少 __syncthreads、无 bank conflict）
//   V2 多块两遍式（部分和 + 单块收尾 + 多块缩放，确定性）
//   V3 多块两遍式 + atomicAdd（跨块部分和用原子加，代码更短）
//   V4 float4 向量化两遍式（16B 访存，读写指令降为 1/4）

#include <cuda_runtime.h>
#include <math.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif
#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

constexpr float kEps = 1e-5f;      // 题目固定 epsilon
constexpr int kThreads = 256;      // 每块线程数
constexpr int kMaxBlocks = 1024;   // 多块版本块数上限（partials 数组大小）


// V0 修正版：单块 + 树归约(到每 warp 一个) + warp shuffle 收尾
__global__ void rmsnorm_v0_single_block(const float* __restrict__ input,
                                        float* __restrict__ output,
                                        int N, float gamma, float beta) {
    const int thx = threadIdx.x;
    const int idx = threadIdx.x + blockDim.x * blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    __shared__ float sData[kThreads];

    // 第 1 段：累加平方和
    float val = 0.0f;
    for (int i = idx; i < N; i += stride) {
        const float x = input[i];
        val += x * x;
    }
    sData[thx] = val;
    __syncthreads();

    // 
    for (int s = blockDim.x / 2; s >= 32; s >>= 1) {
        if (thx < s) {
            sData[thx] += sData[thx + s];   // 注意是 thx + s
        }
        __syncthreads();
    }

    // warp 0 把 32 个部分和用 shuffle 归约成 1 个
    if (thx < 32) {
        val = sData[thx];                    
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, offset); 
        }
    }
    if (thx == 0) sData[0] = val;            // 总和写回 sData[0] 广播给全块
    __syncthreads();

    // scale 只算一次：gamma / rms（注意 + eps，不是 + beta）
    const float scale = gamma / sqrtf(sData[0] / N + kEps);

    // 第 2 段：缩放。fmaf(scale, x, beta) = scale*x + beta
    for (int i = idx; i < N; i += stride) {
        output[i] = fmaf(scale, input[i], beta);
    }
}

//针对V0的性能分析
//V0采用的是单Block计算整个输入的方式，由于规约需要计算整个输入的和，多个block之间无法做到同步，如果想单个Kenerl完成，只能采用这种方式/
//因此V0的SM利用率极低
//解决方法：
//采用多个kernel的方式，kernelA 计算每个Block块内的数据和，然后原子操作获取全局累加和，再运行Kernel B，就必须等待KernelA完成，因此这就相当于完成所有block的同步
//然后kernelB直接读d_sum标量（已经是全局累加和），算scale缩放即可
__global__ void partial_sums_atomic_kernel(const float* __restrict__ input,float* __restrict__ d_sum, int N)
{
    const int thx = threadIdx.x;
    const int idx = threadIdx.x + blockDim.x * blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    __shared__ float sData[kThreads];

    // 第 1 段：累加平方和
    float val = 0.0f;
    for (int i = idx; i < N; i += stride) {
        const float x = input[i];
        val += x * x;
    }
    sData[thx] = val;
    __syncthreads();

    // 
    for (int s = blockDim.x / 2; s >= 32; s >>= 1) {
        if (thx < s) {
            sData[thx] += sData[thx + s];   // 注意是 thx + s
        }
        __syncthreads();
    }

    // warp 0 把 32 个部分和用 shuffle 归约成 1 个
    if (thx < 32) {
        val = sData[thx];                    
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, offset); 
        }
    }
    
    if (thx == 0) 
        atomicAdd(d_sum,val);
}

__global__ void scale_from_sum_kernel(const float* __restrict__ input,float* __restrict__ output, float* d_sum,
    int N,float gamma,float beta)
{
    int thx = threadIdx.x;
    int idx = thx + blockDim.x * blockIdx.x;
     const int stride = blockDim.x * gridDim.x;
     const float scale = gamma / sqrtf(d_sum[0] / N + kEps);

    // 第 2 段：缩放。fmaf(scale, x, beta) = scale*x + beta
    for (int i = idx; i < N; i += stride) {
        output[i] = fmaf(scale, input[i], beta);
    }
    

}

//V4 采用向量化的方式，使用float4类型进行数据处理，减少内存访问次数，提高计算效率
// 关键：向量化的收益来自"读 float4"，归约仍然用标量（和 V3 一样），不要用 float4 去归约
__global__ void partial_sums_float4(const float4* __restrict__ input, float* __restrict__ d_sum, int N4)
{
    const int thx = threadIdx.x;
    const int idx = threadIdx.x + blockDim.x * blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    __shared__ float sData[kThreads];

    // 第 1 段：读 float4，把 4 个平方合成一个标量累加
    float val = 0.0f;
    for (int i = idx; i < N4; i += stride) {
        const float4 t = input[i];
        val += t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w;
    }
    sData[thx] = val;
    __syncthreads();

    // 树归约（标量，和 V3 一样）
    for (int s = blockDim.x / 2; s >= 32; s >>= 1) {
        if (thx < s) {
            sData[thx] += sData[thx + s];
        }
        __syncthreads();
    }

    // warp shuffle 归约（标量，无条件执行）
    if (thx < 32) {
        val = sData[thx];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, offset);
        }
    }
    if (thx == 0) 
        atomicAdd(d_sum, val);
}

__global__ void scale_float4(const float4* __restrict__ input,float4* __restrict__ output, float* d_sum,
    int N4,float gamma,float beta)
{
    int thx = threadIdx.x;
    int idx = thx + blockDim.x * blockIdx.x;
     const int stride = blockDim.x * gridDim.x;
     const float scale = gamma / sqrtf(d_sum[0] / (N4 * 4) + kEps);

    // 第 2 段：缩放。fmaf(scale, x, beta) = scale*x + beta
    for (int i = idx; i < N4; i += stride) {
        output[i].x = fmaf(scale, input[i].x, beta);
        output[i].y = fmaf(scale, input[i].y, beta);
        output[i].z = fmaf(scale, input[i].z, beta);
        output[i].w = fmaf(scale, input[i].w, beta);
    }
    

}

// CPU 参考实现（double 累加平方和，作为"真值"）
void rmsnorm_cpu(const float* in, float* out, int n, float gamma, float beta) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += static_cast<double>(in[i]) * in[i];
    }
    const float rms = static_cast<float>(std::sqrt(sum / n + kEps));
    const float scale = gamma / rms;
    for (int i = 0; i < n; ++i) {
        out[i] = scale * in[i] + beta;
    }
}

// 两个向量的最大相对误差（相对基准值，避免小值处绝对误差失真）
float max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    float err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        err = std::fmax(err, std::fabs(a[i] - b[i]) /
                                 std::fmax(1.0f, std::fabs(b[i])));
    }
    return err;
}

// 计算网格数：min(ceil(N/threads), kMaxBlocks)，超出部分靠 grid-stride 覆盖
int grid_for(int n) {
    const int need = (n + kThreads - 1) / kThreads;
    return need < kMaxBlocks ? need : kMaxBlocks;
}

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    print_device_info();

    // =========================================================================
    // 1. 正确性验证
    // =========================================================================
    std::printf("\n========== 正确性验证 ==========\n");

    {
        std::printf("\n========== 性能基准（N = 100,000，LeetGPU 规模）==========\n");
        const int N = 100000;
        const size_t bytes = 3ull * N * sizeof(float);

        std::vector<float> hin(N);
        fill_random(hin, 7u);
        float *d_in = nullptr, *d_out = nullptr, *d_partial = nullptr;
        float *d_inv = nullptr, *d_sum = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_partial, kMaxBlocks * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inv, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_in, hin.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        const int blocks = grid_for(N);
        const float gamma = 1.0f, beta = 0.0f;

        // 正确性：先与 CPU 参考对比（用非平凡 gamma/beta，能暴露"漏 beta"这类 bug）
        {
            const float g = 0.5f, b = 0.1f;
            std::vector<float> href(N), hout(N);
            rmsnorm_cpu(hin.data(), href.data(), N, g, b);

            rmsnorm_v0_single_block<<<1, kThreads>>>(d_in, d_out, N, g, b);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hout.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
            std::printf("[correctness V0] max_abs_diff = %.6g  %s\n",
                        max_abs_diff(hout, href),
                        max_abs_diff(hout, href) < 1e-4f ? "PASS" : "FAIL");

            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));
            partial_sums_atomic_kernel<<<blocks, kThreads>>>(d_in, d_sum, N);
            scale_from_sum_kernel<<<blocks, kThreads>>>(d_in, d_out, d_sum, N, g, b);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hout.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
            std::printf("[correctness V3] max_abs_diff = %.6g  %s\n",
                        max_abs_diff(hout, href),
                        max_abs_diff(hout, href) < 1e-4f ? "PASS" : "FAIL");

            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));
            partial_sums_float4<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(d_in), d_sum, N / 4);
            scale_float4<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(d_in),
                reinterpret_cast<float4*>(d_out), d_sum, N / 4, g, b);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hout.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
            std::printf("[correctness V4] max_abs_diff = %.6g  %s\n",
                        max_abs_diff(hout, href),
                        max_abs_diff(hout, href) < 1e-4f ? "PASS" : "FAIL");
        }

        auto bench = [&](const char* name, const std::function<void()>& launch) {
            GpuTimer t;                       // 每个 kernel 只跑一次：不预热、不循环
            t.begin();
            launch();
            const float ms = t.end();
            print_bandwidth(name, bytes, ms);
        };

        bench("V0 single_block", [&] {
            rmsnorm_v0_single_block<<<1, kThreads>>>(d_in, d_out, N, gamma, beta);
        });
        // bench("V1 warp_shuffle", [&] {
        //     rmsnorm_v1_warp_shuffle<<<1, kThreads>>>(d_in, d_out, N, gamma, beta);
        // }, 50);
        bench("V3 atomic", [&] {
            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));   // 每次跑之前归零
            partial_sums_atomic_kernel<<<blocks, kThreads>>>(d_in, d_sum, N);
            scale_from_sum_kernel<<<blocks, kThreads>>>(d_in, d_out, d_sum, N, gamma, beta);
        });
        bench("V4 float4", [&] {
            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));
            partial_sums_float4<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(d_in), d_sum, N / 4);
            scale_float4<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(d_in),
                reinterpret_cast<float4*>(d_out), d_sum, N / 4, gamma, beta);
        });

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_partial));
        CUDA_CHECK(cudaFree(d_inv));
        CUDA_CHECK(cudaFree(d_sum));
    }

    // 大 N：观察多块版本如何反超单块（单块只占 1 个 SM，带宽上不去）
    {
        std::printf("\n========== 性能基准==========\n");
        const int N = 1 << 25;
        const size_t bytes = 3ull * N * sizeof(float);

        std::vector<float> hin(N);
        fill_random(hin, 11u);
        float *d_in = nullptr, *d_out = nullptr, *d_partial = nullptr;
        float *d_inv = nullptr, *d_sum = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_partial, kMaxBlocks * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inv, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_in, hin.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        const int blocks = grid_for(N);
        const float gamma = 1.0f, beta = 0.0f;

        auto bench = [&](const char* name, const std::function<void()>& launch) {
            GpuTimer t;                       // 每个 kernel 只跑一次：不预热、不循环
            t.begin();
            launch();
            const float ms = t.end();
            print_bandwidth(name, bytes, ms);
        };

        bench("V0 single_block", [&] {
            rmsnorm_v0_single_block<<<1, kThreads>>>(d_in, d_out, N, gamma, beta);
        });
        // bench("V1 warp_shuffle", [&] {
        //     rmsnorm_v1_warp_shuffle<<<1, kThreads>>>(d_in, d_out, N, gamma, beta);
        // }, 10);
        bench("V3 atomic", [&] {
            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));   // 每次跑之前归零
            partial_sums_atomic_kernel<<<blocks, kThreads>>>(d_in, d_sum, N);
            scale_from_sum_kernel<<<blocks, kThreads>>>(d_in, d_out, d_sum, N, gamma, beta);
        });
        bench("V4 float4", [&] {
            CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));
            partial_sums_float4<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(d_in), d_sum, N / 4);
            scale_float4<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(d_in),
                reinterpret_cast<float4*>(d_out), d_sum, N / 4, gamma, beta);
        });

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_partial));
        CUDA_CHECK(cudaFree(d_inv));
        CUDA_CHECK(cudaFree(d_sum));
    }

    return 0;
}
