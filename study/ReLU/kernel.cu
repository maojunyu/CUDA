// ReLU（LeetGPU Easy）
// 对 float32 向量逐元素做 ReLU：output[i] = max(0, input[i])。
// 纯 elementwise、memory-bound 算子：总访存固定 2*N*4 字节（读 input + 写 output），
// 优化目标只有一个——把有效带宽打满（参考 ReverseArray / 01_ElementWise）。
//
// 版本演进：
//   V0 标量          1 线程 1 元素，fmaxf 无分支       （基线）
//   V1 float4        1 线程 4 元素，向量化 + fmaxf     （当前最优，被 solve() 采用）
//   V2 float4 + 粗化 1 线程一次搬 4 个 float4          （堆 MLP，但寄存器压力↑）
//   V3 float4 + 流式 __ldcs/__stcs 缓存流式            （数据无复用，驱逐优先）
#include <cuda_runtime.h>
#include <cstdio>
#include <functional>
#include <vector>

#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

// float4 逐分量 ReLU（FMAX 指令，无分支）
__device__ __forceinline__ float4 relu4(float4 v) {
    return make_float4(fmaxf(v.x, 0.0f), fmaxf(v.y, 0.0f),
                       fmaxf(v.z, 0.0f), fmaxf(v.w, 0.0f));
}

// ---------- V0 标量版：1 线程 1 元素 ----------
__global__ void relu_v0_scalar(const float* __restrict__ input,
                               float* __restrict__ output, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        output[i] = fmaxf(input[i], 0.0f);
    }
}

// ---------- V1 float4 版：1 线程 4 元素 ----------
// 16 字节向量访存，读/写指令数降为 1/4，利于打满带宽。
__global__ void relu_v1_float4(const float4* __restrict__ input,
                               float4* __restrict__ output, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        output[i] = relu4(input[i]);
    }
}

// ---------- V2 float4 + 粗化：1 线程一次搬 4 个 float4 ----------
// 4 条 load 先全部发出再写回，提升 memory-level parallelism。
__global__ void relu_v2_coarsen(const float4* __restrict__ input,
                                float4* __restrict__ output, int n4) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    int i = tid;
    for (; i + 3 * stride < n4; i += 4 * stride) {
        const float4 v0 = input[i];
        const float4 v1 = input[i + stride];
        const float4 v2 = input[i + 2 * stride];
        const float4 v3 = input[i + 3 * stride];
        output[i]            = relu4(v0);
        output[i + stride]   = relu4(v1);
        output[i + 2 * stride] = relu4(v2);
        output[i + 3 * stride] = relu4(v3);
    }
    for (; i < n4; i += stride) {
        output[i] = relu4(input[i]);
    }
}

// ---------- V3 float4 + 流式缓存 ----------
// input 只读一次、output 只写一次，均无复用。__ldcs/__stcs 标记 evict-first，
// 避免污染 L2（当与其他有复用的 kernel 共存时才有意义）。
__global__ void relu_v3_stream(const float4* __restrict__ input,
                               float4* __restrict__ output, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = __ldcs(&input[i]);
        __stcs(&output[i], relu4(v));
    }
}

constexpr int kThreads = 256;

// 对外入口（签名保持不变）：float4 处理主块，标量处理尾部，任意 N 都正确。
// 前提：input/output 需 16 字节对齐（LeetGPU 用 cudaMalloc，默认 256B 对齐）。
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;

    const int n4 = N / 4;
    if (n4 > 0) {
        const int blocks = (n4 + kThreads - 1) / kThreads;
        relu_v1_float4<<<blocks, kThreads>>>(
            reinterpret_cast<const float4*>(input),
            reinterpret_cast<float4*>(output), n4);
    }
    const int base = n4 * 4;
    const int tail = N - base;
    if (tail > 0) {
        const int blocks = (tail + kThreads - 1) / kThreads;
        relu_v0_scalar<<<blocks, kThreads>>>(input + base, output + base, tail);
    }
    cudaDeviceSynchronize();
}

// CPU 参考实现
void relu_cpu(const float* in, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] > 0.0f ? in[i] : 0.0f;
    }
}

int main() {
    print_device_info();

    // ---------- 1. 正确性验证（题目示例 + 随机大数组） ----------
    {
        // 示例 1: [-2,-1,0,1,2] -> [0,0,0,1,2]
        std::vector<float> in{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
        std::vector<float> out(5);
        float *di = nullptr, *do_ = nullptr;
        CUDA_CHECK(cudaMalloc(&di, in.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&do_, out.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(di, in.data(), in.size() * sizeof(float), cudaMemcpyHostToDevice));
        solve(di, do_, static_cast<int>(in.size()));
        CUDA_CHECK(cudaMemcpy(out.data(), do_, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::printf("[example1] [-2,-1,0,1,2] -> [%g, %g, %g, %g, %g]\n",
                    out[0], out[1], out[2], out[3], out[4]);
        CUDA_CHECK(cudaFree(di));
        CUDA_CHECK(cudaFree(do_));

        // 示例 2: [-3.5, 0, 4.2] -> [0, 0, 4.2]
        std::vector<float> in2{-3.5f, 0.0f, 4.2f};
        std::vector<float> out2(3);
        CUDA_CHECK(cudaMalloc(&di, in2.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&do_, out2.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(di, in2.data(), in2.size() * sizeof(float), cudaMemcpyHostToDevice));
        solve(di, do_, static_cast<int>(in2.size()));
        CUDA_CHECK(cudaMemcpy(out2.data(), do_, out2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::printf("[example2] [-3.5,0,4.2] -> [%g, %g, %g]\n", out2[0], out2[1], out2[2]);
        CUDA_CHECK(cudaFree(di));
        CUDA_CHECK(cudaFree(do_));

        // 随机大数组（奇数 N 边界，覆盖 float4 尾部标量路径）
        const int n = 1000003;
        std::vector<float> hin(n), hout(n), href(n);
        fill_random(hin, 1u);
        relu_cpu(hin.data(), href.data(), n);
        CUDA_CHECK(cudaMalloc(&di, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&do_, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(di, hin.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        solve(di, do_, n);
        CUDA_CHECK(cudaMemcpy(hout.data(), do_, n * sizeof(float), cudaMemcpyDeviceToHost));
        std::printf("[small ] n=1000003 max_abs_diff: %.6g\n", max_abs_diff(hout, href));
        CUDA_CHECK(cudaFree(di));
        CUDA_CHECK(cudaFree(do_));
    }

    // ---------- 2. 性能基准（LeetGPU 规模 N = 25,000,000） ----------
    const int N = 25000000;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_in(N), h_out(N), h_ref(N);
    fill_random(h_in, 7u);
    relu_cpu(h_in.data(), h_ref.data(), N);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    const int n4 = N / 4;
    const size_t total_bytes = 2ull * N * sizeof(float);   // 读 input + 写 output

    // 统一跑分框架：time_avg_ms 跑 10 次取平均（output 每次结果确定），再拷回校验。
    auto run_bench = [&](const char* name, std::function<void()> launch_once) {
        const float ms = time_avg_ms(launch_once, 10);
        launch_once();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        const float err = max_abs_diff(h_out, h_ref);
        std::printf("  max_abs_diff: %.6g\n", err);
        print_bandwidth(name, total_bytes, ms);
    };

    // V0 标量
    run_bench("relu_v0_scalar", [&] {
        const int blocks = (N + kThreads - 1) / kThreads;
        relu_v0_scalar<<<blocks, kThreads>>>(d_in, d_out, N);
    });

    // V1 float4
    run_bench("relu_v1_float4", [&] {
        const int blocks = (n4 + kThreads - 1) / kThreads;
        relu_v1_float4<<<blocks, kThreads>>>(
            reinterpret_cast<const float4*>(d_in),
            reinterpret_cast<float4*>(d_out), n4);
    });

    // V2 float4 + 粗化（每线程 ~4 个 float4）
    run_bench("relu_v2_coarsen", [&] {
        const int blocks = (n4 + kThreads * 4 - 1) / (kThreads * 4);
        relu_v2_coarsen<<<blocks, kThreads>>>(
            reinterpret_cast<const float4*>(d_in),
            reinterpret_cast<float4*>(d_out), n4);
    });

    // V3 float4 + 流式
    run_bench("relu_v3_stream", [&] {
        const int blocks = (n4 + kThreads - 1) / kThreads;
        relu_v3_stream<<<blocks, kThreads>>>(
            reinterpret_cast<const float4*>(d_in),
            reinterpret_cast<float4*>(d_out), n4);
    });

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
