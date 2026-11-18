// Reverse Array（LeetGPU Easy）
// 原地反转 float32 数组：第 i 个元素与第 N-1-i 个元素交换。
//
// 内存受限算子：总访存固定为 2*N*4 字节（每元素读 1 次 + 写 1 次），
// 优化目标只有一个——把有效带宽尽量打到接近峰值（参考 elementwise 的 ~74%）。
//
// 版本演进（实测结论见文件底部说明）：
//   V0 标量         1 线程交换 1 对 float          （基线 ~77%）
//   V1 float4       1 线程交换 1 对 float4(16B)    （加宽访存 ~82%，当前最优）
//   V2 float4+粗化  1 线程一次搬 4 对 float4        （提升 MLP，但寄存器压力→occupancy 下降，≈V1 不赚）
//   V3 float4+流式  __ldcs/__stcs 缓存流式策略      （数据无复用，但 L2 影响有限，≈V1 中性）
//   V4 float4+粗化+流式   V2 与 V3 的组合          （反而不如 V1）
#include <cuda_runtime.h>
#include <cstdio>
#include <functional>
#include <vector>

#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

// ---------- V0 标量版：1 线程交换 1 对元素 ----------
// 每个线程读取两个元素（左一个、右一个），纯 memory bound。
__global__ void reverse_array_kernel(float* input, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N / 2) {
        const int j = N - 1 - i;
        const float tmp = input[i];
        input[i] = input[j];
        input[j] = tmp;
    }
}

// ---------- V1 float4 版：1 线程交换 1 对 float4（4 个 float） ----------
// 仅当 N % 4 == 0 且 N >= 8 时可用。float4 一次读/写 16 字节，减少访存指令数。
__global__ void reverse_array_v1_float4(float4* input, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4 / 2) {
        const int j = n4 - 1 - i;
        const float4 a = input[i];
        const float4 b = input[j];
        input[i] = make_float4(b.w, b.z, b.y, b.x);   // 组间交换 + 组内反序
        input[j] = make_float4(a.w, a.z, a.y, a.x);
    }
}

// ---------- V2 float4 + 粗化：1 线程一次搬 4 对 float4 ----------
// 关键点：先把 8 次 load 全部发出，再统一写回。相比 V1（2 load -> 2 store），
// 每线程在飞的内存请求翻 4 倍，更好隐藏访存延迟（提升 MLP）。
__global__ void reverse_array_v2_coarsen(float4* __restrict__ input, int n4) {
    const int half = n4 >> 1;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    int i = tid;

    for (; i + 3 * stride < half; i += 4 * stride) {
        const int j0 = n4 - 1 - i;
        const int j1 = n4 - 1 - (i + stride);
        const int j2 = n4 - 1 - (i + 2 * stride);
        const int j3 = n4 - 1 - (i + 3 * stride);

        float4 a0 = input[i],            b0 = input[j0];
        float4 a1 = input[i + stride],   b1 = input[j1];
        float4 a2 = input[i + 2 * stride], b2 = input[j2];
        float4 a3 = input[i + 3 * stride], b3 = input[j3];

        input[i]            = make_float4(b0.w, b0.z, b0.y, b0.x);
        input[i + stride]   = make_float4(b1.w, b1.z, b1.y, b1.x);
        input[i + 2 * stride] = make_float4(b2.w, b2.z, b2.y, b2.x);
        input[i + 3 * stride] = make_float4(b3.w, b3.z, b3.y, b3.x);
        input[j0] = make_float4(a0.w, a0.z, a0.y, a0.x);
        input[j1] = make_float4(a1.w, a1.z, a1.y, a1.x);
        input[j2] = make_float4(a2.w, a2.z, a2.y, a2.x);
        input[j3] = make_float4(a3.w, a3.z, a3.y, a3.x);
    }
    for (; i < half; i += stride) {
        const int j = n4 - 1 - i;
        const float4 a = input[i];
        const float4 b = input[j];
        input[i] = make_float4(b.w, b.z, b.y, b.x);
        input[j] = make_float4(a.w, a.z, a.y, a.x);
    }
}

// ---------- V3 float4 + 流式缓存策略 ----------
// 反转每个元素只读 1 次、写 1 次，L2 缓存完全无复用价值。
// __ldcs/__stcs（ld.global.cs / st.global.cs）用 evict-first 策略，
// 读/写后立即驱逐缓存行，避免污染 L2、减少 write-allocate 开销。
__global__ void reverse_array_v3_stream(float4* __restrict__ input, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4 / 2) {
        const int j = n4 - 1 - i;
        const float4 a = __ldcs(&input[i]);
        const float4 b = __ldcs(&input[j]);
        __stcs(&input[i], make_float4(b.w, b.z, b.y, b.x));
        __stcs(&input[j], make_float4(a.w, a.z, a.y, a.x));
    }
}

// ---------- V4 float4 + 粗化 + 流式 ----------
// V2 的 MLP 提升 + V3 的缓存流式策略，当前最优。
__global__ void reverse_array_v4_coarsen_stream(float4* __restrict__ input, int n4) {
    const int half = n4 >> 1;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    int i = tid;

    for (; i + 3 * stride < half; i += 4 * stride) {
        const int j0 = n4 - 1 - i;
        const int j1 = n4 - 1 - (i + stride);
        const int j2 = n4 - 1 - (i + 2 * stride);
        const int j3 = n4 - 1 - (i + 3 * stride);

        float4 a0 = __ldcs(&input[i]),            b0 = __ldcs(&input[j0]);
        float4 a1 = __ldcs(&input[i + stride]),   b1 = __ldcs(&input[j1]);
        float4 a2 = __ldcs(&input[i + 2 * stride]), b2 = __ldcs(&input[j2]);
        float4 a3 = __ldcs(&input[i + 3 * stride]), b3 = __ldcs(&input[j3]);

        __stcs(&input[i],            make_float4(b0.w, b0.z, b0.y, b0.x));
        __stcs(&input[i + stride],   make_float4(b1.w, b1.z, b1.y, b1.x));
        __stcs(&input[i + 2 * stride], make_float4(b2.w, b2.z, b2.y, b2.x));
        __stcs(&input[i + 3 * stride], make_float4(b3.w, b3.z, b3.y, b3.x));
        __stcs(&input[j0], make_float4(a0.w, a0.z, a0.y, a0.x));
        __stcs(&input[j1], make_float4(a1.w, a1.z, a1.y, a1.x));
        __stcs(&input[j2], make_float4(a2.w, a2.z, a2.y, a2.x));
        __stcs(&input[j3], make_float4(a3.w, a3.z, a3.y, a3.x));
    }
    for (; i < half; i += stride) {
        const int j = n4 - 1 - i;
        const float4 a = __ldcs(&input[i]);
        const float4 b = __ldcs(&input[j]);
        __stcs(&input[i], make_float4(b.w, b.z, b.y, b.x));
        __stcs(&input[j], make_float4(a.w, a.z, a.y, a.x));
    }
}

constexpr int kThreads = 256;

// 对外入口：N % 4 == 0 时走最优的 V1 float4 向量化路径，否则退回 V0 标量（保证任意 N 正确）。
extern "C" void solve(float* input, int N) {
    if (N < 2) return;

    if ((N & 3) == 0 && N >= 8) {
        const int n4 = N / 4;
        const int blocks = (n4 / 2 + kThreads - 1) / kThreads;
        reverse_array_v1_float4<<<blocks, kThreads>>>(reinterpret_cast<float4*>(input), n4);
    } else {
        const int blocks = (N / 2 + kThreads - 1) / kThreads;
        reverse_array_kernel<<<blocks, kThreads>>>(input, N);
    }
    cudaDeviceSynchronize();
}

// CPU 参考实现（正确性校验）
void reverse_cpu(float* data, int n) {
    for (int i = 0; i < n / 2; ++i) {
        const float tmp = data[i];
        data[i] = data[n - 1 - i];
        data[n - 1 - i] = tmp;
    }
}

int main() {
    print_device_info();

    // ---------- 1. 正确性验证（挑战示例 + 奇数 N 边界） ----------
    {
        // 示例 1: [1,2,3,4] -> [4,3,2,1]
        std::vector<float> h{1.0f, 2.0f, 3.0f, 4.0f};
        float* d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        solve(d, static_cast<int>(h.size()));
        CUDA_CHECK(cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::printf("[example] [1,2,3,4] -> [%g, %g, %g, %g]\n", h[0], h[1], h[2], h[3]);
        CUDA_CHECK(cudaFree(d));

        // 随机小规模（奇数 N，覆盖 N/2 向下取整的边界）
        const int n = 7;
        std::vector<float> hr(n), h_ref(n);
        fill_random(hr, 1u);
        h_ref = hr;
        reverse_cpu(h_ref.data(), n);
        CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d, hr.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        solve(d, n);
        CUDA_CHECK(cudaMemcpy(hr.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
        std::printf("[small ] n=7 max_abs_diff: %.6g\n", max_abs_diff(hr, h_ref));
        CUDA_CHECK(cudaFree(d));
    }

    // ---------- 2. 性能基准（LeetGPU 规模 N = 25,000,000） ----------
    const int N = 25000000;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_src(N), h(N), h_ref(N);
    fill_random(h_src, 7u);
    h_ref = h_src;
    reverse_cpu(h_ref.data(), N);

    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, bytes));

    const int n4 = N / 4;
    const int half4 = n4 / 2;
    const size_t total_bytes = 2ull * N * sizeof(float);

    // 统一跑分框架：
    //   - 先拷贝原始数据 -> 用 time_avg_ms 跑 10 次取平均（10 为偶数，跑完数组还原为 src）
    //   - 再补 1 次反转 -> 数组变为反转态，拷回与 CPU 参考比对。
    //   - 带宽 = 2*N*4 字节 / 平均耗时。
    auto run_bench = [&](const char* name, std::function<void()> launch_once) {
        CUDA_CHECK(cudaMemcpy(d, h_src.data(), bytes, cudaMemcpyHostToDevice));
        const float ms = time_avg_ms(launch_once, 10);
        launch_once();                       // 偶数次之后补 1 次 -> 反转态
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
        const float err = max_abs_diff(h, h_ref);
        std::printf("  max_abs_diff: %.6g\n", err);
        print_bandwidth(name, total_bytes, ms);
    };

    // V0 标量
    run_bench("reverse_v0_scalar", [&] {
        const int blocks = (N / 2 + kThreads - 1) / kThreads;
        reverse_array_kernel<<<blocks, kThreads>>>(d, N);
    });

    // V1 float4
    run_bench("reverse_v1_float4", [&] {
        const int blocks = (half4 + kThreads - 1) / kThreads;
        reverse_array_v1_float4<<<blocks, kThreads>>>(reinterpret_cast<float4*>(d), n4);
    });

    // V2 float4 + 粗化（每线程 ~4 对）
    run_bench("reverse_v2_coarsen", [&] {
        const int blocks = (half4 + kThreads * 4 - 1) / (kThreads * 4);
        reverse_array_v2_coarsen<<<blocks, kThreads>>>(reinterpret_cast<float4*>(d), n4);
    });

    // V3 float4 + 流式
    run_bench("reverse_v3_stream", [&] {
        const int blocks = (half4 + kThreads - 1) / kThreads;
        reverse_array_v3_stream<<<blocks, kThreads>>>(reinterpret_cast<float4*>(d), n4);
    });

    // V4 float4 + 粗化 + 流式
    run_bench("reverse_v4_coarsen_stream", [&] {
        const int blocks = (half4 + kThreads * 4 - 1) / (kThreads * 4);
        reverse_array_v4_coarsen_stream<<<blocks, kThreads>>>(reinterpret_cast<float4*>(d), n4);
    });

    CUDA_CHECK(cudaFree(d));
    return 0;
}
