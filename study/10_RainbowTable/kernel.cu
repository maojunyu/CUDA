// Rainbow Table（LeetGPU Easy）
// 对 N 个 32 位整数执行 R 轮并行哈希：每轮对每个元素调用题目提供的
// FNV-1a 哈希函数，上一轮输出作为下一轮输入。元素之间完全独立 → 纯并行。
//
// 关键特征：
//   * R 轮哈希构成"串行依赖链"（每条链内部 IMAD 延迟 ~4~5 周期逐轮累积），
//     单元素吞吐受延迟限制，而不是带宽限制（每元素只读 4B、写 4B）；
//   * 优化思路 = 每线程同时推进多条独立依赖链（ILP）+ 循环展开，
//     用并行度隐藏乘法延迟；
//   * int4 向量化把访存指令降为 1/4，并天然给出 ILP=4。

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include "bench_utils.h"
#include "cuda_check.h"
#include "CudaTimeHelper.h"

using namespace cuda_utils;

// ---------- 题目提供的哈希函数：FNV-1a（32 位，逐字节） ----------
// FNV_PRIME = 16777619，OFFSET_BASIS = 2166136261。
__device__ __forceinline__ unsigned int fnv1a_hash(unsigned int x) {
    unsigned int h = 2166136261u;
#pragma unroll
    for (int bp = 0; bp < 4; ++bp) {
        h = (h ^ ((x >> (bp * 8)) & 0xFFu)) * 16777619u;
    }
    return h;
}

// ---------- V0 标量基线：1 线程 1 元素（与官方参考实现一致） ----------
__global__ void rainbow_v0_scalar(const int* __restrict__ input,
                                  unsigned int* __restrict__ output,
                                  int N, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
    {
        unsigned int v = static_cast<unsigned int>(input[i]);
        for (int r = 0; r < R; ++r)
            v = fnv1a_hash(v);
        output[i] = v;
    } 

}

// ---------- V1 int4 向量化：1 线程 4 元素，4 条独立依赖链 ----------
// 128 位向量访存（load/store 指令数降为 1/4），同时天然获得 ILP=4：
// 4 条链互不依赖，SM 在等待一条链的乘法延迟时可以推进另外三条。
__global__ void rainbow_v1_int4(const int4* __restrict__ input,
                                uint4* __restrict__ output,
                                int n4, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4)
    {
        const int4 in = input[i];
        unsigned int a = static_cast<unsigned int>(in.x);
        unsigned int b = static_cast<unsigned int>(in.y);
        unsigned int c = static_cast<unsigned int>(in.z);
        unsigned int d = static_cast<unsigned int>(in.w);
        for (int r = 0; r < R; ++r)
        {
            a = fnv1a_hash(a);
            b = fnv1a_hash(b);
            c = fnv1a_hash(c);
            d = fnv1a_hash(d);
        }
        output[i] = make_uint4(a, b, c, d);
    }
    
}

// ---------- V2 int4 + R 循环 4 步展开 ----------
// 在 V1 的 ILP=4 基础上把 R 循环手动展开 4 步，摊薄循环分支开销。
__global__ void rainbow_v2_int4_unroll(const int4* __restrict__ input,
                                       uint4* __restrict__ output,
                                       int n4, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int4 in = input[i];
    unsigned int a = static_cast<unsigned int>(in.x);
    unsigned int b = static_cast<unsigned int>(in.y);
    unsigned int c = static_cast<unsigned int>(in.z);
    unsigned int d = static_cast<unsigned int>(in.w);
    int r = 0;
    for (; r + 3 < R; r += 4) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            a = fnv1a_hash(a);
            b = fnv1a_hash(b);
            c = fnv1a_hash(c);
            d = fnv1a_hash(d);
        }
    }
    for (; r < R; ++r) {
        a = fnv1a_hash(a);
        b = fnv1a_hash(b);
        c = fnv1a_hash(c);
        d = fnv1a_hash(d);
    }
    output[i] = make_uint4(a, b, c, d);
}

// ---------- V3 int4×2：1 线程 8 元素（ILP=8） ----------
// 进一步增加独立依赖链数量，供延迟受限场景（R 较大）对比。
// 参数 n4 = 数组中 int4 的总数（= N/4，与 V1/V2 一致）；每线程处理 2 个 int4。
__global__ void rainbow_v3_int4x2(const int4* __restrict__ input,
                                  uint4* __restrict__ output,
                                  int n4, int R) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 >= n4) return;  // 第 2 个 int4 也必须在界内
    const int4 in0 = input[i];
    const int4 in1 = input[i + 1];
    unsigned int a0 = static_cast<unsigned int>(in0.x);
    unsigned int a1 = static_cast<unsigned int>(in0.y);
    unsigned int a2 = static_cast<unsigned int>(in0.z);
    unsigned int a3 = static_cast<unsigned int>(in0.w);
    unsigned int b0 = static_cast<unsigned int>(in1.x);
    unsigned int b1 = static_cast<unsigned int>(in1.y);
    unsigned int b2 = static_cast<unsigned int>(in1.z);
    unsigned int b3 = static_cast<unsigned int>(in1.w);
    for (int r = 0; r < R; ++r) {
        a0 = fnv1a_hash(a0);
        a1 = fnv1a_hash(a1);
        a2 = fnv1a_hash(a2);
        a3 = fnv1a_hash(a3);
        b0 = fnv1a_hash(b0);
        b1 = fnv1a_hash(b1);
        b2 = fnv1a_hash(b2);
        b3 = fnv1a_hash(b3);
    }
    output[i]     = make_uint4(a0, a1, a2, a3);
    output[i + 1] = make_uint4(b0, b1, b2, b3);
}

constexpr int kThreads = 256;

// 对外入口（签名保持不变）：int4 + 循环展开处理主块，标量处理尾部，任意 N、R 均正确。
// 选用 V2：在 R=1（访存受限）与 R=100（延迟链受限）下都与最优变体持平。
// 前提：input/output 需 16 字节对齐（LeetGPU 用 cudaMalloc，默认 256B 对齐）。
extern "C" void solve(const int* input, unsigned int* output, int N, int R) {
    if (N <= 0 || R <= 0) return;

    const int n4 = N / 4;
    if (n4 > 0) {
        const int blocks = (n4 + kThreads - 1) / kThreads;
        rainbow_v2_int4_unroll<<<blocks, kThreads>>>(
            reinterpret_cast<const int4*>(input),
            reinterpret_cast<uint4*>(output), n4, R);
    }
    const int tail = N - n4 * 4;
    if (tail > 0) {
        rainbow_v0_scalar<<<1, 4>>>(input + n4 * 4, output + n4 * 4, tail, R);
    }
    cudaDeviceSynchronize();
}

// CPU 参考实现（与 GPU 逐位一致）
inline unsigned int fnv1a_cpu(unsigned int x) {
    unsigned int h = 2166136261u;
    for (int bp = 0; bp < 4; ++bp) {
        h = (h ^ ((x >> (bp * 8)) & 0xFFu)) * 16777619u;
    }
    return h;
}

void rainbow_cpu(const int* in, unsigned int* out, int n, int R) {
    for (int i = 0; i < n; ++i) {
        unsigned int v = static_cast<unsigned int>(in[i]);
        for (int r = 0; r < R; ++r) v = fnv1a_cpu(v);
        out[i] = v;
    }
}

// 比对两个 unsigned 数组，返回不匹配元素个数
long long count_mismatch(const std::vector<unsigned int>& a,
                         const std::vector<unsigned int>& b) {
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    long long bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (bad < 5) {
                std::printf("  Mismatch at %zu: GPU=%u CPU=%u\n", i, a[i], b[i]);
            }
            ++bad;
        }
    }
    return bad;
}

int main() {
    print_device_info();

    // ---------- 1. 正确性验证（官方示例 + 随机大数组） ----------
    {
        auto run_example = [](const char* name, const std::vector<int>& in_vec,
                              int R, const std::vector<unsigned int>& expect) {
            const int n = static_cast<int>(in_vec.size());
            std::vector<unsigned int> out(n);
            int* di = nullptr;
            unsigned int* do_ = nullptr;
            CUDA_CHECK(cudaMalloc(&di, in_vec.size() * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&do_, n * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemcpy(di, in_vec.data(), in_vec.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
            solve(di, do_, n, R);
            CUDA_CHECK(cudaMemcpy(out.data(), do_, n * sizeof(unsigned int),
                                  cudaMemcpyDeviceToHost));
            const bool ok = (out == expect);
            std::printf("[%s] ", name);
            for (int i = 0; i < n; ++i) {
                std::printf("%s%u", i ? ", " : "", out[i]);
            }
            std::printf("  ->  %s\n", ok ? "PASS" : "FAIL");
            CUDA_CHECK(cudaFree(di));
            CUDA_CHECK(cudaFree(do_));
        };

        // 示例 1: numbers=[123,456,789], R=2
        run_example("example1 R=2", {123, 456, 789}, 2,
                    {1636807824u, 1273011621u, 2193987222u});
        // 示例 2: numbers=[0,1,2147483647], R=3
        run_example("example2 R=3", {0, 1, 2147483647}, 3,
                    {96754810u, 3571711400u, 2006156166u});

        // 随机大数组（奇数 N 边界，覆盖 int4 尾部标量路径；R 取最大 100）
        const int n = 1000003;
        const int R = 100;
        std::vector<int> hin(n);
        std::srand(123u);
        for (int& x : hin) {
            x = static_cast<int>(
                (static_cast<unsigned int>(std::rand()) & 0x7FFFu) << 16 |
                (static_cast<unsigned int>(std::rand()) & 0xFFFFu));
        }
        std::vector<unsigned int> hout(n), href(n);
        rainbow_cpu(hin.data(), href.data(), n, R);
        int* di = nullptr;
        unsigned int* do_ = nullptr;
        CUDA_CHECK(cudaMalloc(&di, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&do_, n * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemcpy(di, hin.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        solve(di, do_, n, R);
        CUDA_CHECK(cudaMemcpy(hout.data(), do_, n * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
        const long long bad = count_mismatch(hout, href);
        std::printf("[random] n=%d R=%d mismatches=%lld  ->  %s\n", n, R, bad,
                    bad == 0 ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(di));
        CUDA_CHECK(cudaFree(do_));
    }

    // ---------- 2. 性能基准（LeetGPU 性能测试规模 N = 5,000,000） ----------
    const int N = 5000000;
    const size_t bytes = static_cast<size_t>(N) * sizeof(int);
    const int n4 = N / 4;  // 1,250,000

    std::vector<int> h_in(N);
    std::srand(7u);
    for (int& x : h_in) {
        x = static_cast<int>(
            (static_cast<unsigned int>(std::rand()) & 0x7FFFu) << 16 |
            (static_cast<unsigned int>(std::rand()) & 0xFFFFu));
    }
    std::vector<unsigned int> h_out(N), h_ref(N);

    int* d_in = nullptr;
    unsigned int* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    for (const int R : {1, 10, 100}) {
        rainbow_cpu(h_in.data(), h_ref.data(), N, R);
        std::printf("\n--- R = %d (%.2f GHash / 次) ---\n", R,
                    static_cast<double>(N) * R / 1e9);

        auto run_bench = [&](const char* name, std::function<void()> launch) {
            // 先抹成固定值：若某个 kernel 漏写区域，哨兵值会暴露（避免
            // "上一个变体写过的旧数据恰好正确"掩盖漏写 bug）
            CUDA_CHECK(cudaMemset(d_out, 0xAB, bytes));
            for (int w = 0; w < 3; ++w) launch();  // 预热
            CUDA_CHECK(cudaDeviceSynchronize());
            const float ms = time_avg_ms(launch, 20);
            launch();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
            const long long bad = count_mismatch(h_out, h_ref);
            const double ghs = static_cast<double>(N) * R / (static_cast<double>(ms) * 1e6);
            std::printf("  %-20s %9.3f ms  %9.2f GHash/s  (mismatch=%lld)\n",
                        name, ms, ghs, bad);
        };

        run_bench("v0_scalar", [&] {
            const int blocks = (N + kThreads - 1) / kThreads;
            rainbow_v0_scalar<<<blocks, kThreads>>>(d_in, d_out, N, R);
        });

        run_bench("v1_int4", [&] {
            const int blocks = (n4 + kThreads - 1) / kThreads;
            rainbow_v1_int4<<<blocks, kThreads>>>(
                reinterpret_cast<const int4*>(d_in),
                reinterpret_cast<uint4*>(d_out), n4, R);
        });

        run_bench("v2_int4_unroll", [&] {
            const int blocks = (n4 + kThreads - 1) / kThreads;
            rainbow_v2_int4_unroll<<<blocks, kThreads>>>(
                reinterpret_cast<const int4*>(d_in),
                reinterpret_cast<uint4*>(d_out), n4, R);
        });

        run_bench("v3_int4x2", [&] {
            const int blocks = ((n4 + 1) / 2 + kThreads - 1) / kThreads;
            rainbow_v3_int4x2<<<blocks, kThreads>>>(
                reinterpret_cast<const int4*>(d_in),
                reinterpret_cast<uint4*>(d_out), n4, R);
        });

        run_bench("solve(对外入口)", [&] { solve(d_in, d_out, N, R); });
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
