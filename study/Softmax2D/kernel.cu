// ===========================================================================
// 2D Softmax（逐行 softmax）学习基准 · V0：naive baseline
// ===========================================================================
//
// 题目：对二维数组 x[rows, cols]（行主序）逐行做 softmax：
//   y[r,c] = exp(x[r,c] - m_r) / Σ_j exp(x[r,j] - m_r)
//   其中 m_r = max_j x[r,j]（"max trick" 防 exp 溢出）
//   签名：void solve(const float* input, float* output, int rows, int cols)
//
// 这是 attention 里 softmax 的真实形态：打分矩阵 S[rows, cols] 的每一行做一次
// 1D softmax（rows = query 数，cols = key 长度）。study/Softmax 里的 1D 版是它的
// 单行特例（rows=1）。
//
// 与 1D 版最本质的区别：**并行粒度从"多 block 归约一行"变成"一个 block 归约一行"**。
//   - 1D 版：一行很大，要多个 block 合作 → 必须跨块归约（atomic / threadfence /
//     grid.sync 那一整套复杂机制，且 grid.sync 受"所有 block 必须常驻"限制）。
//   - 2D 版：每行独立，让一个 block 负责一行 → 行内归约纯靠 shuffle + 共享内存，
//     **完全不需要跨块同步**，rows 可以任意大。
//
// V0 结构：单 block/行，行内"两遍归约(max + sum) + 逐元素归一化"，行读 3 遍：
//   ① 归约 max：先求本行最大值（max trick，必须先做）
//   ② 归约 sum：求 exp(x - max) 之和
//   ③ 逐元素归一化：y = exp(x - max) / sum
//
// 后续路线（待实现）：V1 在线 softmax（一趟 (m,l)，行读 2 遍）、V2 float4 向量化、
// V3 单 warp/行（窄行 attention 场景）。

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

constexpr int kThreads = 256;         // 每 block 线程数（单块一行）
constexpr double kPeakGbps = 896.0;   // RTX 5070 Ti 显存带宽参考值

//针对CPU实现，每次遍历一行的数据，获取最大值和和，然后再对一行内的数据进行softmax,每一行的计算相互独立
//因此V0的实现，先让一个block负责一行的softmax
template <unsigned int BLOCKSIZE>
__global__ void softmax2d_v0(const float* __restrict__ in, float* __restrict__ out,int rows, int cols) {
    int thx = threadIdx.x;
    int idx = blockIdx.x;        //IN所在的行号
    const float* baseIn = in + idx * cols;
    float* baseOut = out + idx * cols;
    __shared__ float MD[BLOCKSIZE];
    __shared__ float SD[BLOCKSIZE];
    if (idx < rows)
    {
        float max = -INFINITY;
        for (int i = thx; i < cols; i += BLOCKSIZE)
        {
            max = fmax(max,baseIn[i]);
        }
        MD[thx] = max;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s /= 2)
        {
            if (thx < s)
            {
                MD[thx] = fmax(MD[thx], MD[thx + s]); // ① 写回 shared
            }
            __syncthreads();
        }
        max = MD[0];

        float sum = 0.0f;
        for (int i = thx; i < cols; i += BLOCKSIZE)
        {
            sum += exp(baseIn[i] - max);
        }
        SD[thx] = sum;
         __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s /= 2)
        {
            if (thx < s)
            {
                SD[thx] += SD[thx + s];
            }
            __syncthreads();

        }

        sum = SD[0];

        float scale = 1.0f / sum;
        for (int i = thx; i < cols; i += BLOCKSIZE)
        {
            baseOut[i] = exp(baseIn[i] - max) * scale;
        }


    }
    

}

// exp(m_old - m_new)；m_old 为 -inf 时退化为 0，避免 exp(NaN)（合并空 partial 时）
__device__ __forceinline__ float online_alpha(float m_old, float m_new) {
    return (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
}

//针对V0实现，每个block内的线程，先求最大值，读取in一次，求sum,读取in一次，后面计算又要读取in一次，因此一共读取in 3次
//因此V1的实现，使用online-softmax的设计思路
template <unsigned int BLOCKSIZE>
__global__ void softmax2d_v1(const float* __restrict__ in, float* __restrict__ out,int rows, int cols) {
    int thx = threadIdx.x;
    int idx = blockIdx.x;        //IN所在的行号
    const float* baseIn = in + idx * cols;
    float* baseOut = out + idx * cols;
    __shared__ float MD[BLOCKSIZE];
    __shared__ float SD[BLOCKSIZE];
    if (idx < rows)
    {
        float max = -INFINITY , sum = 0.0f;
        for (int i = thx; i < cols; i += BLOCKSIZE)
        {
            float maxNew = fmaxf(max, baseIn[i]);
            sum = sum * online_alpha(max, maxNew) + expf(baseIn[i] - maxNew);
            max = maxNew;
        }
        MD[thx] = max;
        SD[thx] = sum;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s /= 2)
        {
            if (thx < s)
            {
                float m1 = MD[thx], s1 = SD[thx];
                float m2 = MD[thx + s], s2 = SD[thx + s];
                float m = fmaxf(m1, m2);
                SD[thx] = s1 * online_alpha(m1, m) + s2 * online_alpha(m2, m);
                MD[thx] = m;
            }
            __syncthreads();
        }
        max = MD[0];
        sum = SD[0];
        float scale = 1.0f / sum;
        for (int i = thx; i < cols; i += BLOCKSIZE)
        {
            baseOut[i] = exp(baseIn[i] - max) * scale;
        }
    }
}

// V2：float4 向量化在线 softmax（单 block/行）。
template <unsigned int BLOCKSIZE>
__global__ void softmax2d_v2(const float* __restrict__ in, float* __restrict__ out, int cols) {
    const int row = blockIdx.x;
    const float* x = in  + static_cast<size_t>(row) * cols;
    float* y       = out + static_cast<size_t>(row) * cols;
    const int tid = threadIdx.x;
    const int n4 = cols / 4;                     // 每行完整 float4 的个数

    __shared__ float MD[BLOCKSIZE];
    __shared__ float SD[BLOCKSIZE];

    const float4* in4 = reinterpret_cast<const float4*>(x);
    float m = -INFINITY, l = 0.0f;

    // ① 向量化主体：一次搬 4 个连续元素，在线更新 (m,l)
    for (int i = tid; i < n4; i += BLOCKSIZE) {
        const float4 v = in4[i];
        float m_new = fmaxf(m, v.x); l = l * online_alpha(m, m_new) + expf(v.x - m_new); m = m_new;
        m_new = fmaxf(m, v.y); l = l * online_alpha(m, m_new) + expf(v.y - m_new); m = m_new;
        m_new = fmaxf(m, v.z); l = l * online_alpha(m, m_new) + expf(v.z - m_new); m = m_new;
        m_new = fmaxf(m, v.w); l = l * online_alpha(m, m_new) + expf(v.w - m_new); m = m_new;
    }
    // ② 尾巴（cols % 4）标量处理（cols%4==0 时不执行）
    for (int i = n4 * 4 + tid; i < cols; i += BLOCKSIZE) {
        const float xv = x[i];
        const float m_new = fmaxf(m, xv);
        l = l * online_alpha(m, m_new) + expf(xv - m_new);
        m = m_new;
    }

    MD[tid] = m;
    SD[tid] = l;
    __syncthreads();

    // ③ 块内树归约合并 (m,l)
    for (int s = BLOCKSIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float m1 = MD[tid], l1 = SD[tid];
            const float m2 = MD[tid + s], l2 = SD[tid + s];
            const float m_new = fmaxf(m1, m2);
            SD[tid] = l1 * online_alpha(m1, m_new) + l2 * online_alpha(m2, m_new);
            MD[tid] = m_new;
        }
        __syncthreads();
    }
    const float mm = MD[0];
    const float inv = 1.0f / SD[0];

    // ④ 向量化归一化：float4 读 + float4 写
    float4* out4 = reinterpret_cast<float4*>(y);
    for (int i = tid; i < n4; i += BLOCKSIZE) {
        const float4 v = in4[i];
        float4 o;
        o.x = expf(v.x - mm) * inv;
        o.y = expf(v.y - mm) * inv;
        o.z = expf(v.z - mm) * inv;
        o.w = expf(v.w - mm) * inv;
        out4[i] = o;
    }
    // ⑤ 尾巴标量写回
    for (int i = n4 * 4 + tid; i < cols; i += BLOCKSIZE) {
        y[i] = expf(x[i] - mm) * inv;
    }
}

// ---------------------------------------------------------------------------
// CPU 参考实现（double 累加，作为"真值"）
// ---------------------------------------------------------------------------
void cpu_softmax2d(const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        float* yr = y + static_cast<size_t>(r) * cols;

        double m = -INFINITY;
        for (int c = 0; c < cols; ++c) {
            m = std::fmax(m, static_cast<double>(xr[c]));
        }
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum += std::exp(static_cast<double>(xr[c]) - m);
        }
        for (int c = 0; c < cols; ++c) {
            yr[c] = static_cast<float>(std::exp(static_cast<double>(xr[c]) - m) / sum);
        }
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

    struct Shape { int rows, cols; };

    // ========================= 正确性验证 =========================
    std::printf("\n========== 正确性验证 ==========\n");
    {
        const Shape shapes[] = {
            {1, 1000},      // 单行（退化为 1D softmax）
            {8, 8},         // 极小
            {1000, 128},    // 窄行：多 query × 短 key
            {130, 95},      // 非 4 对齐 cols
            {1024, 4096},   // 宽行
            {4096, 64},     // attention decode：超多行 × 极窄
        };

        for (const Shape& s : shapes) {
            const size_t n = static_cast<size_t>(s.rows) * s.cols;
            std::vector<float> hx(n), hy(n), href(n);
            fill_random(hx, 7u);
            cpu_softmax2d(hx.data(), href.data(), s.rows, s.cols);

            float *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));

            const dim3 block(kThreads);
            const dim3 grid(s.rows);

            softmax2d_v0<kThreads><<<grid, block>>>(dx, dy, s.rows,s.cols);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));

            const float err = max_abs_diff(hy, href);
            std::printf("  [V0 rows=%5d cols=%5d] max_abs_diff = %.6g  %s\n",
                        s.rows, s.cols, err, err < 1e-4f ? "PASS" : "FAIL");

            softmax2d_v1<kThreads><<<grid, block>>>(dx, dy, s.rows, s.cols);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
            const float err1 = max_abs_diff(hy, href);
            std::printf("  [V1 rows=%5d cols=%5d] max_abs_diff = %.6g  %s\n",
                        s.rows, s.cols, err1, err1 < 1e-4f ? "PASS" : "FAIL");

            if (s.cols % 4 == 0) {
                softmax2d_v2<kThreads><<<grid, block>>>(dx, dy, s.cols);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
                const float err2 = max_abs_diff(hy, href);
                std::printf("  [V2 rows=%5d cols=%5d] max_abs_diff = %.6g  %s\n",
                            s.rows, s.cols, err2, err2 < 1e-4f ? "PASS" : "FAIL");
            } else {
                std::printf("  [V2 rows=%5d cols=%5d] 跳过（cols %% 4 != 0，float4 无法对齐）\n",
                            s.rows, s.cols);
            }

            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    // ========================= 性能基准 =========================
    // 有效带宽按"理想搬运量 = 读 1 遍 + 写 1 遍"计算（与 1D softmax 口径一致）。
    // V0 实际读 3 遍（max / sum / 归一化各读一次）+ 写 1 遍，故显示带宽只有实际的一半左右。
    std::printf("\n========== 性能基准 ==========\n");
    {
        const Shape shapes[] = {
            {4096, 64},     // 窄行（attention decode 形态）
            {1024, 4096},   // 宽行
            {15369,4096},
            {1, 1 << 20},   // 单行超大（退化为 1D，暴露"单块一行"只占 1 个 SM 的局限）
        };

        for (const Shape& s : shapes) {
            const size_t n = static_cast<size_t>(s.rows) * s.cols;
            const size_t bytes = 2ull * n * sizeof(float);

            std::vector<float> hx(n);
            fill_random(hx, 11u);

            float *dx = nullptr, *dy = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));

            const dim3 block(kThreads);
            const dim3 grid(s.rows);

            const float ms0 = time_avg_ms([&] {
                softmax2d_v0<kThreads><<<grid, block>>>(dx, dy, s.rows, s.cols);
            }, 20);

            std::printf("\n[rows=%d cols=%d]\n", s.rows, s.cols);
            print_bandwidth("V0 naive(读3遍)", bytes, ms0, kPeakGbps);

            const float ms1 = time_avg_ms([&] {
                softmax2d_v1<kThreads><<<grid, block>>>(dx, dy, s.rows, s.cols);
            }, 20);
            print_bandwidth("V1 online(读2遍)", bytes, ms1, kPeakGbps);
            std::printf("  V1 相对 V0 加速: %.2fx\n", ms0 / ms1);

            if (s.cols % 4 == 0) {
                const float ms2 = time_avg_ms([&] {
                    softmax2d_v2<kThreads><<<grid, block>>>(dx, dy, s.cols);
                }, 20);
                print_bandwidth("V2 float4(读2遍)", bytes, ms2, kPeakGbps);
                std::printf("  V2 相对 V0 加速: %.2fx\n", ms0 / ms2);
            }

            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    return 0;
}
