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
#include <cooperative_groups.h>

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
    if (idx < N)
    {
        local_max = fmaxf(local_max, input[idx]);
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

    if (idx < N)
    {

        float local_sum = expf(input[idx] - mx);
        shared_sum[tid] = local_sum;
        __syncthreads();

        // ② 树归约到 32 个部分和
        for (int s = BLOCK_SIZE / 2; s >= 32; s >>= 1)
        {
            if (tid < s)
            {
                shared_sum[tid] += shared_sum[tid + s];
            }
            __syncthreads();
        }

        // ③ warp 0 用 shuffle 归约 32 个部分和
        if (tid < 32)
        {
            float v = shared_sum[tid];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (tid == 0)
            {
                atomicAdd(sum_out, v);
            }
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
    if (idx < N)
    {
        output[idx] = expf(input[idx] - mx) * inv_sum;
    }
}

// ===========================================================================
// V1：在线 softmax —— 把 V0 的 GetMax + GetSum 两趟合并成一趟
// ===========================================================================
// V0 的浪费：input 被读了 3 遍（GetMax / GetSum / normalize），实际搬运约 16N 字节，
// 而理论下限是 8N（读 1 遍 + 写 1 遍）。
//
// V1 用「在线 softmax」一趟同时求出 max 和 sum：
//   m = -inf, l = 0
//   对每个 x： m_new = max(m, x);  l = l*exp(m-m_new) + exp(x-m_new);  m = m_new
// 于是 input 只读 2 遍（在线归约 + normalize），约 12N 字节。
//
// 跨块合并的难点：不同 block 的 sum 是相对各自 block 内 max 算的，不能直接相加，
// 要按 max 的变化 rescale（这正是你 flash_attention 里的 alpha）：
//   合并 (m1,l1) 与 (m2,l2) → m = max(m1,m2)
//     l = l1*exp(m1-m) + l2*exp(m2-m)
// ---------------------------------------------------------------------------

// exp(m_old - m_new)；m_old 为 -inf 时退化为 0，避免 exp(NaN)
__device__ __forceinline__ float online_alpha(float m_old, float m_new) {
    return (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
}

// 每个 block 在线归约出自己的一对 (m, l)，写到 block_m[bid] / block_l[bid]
template <unsigned int BLOCK_SIZE>
__global__ void GetMaxSum(const float* __restrict__ input,
                          float* __restrict__ block_m, float* __restrict__ block_l, int N) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int step = blockDim.x * gridDim.x;

    __shared__ float sm[BLOCK_SIZE];   // 每线程的 running max
    __shared__ float sl[BLOCK_SIZE];   // 每线程的 running sum

    if (idx < N)
    {
        float m = -INFINITY, l = 0.0f;

        const float x = input[idx];
        const float m_new = fmaxf(m, x);
        l = l * online_alpha(m, m_new) + expf(x - m_new);
        m = m_new;
        sm[tid] = m;
        sl[tid] = l;
        __syncthreads();

        // block内warp归约：两两合并 (m,l) 对（带 rescale）
        for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1)
        {
            if (tid < s)
            {
                const float m1 = sm[tid], l1 = sl[tid];
                const float m2 = sm[tid + s], l2 = sl[tid + s];
                const float m_new = fmaxf(m1, m2);
                sm[tid] = m_new;
                sl[tid] = l1 * online_alpha(m1, m_new) + l2 * online_alpha(m2, m_new);
            }
            __syncthreads();
        }

        if (tid == 0)
        {
            block_m[blockIdx.x] = sm[0];
            block_l[blockIdx.x] = sl[0];
        }
    }
    
    
}

// 单 block 把所有 block 的 (m,l) 对合并成全局 (m, l)（数据量极小，可忽略）
__global__ void MergeMaxSum(const float* __restrict__ block_m, const float* __restrict__ block_l,
                            float* __restrict__ out_m, float* __restrict__ out_l, int num_blocks) {
    __shared__ float sm[256], sl[256];

    float m = -INFINITY, l = 0.0f;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        const float mi = block_m[i], li = block_l[i];
        const float m_new = fmaxf(m, mi);
        l = l * online_alpha(m, m_new) + li * online_alpha(mi, m_new);
        m = m_new;
    }
    sm[threadIdx.x] = m;
    sl[threadIdx.x] = l;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float m1 = sm[threadIdx.x], l1 = sl[threadIdx.x];
            const float m2 = sm[threadIdx.x + s], l2 = sl[threadIdx.x + s];
            const float m_new = fmaxf(m1, m2);
            sm[threadIdx.x] = m_new;
            sl[threadIdx.x] = l1 * online_alpha(m1, m_new) + l2 * online_alpha(m2, m_new);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *out_m = sm[0];
        *out_l = sl[0];
    }
}

// V1 宿主封装：在线归约 → 跨块合并 → 归一化（复用 softmax_v0）
template <unsigned int BLOCK_SIZE>
void run_softmax_v1(const float* dx, float* dy,
                    float* d_block_m, float* d_block_l,
                    float* d_m, float* d_l, int N) {
    const int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    GetMaxSum<BLOCK_SIZE><<<num_blocks, BLOCK_SIZE>>>(dx, d_block_m, d_block_l, N);
    MergeMaxSum<<<1, 256>>>(d_block_m, d_block_l, d_m, d_l, num_blocks);
    softmax_v0<<<num_blocks, BLOCK_SIZE>>>(dx, dy, d_m, d_l, N);
}

// ===========================================================================
// V2：threadfence reduction —— 把 V1 的 MergeMaxSum 独立 kernel 消掉
// ===========================================================================
// 思路：每个 block 在线归约完，写自己的 (m,l) 后，用 __threadfence 保证写入全局可见，
// 再 atomicAdd 计数器。最后一个完成的 block 负责把所有 block 的 (m,l) 合并成全局值。
//
// 注意：这里的原子只做「计数 +1」这种简单事，复杂的 (m,l) 合并由最后 block 串行做，
// 所以不需要 64 位 CAS 去原子地合并两个 float。kernel 从 3 个降到 2 个。
// ---------------------------------------------------------------------------
template <unsigned int BLOCK_SIZE>
__global__ void SoftmaxFusedReduce(const float* __restrict__ input,
                                   float* __restrict__ block_m, float* __restrict__ block_l,
                                   float* __restrict__ out_m, float* __restrict__ out_l,
                                   unsigned int* __restrict__ count, int N) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int step = blockDim.x * gridDim.x;
    __shared__ float sm[BLOCK_SIZE], sl[BLOCK_SIZE];
    __shared__ bool is_last_block;

    // ① 每线程 grid-stride 在线归约（同 V1）
    if (idx < N)
    {
        float m = -INFINITY, l = 0.0f;

        const float x = input[idx];
        const float m_new = fmaxf(m, x);
        l = l * online_alpha(m, m_new) + expf(x - m_new);
        m = m_new;
        sm[tid] = m;
        sl[tid] = l;
        __syncthreads();

        // ② 树归约合并块内 (m,l)
        for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1)
        {
            if (tid < s)
            {
                const float m1 = sm[tid], l1 = sl[tid];
                const float m2 = sm[tid + s], l2 = sl[tid + s];
                const float m_new = fmaxf(m1, m2);
                sm[tid] = m_new;
                sl[tid] = l1 * online_alpha(m1, m_new) + l2 * online_alpha(m2, m_new);
            }
            __syncthreads();
        }

        // ③ 写本块 (m,l) → threadfence 保证全局可见 → 原子计数判断谁最后到
        if (tid == 0)
        {
            block_m[blockIdx.x] = sm[0];
            block_l[blockIdx.x] = sl[0];
            __threadfence(); // 保证上面两个写对其它 block 可见
            const unsigned int prev = atomicAdd(count, 1u);
            is_last_block = (prev == gridDim.x - 1); // 数人头：prev == 总块数-1 就是最后
        }
        __syncthreads();

        if (!is_last_block)
            return;

        // ④ 最后一个 block：合并所有 block 的 (m,l)（先串行再树归约）
        float M = -INFINITY, L = 0.0f;
        for (int i = tid; i < gridDim.x; i += BLOCK_SIZE)
        {
            const float mi = block_m[i], li = block_l[i];
            const float m_new = fmaxf(M, mi);
            L = L * online_alpha(M, m_new) + li * online_alpha(mi, m_new);
            M = m_new;
        }
        sm[tid] = M;
        sl[tid] = L;
        __syncthreads();
        for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1)
        {
            if (tid < s)
            {
                const float m1 = sm[tid], l1 = sl[tid];
                const float m2 = sm[tid + s], l2 = sl[tid + s];
                const float m_new = fmaxf(m1, m2);
                sm[tid] = m_new;
                sl[tid] = l1 * online_alpha(m1, m_new) + l2 * online_alpha(m2, m_new);
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            *out_m = sm[0];
            *out_l = sl[0];
        }
    }
    
    
}

// V2 宿主封装：融合归约（last-block 收尾）→ 归一化，共 2 个 kernel
template <unsigned int BLOCK_SIZE>
void run_softmax_v2(const float* dx, float* dy,
                    float* d_block_m, float* d_block_l,
                    float* d_m, float* d_l, unsigned int* d_count, int N) {
    const int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    SoftmaxFusedReduce<BLOCK_SIZE><<<num_blocks, BLOCK_SIZE>>>(
        dx, d_block_m, d_block_l, d_m, d_l, d_count, N);
    softmax_v0<<<num_blocks, BLOCK_SIZE>>>(dx, dy, d_m, d_l, N);
}

// ===========================================================================
// V3：cooperative groups grid.sync —— 单 kernel，input 只读一遍
// ===========================================================================
// 关键前提：softmax 的归一化依赖全局 max/sum，必须「先看到全部数据」。
// 想读一遍，就必须把数据在片上（shared）缓存住，归约完直接就地归一化、不回读。
// 这就要求「全部数据 + 所有 block 同时常驻 GPU」。数据量超过片上容量时读一遍不可能，
// 此时 V1/V2（读两遍）已经是这个问题的合理下限。
//
// 这里每个 block 处理一个 tile（BLOCK_SIZE * ELEMS_PER_THREAD 个元素），
// tile 常驻 shared；grid.sync() 做全局栅栏，替代 V2 的 threadfence + 原子计数。
// BLOCK_SIZE 为block 线程数，ELEMS_PER_THREAD 为每线程处理的元素数。
// ---------------------------------------------------------------------------
template <unsigned int BLOCK_SIZE, unsigned int ELEMS_PER_THREAD>
__global__ void SoftmaxCoop(const float* __restrict__ input, float* __restrict__ output,
                            float* __restrict__ block_m, float* __restrict__ block_l, int N) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();  //整个线程Grid的线程作为一个group

    constexpr int TILE = BLOCK_SIZE * ELEMS_PER_THREAD; // 每个 block 处理的 tile 大小
    const int tid = threadIdx.x;
    const int base = blockIdx.x * TILE;

    __shared__ float tile[TILE];                        //将每个block负责的数据读取到共享内存中
    __shared__ float sm[BLOCK_SIZE], sl[BLOCK_SIZE];    //每个block计算得出的max和sum

    // 把各个 block 的 tile 读进 shared（不再读 input），不足的补 -inf
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
        const int i = base + e * BLOCK_SIZE + tid;
        tile[e * BLOCK_SIZE + tid] = (i < N) ? input[i] : -INFINITY;
    }

    // ② 对 shared 里的 tile 做在线归约
    float m = -INFINITY, l = 0.0f;
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
        const float x = tile[e * BLOCK_SIZE + tid];
        if (x != -INFINITY) {
            const float m_new = fmaxf(m, x);
            l = l * online_alpha(m, m_new) + expf(x - m_new);
            m = m_new;
        }
    }
    sm[tid] = m; 
    sl[tid] = l;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float m1 = sm[tid], l1 = sl[tid];
            const float m2 = sm[tid + s], l2 = sl[tid + s];
            const float m_new = fmaxf(m1, m2);
            sm[tid] = m_new;
            sl[tid] = l1 * online_alpha(m1, m_new) + l2 * online_alpha(m2, m_new);
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_m[blockIdx.x] = sm[0];
        block_l[blockIdx.x] = sl[0];
    }

    // ③ 全局栅栏：等所有 block 都把 (m,l) 写进全局 
    //有一个硬性前提——所有 block 必须同时常驻在 GPU 上
    grid.sync();

    // ④ 每个 block 冗余合并所有 block 的 (m,l) → 得到相同的全局 (M, L)
    float M = -INFINITY, L = 0.0f;
    for (int i = 0; i < gridDim.x; ++i) {
        const float mi = block_m[i], li = block_l[i];
        const float m_new = fmaxf(M, mi);
        L = L * online_alpha(M, m_new) + li * online_alpha(mi, m_new);
        M = m_new;
    }
    const float inv_L = 1.0f / L;

    // ⑤ 直接从 shared 里的 tile 归一化写 output（不再读 input）
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
        const int i = base + e * BLOCK_SIZE + tid;
        if (i < N) {
            output[i] = expf(tile[e * BLOCK_SIZE + tid] - M) * inv_L;
        }
    }
}

// V3 宿主封装：cooperative launch（grid 必须全部常驻，否则返回 CooperativeLaunchTooLarge）
template <unsigned int BLOCK_SIZE, unsigned int ELEMS_PER_THREAD>
cudaError_t run_softmax_v3(const float* dx, float* dy,
                           float* d_block_m, float* d_block_l, int N) {
    constexpr int TILE = BLOCK_SIZE * ELEMS_PER_THREAD;
    const int num_blocks = (N + TILE - 1) / TILE;
    void* args[] = { (void*)&dx, (void*)&dy, (void*)&d_block_m, (void*)&d_block_l, (void*)&N };
    return cudaLaunchCooperativeKernel(
        (void*)SoftmaxCoop<BLOCK_SIZE, ELEMS_PER_THREAD>,
        dim3(num_blocks), dim3(BLOCK_SIZE), args, 0, 0);
}

// ===========================================================================
// V4：float4 向量化 —— 让手写 CUDA 追上 Triton 的自动向量化
// ===========================================================================
// Triton 自动做 float4 向量化 load/store，V1~V3 还是标量，所以被拉开差距。
// V4 在 V1（在线 softmax）基础上，把「读 input / 写 output」改成 float4：
// 每个线程一次搬 4 个 float，减少内存事务数。block 大小可调，扫 256/512/1024。
// ---------------------------------------------------------------------------

// 向量化在线归约：每线程一次处理 4 个连续 float，在线更新 (m,l)
template <unsigned int BLOCK_SIZE>
__global__ void GetMaxSumV4(const float* __restrict__ input,
                            float* __restrict__ block_m, float* __restrict__ block_l, int N) {
    const int tid = threadIdx.x;
    const int base = blockIdx.x * blockDim.x + tid;
    const int step = blockDim.x * gridDim.x;
    const int n4 = N / 4;                    // 完整 float4 的个数

    __shared__ float sm[BLOCK_SIZE], sl[BLOCK_SIZE];

    const float4* in4 = reinterpret_cast<const float4*>(input);
    float m = -INFINITY, l = 0.0f;

    // ① 向量化主体：每线程一次搬 4 个连续元素
    for (int i = base; i < n4; i += step) {
        const float4 v = in4[i];
        float m_new = fmaxf(m, v.x); l = l * online_alpha(m, m_new) + expf(v.x - m_new); m = m_new;
        m_new = fmaxf(m, v.y); l = l * online_alpha(m, m_new) + expf(v.y - m_new); m = m_new;
        m_new = fmaxf(m, v.z); l = l * online_alpha(m, m_new) + expf(v.z - m_new); m = m_new;
        m_new = fmaxf(m, v.w); l = l * online_alpha(m, m_new) + expf(v.w - m_new); m = m_new;
    }
    // ② 尾巴（N % 4 个元素）标量处理
    for (int i = n4 * 4 + base; i < N; i += step) {
        const float x = input[i];
        const float m_new = fmaxf(m, x);
        l = l * online_alpha(m, m_new) + expf(x - m_new);
        m = m_new;
    }

    sm[tid] = m; sl[tid] = l;
    __syncthreads();
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float m1 = sm[tid], l1 = sl[tid];
            const float m2 = sm[tid + s], l2 = sl[tid + s];
            const float m_new = fmaxf(m1, m2);
            sm[tid] = m_new;
            sl[tid] = l1 * online_alpha(m1, m_new) + l2 * online_alpha(m2, m_new);
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_m[blockIdx.x] = sm[0];
        block_l[blockIdx.x] = sl[0];
    }
}

// 向量化归一化：float4 读 + float4 写
__global__ void softmax_norm_v4(const float* __restrict__ input, float* __restrict__ output,
                                const float* __restrict__ max_out,
                                const float* __restrict__ sum_out, int N) {
    const int base = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = blockDim.x * gridDim.x;
    const int n4 = N / 4;
    const float mx = *max_out;
    const float inv_sum = 1.0f / *sum_out;

    const float4* in4 = reinterpret_cast<const float4*>(input);
    float4* out4 = reinterpret_cast<float4*>(output);

    // ① 向量化主体
    for (int i = base; i < n4; i += step) {
        const float4 v = in4[i];
        float4 o;
        o.x = expf(v.x - mx) * inv_sum;
        o.y = expf(v.y - mx) * inv_sum;
        o.z = expf(v.z - mx) * inv_sum;
        o.w = expf(v.w - mx) * inv_sum;
        out4[i] = o;
    }
    // ② 尾巴标量
    for (int i = n4 * 4 + base; i < N; i += step) {
        output[i] = expf(input[i] - mx) * inv_sum;
    }
}

// V4 宿主封装：向量化在线归约 → 跨块合并（复用 MergeMaxSum）→ 向量化归一化
template <unsigned int BLOCK_SIZE>
void run_softmax_v4(const float* dx, float* dy,
                    float* d_bm, float* d_bl, float* d_m, float* d_l, int N) {
    const int n4 = N / 4;
    const int nb = (n4 + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int grid = nb > 0 ? nb : 1;
    GetMaxSumV4<BLOCK_SIZE><<<grid, BLOCK_SIZE>>>(dx, d_bm, d_bl, N);
    MergeMaxSum<<<1, 256>>>(d_bm, d_bl, d_m, d_l, grid);
    softmax_norm_v4<<<grid, BLOCK_SIZE>>>(dx, dy, d_m, d_l, N);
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

            // V1：在线 softmax（一趟归约 max+sum）
            float *d_bm = nullptr, *d_bl = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bm), grid.x * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bl), grid.x * sizeof(float)));
            run_softmax_v1<kThreads>(dx, dy, d_bm, d_bl, d_max, d_sum, N);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, N * sizeof(float), cudaMemcpyDeviceToHost));
            const float err1 = max_abs_diff(hy, href);
            std::printf("  [V1 N=%6d] max_abs_diff = %.6g  %s\n",
                        N, err1, err1 < 1e-4f ? "PASS" : "FAIL");

            // V2：threadfence reduction（last-block 合并，消掉 MergeMaxSum）
            unsigned int *d_count = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_count), sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_count, 0, sizeof(unsigned int)));
            run_softmax_v2<kThreads>(dx, dy, d_bm, d_bl, d_max, d_sum, d_count, N);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, N * sizeof(float), cudaMemcpyDeviceToHost));
            const float err2 = max_abs_diff(hy, href);
            std::printf("  [V2 N=%6d] max_abs_diff = %.6g  %s\n",
                        N, err2, err2 < 1e-4f ? "PASS" : "FAIL");

            // V3：cooperative grid.sync（单 kernel，读一遍）
            CUDA_CHECK((run_softmax_v3<kThreads, 4>(dx, dy, d_bm, d_bl, N)));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, N * sizeof(float), cudaMemcpyDeviceToHost));
            const float err3 = max_abs_diff(hy, href);
            std::printf("  [V3 N=%6d] max_abs_diff = %.6g  %s\n",
                        N, err3, err3 < 1e-4f ? "PASS" : "FAIL");

            // V4：float4 向量化（block 1024）
            run_softmax_v4<1024>(dx, dy, d_bm, d_bl, d_max, d_sum, N);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, N * sizeof(float), cudaMemcpyDeviceToHost));
            const float err4 = max_abs_diff(hy, href);
            std::printf("  [V4 N=%6d] max_abs_diff = %.6g  %s\n",
                        N, err4, err4 < 1e-4f ? "PASS" : "FAIL");
            CUDA_CHECK(cudaFree(d_count));
            CUDA_CHECK(cudaFree(d_bm));
            CUDA_CHECK(cudaFree(d_bl));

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

            float *d_bm = nullptr, *d_bl = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bm), grid.x * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bl), grid.x * sizeof(float)));
            unsigned int *d_count = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_count), sizeof(unsigned int)));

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

            const float ms1 = time_avg_ms([&] {
                run_softmax_v1<kThreads>(dx, dy, d_bm, d_bl, d_max, d_sum, N);
            }, 20);
            print_bandwidth("V1 在线softmax", bytes, ms1, kPeakGbps);
            std::printf("  V1 相对 V0 加速: %.2fx\n", ms / ms1);

            const float ms2 = time_avg_ms([&] {
                CUDA_CHECK(cudaMemset(d_count, 0, sizeof(unsigned int)));
                run_softmax_v2<kThreads>(dx, dy, d_bm, d_bl, d_max, d_sum, d_count, N);
            }, 20);
            print_bandwidth("V2 threadfence", bytes, ms2, kPeakGbps);
            std::printf("  V2 相对 V0 加速: %.2fx\n", ms / ms2);

            // V3：cooperative grid.sync（单 kernel，读一遍；仅当数据能全部常驻）
            {
                constexpr int TILE3 = kThreads * 4;
                const int nb3 = (N + TILE3 - 1) / TILE3;
                int num_sms = 0, max_thr_sm = 0;
                cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
                cudaDeviceGetAttribute(&max_thr_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
                const int max_coop = num_sms * (max_thr_sm / kThreads);
                if (nb3 <= max_coop) {
                    const float ms3 = time_avg_ms([&] {
                        CUDA_CHECK((run_softmax_v3<kThreads, 4>(dx, dy, d_bm, d_bl, N)));
                    }, 20);
                    print_bandwidth("V3 coop单kernel", bytes, ms3, kPeakGbps);
                    std::printf("  V3 相对 V0 加速: %.2fx\n", ms / ms3);
                } else {
                    std::printf("  V3 跳过：N=%d 需 %d 块 > 常驻上限 %d（数据无法全上片，读一遍不可能）\n",
                                N, nb3, max_coop);
                }
            }

            // V4：float4 向量化，扫 block 大小找甜点
            {
                const float ms4_256 = time_avg_ms([&] { run_softmax_v4<256>(dx, dy, d_bm, d_bl, d_max, d_sum, N); }, 20);
                print_bandwidth("V4 float4 b=256 ", bytes, ms4_256, kPeakGbps);
                const float ms4_512 = time_avg_ms([&] { run_softmax_v4<512>(dx, dy, d_bm, d_bl, d_max, d_sum, N); }, 20);
                print_bandwidth("V4 float4 b=512 ", bytes, ms4_512, kPeakGbps);
                const float ms4_1024 = time_avg_ms([&] { run_softmax_v4<1024>(dx, dy, d_bm, d_bl, d_max, d_sum, N); }, 20);
                print_bandwidth("V4 float4 b=1024", bytes, ms4_1024, kPeakGbps);
                const float best4 = fminf(fminf(ms4_256, ms4_512), ms4_1024);
                std::printf("  V4 最优 相对 V0 加速: %.2fx\n", ms / best4);
            }

            CUDA_CHECK(cudaFree(d_count));
            CUDA_CHECK(cudaFree(d_bm));
            CUDA_CHECK(cudaFree(d_bl));

            CUDA_CHECK(cudaFree(d_max));
            CUDA_CHECK(cudaFree(d_sum));
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    return 0;
}
