// 算子优化库 —— 1D Softmax（最优版本，按规模自动分派 V3/V4）。
//
// 语义：
//   y[i] = exp(x[i] - m) / Σ_j exp(x[j] - m)，  其中 m = max_j x[j]（max trick 防溢出）
//
// 学习结论（study/Softmax，详见 报告/softmax/实验报告.md）：
//   - 小规模 N（延迟受限）→ V3：cooperative groups 单 kernel + grid.sync()，
//     input 只读一遍，实测最优 3.51×（N=100k）。
//   - 大规模 N（带宽受限）→ V4：float4 向量化在线 softmax（block=1024），
//     实测最优 1.76×（N=4M）。V3 依赖 grid.sync()，要求所有 block 同时常驻，
//     数据量超过片上容量即无法使用，故大规模回退到 V4。
//
// 分派依据：V3 所需块数 nb3 = ceil(N / 1024) 是否 ≤ 常驻上限
//（max_coop = SM 数 × (每 SM 最大线程数 / 256)）。可行 → V3，否则 → V4。
//
// 与 study 版的唯一差异：跨 block 归约的临时缓冲（block_m/block_l/全局 m/l）
// 不再每次 cudaMalloc，而是懒分配一次后缓存复用（V3 主打低延迟，避免每次调用
// 的开销抵消其收益）。缓存按需增长，线程安全（mutex 保护），但假设调用方
// 不会在并发调用期间触发扩容——对本项目单 stream 推理场景成立。

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cmath>
#include <mutex>

#include "cuda_ops/cuda_ops.h"

namespace {

constexpr int kThreads = 256;                     // V3 block 线程数
constexpr int kElemsPerThread = 4;                // V3 每线程元素数
constexpr int kTile = kThreads * kElemsPerThread; // V3 每块 tile = 1024 元素
constexpr int kV4Threads = 1024;                  // V4 block 线程数（扫参最优）
constexpr int kMergeThreads = 256;                // 跨块合并 kernel 线程数

// exp(m_old - m_new)；m_old 为 -inf 时退化为 0（避免 exp(NaN)）
__device__ __forceinline__ float online_alpha(float m_old, float m_new) {
    return (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
}

// ---------------------------------------------------------------------------
// 临时缓冲（懒分配 + 缓存复用）。
// 布局：block_m[0..n)、block_l[n..2n)、（V4 追加）全局 m、l。
// ---------------------------------------------------------------------------
std::mutex g_scratch_mutex;
float* g_scratch = nullptr;       // 单一连续 device 缓冲
size_t g_scratch_cap = 0;         // 已分配的元素个数（float）

float* ensure_scratch(size_t need) {
    std::lock_guard<std::mutex> lock(g_scratch_mutex);
    if (need <= g_scratch_cap) {
        return g_scratch;
    }
    if (g_scratch != nullptr) {
        cudaFree(g_scratch);
    }
    float* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), need * sizeof(float)) != cudaSuccess) {
        g_scratch = nullptr;
        g_scratch_cap = 0;
        return nullptr;
    }
    g_scratch = p;
    g_scratch_cap = need;
    return p;
}

// ---------------------------------------------------------------------------
// V3：cooperative groups grid.sync —— 单 kernel，input 只读一遍。
// 每个 block 处理一个 TILE（常驻 shared），块内在线归约 (m,l) 写入全局，
// grid.sync() 全局栅栏后，每个 block 冗余合并所有 block 的 (m,l) 得到全局值，
// 再直接从 shared 里的 tile 归一化写 output，不回读 input。
// 前提：所有 block 必须同时常驻 GPU（cooperative launch 会校验）。
// ---------------------------------------------------------------------------
template <unsigned int BLOCK_SIZE, unsigned int ELEMS_PER_THREAD>
__global__ void SoftmaxCoop(const float* __restrict__ input, float* __restrict__ output,
                            float* __restrict__ block_m, float* __restrict__ block_l, int N) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    constexpr int TILE = BLOCK_SIZE * ELEMS_PER_THREAD;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * TILE;

    __shared__ float tile[TILE];
    __shared__ float sm[BLOCK_SIZE], sl[BLOCK_SIZE];

    // ① 把本 block 的 tile 读进 shared，不足的补 -inf
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
        const int i = base + e * BLOCK_SIZE + tid;
        tile[e * BLOCK_SIZE + tid] = (i < N) ? input[i] : -INFINITY;
    }

    // ② 对 shared 里的 tile 做在线归约 (m, l)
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

    // 块内树归约合并 (m, l)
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
    grid.sync();

    // ④ 每个 block 冗余合并所有 block 的 (m,l) → 相同的全局 (M, L)
    float M = -INFINITY, L = 0.0f;
    for (int i = 0; i < gridDim.x; ++i) {
        const float mi = block_m[i], li = block_l[i];
        const float m_new = fmaxf(M, mi);
        L = L * online_alpha(M, m_new) + li * online_alpha(mi, m_new);
        M = m_new;
    }
    const float inv_L = 1.0f / L;

    // ⑤ 直接从 shared 里的 tile 归一化写 output（不回读 input）
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
        const int i = base + e * BLOCK_SIZE + tid;
        if (i < N) {
            output[i] = expf(tile[e * BLOCK_SIZE + tid] - M) * inv_L;
        }
    }
}

// ---------------------------------------------------------------------------
// V4：float4 向量化在线 softmax（block=1024），共 3 个 kernel。
//   GetMaxSumV4：向量化在线归约，每块写回 (m,l)
//   MergeMaxSum：单 block 把所有块的 (m,l) 合并成全局 (m,l)
//   softmax_norm_v4：向量化归一化写 output
// ---------------------------------------------------------------------------
template <unsigned int BLOCK_SIZE>
__global__ void GetMaxSumV4(const float* __restrict__ input,
                            float* __restrict__ block_m, float* __restrict__ block_l, int N) {
    const int tid = threadIdx.x;
    const int base = blockIdx.x * blockDim.x + tid;
    const int step = blockDim.x * gridDim.x;
    const int n4 = N / 4;

    __shared__ float sm[BLOCK_SIZE], sl[BLOCK_SIZE];

    const float4* in4 = reinterpret_cast<const float4*>(input);
    float m = -INFINITY, l = 0.0f;

    // ① 向量化主体：每线程一次搬 4 个连续元素，在线更新 (m,l)
    for (int i = base; i < n4; i += step) {
        const float4 v = in4[i];
        float m_new = fmaxf(m, v.x); l = l * online_alpha(m, m_new) + expf(v.x - m_new); m = m_new;
        m_new = fmaxf(m, v.y); l = l * online_alpha(m, m_new) + expf(v.y - m_new); m = m_new;
        m_new = fmaxf(m, v.z); l = l * online_alpha(m, m_new) + expf(v.z - m_new); m = m_new;
        m_new = fmaxf(m, v.w); l = l * online_alpha(m, m_new) + expf(v.w - m_new); m = m_new;
    }
    // ② 尾巴（N % 4）标量处理
    for (int i = n4 * 4 + base; i < N; i += step) {
        const float x = input[i];
        const float m_new = fmaxf(m, x);
        l = l * online_alpha(m, m_new) + expf(x - m_new);
        m = m_new;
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
}

// 单 block 把所有 block 的 (m,l) 对合并成全局 (m,l)（数据量极小，可忽略）
__global__ void MergeMaxSum(const float* __restrict__ block_m, const float* __restrict__ block_l,
                            float* __restrict__ out_m, float* __restrict__ out_l, int num_blocks) {
    __shared__ float sm[kMergeThreads], sl[kMergeThreads];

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

    for (int s = kMergeThreads / 2; s > 0; s >>= 1) {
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

}  // namespace

// ---------------------------------------------------------------------------
// 对外 C API：按规模分派 V3（小） / V4（大）。
// ---------------------------------------------------------------------------
int cuda_ops_softmax(const float* d_x, float* d_y, int N, void* stream) {
    if (N <= 0 || d_x == nullptr || d_y == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    // 常驻上限（cooperative launch 前提）
    int num_sms = 0, max_thr_sm = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    cudaDeviceGetAttribute(&max_thr_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
    const int max_coop = num_sms * (max_thr_sm / kThreads);

    const int nb3 = (N + kTile - 1) / kTile;   // V3 所需块数

    if (nb3 <= max_coop) {
        // ---- V3：cooperative 单 kernel（读一遍）----
        float* scratch = ensure_scratch(static_cast<size_t>(2) * nb3);
        if (scratch == nullptr) {
            return static_cast<int>(cudaErrorMemoryAllocation);
        }
        float* d_bm = scratch;            // [0, nb3)
        float* d_bl = scratch + nb3;      // [nb3, 2*nb3)

        void* args[] = { (void*)&d_x, (void*)&d_y, (void*)&d_bm, (void*)&d_bl, (void*)&N };
        const cudaError_t err = cudaLaunchCooperativeKernel(
            reinterpret_cast<void*>(SoftmaxCoop<kThreads, kElemsPerThread>),
            dim3(nb3), dim3(kThreads), args, 0, s);
        return static_cast<int>(err);
    }

    // ---- V4：float4 向量化（block=1024，读两遍）----
    const int n4 = N / 4;
    const int nb = (n4 + kV4Threads - 1) / kV4Threads;
    const int grid = nb > 0 ? nb : 1;

    float* scratch = ensure_scratch(static_cast<size_t>(2) * grid + 2);
    if (scratch == nullptr) {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    float* d_bm = scratch;              // [0, grid)
    float* d_bl = scratch + grid;       // [grid, 2*grid)
    float* d_m = scratch + 2 * grid;    // 全局 m
    float* d_l = scratch + 2 * grid + 1; // 全局 l

    GetMaxSumV4<kV4Threads><<<grid, kV4Threads, 0, s>>>(d_x, d_bm, d_bl, N);
    MergeMaxSum<<<1, kMergeThreads, 0, s>>>(d_bm, d_bl, d_m, d_l, grid);
    softmax_norm_v4<<<grid, kV4Threads, 0, s>>>(d_x, d_y, d_m, d_l, N);
    return static_cast<int>(cudaGetLastError());
}
