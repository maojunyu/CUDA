// FlashAttention 前向（分块 + 在线 softmax）手写 CUDA 实现，并与 CPU 参考结果比对。
// 数据布局：[batch, head, seq_len, head_dim]，行主序，float32。
// 本示例固定 head_dim = 64，查询分块 Br = 64，键分块 Bc = 32，4 个 warp。
//
// 算法要点（FlashAttention v1 思路）：
//   * 每个 block 只负责 Br 行查询，K/V 按 Bc 列分块，从头流式扫描一遍；
//   * 用 running max(m) 与 running sum(l) 做在线 softmax，避免 N x N 的注意力矩阵落显存；
//   * O 累加器保存在寄存器中，每换一个 K/V 分块先按 alpha = exp(m_old - m_new) 重缩放。

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cuda_check.h"
#include "bench_utils.h"
using namespace cuda_utils;

namespace {

constexpr int kHeadDim = 64;                          // 每个注意力头的维度 D
constexpr int kKsStride = kHeadDim + 1;               // K 分块行步长：+1 打破 32-bank 对齐，消除 S=QK^T 读 K 的 32 路 bank conflict
constexpr int kBr = 64;                               // 一个block一次搬多少个 query token 进 shared
constexpr int kBc = 32;                               // 一个block一次搬多少个 key token 进 shared
constexpr int kThreads = 128;                         // 每 block 线程数（4 个 warp）
constexpr int kWarps = kThreads / 32;
constexpr int kOElems = kBr * kHeadDim / kThreads;    // 每个线程持有的 O 元素数

// 静态共享内存约 40.9 KB，低于 48 KB 上限，无需 cudaFuncSetAttribute 申请 opt-in。
struct SharedStorage {
    float Qs[kBr * kHeadDim];   // Q 分块
    float Ks[kBc * (kHeadDim + 1)];   // K 分块（行步长 +1 消除 bank conflict）
    float Vs[kBc * kHeadDim];   // V 分块
    float S[kBr * kBc];         // 打分矩阵，后续原地复用为 P
    float m_run[kBr];           // 跨 K/V 分块的 running max
    float alpha[kBr];           // 本分块的 O 重缩放系数
    float l_run[kBr];           // 跨 K/V 分块的 running sum
};

// ===========================================================================
// V0 朴素 attention（物化完整 S 矩阵）：三个 kernel，S 全程留在显存。
//   QK^T → S[seq,seq] → softmax → P → PV → O
// 对比 FlashAttention：S 是 O(seq²) 显存，seq 一大就爆。这是被 FlashAttention 消灭的 baseline。
// ===========================================================================

// ① QK^T：每个线程算 S 的一个元素
__global__ void naive_qk(const float* __restrict__ Q, const float* __restrict__ K,
                         float* __restrict__ S, int seq_len, float scale, bool causal) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;   // 本 head 内 S 的线性下标
    const int i = idx / seq_len;                             // query 行
    const int j = idx % seq_len;                             // key 列
    if (i >= seq_len) return;
    const int bh = blockIdx.y;
    const size_t head_off = (size_t)bh * seq_len * kHeadDim;
    const size_t s_off    = (size_t)bh * seq_len * seq_len;

    float s;
    if (causal && j > i) {
        s = -INFINITY;                                       // 因果 mask
    } else {
        const float* q_row = Q + head_off + (size_t)i * kHeadDim;
        const float* k_row = K + head_off + (size_t)j * kHeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) dot += q_row[d] * k_row[d];
        s = dot * scale;
    }
    S[s_off + (size_t)i * seq_len + j] = s;
}

// ② 逐行 softmax：每个线程负责一行，就地 S → P
__global__ void naive_softmax(float* __restrict__ S, int seq_len, int total_rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;   // 全局行号 = bh*seq + i
    if (row >= total_rows) return;
    float* s_row = S + (size_t)row * seq_len;

    float m = -INFINITY;
    for (int j = 0; j < seq_len; ++j) m = fmaxf(m, s_row[j]);

    float l = 0.0f;
    for (int j = 0; j < seq_len; ++j) {
        const float p = expf(s_row[j] - m);                  // masked 位置 exp(-inf)=0
        s_row[j] = p;
        l += p;
    }
    const float inv = 1.0f / l;
    for (int j = 0; j < seq_len; ++j) s_row[j] *= inv;       // 就地归一化成 P
}

// ③ PV：每个线程算 O 的一个元素
__global__ void naive_pv(const float* __restrict__ P, const float* __restrict__ V,
                         float* __restrict__ O, int seq_len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;   // 本 head 内 O 的线性下标
    const int i = idx / kHeadDim;                            // query 行
    const int d = idx % kHeadDim;                            // 特征列
    if (i >= seq_len) return;
    const int bh = blockIdx.y;
    const size_t head_off = (size_t)bh * seq_len * kHeadDim;
    const float* p_row = P + (size_t)bh * seq_len * seq_len + (size_t)i * seq_len;
    const float* v_col = V + head_off + d;

    float acc = 0.0f;
    for (int j = 0; j < seq_len; ++j) acc += p_row[j] * v_col[j * kHeadDim];
    O[head_off + (size_t)i * kHeadDim + d] = acc;
}

// V0 宿主封装：三个 kernel 顺序执行，S 是临时缓冲
void attention_naive(const float* Q, const float* K, const float* V, float* O,
                     float* S, int bh_count, int seq_len, float scale, bool causal) {
    const int block = 256;

    dim3 grid_qk((seq_len * seq_len + block - 1) / block, bh_count);
    naive_qk<<<grid_qk, block>>>(Q, K, S, seq_len, scale, causal);

    const int total_rows = bh_count * seq_len;
    dim3 grid_sm((total_rows + block - 1) / block);
    naive_softmax<<<grid_sm, block>>>(S, seq_len, total_rows);

    dim3 grid_pv((seq_len * kHeadDim + block - 1) / block, bh_count);
    naive_pv<<<grid_pv, block>>>(S, V, O, seq_len);
}


__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

//每个block负责一个q head的Kbr行token
__global__ __launch_bounds__(kThreads) void flash_attention_fwd(
    const float* __restrict__ Q, const float* __restrict__ K,
    const float* __restrict__ V, float* __restrict__ O,
    int seq_len, float softmax_scale, bool causal) {
    
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    const int q_start = blockIdx.x * kBr;                       // 本 block 的查询起点
    const size_t head_offset = (size_t)blockIdx.y * seq_len * kHeadDim; //当前head在整个注意力中的起始位置

    Q += head_offset;
    K += head_offset;
    V += head_offset;
    O += head_offset;
    
    __shared__ float Qs[kBr * kHeadDim];   // Q 分块
    __shared__ float Ks[kBc * kKsStride];  // K 分块（行步长 +1 消除 bank conflict）
    __shared__ float Vs[kBc * kHeadDim];   // V 分块
    __shared__ float S[kBr * kBc];         // 打分矩阵，后续原地复用为 P
    __shared__ float m_run[kBr];           // 跨 K/V 分块的 running max
    __shared__ float alpha[kBr];           // 本分块的 O 重缩放系数
    __shared__ float l_run[kBr];           // 跨 K/V 分块的 running sum

    //一个block负责一个head内Kbr个token的注意力计算 共Kbr*headDim个元素
    //QHead从左至右从上至下，每个线程搬运一个元素，一个block每次搬运KThreads元素
    for (int idx = tid; idx < kBr * kHeadDim; idx += kThreads) {
        //当前搬运元素在QHead中的二维坐标
        const int r = idx / kHeadDim;
        const int c = idx % kHeadDim;
        const int gr = q_start + r;
        Qs[idx] = (gr < seq_len) ? Q[(size_t)gr * kHeadDim + c] : 0.0f;
    }
    if (tid < kBr) {
        m_run[tid] = -INFINITY;
        l_run[tid] = 0.0f;
        alpha[tid] = 0.0f;
    }
    __syncthreads();

    // ---- 寄存器中的输出累加器 ----
    float o_acc[kOElems];
#pragma unroll
    for (int k = 0; k < kOElems; ++k) {
        o_acc[k] = 0.0f;
    }

    // 因果注意力只需扫描到本查询分块的最后一行为止
    const int kv_limit = causal ? min(seq_len, q_start + kBr) : seq_len;

    for (int k_start = 0; k_start < kv_limit; k_start += kBc) {
        // ---- 载入 K/V 分块 ----
        // 
        for (int idx = tid; idx < kBc * kHeadDim; idx += kThreads) {
            const int r = idx / kHeadDim;
            const int c = idx % kHeadDim;
            const int gr = k_start + r;
            if (gr < seq_len) {
                Ks[r * kKsStride + c] = K[(size_t)gr * kHeadDim + c];
                Vs[idx] = V[(size_t)gr * kHeadDim + c];
            } else {
                Ks[r * kKsStride + c] = 0.0f;
                Vs[idx] = 0.0f;
            }
        }
        __syncthreads();

        // ---- S = Q * K^T * scale，每个线程负责 kOElems 个元素 ----
        for (int idx = tid; idx < kBr * kBc; idx += kThreads) {
            const int i = idx / kBc;
            const int j = idx % kBc;
            const int qi = q_start + i;
            const int kj = k_start + j;
            const float* q_row = Qs + i * kHeadDim;
            const float* k_row = Ks + j * kKsStride;

            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < kHeadDim; ++d) {
                s += q_row[d] * k_row[d];
            }
            s *= softmax_scale;

            // 越界与因果掩码；越界查询行按最后一行掩码，避免整行 -inf 产生 NaN
            const int qi_mask = (qi < seq_len) ? qi : (seq_len - 1);
            if (kj >= seq_len || (causal && kj > qi_mask)) {
                s = -INFINITY;
            }
            S[idx] = s;
        }
        __syncthreads();

        // ---- 行最大值 + 在线 softmax 状态更新（一个 warp 负责若干行）----
        for (int i = warp; i < kBr; i += kWarps) {
            const float mx = warp_max(S[i * kBc + lane]);
            if (lane == 0) {
                const float m_prev = m_run[i];
                const float m_new = fmaxf(m_prev, mx);
                alpha[i] = (m_prev == -INFINITY) ? 0.0f : __expf(m_prev - m_new);
                m_run[i] = m_new;
            }
        }
        __syncthreads();

        // ---- P = exp(S - m_new) 原地写回，并更新 running sum ----
        for (int i = warp; i < kBr; i += kWarps) {
            const float m = m_run[i];
            const float p = __expf(S[i * kBc + lane] - m);
            S[i * kBc + lane] = p;
            const float row_sum = warp_sum(p);
            if (lane == 0) {
                l_run[i] = l_run[i] * alpha[i] + row_sum;
            }
        }
        __syncthreads();

        // ---- O 重缩放并累加 P * V ----
#pragma unroll
        for (int k = 0; k < kOElems; ++k) {
            const int idx = tid + k * kThreads;
            const int i = idx / kHeadDim;   // 输出行
            const int x = idx % kHeadDim;   // 输出列
            const float* p_row = S + i * kBc;
            const float* v_col = Vs + x;

            float acc = o_acc[k] * alpha[i];
#pragma unroll 4
            for (int j = 0; j < kBc; ++j) {
                acc += p_row[j] * v_col[j * kHeadDim];
            }
            o_acc[k] = acc;
        }
        __syncthreads();
    }

    // ---- 写回 O = O_acc / l ----
#pragma unroll
    for (int k = 0; k < kOElems; ++k) {
        const int idx = tid + k * kThreads;
        const int i = idx / kHeadDim;
        const int x = idx % kHeadDim;
        const int gr = q_start + i;
        if (gr < seq_len) {
            O[(size_t)gr * kHeadDim + x] = o_acc[k] / l_run[i];
        }
    }
}

__global__ __launch_bounds__(kThreads) void flash_attention_fwd_fp16(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const __half* __restrict__ V, __half* __restrict__ O,
    int seq_len, float softmax_scale, bool causal) {
    
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    const int q_start = blockIdx.x * kBr;                       // 本 block 的查询起点
    const size_t head_offset = (size_t)blockIdx.y * seq_len * kHeadDim; //当前head在整个注意力中的起始位置

    Q += head_offset;
    K += head_offset;
    V += head_offset;
    O += head_offset;
    
    __shared__ float Qs[kBr * kHeadDim];   // Q 分块
    __shared__ float Ks[kBc * kKsStride];  // K 分块（行步长 +1 消除 bank conflict）
    __shared__ float Vs[kBc * kHeadDim];   // V 分块
    __shared__ float S[kBr * kBc];         // 打分矩阵，后续原地复用为 P
    __shared__ float m_run[kBr];           // 跨 K/V 分块的 running max
    __shared__ float alpha[kBr];           // 本分块的 O 重缩放系数
    __shared__ float l_run[kBr];           // 跨 K/V 分块的 running sum

    //一个block负责一个head内Kbr个token的注意力计算 共Kbr*headDim个元素
    //QHead从左至右从上至下，每个线程搬运一个元素，一个block每次搬运KThreads元素
    for (int idx = tid; idx < kBr * kHeadDim; idx += kThreads) {
        //当前搬运元素在QHead中的二维坐标
        const int r = idx / kHeadDim;
        const int c = idx % kHeadDim;
        const int gr = q_start + r;
        Qs[idx] = (gr < seq_len) ? __half2float(Q[(size_t)gr * kHeadDim + c]) : 0.0f;
    }
    if (tid < kBr) {
        m_run[tid] = -INFINITY;
        l_run[tid] = 0.0f;
        alpha[tid] = 0.0f;
    }
    __syncthreads();

    // ---- 寄存器中的输出累加器 ----
    float o_acc[kOElems];
#pragma unroll
    for (int k = 0; k < kOElems; ++k) {
        o_acc[k] = 0.0f;
    }

    // 因果注意力只需扫描到本查询分块的最后一行为止
    const int kv_limit = causal ? min(seq_len, q_start + kBr) : seq_len;

    for (int k_start = 0; k_start < kv_limit; k_start += kBc) {
        // ---- 载入 K/V 分块 ----
        // 
        for (int idx = tid; idx < kBc * kHeadDim; idx += kThreads) {
            const int r = idx / kHeadDim;
            const int c = idx % kHeadDim;
            const int gr = k_start + r;
            if (gr < seq_len) {
                Ks[r * kKsStride + c] = __half2float(K[(size_t)gr * kHeadDim + c]);
                Vs[idx] = __half2float(V[(size_t)gr * kHeadDim + c]);
            } else {
                Ks[r * kKsStride + c] = 0.0f;
                Vs[idx] = 0.0f;
            }
        }
        __syncthreads();

        // ---- S = Q * K^T * scale，每个线程负责 kOElems 个元素 ----
        for (int idx = tid; idx < kBr * kBc; idx += kThreads) {
            const int i = idx / kBc;
            const int j = idx % kBc;
            const int qi = q_start + i;
            const int kj = k_start + j;
            const float* q_row = Qs + i * kHeadDim;
            const float* k_row = Ks + j * kKsStride;

            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < kHeadDim; ++d) {
                s += q_row[d] * k_row[d];
            }
            s *= softmax_scale;

            // 越界与因果掩码；越界查询行按最后一行掩码，避免整行 -inf 产生 NaN
            const int qi_mask = (qi < seq_len) ? qi : (seq_len - 1);
            if (kj >= seq_len || (causal && kj > qi_mask)) {
                s = -INFINITY;
            }
            S[idx] = s;
        }
        __syncthreads();

        // ---- 行最大值 + 在线 softmax 状态更新（一个 warp 负责若干行）----
        for (int i = warp; i < kBr; i += kWarps) {
            const float mx = warp_max(S[i * kBc + lane]);
            if (lane == 0) {
                const float m_prev = m_run[i];
                const float m_new = fmaxf(m_prev, mx);
                alpha[i] = (m_prev == -INFINITY) ? 0.0f : __expf(m_prev - m_new);
                m_run[i] = m_new;
            }
        }
        __syncthreads();

        // ---- P = exp(S - m_new) 原地写回，并更新 running sum ----
        for (int i = warp; i < kBr; i += kWarps) {
            const float m = m_run[i];
            const float p = __expf(S[i * kBc + lane] - m);
            S[i * kBc + lane] = p;
            const float row_sum = warp_sum(p);
            if (lane == 0) {
                l_run[i] = l_run[i] * alpha[i] + row_sum;
            }
        }
        __syncthreads();

        // ---- O 重缩放并累加 P * V ----
#pragma unroll
        for (int k = 0; k < kOElems; ++k) {
            const int idx = tid + k * kThreads;
            const int i = idx / kHeadDim;   // 输出行
            const int x = idx % kHeadDim;   // 输出列
            const float* p_row = S + i * kBc;
            const float* v_col = Vs + x;

            float acc = o_acc[k] * alpha[i];
#pragma unroll 4
            for (int j = 0; j < kBc; ++j) {
                acc += p_row[j] * v_col[j * kHeadDim];
            }
            o_acc[k] = acc;
        }
        __syncthreads();
    }

    // ---- 写回 O = O_acc / l ----
#pragma unroll
    for (int k = 0; k < kOElems; ++k) {
        const int idx = tid + k * kThreads;
        const int i = idx / kHeadDim;
        const int x = idx % kHeadDim;
        const int gr = q_start + i;
        if (gr < seq_len) {
            O[(size_t)gr * kHeadDim + x] = __float2half(o_acc[k] / l_run[i]);
        }
    }
}


// CPU 参考实现：朴素的 softmax(QK^T / sqrt(D)) V，用 double 计算以减少误差
// Q Query 查询矩阵/K Key 键矩阵/V Value/Output 输出 shape都是[batch, head, seq_len, head_dim]
// bh_count batch × head 的数量 总共的头数
// seq_len 序列长度（token 数）
// scale 打分缩放系数√d_k
// causal 是否因果 mask
void attention_reference(const float* Q, const float* K, const float* V, float* O,
    int bh_count, int seq_len, float scale, bool causal) 
{
    const size_t head_offset = (size_t)seq_len * kHeadDim;  //一头数据的偏移量
    std::vector<double> scores(seq_len);
    //遍历所有的注意力头
    for (int bh = 0; bh < bh_count; ++bh) {
        const float* qh = Q + bh * head_offset;
        const float* kh = K + bh * head_offset;
        const float* vh = V + bh * head_offset;
        float* oh = O + bh * head_offset;
        //遍历Qi中的第i行
        for (int i = 0; i < seq_len; ++i) {
            const int j_end = causal ? (i + 1) : seq_len;
            double m = -INFINITY;
            for (int j = 0; j < j_end; ++j)             //当前qi与k中的第j个head相乘 
            {
                double s = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    s += static_cast<double>(qh[i * kHeadDim + d]) *
                         static_cast<double>(kh[j * kHeadDim + d]);
                }
                s *= scale;
                scores[j] = s;
                m = std::max(m, s);
            }

            double l = 0.0;
            for (int j = 0; j < j_end; ++j) {
                scores[j] = std::exp(scores[j] - m);
                l += scores[j];
            }

            for (int d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < j_end; ++j) {
                    acc += scores[j] * static_cast<double>(vh[j * kHeadDim + d]);
                }
                oh[i * kHeadDim + d] = static_cast<float>(acc / l);
            }
        }
    }
}


}
int main()
{
    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);

    const int batch = 2;
    const int heads = 8;
    const int seq_len = 2048;
    const int bh_count = batch * heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    const size_t elems = (size_t)bh_count * seq_len * kHeadDim; //总元素
    const size_t bytes_f = elems * sizeof(float);
    const size_t bytes_h = elems * sizeof(__half);

    // ---- ① 生成 float 随机数据 ----
    std::vector<float> h_qf(elems), h_kf(elems), h_vf(elems);
    fill_random(h_qf, 2024u);
    fill_random(h_kf, 7u);
    fill_random(h_vf, 13u);

    // ---- ② 转 half（fp16 kernel 的输入）----
    std::vector<__half> h_q(elems), h_k(elems), h_v(elems);
    for (size_t i = 0; i < elems; ++i) {
        h_q[i] = __float2half(h_qf[i]);
        h_k[i] = __float2half(h_kf[i]);
        h_v[i] = __float2half(h_vf[i]);
    }

    // ---- ③ 参考用"量化后"的输入（half→float），公平对比 fp16 kernel ----
    std::vector<float> h_q_ref(elems), h_k_ref(elems), h_v_ref(elems);
    for (size_t i = 0; i < elems; ++i) {
        h_q_ref[i] = __half2float(h_q[i]);
        h_k_ref[i] = __half2float(h_k[i]);
        h_v_ref[i] = __half2float(h_v[i]);
    }

    // ---- ④ 设备内存：fp32 版 + fp16 版 ----
    float *d_qf = nullptr, *d_kf = nullptr, *d_vf = nullptr, *d_of = nullptr;
    __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qf, bytes_f));
    CUDA_CHECK(cudaMalloc(&d_kf, bytes_f));
    CUDA_CHECK(cudaMalloc(&d_vf, bytes_f));
    CUDA_CHECK(cudaMalloc(&d_of, bytes_f));
    CUDA_CHECK(cudaMalloc(&d_q, bytes_h));
    CUDA_CHECK(cudaMalloc(&d_k, bytes_h));
    CUDA_CHECK(cudaMalloc(&d_v, bytes_h));
    CUDA_CHECK(cudaMalloc(&d_o, bytes_h));
    CUDA_CHECK(cudaMemcpy(d_qf, h_qf.data(), bytes_f, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kf, h_kf.data(), bytes_f, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vf, h_vf.data(), bytes_f, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), bytes_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), bytes_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), bytes_h, cudaMemcpyHostToDevice));

    const dim3 block(kThreads);
    //每个block负责一个查询head内KBr个token的注意力计算
    const dim3 grid((seq_len + kBr - 1) / kBr, bh_count);

    // ---- ⑤ 正确性验证 ----
    std::vector<float> h_o(elems), h_ref(elems);
    std::vector<__half> h_o_half(elems);
    bool ok = true;
    for (const bool causal : {false, true})
    {
        // fp32 版（对比原始 float 输入）
        CUDA_CHECK(cudaMemset(d_of, 0, bytes_f));
        flash_attention_fwd<<<grid, block>>>(d_qf, d_kf, d_vf, d_of, seq_len, scale, causal);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_o.data(), d_of, bytes_f, cudaMemcpyDeviceToHost));
        attention_reference(h_qf.data(), h_kf.data(), h_vf.data(), h_ref.data(),
                            bh_count, seq_len, scale, causal);
        const float err_f = max_abs_diff(h_o, h_ref);
        const bool pass_f = err_f < 2e-3f;
        ok = ok && pass_f;
        std::printf("[fp32 %s] max_abs_diff = %.6g  %s\n",
                    causal ? "causal    " : "non-causal", err_f, pass_f ? "PASS" : "FAIL");

        // fp16 版（对比量化后的输入，容差放宽）
        CUDA_CHECK(cudaMemset(d_o, 0, bytes_h));
        flash_attention_fwd_fp16<<<grid, block>>>(d_q, d_k, d_v, d_o, seq_len, scale, causal);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_o_half.data(), d_o, bytes_h, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < elems; ++i) h_o[i] = __half2float(h_o_half[i]);
        attention_reference(h_q_ref.data(), h_k_ref.data(), h_v_ref.data(), h_ref.data(),
                            bh_count, seq_len, scale, causal);
        const float err_h = max_abs_diff(h_o, h_ref);
        const bool pass_h = err_h < 1e-2f;   // fp16 容差放宽
        ok = ok && pass_h;
        std::printf("[fp16 %s] max_abs_diff = %.6g  %s\n",
                    causal ? "causal    " : "non-causal", err_h, pass_h ? "PASS" : "FAIL");
    }

    // ---- ⑥ 计时（因果模式）----
    constexpr int kIters = 1;
    cudaEvent_t ev_start{}, ev_stop{};
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // fp32
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int it = 0; it < kIters; ++it)
        flash_attention_fwd<<<grid, block>>>(d_qf, d_kf, d_vf, d_of, seq_len, scale, true);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_f = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f, ev_start, ev_stop));
    const double flops = 2.0 * 2.0 * bh_count * (double)seq_len * seq_len * kHeadDim * 0.5;
    std::printf("fp32 kernel (causal): %.3f ms / iter (%.1f GFLOP/s)\n", ms_f / kIters,
                flops / (ms_f / kIters * 1e6));

    // fp16
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int it = 0; it < kIters; ++it)
        flash_attention_fwd_fp16<<<grid, block>>>(d_q, d_k, d_v, d_o, seq_len, scale, true);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_h = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_h, ev_start, ev_stop));
    std::printf("fp16 kernel (causal): %.3f ms / iter\n", ms_h / kIters);
    std::printf("fp16 相对 fp32 加速: %.2fx\n", ms_f / ms_h);

    // ---- ⑦ 释放 ----
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_qf));
    CUDA_CHECK(cudaFree(d_kf));
    CUDA_CHECK(cudaFree(d_vf));
    CUDA_CHECK(cudaFree(d_of));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o));

    std::printf("%s\n", ok ? "FlashAttention CUDA OK!" : "FlashAttention CUDA FAILED!");
    return ok ? 0 : 1;
}
