// FlashAttention 前向（WMMA Tensor Core fp16）学习基准。
// 与 kernel.cu 的 CUDA-core 版本对比：QK^T 与 PV 都用 wmma::mma_sync（16x16x16 fp16）。
//
// 数据布局：[batch, head, seq_len, head_dim]，输入 fp16，输出 fp32（累加器本身就是 fp32）。
// head_dim = 64，Br = 64，Bc = 32，4 个 warp（每个 warp 负责 16 行 query）。
//
// 关键设计：
//   * K 以转置 K^T 形式存 shared（[D][Bc]），既消除 bank conflict，又正好是 WMMA matrix_b 的布局；
//   * S = Q@K^T 用 WMMA 算进 fp32 累加器，乘 scale 后存 shared 做 softmax；
//   * 在线 softmax：running max / running sum，alpha = exp(m_prev - m_new)；
//   * PV = P@V 用 WMMA，累加进 4 个 16x16 的 O 累加器；每轮先按 alpha 对累加器逐行 rescale。

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cuda_check.h"
#include "bench_utils.h"
using namespace cuda_utils;
using namespace nvcuda;

namespace {

constexpr int kHeadDim = 64;
constexpr int kBr = 64;
constexpr int kBc = 32;
constexpr int kWarpsW = 4;
constexpr int kThreadsW = kWarpsW * 32;

constexpr int kWmmaM = 16, kWmmaN = 16, kWmmaK = 16;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// 把 WMMA 累加器 fragment 的每行乘以 scale[row]。
// 依赖 m16n16k16 fp32 累加器的标准布局：lane 持有 8 个元素，
// 行 = {lane/4, lane/4+8}，每个行号对应 4 个元素（x[0..1]/x[4..5] 属 r0，x[2..3]/x[6..7] 属 r0+8）。
__device__ __forceinline__ void rescale_acc_rows(
    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float>& c,
    const float* scale, int row_base, int lane) {
    const int r0 = lane >> 2;
    const float s0 = scale[row_base + r0];
    const float s1 = scale[row_base + r0 + 8];
    c.x[0] *= s0; c.x[1] *= s0;
    c.x[2] *= s1; c.x[3] *= s1;
    c.x[4] *= s0; c.x[5] *= s0;
    c.x[6] *= s1; c.x[7] *= s1;
}

__global__ void __launch_bounds__(kThreadsW) flash_attention_fwd_wmma(
    const __half* __restrict__ Q, const __half* __restrict__ K,
    const __half* __restrict__ V, float* __restrict__ O,
    int seq_len, float softmax_scale, bool causal) {

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    const int q_start = blockIdx.x * kBr;
    const size_t head_offset = (size_t)blockIdx.y * seq_len * kHeadDim;
    Q += head_offset;
     K += head_offset;
     V += head_offset;
     O += head_offset;

    __shared__ __half Qs[kBr * kHeadDim];   // [64][64] Q
    __shared__ __half Ks[kHeadDim * kBc];   // [64][32] K^T（转置）
    __shared__ __half Vs[kBc * kHeadDim];   // [32][64] V
    __shared__ float  S[kBr * kBc];         // [64][32] 打分（fp32，softmax 用）
    __shared__ __half P[kBr * kBc];         // [64][32] softmax 后（fp16，PV 用）
    __shared__ float  m_run[kBr], l_run[kBr], alpha[kBr];

    
    for (int idx = tid; idx < kBr * kHeadDim; idx += kThreadsW) {
        const int r = idx / kHeadDim, c = idx % kHeadDim;
        const int gr = q_start + r;
        Qs[idx] = (gr < seq_len) ? Q[(size_t)gr * kHeadDim + c] : __float2half(0.0f);
    }
    if (tid < kBr) 
    { 
        m_run[tid] = -INFINITY; 
        l_run[tid] = 0.0f; 
        alpha[tid] = 0.0f; 
    }
    __syncthreads();

    // ---- O 累加器：本 warp 的 16 行 × 64 列 = 4 个 16x16 fp32 tile ----
    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> o_acc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) wmma::fill_fragment(o_acc[t], 0.0f);

    const int row_base = warp * kWmmaM;   // 本 warp 负责的 16 行
    const int kv_limit = causal ? min(seq_len, q_start + kBr) : seq_len;

    for (int k_start = 0; k_start < kv_limit; k_start += kBc) {
        // ---- 载入 K^T / V ----
        for (int idx = tid; idx < kHeadDim * kBc; idx += kThreadsW) {
            const int d = idx / kBc, j = idx % kBc;
            const int gr = k_start + j;
            Ks[idx] = (gr < seq_len) ? K[(size_t)gr * kHeadDim + d] : __float2half(0.0f);
        }
        for (int idx = tid; idx < kBc * kHeadDim; idx += kThreadsW) {
            const int j = idx / kHeadDim, d = idx % kHeadDim;
            const int gr = k_start + j;
            Vs[idx] = (gr < seq_len) ? V[(size_t)gr * kHeadDim + d] : __float2half(0.0f);
        }
        __syncthreads();

        // ---- S = Q @ K^T ----
        //Qs[kBr * kHeadDim] * Ks[kHeadDim * kBc] = S[kBr * kBc]
        //
        wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> b_frag;
        //总共KWmmaM * KWmmaN 个数，每个线程KWmmaM * KWmmaN / 32 = num_elements
        wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> s_acc;
        //S为kBr * kBc，经过tiling后，总共需要Kbr/KWmmaM * KBc/KWmmaN * KHeadDim/kWmmaK次Wmma运算
        //然后每个block含有W个warp，所以每个warp需要执行Kbr/KWmmaM * KBc/KWmmaN * KHeadDim/kWmmaK /W次Wmma运算
#pragma unroll
        for (int nt = 0; nt < kBc / kWmmaN; ++nt) {
            wmma::fill_fragment(s_acc, 0.0f);
#pragma unroll
            for (int kt = 0; kt < kHeadDim / kWmmaK; ++kt) {
                wmma::load_matrix_sync(a_frag, Qs + row_base * kHeadDim + kt * kWmmaK, kHeadDim);
                wmma::load_matrix_sync(b_frag, Ks + kt * kWmmaK * kBc + nt * kWmmaN, kBc);
                wmma::mma_sync(s_acc, a_frag, b_frag, s_acc);
            }
#pragma unroll
            //S
            for (int e = 0; e < s_acc.num_elements; ++e) s_acc.x[e] *= softmax_scale;
            wmma::store_matrix_sync(S + row_base * kBc + nt * kWmmaN, s_acc, kBc, wmma::mem_row_major);
        }
        __syncthreads();

        // ---- 在线 softmax----
        for (int i = warp; i < kBr; i += kWarpsW) {
            const int qi = q_start + i;
            const int qi_mask = (qi < seq_len) ? qi : (seq_len - 1);
            const int kj = k_start + lane;
            float v = S[i * kBc + lane];
            if (kj >= seq_len || (causal && kj > qi_mask)) v = -INFINITY;
            const float mx = warp_max(v);
            if (lane == 0) {
                const float m_prev = m_run[i];
                const float m_new = fmaxf(m_prev, mx);
                alpha[i] = (m_prev == -INFINITY) ? 0.0f : __expf(m_prev - m_new);
                m_run[i] = m_new;
            }
        }
        __syncthreads();

        for (int i = warp; i < kBr; i += kWarpsW) {
            const int qi = q_start + i;
            const int qi_mask = (qi < seq_len) ? qi : (seq_len - 1);
            const int kj = k_start + lane;
            const float m = m_run[i];
            float p = __expf(S[i * kBc + lane] - m);
            if (kj >= seq_len || (causal && kj > qi_mask)) p = 0.0f;
            P[i * kBc + lane] = __float2half(p);
            const float row_sum = warp_sum(p);
            if (lane == 0) l_run[i] = l_run[i] * alpha[i] + row_sum;
        }
        __syncthreads();

        // ---- PV = P @ V：先按 alpha 重缩放 O 累加器，再累加 P@V ----
#pragma unroll
        for (int t = 0; t < 4; ++t) rescale_acc_rows(o_acc[t], alpha, row_base, lane);

        wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> p_frag;
        wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> v_frag;
#pragma unroll
        for (int nt = 0; nt < kHeadDim / kWmmaN; ++nt) {
#pragma unroll
            for (int kt = 0; kt < kBc / kWmmaK; ++kt) {
                wmma::load_matrix_sync(p_frag, P + row_base * kBc + kt * kWmmaK, kBc);
                wmma::load_matrix_sync(v_frag, Vs + kt * kWmmaK * kHeadDim + nt * kWmmaN, kHeadDim);
                wmma::mma_sync(o_acc[nt], p_frag, v_frag, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    // ---- 写回 O（未归一化）----
#pragma unroll
    for (int nt = 0; nt < kHeadDim / kWmmaN; ++nt) {
        wmma::store_matrix_sync(O + (size_t)(q_start + row_base) * kHeadDim + nt * kWmmaN,
                                o_acc[nt], kHeadDim, wmma::mem_row_major);
    }
    __syncthreads();

    // ---- 归一化 O /= l ----
    for (int idx = tid; idx < kBr * kHeadDim; idx += kThreadsW) {
        const int i = idx / kHeadDim, d = idx % kHeadDim;
        const int gr = q_start + i;
        if (gr < seq_len) O[(size_t)gr * kHeadDim + d] /= l_run[i];
    }
}

// CPU 参考：softmax(QK^T / sqrt(D)) V，double 累加
void attention_reference(const float* Q, const float* K, const float* V, float* O,
                         int bh_count, int seq_len, float scale, bool causal) {
    const size_t head_off = (size_t)seq_len * kHeadDim;
    std::vector<double> scores(seq_len);
    for (int bh = 0; bh < bh_count; ++bh) {
        const float* qh = Q + bh * head_off;
        const float* kh = K + bh * head_off;
        const float* vh = V + bh * head_off;
        float* oh = O + bh * head_off;
        for (int i = 0; i < seq_len; ++i) {
            const int j_end = causal ? (i + 1) : seq_len;
            double m = -INFINITY;
            for (int j = 0; j < j_end; ++j) {
                double s = 0.0;
                for (int d = 0; d < kHeadDim; ++d)
                    s += (double)qh[i * kHeadDim + d] * (double)kh[j * kHeadDim + d];
                s *= scale;
                scores[j] = s;
                m = std::max(m, s);
            }
            double l = 0.0;
            for (int j = 0; j < j_end; ++j) { scores[j] = std::exp(scores[j] - m); l += scores[j]; }
            for (int d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < j_end; ++j) acc += scores[j] * (double)vh[j * kHeadDim + d];
                oh[i * kHeadDim + d] = (float)(acc / l);
            }
        }
    }
}

}  // namespace

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);

    const int batch = 2, heads = 8, seq_len = 2048;
    const int bh_count = batch * heads;
    const float scale = 1.0f / std::sqrt((float)kHeadDim);

    const size_t elems = (size_t)bh_count * seq_len * kHeadDim;
    const size_t bytes_f = elems * sizeof(float);
    const size_t bytes_h = elems * sizeof(__half);

    std::vector<float> h_qf(elems), h_kf(elems), h_vf(elems);
    fill_random(h_qf, 2024u); fill_random(h_kf, 7u); fill_random(h_vf, 13u);

    std::vector<__half> h_q(elems), h_k(elems), h_v(elems);
    std::vector<float> h_q_ref(elems), h_k_ref(elems), h_v_ref(elems);
    for (size_t i = 0; i < elems; ++i) {
        h_q[i] = __float2half(h_qf[i]);
        h_k[i] = __float2half(h_kf[i]);
        h_v[i] = __float2half(h_vf[i]);
        h_q_ref[i] = __half2float(h_q[i]);
        h_k_ref[i] = __half2float(h_k[i]);
        h_v_ref[i] = __half2float(h_v[i]);
    }

    __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, bytes_h));
    CUDA_CHECK(cudaMalloc(&d_k, bytes_h));
    CUDA_CHECK(cudaMalloc(&d_v, bytes_h));
    CUDA_CHECK(cudaMalloc(&d_o, bytes_f));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), bytes_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), bytes_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), bytes_h, cudaMemcpyHostToDevice));

    const dim3 block(kThreadsW);
    const dim3 grid((seq_len + kBr - 1) / kBr, bh_count);

    // ---- 正确性 ----
    std::vector<float> h_o(elems), h_ref(elems);
    bool ok = true;
    for (const bool causal : {false, true}) {
        CUDA_CHECK(cudaMemset(d_o, 0, bytes_f));
        flash_attention_fwd_wmma<<<grid, block>>>(d_q, d_k, d_v, d_o, seq_len, scale, causal);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_o.data(), d_o, bytes_f, cudaMemcpyDeviceToHost));
        attention_reference(h_q_ref.data(), h_k_ref.data(), h_v_ref.data(), h_ref.data(),
                            bh_count, seq_len, scale, causal);
        const float err = max_abs_diff(h_o, h_ref);
        const bool pass = err < 1e-2f;   // fp16 输入 + tensor core，容差放宽
        ok = ok && pass;
        std::printf("[wmma %s] max_abs_diff = %.6g  %s\n",
                    causal ? "causal    " : "non-causal", err, pass ? "PASS" : "FAIL");
    }

    // ---- 计时（causal） ----
    constexpr int kIters = 10;
    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    // 预热
    flash_attention_fwd_wmma<<<grid, block>>>(d_q, d_k, d_v, d_o, seq_len, scale, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < kIters; ++it)
        flash_attention_fwd_wmma<<<grid, block>>>(d_q, d_k, d_v, d_o, seq_len, scale, true);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    const double flops = 2.0 * 2.0 * bh_count * (double)seq_len * seq_len * kHeadDim * 0.5;
    std::printf("wmma kernel (causal): %.3f ms / iter (%.1f GFLOP/s)\n", ms / kIters,
                flops / (ms / kIters * 1e6));

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o));

    std::printf("%s\n", ok ? "FlashAttention WMMA OK!" : "FlashAttention WMMA FAILED!");
    return ok ? 0 : 1;
}
