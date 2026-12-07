// cuda_ops 库冒烟测试：链接 DLL，用 CPU 参考实现校验 SGEMM 与 FlashAttention。
// 用法：构建后运行 build/<preset>/ops/tests/<config>/test_ops.exe

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cuda_ops/cuda_ops.h"

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err_));                            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

static void fill_random(std::vector<float>& v, unsigned seed) {
    std::srand(seed);
    for (float& x : v) {
        x = (static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f;
    }
}

// ---------- SGEMM ----------
static void cpu_sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                s += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = s;
        }
    }
}

static bool test_sgemm() {
    const int M = 256, N = 256, K = 256;   // 对齐 128/8，命中 V7 快速路径
    std::vector<float> hA(M * K), hB(K * N), hC(M * N), hRef(M * N);
    fill_random(hA, 1u);
    fill_random(hB, 2u);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dC), hC.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int st = cuda_ops_sgemm(dA, dB, dC, M, N, K, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cpu_sgemm(hA.data(), hB.data(), hRef.data(), M, N, K);

    float max_err = 0.0f;
    for (size_t i = 0; i < hC.size(); ++i) {
        max_err = std::fmax(max_err, std::fabs(hC[i] - hRef[i]));
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));

    const bool pass = (st == 0) && (max_err < 1e-3f);
    std::printf("SGEMM          status=%d  max_err=%.6g  -> %s\n",
                st, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// ---------- RMSNorm ----------
static void cpu_rmsnorm(const float* x, const float* w, float* y,
                        int rows, int cols, float eps) {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            ss += static_cast<double>(x[(size_t)r * cols + c]) * x[(size_t)r * cols + c];
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(ss / cols) + eps);
        for (int c = 0; c < cols; ++c) {
            y[(size_t)r * cols + c] = x[(size_t)r * cols + c] * scale * w[c];
        }
    }
}

static bool test_rmsnorm() {
    const float eps = 1e-5f;
    struct Case { int rows, cols; };
    const Case cases[] = {
        {3, 256},    // float4 向量化路径
        {2, 130},    // 标量回退路径（cols%4 != 0）
        {1, 4096},   // mini_llama hidden dim 典型规模
    };

    bool ok = true;
    for (const Case& c : cases) {
        const size_t elems = static_cast<size_t>(c.rows) * c.cols;
        std::vector<float> hx(elems), hw(c.cols), hy(elems), hRef(elems);
        fill_random(hx, 7u);
        fill_random(hw, 9u);

        float *dx = nullptr, *dw = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), hx.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dw), hw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), hy.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int st = cuda_ops_rmsnorm(dx, dw, dy, c.rows, c.cols, eps, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

        cpu_rmsnorm(hx.data(), hw.data(), hRef.data(), c.rows, c.cols, eps);

        float max_err = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            max_err = std::fmax(max_err, std::fabs(hy[i] - hRef[i]));
        }

        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dy));

        const bool pass = (st == 0) && (max_err < 1e-4f);
        ok = ok && pass;
        std::printf("RMSNorm [%d x %d] status=%d  max_err=%.6g  -> %s\n",
                    c.rows, c.cols, st, max_err, pass ? "PASS" : "FAIL");
    }
    return ok;
}

// ---------- GEMV ----------
static void cpu_gemv(const float* W, const float* x, float* y, int M, int K) {
    for (int i = 0; i < M; ++i) {
        double s = 0.0;   // double 累加作为真值，避免与 kernel float 累加顺序差异造成假阳性
        for (int k = 0; k < K; ++k) {
            s += static_cast<double>(W[static_cast<size_t>(i) * K + k]) * x[k];
        }
        y[i] = static_cast<float>(s);
    }
}

static bool test_gemv() {
    struct Case { int M, K; };
    const Case cases[] = {
        {256, 256},     // float4 路径（K%4 == 0）
        {130, 95},      // 标量回退路径（K%4 != 0）
        {4096, 4096},   // mini_llama hidden 投影规模
    };

    bool ok = true;
    for (const Case& c : cases) {
        const size_t n_w = static_cast<size_t>(c.M) * c.K;
        std::vector<float> hW(n_w), hx(c.K), hy(c.M), hRef(c.M);
        fill_random(hW, 5u);
        fill_random(hx, 7u);

        float *dW = nullptr, *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dW), hW.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), hx.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), hy.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int st = cuda_ops_gemv(dW, dx, dy, c.M, c.K, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

        cpu_gemv(hW.data(), hx.data(), hRef.data(), c.M, c.K);

        float max_err = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            max_err = std::fmax(max_err, std::fabs(hy[i] - hRef[i]));
        }

        CUDA_CHECK(cudaFree(dW));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dy));

        const bool pass = (st == 0) && (max_err < 1e-3f);
        ok = ok && pass;
        std::printf("GEMV [%d x %d] status=%d  max_err=%.6g  -> %s\n",
                    c.M, c.K, st, max_err, pass ? "PASS" : "FAIL");
    }
    return ok;
}

// ---------- GEMV Q8_0 ----------
static void quantize_q80_host(const float* W, int M, int K, std::vector<uint8_t>& out) {
    constexpr int kBlock = 32;
    constexpr int kBlockBytes = 34;
    const int nblocks = (K + kBlock - 1) / kBlock;
    out.assign(static_cast<size_t>(M) * nblocks * kBlockBytes, 0);
    for (int i = 0; i < M; ++i) {
        for (int b = 0; b < nblocks; ++b) {
            const int base = b * kBlock;
            const int len = std::min(kBlock, K - base);
            float max_abs = 0.0f;
            for (int k = base; k < base + len; ++k) {
                max_abs = std::fmax(max_abs, std::fabs(W[static_cast<size_t>(i) * K + k]));
            }
            uint8_t* blk = out.data() + (static_cast<size_t>(i) * nblocks + b) * kBlockBytes;
            if (max_abs > 0.0f) {
                const float d = max_abs / 127.0f;
                const uint16_t dbits = __half_as_ushort(__float2half_rn(d));
                std::memcpy(blk, &dbits, sizeof(dbits));
                for (int k = base; k < base + len; ++k) {
                    int q = static_cast<int>(
                        std::lround(W[static_cast<size_t>(i) * K + k] / max_abs * 127.0f));
                    q = std::max(-127, std::min(127, q));
                    blk[2 + (k - base)] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
    }
}

static bool test_gemv_q80() {
    struct Case { int M, K; };
    const Case cases[] = {
        {256, 256},     // K%32 == 0
        {130, 95},      // K%32 != 0（尾块）
        {4096, 4096},   // mini_llama hidden 投影规模
    };

    bool ok = true;
    for (const Case& c : cases) {
        const size_t n_w = static_cast<size_t>(c.M) * c.K;
        std::vector<float> hW(n_w), hx(c.K), hy(c.M), hRef(c.M);
        fill_random(hW, 5u);
        fill_random(hx, 7u);
        cpu_gemv(hW.data(), hx.data(), hRef.data(), c.M, c.K);   // 参考用 F32 原权重

        std::vector<uint8_t> qbytes;
        quantize_q80_host(hW.data(), c.M, c.K, qbytes);

        float *dWq = nullptr, *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dWq), qbytes.size()));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), hx.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), hy.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dWq, qbytes.data(), qbytes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int st = cuda_ops_gemv_q80(dWq, dx, dy, c.M, c.K, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // 参考输出的 RMS 幅度作为“信号尺度”：int8 量化误差量级与 |W||x| 成正比，
        // 而相对 |y| 的误差在 y≈0（求和抵消）处会爆炸，故用全局尺度归一化。
        double ref_sq = 0.0;
        for (size_t i = 0; i < hRef.size(); ++i) {
            ref_sq += static_cast<double>(hRef[i]) * hRef[i];
        }
        const float ref_scale = 1.0f + std::sqrt(static_cast<float>(ref_sq / hRef.size()));

        float max_err = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            max_err = std::fmax(max_err, std::fabs(hy[i] - hRef[i]));
        }

        CUDA_CHECK(cudaFree(dWq));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dy));

        // 误差来自 int8 量化，按“相对参考 RMS 尺度”校验（< 5%）。
        const bool pass = (st == 0) && (max_err / ref_scale < 5e-2f);
        ok = ok && pass;
        std::printf("GEMV_Q80 [%d x %d] status=%d  max_err=%.6g (rel %.2f%%)  -> %s\n",
                    c.M, c.K, st, max_err, 100.0f * max_err / ref_scale, pass ? "PASS" : "FAIL");
    }
    return ok;
}

// ---------- FlashAttention ----------
static constexpr int kHeadDim = 64;

static void cpu_attention(const float* Q, const float* K, const float* V, float* O,
                          int bh_count, int seq_len, float scale, bool causal) {
    const size_t head = (size_t)seq_len * kHeadDim;
    for (int bh = 0; bh < bh_count; ++bh) {
        const float* qh = Q + bh * head;
        const float* kh = K + bh * head;
        const float* vh = V + bh * head;
        float* oh = O + bh * head;
        for (int i = 0; i < seq_len; ++i) {
            const int j_end = causal ? (i + 1) : seq_len;
            double m = -INFINITY;
            for (int j = 0; j < j_end; ++j) {
                double s = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    s += (double)qh[i * kHeadDim + d] * (double)kh[j * kHeadDim + d];
                }
                s *= scale;
                m = std::max(m, s);
            }
            double l = 0.0;
            for (int j = 0; j < j_end; ++j) {
                double s = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    s += (double)qh[i * kHeadDim + d] * (double)kh[j * kHeadDim + d];
                }
                l += std::exp(s * scale - m);
            }
            for (int d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < j_end; ++j) {
                    double s = 0.0;
                    for (int dd = 0; dd < kHeadDim; ++dd) {
                        s += (double)qh[i * kHeadDim + dd] * (double)kh[j * kHeadDim + dd];
                    }
                    acc += std::exp(s * scale - m) * (double)vh[j * kHeadDim + d];
                }
                oh[i * kHeadDim + d] = (float)(acc / l);
            }
        }
    }
}

static bool test_flash_attention() {
    const int batch = 1, heads = 1, seq_len = 128;
    const int bh_count = batch * heads;
    const float scale = 1.0f / std::sqrt((float)kHeadDim);
    const size_t elems = (size_t)bh_count * seq_len * kHeadDim;

    std::vector<float> hQ(elems), hK(elems), hV(elems), hO(elems), hRef(elems);
    fill_random(hQ, 11u);
    fill_random(hK, 22u);
    fill_random(hV, 33u);

    float *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dQ), elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dK), elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dV), elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dO), elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), elems * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    for (const bool causal : {false, true}) {
        CUDA_CHECK(cudaMemset(dO, 0, elems * sizeof(float)));
        const int st = cuda_ops_flash_attention_fwd(dQ, dK, dV, dO, batch, heads,
                                                    seq_len, kHeadDim, scale, causal, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hO.data(), dO, elems * sizeof(float), cudaMemcpyDeviceToHost));

        cpu_attention(hQ.data(), hK.data(), hV.data(), hRef.data(), bh_count, seq_len,
                      scale, causal);

        float max_err = 0.0f;
        for (size_t i = 0; i < hO.size(); ++i) {
            max_err = std::fmax(max_err, std::fabs(hO[i] - hRef[i]));
        }
        const bool pass = (st == 0) && (max_err < 2e-3f);
        ok = ok && pass;
        std::printf("FlashAttention (%s) status=%d  max_err=%.6g  -> %s\n",
                    causal ? "causal    " : "non-causal", st, max_err, pass ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO));
    return ok;
}

// ---------- Softmax (1D) ----------
static void cpu_softmax(const float* x, float* y, int N) {
    float mx = -INFINITY;
    for (int i = 0; i < N; ++i) {
        mx = std::fmax(mx, x[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float e = std::exp(x[i] - mx);
        y[i] = e;
        sum += e;
    }
    for (int i = 0; i < N; ++i) {
        y[i] /= sum;
    }
}

static bool test_softmax() {
    // 前 5 个规模走 V3（cooperative 单 kernel），最后一个走 V4（float4 向量化）。
    const int Ns[] = {1, 8, 64, 1000, 100000, 1 << 22};

    bool ok = true;
    for (int N : Ns) {
        std::vector<float> hx(N), hy(N), href(N);
        fill_random(hx, 7u);
        cpu_softmax(hx.data(), href.data(), N);

        float *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), hx.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), hy.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int st = cuda_ops_softmax(dx, dy, N, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            max_err = std::fmax(max_err, std::fabs(hy[i] - href[i]));
        }

        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dy));

        const bool pass = (st == 0) && (max_err < 1e-4f);
        ok = ok && pass;
        std::printf("Softmax [N=%7d] status=%d  max_err=%.6g  -> %s\n",
                    N, st, max_err, pass ? "PASS" : "FAIL");
    }
    return ok;
}

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("cuda_ops version: %s\n\n", cuda_ops_version());

    const bool ok_sgemm = test_sgemm();
    const bool ok_gemv = test_gemv();
    const bool ok_gemv_q80 = test_gemv_q80();
    const bool ok_rmsnorm = test_rmsnorm();
    const bool ok_fa = test_flash_attention();
    const bool ok_softmax = test_softmax();

    const bool ok = ok_sgemm && ok_gemv && ok_gemv_q80 && ok_rmsnorm && ok_fa && ok_softmax;
    std::printf("\n%s\n", ok ? "cuda_ops DLL OK!" : "cuda_ops DLL FAILED!");
    return ok ? 0 : 1;
}
