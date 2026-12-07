#pragma once

// cuda_ops 统一入口头文件。
// 构建库时（见 ops/CMakeLists.txt）会定义 CUDA_OPS_BUILD，从而导出符号；
// 使用库的一方不定义它，自动走 __declspec(dllimport)。
#ifdef _WIN32
  #ifdef CUDA_OPS_BUILD
    #define CUDA_OPS_API __declspec(dllexport)
  #else
    #define CUDA_OPS_API __declspec(dllimport)
  #endif
#else
  #define CUDA_OPS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// 库版本字符串，例如 "0.1.0"。
CUDA_OPS_API const char* cuda_ops_version(void);

// RMSNorm（按行归一化）：对每一行 r 独立计算
//   scale[r] = 1 / sqrt(mean(x[r,:]^2) + eps)
//   y[r,c]   = x[r,c] * scale[r] * w[c]
// x、y 为 [rows, cols] 行主序，w 为 [cols]（所有行共享）。
// 返回 0 表示成功，非 0 为 cudaError_t。
CUDA_OPS_API int cuda_ops_rmsnorm(
    const float* d_x, const float* d_w, float* d_y,
    int rows, int cols, float eps, void* stream);

// GEMV（矩阵 × 向量）：y[M] = W[M×K] · x[K]，W 行主序。
// 返回 0 表示成功，非 0 为 cudaError_t。
CUDA_OPS_API int cuda_ops_gemv(
    const float* d_W, const float* d_x, float* d_y,
    int M, int K, void* stream);

// GEMV（Q8_0 量化权重）：y[M] = W[M×K] · x[K]。
// d_W 为 Q8_0 block 序列（每 block 34 字节 = 2B FP16 scale + 32×int8），
// 按行连续排布，共 M * ceil(K/32) 个 block。
// 返回 0 表示成功，非 0 为 cudaError_t。
CUDA_OPS_API int cuda_ops_gemv_q80(
    const void* d_W, const float* d_x, float* d_y,
    int M, int K, void* stream);

CUDA_OPS_API int cuda_ops_flash_attention_fwd(
    const float* d_Q, const float* d_K, const float* d_V, float* d_O,
    int batch, int heads, int seq_len, int head_dim,
    float softmax_scale, int causal,
    void* stream);

CUDA_OPS_API int cuda_ops_sgemm(
    const float* d_A, const float* d_B, float* d_C,
    int M, int N, int K,
    void* stream);

// Softmax（1D）：y[i] = exp(x[i] - m) / Σ_j exp(x[j] - m)，m = max_j x[j]。
// 小规模自动走 cooperative 单 kernel（V3），大规模走 float4 向量化（V4）。
// 返回 0 表示成功，非 0 为 cudaError_t。
CUDA_OPS_API int cuda_ops_softmax(
    const float* d_x, float* d_y, int N, void* stream);
#ifdef __cplusplus
}
#endif
