#pragma once

// benchmark 通用辅助：设备信息、随机填充、误差比较、有效带宽计算。
// 全部为 host 端小工具，供各算子的 main() 使用。

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cuda_utils {

// 打印当前设备名称与计算能力
inline void print_device_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
}

// 用 [−1, 1) 的随机数填充向量
inline void fill_random(std::vector<float>& v, unsigned seed = 42u) {
    std::srand(seed);
    for (float& x : v) {
        x = (static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f;
    }
}

// 两个向量的最大绝对误差（取较短的长度）
inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    float err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        err = std::fmax(err, std::fabs(a[i] - b[i]));
    }
    return err;
}

// 用 [−1, 1) 的随机数填充裸指针数组（用于 malloc 分配的 float*）
inline void fill_random(float* v, size_t n, unsigned seed = 42u) {
    std::srand(seed);
    for (size_t i = 0; i < n; ++i) {
        v[i] = (static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f;
    }
}

// 以 ref 为基准比对，输出最大绝对/相对误差与不匹配元素个数。
// tol 为相对误差容差；Tensor Core(TF32) 精度 ~1e-3，需传更大的 tol。
inline void compare_matrix(const float* ref, const float* test, int rows, int cols,
                           double tol = 1e-4) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int mismatches = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const int idx = i * cols + j;
            const double r = static_cast<double>(ref[idx]);
            const double diff = std::fabs(r - static_cast<double>(test[idx]));
            const double rel = diff / std::max(1.0, std::fabs(r));

            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, rel);

            if (rel > tol) {
                if (mismatches < 5) {
                    std::printf("  Mismatch at (%d, %d): CPU = %f, GPU = %f, rel = %.3e\n",
                                i, j, ref[idx], test[idx], rel);
                }
                ++mismatches;
            }
        }
    }

    std::printf("[Compare] max_abs_diff = %.6e, max_rel_diff = %.6e, mismatches = %d / %d\n",
                max_abs, max_rel, mismatches, rows * cols);
    std::printf("[Compare] %s (tolerance: rel <= %g)\n",
                mismatches == 0 ? "PASS - CPU and GPU results match."
                                : "FAIL - CPU and GPU results differ.", tol);
}

// 有效带宽（GB/s）：bytes 是本次 kernel 的总读写字节数，ms 是耗时。
// 例如向量加 add：读 a + 读 b + 写 c = 3 * n * sizeof(float) 字节。
inline double effective_bandwidth_gbps(size_t bytes, float ms) {
    return static_cast<double>(bytes) / (static_cast<double>(ms) * 1e6);
}

// 打印带宽结果，并与峰值对比（默认 896 GB/s = RTX 5070 Ti）。
// 判断 elementwise 优化的好坏就看"占峰值百分比"是否接近 85~90%。
inline void print_bandwidth(const char* name, size_t bytes, float ms,
                            double peak_gbps = 896.0) {
    const double gbps = effective_bandwidth_gbps(bytes, ms);
    std::printf("  %-28s %8.3f ms  %9.1f GB/s  (%5.1f%% of peak)\n",
                name, ms, gbps, gbps / peak_gbps * 100.0);
}

}  // namespace cuda_utils
