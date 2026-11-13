// 最小可运行示例：SAXPY（y = a*x + y），用于验证 CUDA 工具链是否配置成功。
// 同时作为 utils 辅助函数（CUDA_CHECK、print_device_info）的最简使用示范。

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "cuda_check.h"
#include "bench_utils.h"
using namespace cuda_utils;

__global__ void saxpy_kernel(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    print_device_info();

    const int n = 1 << 20;               // 1M 个元素
    const size_t bytes = n * sizeof(float);

    float* hx = static_cast<float*>(malloc(bytes));
    float* hy = static_cast<float*>(malloc(bytes));
    for (int i = 0; i < n; ++i) {
        hx[i] = 1.0f;
        hy[i] = 2.0f;
    }

    float *dx = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, bytes));
    CUDA_CHECK(cudaMalloc(&dy, bytes));
    CUDA_CHECK(cudaMemcpy(dx, hx, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy, bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    saxpy_kernel<<<blocks, threads>>>(n, 3.0f, dx, dy);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(hy, dy, bytes, cudaMemcpyDeviceToHost));

    // 校验：y = 3*1 + 2 = 5
    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        max_err = fmaxf(max_err, fabsf(hy[i] - 5.0f));
    }
    printf("SAXPY max error: %f\n", max_err);
    if (max_err < 1e-4f) {
        printf("CUDA toolchain OK!\n");
    }

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    free(hx);
    free(hy);
    return 0;
}
