#pragma once

// CUDA 错误检查宏：调用失败时打印文件、行号和错误信息并退出。
// 用法：CUDA_CHECK(cudaMalloc(&p, bytes));
//
// 所有学习区 benchmark 统一用它，避免每个算子目录各自写一份。

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err_));                            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)
