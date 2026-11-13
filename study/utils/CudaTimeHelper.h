#pragma once

// 计时辅助：GPU 用 CUDA Event（设备端耗时），CPU 用 std::chrono（主机端耗时）。
// 均输出毫秒。所有学习区 benchmark 统一使用，避免重复实现。

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>

namespace cuda_utils {

// GPU 计时（CUDA Event，单位 ms）。Event 记录在流上，测量的是设备端真实耗时，
// 不受主机端 launch 开销影响。
struct GpuTimer {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    GpuTimer() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }
    ~GpuTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void begin() { cudaEventRecord(start); }

    // 结束计时，返回 ms（不打印）
    float end() {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }

    // 结束计时，打印标签并返回 ms
    float end(const char* name) {
        const float ms = end();
        std::printf("  [GPU] %-32s %9.3f ms\n", name, ms);
        return ms;
    }
};

// CPU 计时（std::chrono，单位 ms）。用于测量主机端代码（如 CPU 参考实现）耗时。
struct CpuTimer {
    std::chrono::high_resolution_clock::time_point t0;

    void begin() { t0 = std::chrono::high_resolution_clock::now(); }

    // 结束计时，返回 ms（不打印）
    double end() {
        const auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // 结束计时，打印标签并返回 ms
    double end(const char* name) {
        const double ms = end();
        std::printf("  [CPU] %-32s %9.3f ms\n", name, ms);
        return ms;
    }
};

// 重复执行 launch() 若干次，返回平均每次耗时（ms）。
// elementwise 这类短 kernel 单次计时噪声大（±10%），多次取平均更稳。
// 注意：launch 必须是"排队一个 kernel"的可调用对象，例如
//   time_avg_ms([&]{ kernel<<<grid, block>>>(args); }, 50);
template <typename F>
float time_avg_ms(F&& launch, int iters = 50) {
    GpuTimer t;
    t.begin();
    for (int i = 0; i < iters; ++i) {
        launch();
    }
    return t.end() / static_cast<float>(iters);
}

}  // namespace cuda_utils
