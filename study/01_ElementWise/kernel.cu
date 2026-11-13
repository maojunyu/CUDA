// 逐元素操作（elementwise）学习基准。
//
// 当前：V0 朴素版 —— 向量加 c = a + b，每个线程只处理一个元素。
//
// 学习要点（与 SGEMM 完全不同）：
//   elementwise 是 memory-bound，优化目标是"逼近峰值带宽"，而不是提高 FLOPS。
//   衡量标准 = 有效带宽 GB/s = 总读写字节数 / 耗时。
//
// 后续版本规划（在同一文件里往下加即可）：
//   V1 grid-stride loop：1 个线程处理多个元素，减少 block 启动开销
//   V2 float4 向量化：128-bit 访存，指令数 / 4，最容易逼近峰值带宽
//   V3 融合：add + SiLU 合成一个 kernel，省掉中间结果往全局内存的往返

#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

// ---------- V0 朴素版：1 线程 1 元素 ----------
__global__ void add_v0_naive(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// CPU 参考实现（用于正确性校验）
void add_cpu(const float* a, const float* b, float* c, int n) {
    for (int i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    print_device_info();

    // 元素个数：67M，每数组 256MB，总访存 768MB，足以测出带宽
    const int N = 1 << 26;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    // 主机端数据
    std::vector<float> ha(N), hb(N), hc(N), href(N);
    fill_random(ha, 1u);
    fill_random(hb, 2u);

    // 设备端数据
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    CUDA_CHECK(cudaMalloc(&da, bytes));
    CUDA_CHECK(cudaMalloc(&db, bytes));
    CUDA_CHECK(cudaMalloc(&dc, bytes));
    CUDA_CHECK(cudaMemcpy(da, ha.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb.data(), bytes, cudaMemcpyHostToDevice));

    // 启动配置
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;

    // 计时 + 启动
    GpuTimer t;
    t.begin();
    add_v0_naive<<<blocks, threads>>>(da, db, dc, N);
    CUDA_CHECK(cudaGetLastError());   // 先抓启动错误（如 grid 超限）
    const float ms = t.end("add_v0_naive");

    // 拷回并校验
    CUDA_CHECK(cudaMemcpy(hc.data(), dc, bytes, cudaMemcpyDeviceToHost));
    add_cpu(ha.data(), hb.data(), href.data(), N);
    const float err = max_abs_diff(hc, href);
    std::printf("max_abs_diff: %.6g\n", err);

    // 有效带宽：读 a + 读 b + 写 c = 3 * N * 4 字节
    const size_t total_bytes = 3ull * N * sizeof(float);
    print_bandwidth("add_v0_naive", total_bytes, ms);

    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dc));
    return 0;
}
