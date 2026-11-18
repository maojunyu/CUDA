#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

// ---------- V0 naive：每线程 1 元素 + atomicAdd 全局收尾 ----------
// 正常的 out += in[i],需要三步1.从内存中取in[i]放入寄存器 2.寄存器上执行加法 3.结果写回内存
// 如果不加保护，在多线程的情况下，上面的执行顺序可能会被打乱最终导致结果不对
// 因此使用atomicAdd原子操作，来约束上面的步骤不能被打乱。
// 导致的问题：线程都在顺序执行。
__global__ void reduce_v0_naive(const float* __restrict__ in, float* __restrict__ out,
                                int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) 
        atomicAdd(out, in[i]);
}
//---------- V1 naive：每线程 1 元素 + atomicAdd 全局收尾 ----------


// CPU 参考：double 串行累加，作为"真值"。
double reduce_cpu(const std::vector<float>& h) {
    double s = 0.0;
    for (float x : h) s += static_cast<double>(x);
    return s;
}

int main() {
    print_device_info();

    // 67M 元素 = 256 MB，kernel 一次跑约 0.3 ms，适合多次计时取平均
    const int N = 1 << 26;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h(N);
    fill_random(h, 7u);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice));

    const double cpu_sum = reduce_cpu(h);
    std::printf("[Ref ] CPU double sum = %.6f\n", cpu_sum);

    const int iters = 50;

    // ---- V0：atomic 收尾。注意计时循环不重置 out，结果跨迭代累加，
    //      因此校验值在计时前先拷出；计时循环只关心访存模式。----
    {
        constexpr int threads = 1024;
        const int blocks = (N + threads - 1) / threads;   // 65536

        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
        reduce_v0_naive<<<blocks, threads>>>(d_in, d_out, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        float v0_sum = 0.f;   // 计时前先把正确性结果拷走
        CUDA_CHECK(cudaMemcpy(&v0_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        // 容差放宽到 1e-3：67M 次 float atomicAdd 以不确定顺序累加，
        // 舍入误差随累加次数增长。树形归约版本误差会小得多（~1e-6）。
        const double rel =
            std::fabs(v0_sum - cpu_sum) / std::max(1.0, std::fabs(cpu_sum));
        std::printf("[V0 naive+atomicAdd] GPU sum = %.6f, rel_err = %.3e  %s\n",
                    static_cast<double>(v0_sum), rel, rel < 1e-3 ? "PASS" : "FAIL");

        const float ms = time_avg_ms([&] { reduce_v0_naive<<<blocks, threads>>>(d_in, d_out, N); },
                                     iters);
        print_bandwidth("V0 naive+atomicAdd", bytes, ms);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
