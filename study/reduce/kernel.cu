#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"
using namespace cuda_utils;
constexpr int threads = 1024;
// ---------- V0 naive：每线程 1 元素 + atomicAdd 全局收尾 ----------
// 针对v0分析：
// 每个线程使用原子操作，本质上相当于串行计算
__global__ void reduce_v0_naive(const float* __restrict__ in, float* __restrict__ out,
                                int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) 
        atomicAdd(out, in[i]);
}
//---------- V1----------
// 针对v1分析：
// 使用共享内存，先将block计算的数据都搬运到共享内存，
// block内的线程跨线程计算，存在warp divergent的情况，第一轮一个warp内只有16个线程干活，第二轮8个。
// 最后得到一个block内的局部和，然后再通过原子操作，累加所有的和。
__global__ void reduce_v1(const float* __restrict__ in, float* __restrict__ out, int n) {
       __shared__ float sdata[threads];
       const int tid = threadIdx.x;
       const int idx = blockIdx.x * blockDim.x + tid;

       // 1. 搬入共享内存（带边界检查，越界补 0）
       sdata[tid] = (idx < n) ? in[idx] : 0.0f;
       __syncthreads();

       // 2. 块内树归约：步长折半，sync 在 if 外
       for (int s = 1; s < blockDim.x; s *= 2) 
       {
           if (tid % (s * 2) == 0) 
                sdata[tid] += sdata[tid + s];
           __syncthreads();          // 全体线程都到这里，不是只有干活的线程
       }

       // 3. 跨块：每块只 1 次 atomicAdd（而非 V0 的 67M 次）
       if (tid == 0) 
            atomicAdd(out, sdata[0]);
}
//---------- V2----------
// 针对v2分析：
// 使用共享内存，先将block计算的数据都搬运到共享内存，
// block内的线程跨线程计算，存在warp divergent的情况，第一轮一个warp内只有16个线程干活，第二轮8个。
// 最后得到一个block内的局部和，然后再通过原子操作，累加所有的和。
__global__ void reduce_v2(const float* __restrict__ in, float* __restrict__ out, int n) {
       __shared__ float sdata[threads];
       const int tid = threadIdx.x;
       const int idx = blockIdx.x * blockDim.x + tid;

       // 1. 搬入共享内存（带边界检查，越界补 0）
       sdata[tid] = (idx < n) ? in[idx] : 0.0f;
       __syncthreads();

       // 2. 块内树归约：步长折半，sync 在 if 外
       for (int s = blockDim.x / 2; s > 0; s /= 2) 
       {
           if (tid  < s) 
                sdata[tid] += sdata[tid + s];
           __syncthreads();          // 全体线程都到这里，不是只有干活的线程
       }

       // 3. 跨块：每块只 1 次 atomicAdd（而非 V0 的 67M 次）
       if (tid == 0) 
            atomicAdd(out, sdata[0]);
}


//---------- V3 coarsening：每线程累加多个元素，解决 V2 的 idle 线程 ----------
// 针对 V2 的 idle 线程问题：
//   V2 里每个线程只负责 1 个元素，载入完成后线程在树归约里逐层闲置（第一层就闲一半），
//   而且 blocks = 65536，跨块要 65536 次 atomicAdd。
// V3 思路（coarsening）：让每个线程在"载入阶段"就用 grid-stride 循环累加coarsen多个元素——
//   - 载入阶段所有线程全程满载，idle 只发生在最后那点树归约里，占比被摊薄；
//   - block 数量骤降（65536 → 8192），跨块 atomicAdd 次数大幅减少。
__global__ void reduce_v3_coarsen(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float sdata[threads];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. 载入 + 部分累加：每线程 grid-stride 累加多个元素（全部线程都忙）
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        sum += in[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    // 2. 块内树归约（与 V2 相同的折半，但每个值已经是多个元素的累加结果）
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // 3. 跨块：每块 1 次 atomicAdd（block 数已从 65536 降到 8192）
    if (tid == 0) 
        atomicAdd(out, sdata[0]);
}


//---------- V4 unroll last warp：减少块级 __syncthreads 次数 ----------
// 针对 V3：树归约 10 层、每层一次块级 __syncthreads（要等全块 32 个 warp 到齐，很贵）。
// 观察：从 s=32 起，活跃线程只剩 warp 0 一个 warp，warp 内天然同步，
//       最后 6 层根本不需要块级栅栏。
// 做法：前 4 层（s=512,256,128,64）照旧 __syncthreads；最后 6 层展开，
//       改用 __syncwarp()（Volta+ 独立线程调度下必须显式同步，否则是 UB）。
// 效果：块级 __syncthreads 10 次 → 4 次。
__global__ void reduce_v4_unroll_warp(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float sdata[threads];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. coarsening：每线程 grid-stride 累加多个元素
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        sum += in[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    // 2. 跨 warp 的树归约：s=512,256,128,64，需要块级栅栏
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // 3. 最后 6 层都在 warp 0 内：__syncwarp() 取代块级 __syncthreads
    if (tid < 32) {
        sdata[tid] += sdata[tid + 32]; __syncwarp();
        sdata[tid] += sdata[tid + 16]; __syncwarp();
        sdata[tid] += sdata[tid + 8];  __syncwarp();
        sdata[tid] += sdata[tid + 4];  __syncwarp();
        sdata[tid] += sdata[tid + 2];  __syncwarp();
        sdata[tid] += sdata[tid + 1];
    }

    // 4. 跨块：每块 1 次 atomicAdd
    if (tid == 0) atomicAdd(out, sdata[0]);
}


//---------- V5 warp shuffle：块内归约彻底寄存器化 ----------
// 针对 V3/V4：块内归约仍要读写共享内存。V5 用 __shfl_down_sync 在 warp 内部
// 完成归约（寄存器间交换数据），共享内存只保留"32 个 warp 各写 1 个部分和"这一层。
//   - 每个 warp 32 个 lane 只需 5 轮 shuffle 得到 warp 和；
//   - 无共享内存 bank conflict，且 shuffle 自带同步（Volta+ 安全，不需要 __syncwarp）；
//   - 块内归约只剩 1 次 __syncthreads（等 32 个 warp leader 写共享内存）。
__global__ void reduce_v5_warp_shuffle(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. coarsening：每线程 grid-stride 累加多个元素
    float val = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        val += in[i];
    }

    // 2. warp 内 shuffle 归约：offset 16→8→4→2→1，5 轮后 32 个 lane 都拿到 warp 和
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }

    // 3. 跨 warp：每个 warp 的 lane 0 写一个部分和（1024 线程 = 32 个 warp）
    __shared__ float s_warp[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();

    // 4. warp 0 归约 32 个 warp 部分和
    if (wid == 0) {
        val = s_warp[lane];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, offset);
        }
        if (lane == 0) atomicAdd(out, val);
    }
}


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
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    //V0
    {
        const int blocks = (N + threads - 1) / threads;   // 65536

       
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
        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    }
    //v1
    {
        const int blocks = (N + threads - 1) / threads;   // 65536
        reduce_v1<<<blocks, threads>>>(d_in, d_out, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        float gpu_sum = 0.f;   // 计时前先把正确性结果拷走
        CUDA_CHECK(cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        // 容差放宽到 1e-3：67M 次 float atomicAdd 以不确定顺序累加，
        // 舍入误差随累加次数增长。树形归约版本误差会小得多（~1e-6）。
        const double rel =
            std::fabs(gpu_sum - cpu_sum) / std::max(1.0, std::fabs(cpu_sum));
        std::printf("[V1] GPU sum = %.6f, rel_err = %.3e  %s\n",
                    static_cast<double>(gpu_sum), rel, rel < 1e-3 ? "PASS" : "FAIL");

        const float ms = time_avg_ms([&] { reduce_v1<<<blocks, threads>>>(d_in, d_out, N); },
                                     iters);
        print_bandwidth("V1", bytes, ms);
        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    }
    //v2
    {
        const int blocks = (N + threads - 1) / threads;   // 65536
        reduce_v2<<<blocks, threads>>>(d_in, d_out, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        float gpu_sum = 0.f;   // 计时前先把正确性结果拷走
        CUDA_CHECK(cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        // 容差放宽到 1e-3：67M 次 float atomicAdd 以不确定顺序累加，
        // 舍入误差随累加次数增长。树形归约版本误差会小得多（~1e-6）。
        const double rel =
            std::fabs(gpu_sum - cpu_sum) / std::max(1.0, std::fabs(cpu_sum));
        std::printf("[V2] GPU sum = %.6f, rel_err = %.3e  %s\n",
                    static_cast<double>(gpu_sum), rel, rel < 1e-3 ? "PASS" : "FAIL");

        const float ms = time_avg_ms([&] { reduce_v2<<<blocks, threads>>>(d_in, d_out, N); },
                                     iters);
        print_bandwidth("V2", bytes, ms);
    }
    //v3
    {
        // 每线程处理约 coarsen 个元素 → block 数约为原来的 1/coarsen
        const int coarsen = 8;
        const int blocks = (N + threads * coarsen - 1) / (threads * coarsen);   // 8192

        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));  // 每个版本跑自己的校验前先清零
        reduce_v3_coarsen<<<blocks, threads>>>(d_in, d_out, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        float gpu_sum = 0.f;
        CUDA_CHECK(cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        const double rel =
            std::fabs(gpu_sum - cpu_sum) / std::max(1.0, std::fabs(cpu_sum));
        std::printf("[V3 coarsen] GPU sum = %.6f, rel_err = %.3e  %s\n",
                    static_cast<double>(gpu_sum), rel, rel < 1e-3 ? "PASS" : "FAIL");

        const float ms = time_avg_ms([&] { reduce_v3_coarsen<<<blocks, threads>>>(d_in, d_out, N); },
                                     iters);
        print_bandwidth("V3 coarsen", bytes, ms);
    }
    //v4
    {
        const int coarsen = 8;
        const int blocks = (N + threads * coarsen - 1) / (threads * coarsen);   // 8192

        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));  // 每个版本跑自己的校验前先清零
        reduce_v4_unroll_warp<<<blocks, threads>>>(d_in, d_out, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        float gpu_sum = 0.f;
        CUDA_CHECK(cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        const double rel =
            std::fabs(gpu_sum - cpu_sum) / std::max(1.0, std::fabs(cpu_sum));
        std::printf("[V4 unroll_warp] GPU sum = %.6f, rel_err = %.3e  %s\n",
                    static_cast<double>(gpu_sum), rel, rel < 1e-3 ? "PASS" : "FAIL");

        const float ms = time_avg_ms([&] { reduce_v4_unroll_warp<<<blocks, threads>>>(d_in, d_out, N); },
                                     iters);
        print_bandwidth("V4 unroll_warp", bytes, ms);
    }
    //v5
    {
        const int coarsen = 8;
        const int blocks = (N + threads * coarsen - 1) / (threads * coarsen);   // 8192

        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));  // 每个版本跑自己的校验前先清零
        reduce_v5_warp_shuffle<<<blocks, threads>>>(d_in, d_out, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        float gpu_sum = 0.f;
        CUDA_CHECK(cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        const double rel =
            std::fabs(gpu_sum - cpu_sum) / std::max(1.0, std::fabs(cpu_sum));
        std::printf("[V5 warp_shuffle] GPU sum = %.6f, rel_err = %.3e  %s\n",
                    static_cast<double>(gpu_sum), rel, rel < 1e-3 ? "PASS" : "FAIL");

        const float ms = time_avg_ms([&] { reduce_v5_warp_shuffle<<<blocks, threads>>>(d_in, d_out, N); },
                                     iters);
        print_bandwidth("V5 warp_shuffle", bytes, ms);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}


// 实验环境：WIN11 + CUDA 13.1
// 硬件配置：GPU: NVIDIA GeForce RTX 5070 Ti
// V0                              85.599 ms        3.1 GB/s(  0.3% of peak)
// V1                              1.425 ms      188.3 GB/s( 21.0% of peak)
// V2                              1.394 ms      192.6 GB/s  ( 21.5% of peak)
// V3 coarsen                      0.339 ms      792.6 GB/s  ( 88.5% of peak)