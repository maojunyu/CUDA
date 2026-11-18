// 逐元素操作（elementwise）学习基准。
#include "cuda_check.h"
#include "CudaTimeHelper.h"
#include "bench_utils.h"

using namespace cuda_utils;

// ---------- V0 朴素版：1 线程 1 元素 ----------
//分析：每个线程从A中读取1个float从B中读取1个float 执行一次加法操作 计算访存比 1/8
__global__ void add_v0_naive(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
//---------- V1 float4：1 线程 4 元素 ----------
__global__ void add_V1(float* __restrict__ a,
                             float* __restrict__ b,
                             float* __restrict__ c, int n)
                             {
           const int idx = blockIdx.x * blockDim.x + threadIdx.x;
           if (idx < (n / 4) )
           {
                float4 tmpA = *reinterpret_cast<float4*>(a + idx * 4);
                float4 tmpB = *reinterpret_cast<float4*>(b + idx * 4);
                float4 tmpC;
                tmpC.x = tmpA.x + tmpB.x;
                tmpC.y = tmpA.y + tmpB.y;
                tmpC.z = tmpA.z + tmpB.z;
                tmpC.w = tmpA.w + tmpB.w;
                float4* ptrC = reinterpret_cast<float4*>(c + idx * 4);
                *ptrC = tmpC;
           }
           
}

 __global__ void add_v2(float4* __restrict__ a,
                                float4* __restrict__ b,
                                float4* __restrict__ c, int n4) {
       int i = blockIdx.x * blockDim.x + threadIdx.x;
       const int stride = gridDim.x * blockDim.x;

       // 主循环：一次搬 4 个 float4（16 个 float），4 条 load 先全部发出
       for (; i + 3 * stride < n4 / 4; i += 4 * stride) {
           float4 a0 = a[i],               a1 = a[i + stride],
                  a2 = a[i + 2 * stride],  a3 = a[i + 3 * stride];
           float4 b0 = b[i],               b1 = b[i + stride],
                  b2 = b[i + 2 * stride],  b3 = b[i + 3 * stride];

           c[i]            = make_float4(a0.x+b0.x, a0.y+b0.y, a0.z+b0.z, a0.w+b0.w);
           c[i + stride]   = make_float4(a1.x+b1.x, a1.y+b1.y, a1.z+b1.z, a1.w+b1.w);
           c[i + 2*stride] = make_float4(a2.x+b2.x, a2.y+b2.y, a2.z+b2.z, a2.w+b2.w);
           c[i + 3*stride] = make_float4(a3.x+b3.x, a3.y+b3.y, a3.z+b3.z, a3.w+b3.w);
       }
       // 尾巴：剩下的不足 4 个的，退回单 float4
       for (; i < n4 / 4; i += stride) {
           float4 a0 = a[i], b0 = b[i];
           c[i] = make_float4(a0.x+b0.x, a0.y+b0.y, a0.z+b0.z, a0.w+b0.w);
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

    GpuTimer t;
    //V0
    {
         const int threads = 256;
    const int blocks = (N + threads - 1) / threads;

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
    }
   
    //v1
    {
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    t.begin();
    add_V1<<<blocks, threads>>>(da, db, dc, N);
    CUDA_CHECK(cudaGetLastError());   // 先抓启动错误（如 grid 超限）
    const float ms = t.end("add_v1");

    // 拷回并校验
    CUDA_CHECK(cudaMemcpy(hc.data(), dc, bytes, cudaMemcpyDeviceToHost));
    add_cpu(ha.data(), hb.data(), href.data(), N);
    const float err = max_abs_diff(hc, href);
    std::printf("max_abs_diff: %.6g\n", err);

    // 有效带宽：读 a + 读 b + 写 c = 3 * N * 4 字节
    const size_t total_bytes = 3ull * N * sizeof(float);
    print_bandwidth("add_v1", total_bytes, ms);
    }

 //v2
    {
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    t.begin();
    add_v2<<<blocks, threads>>>((float4*)da, (float4*)db, (float4*)dc, N);
    CUDA_CHECK(cudaGetLastError());   // 先抓启动错误（如 grid 超限）
    const float ms = t.end("add_v1");

    // 拷回并校验
    CUDA_CHECK(cudaMemcpy(hc.data(), dc, bytes, cudaMemcpyDeviceToHost));
    add_cpu(ha.data(), hb.data(), href.data(), N);
    const float err = max_abs_diff(hc, href);
    std::printf("max_abs_diff: %.6g\n", err);

    // 有效带宽：读 a + 读 b + 写 c = 3 * N * 4 字节
    const size_t total_bytes = 3ull * N * sizeof(float);
    print_bandwidth("add_v2", total_bytes, ms);
    }

    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dc));
    return 0;
}
