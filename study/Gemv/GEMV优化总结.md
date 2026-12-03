# GEMV 优化总结（LLM 解码的核心算子）

> 学习方式：一次只加一个优化，跑通、看懂数字再进入下一步。
> 当前进度：**第 1 步 V0 naive baseline**。

## 问题

对 `y[M] = W[M×K] · x[K]`（W 行主序），等价于 `Linear(x, W) = x @ W^T`。

LLM 自回归解码（单 token）里，"矩阵乘法"其实就是 **batch=1 的 GEMV**：

- 每层 7 个投影（`wq/wk/wv/wo/w_gate/w_up/w_down`）都是 GEMV；
- `lm_head` 是 `[vocab, dim]` 的 GEMV，单次最大。

## 本质：访存受限（memory-bound）

| 算子 | 瓶颈 | 优化目标 |
|------|------|----------|
| SGEMM | 计算受限 | 提高 FLOPs（tiling / Tensor Core） |
| **GEMV** | **访存受限** | **吃满显存带宽** |

GEMV 理想情况只读 W 一遍 + 写 y 一遍，共 `(M·K + M + K)·4` 字节。
判断好坏只看 **有效带宽 GB/s 与峰值占比**，不是 FLOPs。

## 第 1 步：V0 naive baseline（当前）

一个线程算一行：

```cuda
__global__ void gemv_v0(const float* W, const float* x, float* y, int M, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float* wrow = W + row * K;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += wrow[k] * x[k];
    y[row] = sum;
}
```

### 运行后要观察的两个"丑点"

1. **W 不合并访问**：同一 warp 相邻线程算相邻行，同时读 `W[row,k]` 与
   `W[row+1,k]`，地址差 K 个 float（stride=K）→ 32 次独立事务。
2. **x 被读 M 遍**：每个线程都完整读一遍 `x[0..K-1]`。

预期现象：V0 的有效带宽可能只有峰值的 10~20%。

## 路线图

| 步骤 | 版本 | 要解决什么 | 状态 |
|------|------|-----------|------|
| 1 | V0 baseline | ——（打底，看慢在哪） | ✅ 当前 |
| 2 | V1 warp-per-row | W 合并访存 + `__shfl_down_sync` 归约 | ⏳ |
| 3 | V2 float4 + 共享内存 | 16B 事务 + x 只读一次 | ⏳ |
| 4 | V3 Q8_0 反量化融合 | 权重 4B→~1B/元素 | ⏳ |

## 与 mini_llama 的对接

- `mini_llama::Linear`（`matmul_dispatch.cpp`）是 F32 GEMV；
- `mini_llama::LinearQ80`（`quant.cpp`）是 Q8_0 GEMV；
- 本目录跑通后把最优版本晋升到 `ops/src/`，再接到 `Linear`/`LinearQ80` 分发里。
