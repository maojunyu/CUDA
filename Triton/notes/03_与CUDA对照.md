# 03 · Triton ↔ CUDA 概念对照表

学习时脑子里做映射，你会学得飞快。

## 1. 启动与索引

| CUDA | Triton |
|------|--------|
| `dim3 grid(BX, BY)` | `grid = (BX, BY)`，`k[grid](...)` |
| `dim3 block(TX, TY)` | 隐式：`tl.arange(0, BLOCK)` + `num_warps` |
| `blockIdx.x` / `blockIdx.y` | `tl.program_id(0)` / `tl.program_id(1)` |
| `gridDim.x` | `tl.num_programs(0)` |
| `threadIdx.x` | 没有直接对应；`tl.arange(0, BLOCK)` 是它的"向量化"形式 |
| `idx = blockIdx.x*blockDim.x + threadIdx.x` | `pid * BLOCK + tl.arange(0, BLOCK)` |
| `if (idx < n)` | `mask = offs < n` |

## 2. 内存

| CUDA | Triton |
|------|--------|
| `float *p = x + i; x[i]` | `tl.load(ptr + offs, mask=...)` |
| `x[i] = v` | `tl.store(ptr + offs, v, mask=...)` |
| `__shared__ float s[...]; __syncthreads()` | 无显式语法，Triton 自动管理 shared + 同步 |
| `__constant__` / `__restrict__` | 无直接对应 |
| `float4` 向量化 load | 自动 |
| `cudaMemcpy` / 传指针 | 直接传 `torch.Tensor`，Triton 拿到数据指针 |

## 3. 运算

| CUDA | Triton |
|------|--------|
| `a + b`, `a * b`, `a / b` | 同名运算，标量会广播 |
| `fmaxf(a, b)` | `tl.maximum(a, b)` |
| `fminf(a, b)` | `tl.minimum(a, b)` |
| `expf`, `tanhf`, `sqrtf` | `tl.exp`, `tl.tanh`, `tl.sqrt` |
| `__expf`（快速近似） | Triton 自动选 fast math |
| `rsqrtf` | `tl.rsqrt` |
| `a > b ? x : y`（三元） | `tl.where(cond, x, y)` |
| 类型转换 `(float)x` | `x.to(tl.float32)` / `tl.cast(x, tl.float16)` |

## 4. 规约与矩阵乘

| CUDA | Triton |
|------|--------|
| warp shuffle + shared 手动归约求和 | `tl.sum(x, axis=0)` |
| 手动找 max | `tl.max(x, axis=0)` |
| `__syncthreads` 后累加 | 自动 |
| Tensor Core mma (内联 PTX) | `tl.dot(a, b)`（自动用 tensor core） |
| 手写转置/分块 GEMM | `for k in range(...) + tl.dot` |

## 5. 编译期 vs 运行期

| CUDA | Triton |
|------|--------|
| 模板 `<int BLOCK>` / `#define` | `BLOCK: tl.constexpr` |
| `-arch=sm_120` 编译期指定 | 运行时探测 GPU 自动定 arch |
| 编译产物 `.cubin` 打包进 exe/dll | 运行时 JIT，缓存到 `~/.triton/cache` |
| `nvcc` | Triton → MLIR → LLVM → `ptxas` |

## 6. 一个例子对照

**CUDA 版（你 study/00_toolchain 里的 SAXPY 味道）**

```cuda
__global__ void add(const float* x, const float* y, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = x[idx] + y[idx];
}
// add<<<(n+255)/256, 256>>>(x, y, out, n);
```

**Triton 版**

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

add_kernel[(triton.cdiv(n, BLOCK),)](x, y, out, n, BLOCK=256)
```

CUDA 的 `blockDim.x=256` 在 Triton 里变成了 `BLOCK=256` 这个 constexpr；`threadIdx.x` 被 `tl.arange` 抽象掉；`if (idx<n)` 变成 `mask`。

## 7. 什么时候用哪个

- **写一遍、追求极致、嵌入 C++ 工程** → CUDA（你 `ops/` 里的路）。
- **快速验证算法、给 PyTorch 写自定义 op、跨厂商(AMD)** → Triton。
- 实际工业界：**两个都懂**。Triton 快速出正确版本 → 测出瓶颈 → 关键算子再用 CUDA 手调（这正是你 `study/` → `ops/` 的晋升流程，只是多了个"Triton 原型"环节）。
