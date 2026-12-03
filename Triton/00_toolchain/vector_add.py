"""第一个 Triton kernel：向量相加  C[i] = A[i] + B[i]

对照你在 CUDA 里学过的 SAXPY / ElementWise：
  - Triton 没有显式线程，只有 program（≈ 一个 block）
  - tl.arange(0, BLOCK) 生成 BLOCK 个数据 lane（≈ BLOCK 个线程的抽象）
  - Triton 自动决定 warp 划分、向量化 load（ld.global.v4）、mask 处理

关键概念（详见 notes/01_编程模型.md）：
  1. @triton.jit          把 Python 函数 JIT 编译成 GPU kernel
  2. tl.program_id(axis)  当前 program 在 grid 里的索引（≈ blockIdx）
  3. tl.arange(0, BLOCK)  0..BLOCK-1 的索引向量（≈ threadIdx 展开）
  4. BLOCK: tl.constexpr  编译期常量，不同取值编译出不同 kernel
  5. mask                 越界保护，等价于 if (idx < n)
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                       # 当前 block 编号
    offs = pid * BLOCK + tl.arange(0, BLOCK)          # 本 block 负责的全局下标
    mask = offs < n                                   # 越界保护
    x = tl.load(x_ptr + offs, mask=mask)              # 全局内存读
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)        # 写回


def add(x: torch.Tensor, y: torch.Tensor, BLOCK: int = 1024) -> torch.Tensor:
    assert x.shape == y.shape and x.is_cuda
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK),)                   # 需要多少个 program
    add_kernel[grid](x, y, out, n, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    n = 1 << 22  # 4M 个元素
    x = torch.rand(n, device="cuda")
    y = torch.rand(n, device="cuda")

    # 正确性
    out = add(x, y)
    err = (out - (x + y)).abs().max().item()
    print(f"正确性 max err = {err:.2e}")

    # 不同 BLOCK 大小的带宽对比（体会 launch 开销 vs 并行度）
    print("\n不同 BLOCK 大小的带宽：")
    for b in [128, 256, 512, 1024, 2048]:
        ms = do_bench(lambda: add(x, y, BLOCK=b))
        bytes_moved = 3 * n * 4   # 读 x、读 y、写 out 各 4 字节
        # do_bench 返回毫秒：GB/s = bytes / (ms*1e-3) / 1e9 = bytes/ms/1e6
        print(f"  BLOCK={b:5d}: {ms*1e3:8.2f} us   {bytes_moved/ms/1e6:7.1f} GB/s")

    # 对照 torch
    ms = do_bench(lambda: x + y)
    print(f"\ntorch.add  : {ms*1e3:8.2f} us")
