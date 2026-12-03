"""规约类算子：softmax  p_i = exp(x_i - max(x)) / sum(exp(x_j - max(x)))

对照你 study/Softmax 里的 CUDA 在线 softmax：
  1. 先求每行 max（数值稳定）
  2. 再求 exp 并求和
  3. 归一化

Triton 写法：一个 program 处理一行，用 tl.max / tl.sum 做块内规约，
Triton 自动生成 warp 级 shuffle + shared memory 的归约。
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)                              # 每行一个 program
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols

    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=float("-inf"))

    # 1) 数值稳定：减去行内最大值
    m = tl.max(x, axis=0)
    x = x - m

    # 2) exp 并求和
    e = tl.exp(x)
    s = tl.sum(e, axis=0)

    # 3) 归一化写回
    tl.store(out_ptr + row * n_cols + offs, e / s, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.dim() == 2 and x.is_cuda
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    BLOCK = triton.next_power_of_2(n_cols)              # arange 要求 2 的幂
    softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    x = torch.randn(4096, 4096, device="cuda")

    out = softmax(x)
    torch.testing.assert_close(out, torch.softmax(x, dim=-1), atol=1e-6, rtol=1e-6)
    print("softmax 正确")

    ms = do_bench(lambda: softmax(x))
    print(f"triton softmax: {ms*1e3:8.2f} us")
    ms = do_bench(lambda: torch.softmax(x, dim=-1))
    print(f"torch  softmax: {ms*1e3:8.2f} us")
