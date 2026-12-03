"""逐元素算子 ②：ReLU  y = max(0, x)

要点：
  - tl.maximum(a, b)：逐元素 max，标量 0.0 会自动广播
  - load 用 mask + other 处理越界（否则越界 lane 读到垃圾）
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def relu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.maximum(x, 0.0), mask=mask)


def relu(x: torch.Tensor, BLOCK: int = 1024) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    relu_kernel[(triton.cdiv(n, BLOCK),)](x, out, n, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    x = torch.randn(1 << 22, device="cuda")

    out = relu(x)
    torch.testing.assert_close(out, torch.relu(x))
    print("ReLU 正确")

    ms = do_bench(lambda: relu(x))
    print(f"triton relu: {ms*1e3:8.2f} us")
    ms = do_bench(lambda: torch.relu(x))
    print(f"torch  relu: {ms*1e3:8.2f} us")
