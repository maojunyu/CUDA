"""逐元素算子 ③：GELU（tanh 近似）

GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

要点：
  - 一个 kernel 里写任意算术表达式即可
  - tl.sqrt / tl.tanh 等会映射到 GPU 快速内建函数（fast math）
  - 对照 torch 的 approximate="tanh" 版本验证
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice  # 更全的数学函数（tanh/erf 等）
from triton.testing import do_bench


@triton.jit
def gelu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # sqrt(2/pi) = 0.7978845608028654
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    y = 0.5 * x * (1.0 + libdevice.tanh(inner))  # 注意：tanh 在 libdevice 里，不在 tl 顶层

    tl.store(out_ptr + offs, y, mask=mask)


def gelu(x: torch.Tensor, BLOCK: int = 1024) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    gelu_kernel[(triton.cdiv(n, BLOCK),)](x, out, n, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    x = torch.randn(1 << 22, device="cuda")

    out = gelu(x)
    ref = torch.nn.functional.gelu(x, approximate="tanh")
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)
    print("GELU(tanh 近似) 正确")

    ms = do_bench(lambda: gelu(x))
    print(f"triton gelu: {ms*1e3:8.2f} us")
    ms = do_bench(lambda: torch.nn.functional.gelu(x, approximate='tanh'))
    print(f"torch  gelu: {ms*1e3:8.2f} us")
