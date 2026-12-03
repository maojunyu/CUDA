"""逐元素算子 ①：add + 自动调参（@triton.autotune）

对照 00_toolchain/vector_add.py：
  - 这里把 BLOCK 和 num_warps 交给 autotune 自动选
  - 体会"手测 BLOCK" 变成 "声明候选 config，Triton 帮你 bench 选最优"
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=4),
        triton.Config({"BLOCK": 1024}, num_warps=8),
        triton.Config({"BLOCK": 2048}, num_warps=8),
    ],
    key=["n"],   # 按 n 分别调优并缓存
)
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    add_kernel[grid](x, y, out, n)
    return out


if __name__ == "__main__":
    n = 1 << 22
    x = torch.rand(n, device="cuda")
    y = torch.rand(n, device="cuda")

    out = add(x, y)
    err = (out - (x + y)).abs().max().item()
    print(f"正确性 max err = {err:.2e}")

    ms = do_bench(lambda: add(x, y))
    print(f"triton add (autotune): {ms*1e3:8.2f} us")
    ms = do_bench(lambda: x + y)
    print(f"torch  add           : {ms*1e3:8.2f} us")
