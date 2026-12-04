"""观察 Triton 编译链：Python 源码 → TTIR → PTX

用法： source activate.sh && python 00_toolchain/dump_artifacts.py
用途：直观看到 Triton 怎么把你的 Python kernel 变成 GPU 代码。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


n = 1024
BLOCK = 1024
x = torch.rand(n, device="cuda")
y = torch.rand(n, device="cuda")
out = torch.empty_like(x)

compiled = add_kernel.warmup(x, y, out, n, BLOCK=BLOCK, grid=(1,))

md = getattr(compiled, "metadata", None)
if md is not None:
    print("kernel 元数据:", md)
print()
print("=" * 70)
print("[1] TTIR —— 最接近你 Python 源码的中间表示")
print("=" * 70)
print(compiled.asm["ttir"])

print("=" * 70)
print("[2] PTX —— 最终交给 GPU 的汇编（主函数入口附近）")
print("=" * 70)
ptx = compiled.asm["ptx"]
idx = ptx.find("add_kernel")
print(ptx[idx:idx + 1800] if idx >= 0 else ptx[:1800])
