"""环境冒烟测试：验证 torch + triton + GPU(sm_120) 是否就绪。

跑法： source activate.sh && python 00_toolchain/check_env.py
通过标准：打印 ✅ 环境就绪。
"""
import torch
import triton
import triton.language as tl

print("=== 环境检查 ===")
print("torch   :", torch.__version__)
print("triton  :", triton.__version__)
print("CUDA 可用:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("❌ 检测不到 CUDA GPU，请在 WSL2 里运行（Triton 不支持 Windows 原生）")

print("GPU     :", torch.cuda.get_device_name(0))
cap = torch.cuda.get_device_capability(0)
print("计算能力 :", f"sm_{cap[0]}{cap[1]}")
props = torch.cuda.get_device_properties(0)
print("显存     : %.1f GB" % (props.total_memory / 1e9))

# Triton 实际编译目标（应看到 arch=120，即 Blackwell sm_120）
from triton.runtime import driver
print("Triton 编译目标:", driver.active.get_current_target())

print("\n=== 冒烟测试：vector add ===")


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


n = 1 << 20
x = torch.rand(n, device="cuda")
y = torch.rand(n, device="cuda")
out = torch.empty_like(x)

grid = (triton.cdiv(n, 1024),)
add_kernel[grid](x, y, out, n, BLOCK=1024)
torch.cuda.synchronize()

err = (out - (x + y)).abs().max().item()
print(f"max error = {err:.2e}")

if err < 1e-6:
    print("✅ 环境就绪，Triton kernel 编译 & 运行正常")
else:
    raise SystemExit("❌ vector add 结果错误")
