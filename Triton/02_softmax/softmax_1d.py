"""1D softmax（LeetGPU 语义）：y[i] = exp(x[i]-max) / Σ exp(x[j]-max)

和 study/Softmax 里的 CUDA 版本做**同语义**对比。CUDA 那边是 1D（一整个 N 元素数组），
所以这里也写成 1D，并镜像同样的两个算法：

  V0 naive   ：3 个 kernel（max → sum → norm），跨 program 用原子归约
  V1 在线     ：3 个 kernel（reduce(max+sum) → merge → norm），跨 program 合并要 rescale

Triton 的"float4 调优"是自动的：编译器看到连续访问就会向量化。所以对应的调优手段
是扫 BLOCK（每 program 元素数）× num_warps，让编译器拿到最佳向量化配置。

跑法： source activate.sh && python 02_softmax/softmax_1d.py
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


# ---------------------------------------------------------------- V0 naive ----
@triton.jit
def max_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)
    tl.atomic_max(out_ptr, m)


@triton.jit
def sum_kernel(x_ptr, max_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    mx = tl.load(max_ptr)
    e = tl.exp(x - mx)
    s = tl.sum(e, axis=0)
    tl.atomic_add(out_ptr, s)


@triton.jit
def norm_kernel(x_ptr, max_ptr, sum_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    mx = tl.load(max_ptr)
    inv_sum = 1.0 / tl.load(sum_ptr)
    tl.store(out_ptr + offs, tl.exp(x - mx) * inv_sum, mask=mask)


def softmax_v0(x: torch.Tensor, BLOCK: int = 1024, num_warps: int = 4) -> torch.Tensor:
    n = x.numel()
    out = torch.empty_like(x)
    mx = torch.full((1,), float("-inf"), device=x.device, dtype=torch.float32)
    s = torch.zeros((1,), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(n, BLOCK),)
    max_kernel[grid](x, mx, n, BLOCK=BLOCK, num_warps=num_warps)
    sum_kernel[grid](x, mx, s, n, BLOCK=BLOCK, num_warps=num_warps)
    norm_kernel[grid](x, mx, s, out, n, BLOCK=BLOCK, num_warps=num_warps)
    return out


# ---------------------------------------------------------------- V1 在线 ----
@triton.jit
def reduce_maxsum_kernel(x_ptr, bm_ptr, bl_ptr, n, BLOCK: tl.constexpr):
    """每个 program 归约出自己块的一对 (m, l)，l 相对块内 m 计算。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    l = tl.sum(e, axis=0)
    tl.store(bm_ptr + pid, m)
    tl.store(bl_ptr + pid, l)


@triton.jit
def merge_kernel(bm_ptr, bl_ptr, om_ptr, ol_ptr, num_blocks, MBLOCK: tl.constexpr):
    """单 program 把所有 block 的 (m,l) 在线合并成全局 (M,L)，带 rescale。"""
    M = -float("inf")
    L = 0.0
    for start in range(0, num_blocks, MBLOCK):
        offs = start + tl.arange(0, MBLOCK)
        mask = offs < num_blocks
        m = tl.load(bm_ptr + offs, mask=mask, other=-float("inf"))
        l = tl.load(bl_ptr + offs, mask=mask, other=0.0)
        M_new = tl.maximum(M, tl.max(m, axis=0))
        L = L * tl.exp(M - M_new) + tl.sum(l * tl.exp(m - M_new), axis=0)
        M = M_new
    tl.store(om_ptr, M)
    tl.store(ol_ptr, L)


def softmax_v1(x: torch.Tensor, BLOCK: int = 1024, num_warps: int = 4) -> torch.Tensor:
    n = x.numel()
    out = torch.empty_like(x)
    num_blocks = triton.cdiv(n, BLOCK)
    bm = torch.empty(num_blocks, device=x.device, dtype=torch.float32)
    bl = torch.empty(num_blocks, device=x.device, dtype=torch.float32)
    mx = torch.empty(1, device=x.device, dtype=torch.float32)
    s = torch.empty(1, device=x.device, dtype=torch.float32)

    reduce_maxsum_kernel[(num_blocks,)](x, bm, bl, n, BLOCK=BLOCK, num_warps=num_warps)
    merge_kernel[(1,)](bm, bl, mx, s, num_blocks, MBLOCK=1024)
    norm_kernel[(num_blocks,)](x, mx, s, out, n, BLOCK=BLOCK, num_warps=num_warps)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)

    # V1 调优配置：BLOCK × num_warps。每线程元素数 = BLOCK/(num_warps*32)，
    # 取 4 的倍数时 Triton 正好做满 float4 向量化。
    CONFIGS = [
        (512, 4), (1024, 4), (2048, 4), (4096, 4),
        (1024, 8), (2048, 8), (4096, 8),
        (2048, 16), (4096, 16),
    ]

    for n in [100000, 1 << 22]:
        x = torch.randn(n, device="cuda")
        ref = torch.softmax(x, dim=0)

        # 正确性（算法级，一次即可）
        out = softmax_v1(x)
        err = (out - ref).abs().max().item()
        print(f"[N={n}] V1 正确性 max_err={err:.3e} {'PASS' if err < 1e-4 else 'FAIL'}")

        # V0 基准（默认配置）
        ms0 = do_bench(lambda: softmax_v0(x))
        print(f"  V0 naive (默认)      : {ms0*1e3:8.2f} us")

        # V1 调优扫描
        print(f"  V1 调优扫描 (BLOCK, num_warps):")
        best_ms, best_cfg = float("inf"), None
        for blk, nw in CONFIGS:
            ms = do_bench(lambda: softmax_v1(x, BLOCK=blk, num_warps=nw))
            mark = ""
            if ms < best_ms:
                best_ms, best_cfg = ms, (blk, nw)
                mark = "  <-- 当前最优"
            print(f"    BLOCK={blk:5d} warps={nw:2d} : {ms*1e3:8.2f} us{mark}")
        print(f"  V1 最优: BLOCK={best_cfg[0]} warps={best_cfg[1]} = {best_ms*1e3:.2f} us")
        print(f"  torch.softmax       : {do_bench(lambda: torch.softmax(x, dim=0))*1e3:8.2f} us")
        print()
