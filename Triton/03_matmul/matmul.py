"""GEMM：C = A @ B，展示 naive → tiled(tl.dot tensor core) 两个版本。

对照你 study/sgemm 的 V0→V9：
  - naive 版：一个 program 算一个输出元素，循环 K，用 tl.sum（无 tensor core）
  - tiled 版：一个 program 算一个 (BM x BN) 块，循环 K 块，用 tl.dot（tensor core）
    Triton 自动完成：分 tile 进 shared、向量化、bank conflict 规避、软件流水线

性能对照：torch.matmul（cuBLAS）。Tiled 版通常能到 cuBLAS 的 80%+。
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


# ---------------------------------------------------------------- naive ----
@triton.jit
def matmul_naive_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)                    # 输出行
    pid_n = tl.program_id(1)                    # 输出列
    offs_k = tl.arange(0, BLOCK_K)

    acc = 0.0
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + pid_m * stride_am + (k + offs_k) * stride_ak,
                    mask=k + offs_k < K, other=0.0)
        b = tl.load(b_ptr + (k + offs_k) * stride_bk + pid_n * stride_bn,
                    mask=k + offs_k < K, other=0.0)
        acc += tl.sum(a * b, axis=0)            # 逐元素乘再求和（无 tensor core）

    tl.store(c_ptr + pid_m * stride_cm + pid_n * stride_cn, acc)


def matmul_naive(a, b):
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (M, N)
    matmul_naive_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_K=128,
    )
    return c


# ---------------------------------------------------------------- tiled ----
@triton.jit
def matmul_tiled_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # group swizzle：让相邻 program 复用同一块 A，提升 L2 命中率
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        mask_a = (offs_m[:, None] < M) & (k * BLOCK_K + offs_k[None, :] < K)
        mask_b = (k * BLOCK_K + offs_k[:, None] < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)   # 自动进 shared memory
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)
        acc += tl.dot(a, b)                           # tensor core
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask_c)


def matmul_tiled(a, b):
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, 128) * triton.cdiv(N, 128),)
    matmul_tiled_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8,
    )
    return c


if __name__ == "__main__":
    torch.manual_seed(0)
    M, N, K = 4096, 4096, 4096

    # ---- 正确性：fp32 naive 版 ----
    a32 = torch.randn(M, K, device="cuda")
    b32 = torch.randn(K, N, device="cuda")
    c_naive = matmul_naive(a32, b32)
    torch.testing.assert_close(c_naive, a32 @ b32, atol=1e-2, rtol=1e-2)
    print(f"naive fp32 正确 (M=N=K={K})")

    # ---- fp16 tiled 版（tensor core 需要 fp16/bf16 才能发挥）----
    a16 = a32.half()
    b16 = b32.half()
    c_tiled = matmul_tiled(a16, b16)
    ref16 = a16 @ b16
    torch.testing.assert_close(c_tiled, ref16, atol=1e-1, rtol=1e-1)
    print("tiled fp16 正确")

    # ---- 性能对照 ----
    print("\n性能对照：")
    ms = do_bench(lambda: matmul_naive(a32, b32))
    print(f"  naive fp32          : {ms*1e3:10.2f} us   {2*M*N*K/ms/1e9:7.2f} TFLOPS")
    ms = do_bench(lambda: matmul_tiled(a16, b16))
    print(f"  tiled  fp16(tl.dot) : {ms*1e3:10.2f} us   {2*M*N*K/ms/1e9:7.2f} TFLOPS")
    ms = do_bench(lambda: a16 @ b16)
    print(f"  torch  fp16(cuBLAS) : {ms*1e3:10.2f} us   {2*M*N*K/ms/1e9:7.2f} TFLOPS")
