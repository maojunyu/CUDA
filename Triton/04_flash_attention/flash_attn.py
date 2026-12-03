"""FlashAttention 前向（在线 softmax 版本，fp16）。

对照你 study/flash_attention 里的 CUDA 实现：
  - 核心思想一致：把 Q/K/V 分块，在线更新 softmax 的 max 与 sum（避免显存 O(N^2) 的注意力矩阵）
  - Triton 版里 tl.dot 自动用 tensor core，一个 program 算一个 (BLOCK_M x d) 的输出块

数学（在线 softmax 递推）：
  m_new = max(m_old, rowmax(qk))
  l_new = l_old * exp(m_old - m_new) + rowsum(exp(qk - m_new))
  acc   = acc * exp(m_old - m_new) + P @ V

用法（在 WSL2）：
  source activate.sh
  python 04_flash_attention/flash_attn.py
"""
import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def _fwd_kernel(
    Q, K, V, sm_scale, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_DMODEL: tl.constexpr, BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)          # 输出块的行方向索引
    off_hz = tl.program_id(1)           # (z, h) 扁平化后的 head 索引
    off_z = off_hz // H
    off_h = off_hz % H
    qvk_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    q_ptrs = Q + qvk_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    k_ptrs = K + qvk_offset + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kk
    v_ptrs = V + qvk_offset + offs_n[:, None] * stride_vk + offs_d[None, :] * stride_vn

    # 在线 softmax 状态
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    for start_n in range(0, N_CTX, BLOCK_N):
        # 注意：k 已按 (BLOCK_DMODEL, BLOCK_N) 布局加载，直接 tl.dot(q, k) 即 Q @ K^T
        k = tl.load(k_ptrs, mask=(start_n + offs_n)[None, :] < N_CTX, other=0.0)
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, k)                          # (BM,D) @ (D,BN) = (BM,BN)
        qk *= sm_scale

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))  # 行内 max
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)

        alpha = tl.exp(m_i - m_ij)                  # 旧累加量的衰减因子
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v = tl.load(v_ptrs, mask=(start_n + offs_n)[:, None] < N_CTX, other=0.0)
        acc += tl.dot(p.to(v.dtype), v)             # P @ V

        m_i = m_ij
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vk

    acc = acc / l_i[:, None]                        # 归一化

    out_ptrs = Out + qvk_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_on
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def flash_attn_fwd(q, k, v, sm_scale):
    """q/k/v: (Z, H, N_CTX, D) fp16/bf16。返回 attention 输出 (Z, H, N_CTX, D)。"""
    assert q.dim() == 4 and q.shape == k.shape == v.shape
    Z, H, N_CTX, D = q.shape
    assert D in (16, 32, 64, 128), "head_dim 需为 2 的幂（tl.arange 要求）"

    o = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 128, 64
    grid = (triton.cdiv(N_CTX, BLOCK_M), Z * H)

    _fwd_kernel[grid](
        q, k, v, sm_scale, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        Z, H, N_CTX,
        BLOCK_M=BLOCK_M, BLOCK_DMODEL=D, BLOCK_N=BLOCK_N,
    )
    return o


if __name__ == "__main__":
    torch.manual_seed(0)
    Z, H, N_CTX, D = 2, 8, 1024, 64
    q = torch.randn(Z, H, N_CTX, D, device="cuda", dtype=torch.float16)
    k = torch.randn(Z, H, N_CTX, D, device="cuda", dtype=torch.float16)
    v = torch.randn(Z, H, N_CTX, D, device="cuda", dtype=torch.float16)
    sm_scale = D ** -0.5

    out = flash_attn_fwd(q, k, v, sm_scale)

    # 对照 torch 的 SDPA（flash attention 内核，fp16）
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=False, scale=sm_scale
    )
    err = (out - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    print(f"max abs err = {err:.3e}  相对 = {rel:.3e}")
    assert rel < 1e-2, "FlashAttention 结果偏差过大"

    # 性能
    ms = do_bench(lambda: flash_attn_fwd(q, k, v, sm_scale))
    print(f"triton flash_attn: {ms*1e3:9.2f} us")
    ms = do_bench(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False, scale=sm_scale))
    print(f"torch  sdpa       : {ms*1e3:9.2f} us")
    print("\n（注意：本例是教学版，未做 causal mask / 反向 / 更细的 tile 调优）")
