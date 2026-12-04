#!/usr/bin/env bash
# ============================================================
# CUDA vs Triton · 1D softmax 性能对比
#
# 语义一致：对 N 元素的一维数组做 softmax（LeetGPU 1D），
# 两边都跑 N=100000 和 N=4194304 两个规模。
#
# 跑法（WSL2 里）：
#   cd /mnt/e/AI_Infra/CUDA/Triton
#   bash compare_softmax.sh
# ============================================================
set -e

VENV=/home/administrator/.venvs/triton
CUDA_LIB="$VENV/lib/python3.13/site-packages/nvidia/cu13/lib"
CUDA_ROOT=/mnt/e/AI_Infra/CUDA
TRITON_ROOT=/mnt/e/AI_Infra/CUDA/Triton

echo "════════════ ① CUDA（study/Softmax，V0~V4）════════════"
cd "$CUDA_ROOT"
cmake --build --preset linux-wsl-cuda-release -j 8 > /dev/null 2>&1
cd "$CUDA_ROOT/build/linux-wsl-cuda"
LD_LIBRARY_PATH="$CUDA_LIB:$PWD/lib:/usr/lib/wsl/lib" ./study/Softmax/softmax_bench | sed -n '/性能基准/,$p'

echo ""
echo "════════════ ② Triton（Triton/02_softmax/softmax_1d.py，V0/V1）════════════"
cd "$TRITON_ROOT"
export TRITON_DEFAULT_FP_FUSION=1
"$VENV/bin/python" 02_softmax/softmax_1d.py 2>/dev/null

echo ""
echo "对比要点：看相同 N 下谁的 us 更小；大 N(4M) 看带宽是否接近峰值(896 GB/s)。"
