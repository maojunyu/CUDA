#!/usr/bin/env bash
# 激活 Triton 学习环境（WSL2 内运行）
VENV=/home/administrator/.venvs/triton

if [ ! -d "$VENV" ]; then
    echo "❌ 未找到虚拟环境 $VENV"
    echo "   请先运行： bash setup_env.sh"
    return 1 2>/dev/null || exit 1
fi

source "$VENV/bin/activate"
export PATH="/home/administrator/.local/bin:$PATH"
# 保持 Triton 3.9 的默认浮点融合行为，避免每次运行的提示噪声
export TRITON_DEFAULT_FP_FUSION=1

# CUDA 运行时库（pip 装的 nvidia-cu13 包，跑 study/ 下的 CUDA 二进制需要）
CUDA_LIB="$VENV/lib/python3.13/site-packages/nvidia/cu13/lib"
export LD_LIBRARY_PATH="$CUDA_LIB:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="$VENV/lib/python3.13/site-packages/nvidia/cu13"

python - <<'PY'
import torch, triton
print(f"✅ 环境已激活  torch={torch.__version__}  triton={triton.__version__}  cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    print(f"   GPU: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")
PY
