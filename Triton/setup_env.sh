#!/usr/bin/env bash
# 一键搭建 Triton 学习环境（WSL2 内运行，需要联网）
set -e

VENV=/home/administrator/.venvs/triton

# 1. 安装 uv（极快的 Python 包管理器，能顺带下载指定版本 CPython）
if ! command -v uv &>/dev/null; then
    echo "==> 安装 uv ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="/home/administrator/.local/bin:$PATH"

# 2. 创建虚拟环境（Python 3.13，torch/triton 支持最好）
echo "==> 创建 venv: $VENV (Python 3.13)"
rm -rf "$VENV"
uv venv --python 3.13 "$VENV"

# 3. 安装依赖（Linux 上 pip 装 torch 默认带 CUDA，triton 只在 Linux 有 wheel）
echo "==> 安装 torch + triton + numpy ..."
uv pip install --python "$VENV/bin/python" torch triton numpy

echo ""
echo "✅ 完成。以后激活环境："
echo "   cd /mnt/e/AI_Infra/CUDA/Triton && source activate.sh"
echo "   然后：python 00_toolchain/check_env.py"
