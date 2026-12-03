@echo off
REM ============================================================
REM  打开一个"已激活 Triton 环境"的 WSL 交互式终端
REM  之后直接敲： python 00_toolchain/vector_add.py
REM ============================================================
wsl -d Ubuntu -- bash -lic "cd /mnt/e/AI_Infra/CUDA/Triton && source activate.sh && exec bash"
