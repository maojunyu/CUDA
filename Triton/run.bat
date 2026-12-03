@echo off
REM ============================================================
REM  从 Windows 运行 Triton 脚本（自动转调 WSL2）
REM  Triton 只支持 Linux，不能在 Windows 的 Python 里跑！
REM
REM  用法： run.bat 相对路径.py
REM  例：   run.bat 00_toolchain/vector_add.py
REM         run.bat 03_matmul/matmul.py
REM ============================================================
setlocal

if "%~1"=="" (
    echo 用法: run.bat 相对路径.py
    echo 例:   run.bat 00_toolchain/vector_add.py
    exit /b 1
)

set "SCRIPT=%~1"
REM Windows 路径分隔符转正斜杠
set "SCRIPT=%SCRIPT:\=/%"

wsl -d Ubuntu -- bash -lc "cd /mnt/e/AI_Infra/CUDA/Triton && source activate.sh && python %SCRIPT%"
