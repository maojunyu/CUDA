# Triton 学习区

用 **OpenAI Triton** 写 GPU kernel，对照你已经学过的 CUDA 算子（`../study/`）来理解"高层 DSL"和"手写 CUDA"的差异。

> **本目录是纯 Python 项目，不参与顶层 CMake 构建**（顶层 CMakeLists 只 add `ops/` 和 `study/`）。

## 为什么学 Triton

| 维度 | CUDA（你已学） | Triton（这里学） |
|------|---------------|-----------------|
| 语言 | C++ 扩展 + nvcc | Python 装饰器，JIT 编译 |
| 线程模型 | 显式 `threadIdx`/`blockIdx` | 只有 `program`（≈block）+ 向量 `tl.arange` |
| 向量化/共享内存 | 手写 `float4`、手写 `__shared__` | Triton 自动做 block 划分、向量化、shared memory |
| 编译链 | nvcc → cubin | Triton → MLIR → LLVM → PTX → cubin |
| 产物 | `.cu` → DLL/exe | 运行时的 Python 函数 |
| 适用 | 极致手调、量产 | 快速写高效 kernel（PyTorch 内部大量用） |

Triton 不是替代 CUDA，而是**把大量机械重复的优化（tile、向量化、bank conflict 规避）自动化**，让你专注在"数据怎么流动"上。

## 环境（重要：Triton 只能在 Linux 跑）

Triton 官方 **不支持 Windows 原生**，必须在 **WSL2** 里使用。本项目环境已经搭好：

| 项目 | 值 |
|------|----|
| 运行环境 | WSL2（Ubuntu） |
| Python | 3.13（`uv` 管理） |
| torch | 2.15.0+cu132 |
| triton | 3.9.0 |
| GPU | RTX 5070 Ti，`sm_120`（Blackwell） |
| 虚拟环境 | `/home/administrator/.venvs/triton` |

### ⚠️ 别用 Windows 的 Python 跑

`E:\Tools\MSYS32\...\python.exe`、`C:\...\Python313\python.exe` 这些 **Windows 的 Python 都没有 triton**（Triton 无 Windows 版）。跑起来会报 `ModuleNotFoundError: No module named 'triton'`。**必须走 WSL2**。

### 方式一：Windows 一键脚本（推荐）

```bat
cd /d E:\AI_Infra\CUDA\Triton
run.bat 00_toolchain/vector_add.py       REM 运行某个脚本
wsl_shell.bat                            REM 打开已激活环境的 WSL 终端
```

### 方式二：手动进 WSL

在「开始菜单 → Ubuntu」或 `wsl -d Ubuntu` 打开 WSL 终端，然后：

```bash
cd /mnt/e/AI_Infra/CUDA/Triton
source activate.sh
python 00_toolchain/check_env.py        # 环境冒烟测试
python 01_elementwise/relu.py           # 逐元素算子
python 02_softmax/softmax.py            # 规约类算子
python 03_matmul/matmul.py              # GEMM（naive → tensor core）
python 04_flash_attention/flash_attn.py # FlashAttention
```

> 首次没搭过环境：在 WSL 里 `bash setup_env.sh`（需要联网，用 `uv` 自动装 torch + triton）。

### VSCode 里直接跑（可选）

装 **WSL** 扩展 → 左下角 `><` → **Reopen Folder in WSL**（或 `Ctrl+Shift+P` → `WSL: Reopen Folder in WSL`）→ 选 `E:\AI_Infra\CUDA\Triton`。之后 VSCode 里的终端就是 WSL，`source activate.sh` 后直接 `python xxx.py`。选解释器选 `/home/administrator/.venvs/triton/bin/python`。

## 目录结构与学习路线

```
Triton/
├── README.md
├── setup_env.sh            # 一键搭环境（uv + torch + triton）
├── activate.sh             # 激活虚拟环境
├── requirements.txt
├── notes/                  # 学习笔记
│   ├── 01_编程模型.md        # program / grid / arange / constexpr
│   ├── 02_内存与优化.md       # load/store / mask / swizzle / 性能
│   └── 03_与CUDA对照.md       # 概念映射表
├── utils/
│   └── benchmark.py        # do_bench 封装
├── 00_toolchain/           # ① 环境冒烟测试 + 第一个 kernel
│   ├── check_env.py
│   └── vector_add.py
├── 01_elementwise/         # ② 逐元素：add / relu / gelu
├── 02_softmax/             # ③ 规约：在线 softmax
├── 03_matmul/              # ④ GEMM：naive → tiled(tl.dot)
└── 04_flash_attention/     # ⑤ FlashAttention 前向
```

**建议顺序**：00 → 01 → 02 → 03 → 04。每个文件顶部都有注释，对照你 `study/` 里的同名 CUDA 算子看，理解最深。

## Triton 最小内核长这样

```python
import triton
import triton.language as tl

@triton.jit                              # 把这个函数 JIT 编译成 GPU kernel
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)               # ≈ blockIdx.x
    offs = pid * BLOCK + tl.arange(0, BLOCK)  # 这个 block 要处理的全局下标
    mask = offs < n                      # 越界保护
    x = tl.load(x_ptr + offs, mask=mask) # 全局内存读
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

grid = (triton.cdiv(n, BLOCK),)          # 需要多少 program
add_kernel[grid](x, y, out, n, BLOCK=1024)
```

与 CUDA 的关键差异：**没有 `threadIdx`**。`tl.arange(0, BLOCK)` 是一整个 block 内 1024 个"数据 lane"的抽象，Triton 负责把它们映射到 warp/线程，并自动向量化内存访问。

## 常见坑

1. **`@triton.jit` 函数必须写在 `.py` 文件里**，不能写在 `python -c` / 交互式 REPL / Jupyter 里直接定义（Triton 需要读取源码）。要交互试，就写个小脚本文件跑。
2. `tl.arange(0, N)` 的 `N` **必须是 2 的幂**，且通常要 `tl.constexpr`；不是 2 的幂就用 `triton.next_power_of_2()` 再配 `mask`。
3. 越界必须用 `mask`（Triton 不会自动帮你挡），否则读到垃圾数据。
4. 编译缓存默认在 `~/.triton/cache`，同一份 kernel 第二次跑会命中缓存，很快。
5. 想开 debug 或看 PTX：`TRITON_PRINT_AUTOTUNING=1`、编译时 `TRITON_KERNEL_DUMP=1`，或用 `kernel.warmup(...).asm["ptx"]` 看生成的 PTX。

## 参考

- 官方教程（强烈推荐过一遍）：<https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html>
- Triton 语言参考：<https://triton-lang.org/main/python-api/triton.language.html>
- 你本机 CUDA 学习对照：`../study/`、`../优化学习笔记.md`
