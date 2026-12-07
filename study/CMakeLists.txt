# ② 算子学习区：每个算子一个目录，编译为独立的基准可执行文件（含 main）。
#
# 这里保留算子的所有实验版本（如 SGEMM 的 V0~V9、T0/T1），
# 用于调参、计时、与 CPU/cuBLAS 参考比对。跑出最优版本后，
# 把它"晋升"到 ops/src/ 对应文件，对外 API 保持不变。

add_subdirectory(utils)            # 公共辅助函数（计时/错误检查/带宽计算，header-only）
add_subdirectory(00_toolchain)      # 工具链冒烟测试（SAXPY）
add_subdirectory(01_ElementWise)    # 逐元素操作
add_subdirectory(sgemm)             # SGEMM 学习：V0~V9 + Tensor Core T0/T1
add_subdirectory(flash_attention)   # FlashAttention 学习
add_subdirectory(reduce)           # 归约学习：V0~V6（原子/树归约/shuffle/coarsening）
add_subdirectory(ReverseArray)      # 数组反转（LeetGPU Easy）：内存搬移 + 对称交换
add_subdirectory(08_ReLU)              # ReLU 激活（LeetGPU Easy）：逐元素 max(0,x) + 向量化
add_subdirectory(10_RainbowTable)
add_subdirectory(RmsNorm)             # RMS Normalization（LeetGPU Medium）：归约(平方和) + 逐元素缩放
add_subdirectory(Gemv)                # GEMV（LLM 解码核心）：访存受限 + warp-per-row + Q8_0 反量化融合
add_subdirectory(Softmax)             # Softmax（attention 正常流程第②步）：双归约(max+sum) + 逐元素
add_subdirectory(Softmax2D)           # 2D Softmax（逐行，attention 形态）：单块/单warp归约一行，无跨块同步