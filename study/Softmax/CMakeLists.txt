# Softmax 学习基准：kernel.cu 内含 main，验证正确性并计时。
# 1D softmax（LeetGPU 题）：y[i] = exp(x[i]-max) / Σ exp(x[j]-max)。
# 结构与 RmsNorm 类似但有两个归约：max + sum（max trick 防溢出）。
# 学习目标：naive(单block+共享内存归约) → warp shuffle 归约。
add_executable(softmax_bench kernel.cu)

target_compile_features(softmax_bench PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(softmax_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        # CCCL 头（cooperative_groups.h 引入）要求 MSVC 用符合标准的预处理器
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    )
endif()

# cooperative_groups.h 会拉入 CCCL 头，CCCL 会严格校验「编译器版本 == CUDART 版本」。
# 当前 WSL 环境里 nvcc 是 13.5、而 torch 依赖链的 CRT 头是 13.2，会误报 incompatible。
# 用 NVIDIA 官方提供的开关跳过这个版本一致性检查（grid.sync 不受影响）。
target_compile_options(softmax_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK>
)

set_target_properties(softmax_bench PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# study_utils：公共计时/错误检查/带宽计算辅助头文件
target_link_libraries(softmax_bench PRIVATE study_utils CUDA::cudart)
