# RMS Normalization（LeetGPU Medium）学习基准。
# 学习目标："归约(平方和) + 逐元素缩放"两段式算子：
#   块内树归约 → warp shuffle 归约 → 多块两遍式 → float4 向量化。
# LeetGPU 题目：rms = sqrt(mean(x^2) + eps)，y = gamma * x / rms + beta（1D 向量）。

# 完整版（kernel.cu 内含 V0~V4 全部版本 + 基准对比）
add_executable(rmsnorm_bench kernel.cu)

# 公共编译配置（两个 target 一致：C++17/CUDA17、/utf-8、sm 架构、链接 study_utils）
foreach(target rmsnorm_bench)
    target_compile_features(${target} PRIVATE cxx_std_17 cuda_std_17)

    if(MSVC)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        )
    endif()

    set_target_properties(${target} PROPERTIES
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )

    # study_utils：公共计时/错误检查/带宽计算辅助头文件
    # CUDA::cudart：CUDA 运行时
    target_link_libraries(${target} PRIVATE study_utils CUDA::cudart)
endforeach()
