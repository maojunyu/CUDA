# GEMV 学习基准：kernel.cu 内含 main，依次验证 V0~V3 正确性并计时。
# GEMV 是 LLM 解码(单 token) 的核心算子，学习目标是"访存受限算子如何吃满带宽"：
#   基线(一线程一行) → warp-per-row(合并访存 + shuffle 归约)
#   → float4 + 共享内存 → Q8_0 反量化融合。
add_executable(gemv_bench kernel.cu)

target_compile_features(gemv_bench PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(gemv_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

set_target_properties(gemv_bench PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# study_utils：公共计时/错误检查/带宽计算辅助头文件
# CUDA::cudart：CUDA 运行时
target_link_libraries(gemv_bench PRIVATE study_utils CUDA::cudart)
