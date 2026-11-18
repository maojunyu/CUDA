# Reverse Array（LeetGPU Easy）学习基准：kernel.cu 内含 main。
# 学习目标：内存受限算子的数据搬移 + 对称交换（V0 标量 vs V1 float4 向量化）。
add_executable(reverse_array_bench kernel.cu)

target_compile_features(reverse_array_bench PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(reverse_array_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

set_target_properties(reverse_array_bench PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# study_utils：公共计时/错误检查/带宽计算辅助头文件
# CUDA::cudart：CUDA 运行时
target_link_libraries(reverse_array_bench PRIVATE study_utils CUDA::cudart)
