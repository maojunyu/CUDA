# ReLU（LeetGPU Easy）学习基准：kernel.cu 内含 main。
# 学习目标：elementwise 算子的向量化（V0 标量 vs V1 float4）+ 带宽优化。
add_executable(relu_bench kernel.cu)

target_compile_features(relu_bench PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(relu_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

set_target_properties(relu_bench PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# study_utils：公共计时/错误检查/带宽计算辅助头文件
# CUDA::cudart：CUDA 运行时
target_link_libraries(relu_bench PRIVATE study_utils CUDA::cudart)
