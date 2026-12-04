# 逐元素操作（elementwise）学习基准：kernel.cu 内含 main，
# 计时各版本并计算有效带宽 GB/s。
add_executable(Elementwise kernel.cu)

target_compile_features(Elementwise PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(Elementwise PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

set_target_properties(Elementwise PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# study_utils：公共计时/错误检查/带宽计算辅助头文件
# CUDA::cudart：CUDA 运行时
target_link_libraries(Elementwise PRIVATE study_utils CUDA::cudart)
