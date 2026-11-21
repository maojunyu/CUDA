
add_executable(RainbowTable_bench kernel.cu)

target_compile_features(RainbowTable_bench PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(RainbowTable_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

set_target_properties(RainbowTable_bench PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# study_utils：公共计时/错误检查/带宽计算辅助头文件
# CUDA::cudart：CUDA 运行时
target_link_libraries(RainbowTable_bench PRIVATE study_utils CUDA::cudart)
