# Reduce 学习基准：kernel.cu 内含 main，V0~V6 + CPU 参考比对 + 计时。
# 学习目标：内存受限算子的带宽优化 + 树形归约结构（warp shuffle / bank conflict）。
add_executable(reduce_bench kernel.cu)

target_compile_features(reduce_bench PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(reduce_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

set_target_properties(reduce_bench PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

target_link_libraries(reduce_bench PRIVATE study_utils CUDA::cudart)
