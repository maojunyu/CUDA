# FlashAttention 学习基准：kernel.cu 内含 main，前向 + CPU 参考比对 + 计时。
# 当前版本已晋升到 ops/src/flash_attention.cu。
add_executable(flash_attention_bench kernel.cu)

# WMMA Tensor Core fp16 版（QK^T / PV 用 mma_sync）
add_executable(flash_attention_wmma kernel_wmma.cu)

foreach(tgt flash_attention_bench flash_attention_wmma)
    target_compile_features(${tgt} PRIVATE cxx_std_17 cuda_std_17)

    if(MSVC)
        target_compile_options(${tgt} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        )
    endif()

    set_target_properties(${tgt} PROPERTIES
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )

    target_link_libraries(${tgt} PRIVATE study_utils CUDA::cudart)
endforeach()
