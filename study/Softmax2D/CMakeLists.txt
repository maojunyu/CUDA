# 2D Softmax（逐行 softmax，attention 形态）学习基准。
# 学习目标：“一行 = 一次 1D softmax”，并行粒度从“多块归约一行”（1D 版）变成
#   “单块归约一行”（2D 版）——行内归约纯靠 shuffle + 共享内存，无需跨块同步。
# 当前版本：V0 单 block/行 · 两遍归约(max+sum) + 逐元素归一化（行读 3 遍）。
# 后续：V1 在线 softmax、V2 float4 向量化、V3 单 warp/行（窄行场景）。

add_executable(softmax2d_bench kernel.cu)

target_compile_features(softmax2d_bench PRIVATE cxx_std_17 cuda_std_17)

if(MSVC)
    target_compile_options(softmax2d_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

set_target_properties(softmax2d_bench PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

# study_utils：公共计时/错误检查/带宽计算辅助头文件
# CUDA::cudart：CUDA 运行时
target_link_libraries(softmax2d_bench PRIVATE study_utils CUDA::cudart)
