cmake_minimum_required(VERSION 3.24)

# CUDA 作为语言参与编译；CXX 用于宿主代码
project(cuda_ops_project LANGUAGES CXX CUDA)

# 定位 NVIDIA CUDA Toolkit（nvcc、头文件、库）
find_package(CUDAToolkit REQUIRED)

# 目标 GPU 架构：RTX 5070 Ti = Blackwell = sm_120
# 也可以在 CMakePresets.json 或命令行里用 -DCMAKE_CUDA_ARCHITECTURES=... 覆盖
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

message(STATUS "CUDA Toolkit  : ${CUDAToolkit_VERSION}")
message(STATUS "nvcc          : ${CUDAToolkit_NVCC_EXECUTABLE}")
message(STATUS "CUDA arch     : ${CMAKE_CUDA_ARCHITECTURES}")

# 运行时自动定位 CUDA 库：pip 安装的 toolkit 不在系统默认库路径
# （/lib /usr/lib），直接把库目录烧进二进制的 RPATH，避免手动设 LD_LIBRARY_PATH。
# BUILD_RPATH 用于在 build/ 目录直接运行；INSTALL_RPATH 用于安装后运行。
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
set(CMAKE_INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
message(STATUS "CUDA rpath    : ${CUDAToolkit_LIBRARY_DIR}")

# 项目分两块：
#   ① ops/   算子优化库（编译为 DLL，对外发布，只放各算子最优版本）
#   ② study/ 算子学习区（每个算子一个目录，保留所有实验版本 + 基准测试）
option(CUDA_OPS_BUILD_STUDY "Build the study/ learning benchmarks" ON)

add_subdirectory(ops)
if(CUDA_OPS_BUILD_STUDY)
    add_subdirectory(study)
endif()
