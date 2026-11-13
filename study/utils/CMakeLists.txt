# 学习区公共辅助函数（header-only，INTERFACE 目标，不产生库文件）。
#
# 各算子目录引用方式：在它的 CMakeLists.txt 里
#   target_link_libraries(<目标> PRIVATE study_utils)
# 然后在源码里
#   #include "cuda_check.h"
#   #include "CudaTimeHelper.h"
#   #include "bench_utils.h"
add_library(study_utils INTERFACE)
target_include_directories(study_utils INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
