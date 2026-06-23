# Unified CUDA library: automatically gathers every function under src/.
#
# Each testable function lives in its own folder (header + .cu together), e.g.
#   src/vector_add/vector_add.{h,cu}
# To add a new one, just drop a new folder with its .h/.cu in — no edits here.
#
# CONFIGURE_DEPENDS makes CMake re-run the glob when files are added/removed, so
# new functions are picked up automatically on the next build.
file(GLOB_RECURSE CORE_CUDA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")
file(GLOB_RECURSE CORE_HEADERS      CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.h")

add_library(core ${CORE_CUDA_SOURCES} ${CORE_HEADERS})

# src/ is the include root, so headers are included folder-qualified, e.g.
#   #include "vector_add/vector_add.h"
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
