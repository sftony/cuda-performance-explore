# Unified CUDA library: automatically gathers every function under src/.
# To add a new one, just drop a new folder with its .h/.cu in — no edits here.
#
# CONFIGURE_DEPENDS makes CMake re-run the glob when files are added/removed, so
# new functions are picked up automatically on the next build.
file(GLOB_RECURSE CORE_CUDA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")
file(GLOB_RECURSE CORE_CXX_SOURCES  CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
file(GLOB_RECURSE CORE_HEADERS      CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.h")

add_library(core ${CORE_CUDA_SOURCES} ${CORE_CXX_SOURCES} ${CORE_HEADERS})

# src/ is the include root, so headers are included folder-qualified
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if (MSVC)
	target_compile_options(core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4819;-diag-suppress=221> $<$<COMPILE_LANGUAGE:CXX>:/wd4819>)
endif()

# NPP (NVIDIA Performance Primitives)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(core PUBLIC CUDA::nppif CUDA::nppc)
