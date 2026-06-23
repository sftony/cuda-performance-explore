cmake_minimum_required(VERSION 3.24)

project(cuda_performance_explore
    VERSION 0.0.0
    DESCRIPTION "A basic CMake + CUDA project scaffold (MSVC + CUDA toolchain)"
    LANGUAGES CXX CUDA)

# --- Language standards -------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# --- CUDA architectures -------------------------------------------------------
# Default to building for the GPU(s) present on this machine. Override with
# -DCMAKE_CUDA_ARCHITECTURES=... (e.g. "75;86") for a portable build.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# Group targets into solution folders in the Visual Studio Solution Explorer.
# This tucks CMake's own targets (ALL_BUILD/ZERO_CHECK/RUN_TESTS) under a
# "CMakePredefinedTargets" folder and lets us move GoogleTest under "3rdparty",
# so the top level shows only our own targets (core, utest).
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# --- Testing ------------------------------------------------------------------
# Use enable_testing() directly instead of include(CTest): include(CTest) would
# add the CDash dashboard targets (Continuous/Experimental/Nightly/...) to the
# solution, which this project does not need. We declare BUILD_TESTING ourselves
# so tests can still be turned off with -DBUILD_TESTING=OFF.
option(BUILD_TESTING "Build the unit tests" ON)
enable_testing()

# --- Subdirectories -----------------------------------------------------------
add_subdirectory(src)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
