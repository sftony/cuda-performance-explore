# GoogleTest is provided by vcpkg (see vcpkg.json) and consumed as a pre-built
# package via find_package. Because it is an IMPORTED target, it adds no
# gtest/gtest_main projects to the Visual Studio solution.
find_package(GTest CONFIG REQUIRED)

# A single test executable covering every function in the library. Test files
# follow the `xxx_utest.cpp` naming convention and are picked up automatically;
# CONFIGURE_DEPENDS re-globs when a new one is added.
file(GLOB_RECURSE UTEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_utest.cpp")

add_executable(utest ${UTEST_SOURCES})
target_link_libraries(utest PRIVATE core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(utest)
