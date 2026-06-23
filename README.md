# cuda-performance-explore

A CMake-managed C++/CUDA playground for **comparing the execution speed of different
implementations of the same function**, in order to discover which implementation
principles perform best on the GPU.

The idea: for a given operation (e.g. `vector_add`), write several alternative CUDA
implementations, verify they all produce the same result, then measure and compare how
fast each one runs. Over many such experiments the project builds up a practical sense
of what makes a CUDA kernel fast.

It defaults to the **MSVC + CUDA** toolchain via CMake presets and produces exactly two
artifacts: one unified CUDA library (`core`) holding every implementation, and one
unit-test executable (`utest`) that checks their correctness.

## Layout

```
CMakeLists.txt        Top-level project (languages CXX + CUDA)
CMakePresets.json     Presets: Visual Studio 2022 generator + Debug/Release build & test
src/
  CMakeLists.txt      Recursively globs every .cu/.h under src/ into the `core` library
  vector_add/         One folder per operation — header + .cu implementation(s) together
    vector_add.h
    vector_add.cu
tests/
  CMakeLists.txt      Globs every *_utest.cpp into the single `utest` executable
  vector_add_utest.cpp
vcpkg.json            Declares the GoogleTest dependency (installed by vcpkg)
```

Each `src/<operation>/` folder owns one operation. To compare alternatives, declare
several implementations of the same operation in its header (e.g. `vector_add_naive`,
`vector_add_tiled`) and put them in one or more `.cu` files in that folder — they all
land in the `core` library automatically.

### Adding a new operation (or a new implementation to compare)

1. Create / extend `src/<operation>/<operation>.{h,cu}` (header and `.cu` together in
   their own folder). Add each implementation variant you want to compare.
2. Add `tests/<operation>_utest.cpp` to verify every variant produces the same result
   (and, as the project grows, to time and compare them).

That's it — `src/CMakeLists.txt` picks up the new sources for `core` and
`tests/CMakeLists.txt` picks up the new `*_utest.cpp` automatically (no CMake edits).
`utest` links only `core`, so it can exercise every implementation in the library.

## Prerequisites

- Visual Studio 2022 with the **Desktop development with C++** workload.
- **CUDA Toolkit 12.8** with its Visual Studio 2022 MSBuild integration installed
  (the CUDA installer adds `CUDA 12.8.props` under VS 2022's `BuildCustomizations`).
  CUDA 12.8 officially supports the VS 2022 MSVC compiler, so no compatibility flags
  are needed. The preset selects it via `"toolset": "cuda=12.8"`.
- CMake >= 3.24 (the system CMake at `C:\Program Files\CMake` is fine).
- **vcpkg**, with the `VCPKG_ROOT` environment variable pointing at your vcpkg clone.
  GoogleTest is declared in `vcpkg.json` and installed automatically on first configure
  (the preset sets `CMAKE_TOOLCHAIN_FILE` to `$env{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake`).
  Because GTest comes in as a pre-built package via `find_package(GTest CONFIG)`, it adds
  no `gtest`/`gtest_main` projects to the Visual Studio solution.
- An NVIDIA GPU + driver (the build targets `native`, i.e. the local GPU).

## Build & test

This project uses the **Visual Studio 2022** generator, so CMake locates MSVC and CUDA
itself — you can run everything from an **ordinary terminal (PowerShell or cmd); no
"developer command prompt" is required.** From the project root:

```bat
cmake --preset msvc-cuda          :: configure (vcpkg installs GoogleTest on first run)
cmake --build --preset debug      :: build the core library + utest (Debug)
ctest --preset debug              :: run the unit tests
build\Debug\utest.exe             :: or run the test executable directly
```

For an optimized build, swap `debug` for `release`:

```bat
cmake --build --preset release
ctest --preset release
build\Release\utest.exe
```

## Notes

- `CMAKE_CUDA_ARCHITECTURES` defaults to `native`. For a portable build, override it, e.g.
  `cmake --preset msvc-cuda -DCMAKE_CUDA_ARCHITECTURES="75;86"`.
- The first configure needs network access so vcpkg can fetch/build GoogleTest; it is
  cached afterward (in vcpkg's binary cache, shared across projects).
