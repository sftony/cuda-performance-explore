#include "vectorAdd/vectorAdd.h"
#include "benchmark/benchmark.h"

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <iostream>
#include <vector>

TEST(vectorAdd, MatchesCpuReferenceForLargeInput) {
    size_t n = 10000;
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> out(n, 0.0f);

    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i) * 0.5f;
        b[i] = static_cast<float>(n - i);
    }

    float* a_device;
    float* b_device;
    float* out_device;
    cudaMalloc(&a_device, n * sizeof(float));
    cudaMalloc(&b_device, n * sizeof(float));
    cudaMalloc(&out_device, n * sizeof(float));
    cudaMemcpy(a_device, a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b_device, b.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(out_device, 0, n * sizeof(float));

    int elemCnt = static_cast<int>(n);
    float ms = CPE::benchmarkMs([&] {
        vectorAdd(a_device, b_device, out_device, elemCnt);
    });
    std::cout << "Avg. time for vectorAdd kernel: " << ms << " ms" << std::endl;

    cudaMemcpy(out.data(), out_device, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(out[i], a[i] + b[i]) << "mismatch at index " << i;
    }

    cudaFree(a_device);
    cudaFree(b_device);
    cudaFree(out_device);
}
