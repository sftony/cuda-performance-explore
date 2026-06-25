#include "vectorAdd/vectorAdd.h"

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

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int iters = 200;
    int elemCnt = static_cast<int>(n);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        vectorAdd(a_device, b_device, out_device, elemCnt);
    }
    cudaEventRecord(stop);

    cudaMemcpy(out.data(), out_device, n * sizeof(float), cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(out[i], a[i] + b[i]) << "mismatch at index " << i;
    }

    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Avg. time for vectorAdd kernel over " << iters << " runs: " << milliseconds / static_cast<float>(iters) << " ms" << std::endl;

    cudaFree(a_device);
    cudaFree(b_device);
    cudaFree(out_device);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
