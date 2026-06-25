#include "houghLines/houghLines.h"

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <vector>

TEST(houghLines, DetectsLine) {
    int width = 8192;
    int height = 1024;
    int x1 = 60;
    int x2 = 160;

    std::vector<Npp8u> h_img(static_cast<size_t>(width) * height, 0);
    int lineSpacing = height / 100;
    int lineCnt = height / lineSpacing + 1;
    for (int y = 0; y < height; y += lineSpacing) {
        std::memset(h_img.data() + static_cast<size_t>(y) * width, 255, width);
    }

    Npp8u* d_img = nullptr;
    size_t pitch = 0;
    ASSERT_EQ(cudaMallocPitch(&d_img, &pitch, static_cast<size_t>(width) * sizeof(Npp8u),
                              static_cast<size_t>(height)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy2D(d_img, pitch, h_img.data(), static_cast<size_t>(width) * sizeof(Npp8u),
                           static_cast<size_t>(width) * sizeof(Npp8u), static_cast<size_t>(height),
                           cudaMemcpyHostToDevice), cudaSuccess);

    int maxLines = 256;
    NppPointPolar* d_lines = nullptr;
    int* d_count = nullptr;
    ASSERT_EQ(cudaMalloc(&d_lines, maxLines * sizeof(NppPointPolar)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_lines, 0, maxLines * sizeof(NppPointPolar)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_count, sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_count, 0, sizeof(int)), cudaSuccess);

    NppiSize roi{width, height};
    NppPointPolar delta{1.0f, 1.0f};
    int threshold = width * 9 / 10;

    int bufferSize = 0;
    ASSERT_EQ(houghLines(nullptr, 0, roi, delta, 0, nullptr, maxLines, nullptr,
                         nullptr, &bufferSize), NPP_SUCCESS);
    Npp8u* d_buffer = nullptr;
    ASSERT_EQ(cudaMalloc(&d_buffer, static_cast<size_t>(bufferSize)), cudaSuccess);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    NppStatus status;
    int iters = 100;
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        status = houghLines(d_img, static_cast<int>(pitch), roi, delta, threshold, d_lines,
                            maxLines, d_count, d_buffer, nullptr);
    }
    cudaEventRecord(stop);
    ASSERT_EQ(status, NPP_SUCCESS);

    int count = 0;
    ASSERT_EQ(cudaMemcpy(&count, d_count, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    count = std::clamp(count, 0, maxLines);
    ASSERT_EQ(count, lineCnt);

    std::vector<NppPointPolar> lines(static_cast<size_t>(count));
    ASSERT_EQ(cudaMemcpy(lines.data(), d_lines, static_cast<size_t>(count) * sizeof(NppPointPolar),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    for(auto& line : lines) {
        EXPECT_NEAR(line.rho / lineSpacing, std::roundf(line.rho / lineSpacing), 1.0f);
        EXPECT_NEAR(line.theta, 90.0f, 1.0f);
    }

    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Avg. time for Hough transform over " << iters << " runs: " 
        << milliseconds / static_cast<float>(iters) << " ms" << std::endl;

    cudaFree(d_img);
    cudaFree(d_lines);
    cudaFree(d_count);
    cudaFree(d_buffer);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
