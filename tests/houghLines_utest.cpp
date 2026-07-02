#include "houghLines/houghLines.h"
#include "benchmark/benchmark.h"

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <vector>

TEST(houghLines, DetectsLine) {
    int width = 8192;
    int height = 1024;

    std::vector<uint8_t> h_img(static_cast<size_t>(width) * height, 0);
    int lineSpacing = height / 100;
    int lineCnt = height / lineSpacing + 1;
    for (int y = 0; y < height; y += lineSpacing) {
        std::memset(h_img.data() + static_cast<size_t>(y) * width, 255, static_cast<size_t>(width));
    }

    PitchedPtr<uint8_t> d_img;
    d_img.w = width;
    d_img.h = height;
    size_t pitch = 0;
    ASSERT_EQ(cudaMallocPitch(&d_img.ptr, &pitch, static_cast<size_t>(width) * sizeof(uint8_t),
                              static_cast<size_t>(height)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy2D(d_img.ptr, pitch, h_img.data(), static_cast<size_t>(width) * sizeof(uint8_t),
                           static_cast<size_t>(width) * sizeof(uint8_t), static_cast<size_t>(height),
                           cudaMemcpyHostToDevice), cudaSuccess);
    d_img.pitch = static_cast<int>(pitch);

    int maxLines = 256;
    NppPointPolar* d_lines = nullptr;
    int* d_lineCnt = nullptr;
    ASSERT_EQ(cudaMalloc(&d_lines, maxLines * sizeof(NppPointPolar)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_lines, 0, maxLines * sizeof(NppPointPolar)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lineCnt, sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_lineCnt, 0, sizeof(int)), cudaSuccess);

    NppiSize roi{width, height};
    NppPointPolar resolution{1.0f, 1.0f};
    int minVotes = width * 9 / 10;

    int bufferSize = 0;
    ASSERT_EQ(CPE::calcHoughLinesV1(d_img, resolution, minVotes, maxLines, d_lines, d_lineCnt,
                                    nullptr, &bufferSize), NPP_SUCCESS);
    uint8_t* d_buffer = nullptr;
    ASSERT_EQ(cudaMalloc(&d_buffer, static_cast<size_t>(bufferSize)), cudaSuccess);

    NppStatus status = NPP_SUCCESS;
    float ms = CPE::benchmarkMs([&] {
        status = CPE::calcHoughLinesV1(d_img, resolution, minVotes, maxLines, 
                                       d_lines, d_lineCnt, d_buffer, &bufferSize);
    });
    ASSERT_EQ(status, NPP_SUCCESS);
    std::cout << "Avg. time for Hough transform: " << ms << " ms" << std::endl;

    int count = 0;
    ASSERT_EQ(cudaMemcpy(&count, d_lineCnt, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    count = std::clamp(count, 0, maxLines);
    ASSERT_EQ(count, lineCnt);

    std::vector<NppPointPolar> lines(static_cast<size_t>(count));
    ASSERT_EQ(cudaMemcpy(lines.data(), d_lines, static_cast<size_t>(count) * sizeof(NppPointPolar),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    for (auto& line : lines) {
        const float spacing = static_cast<float>(lineSpacing);
        EXPECT_NEAR(line.rho / spacing, std::roundf(line.rho / spacing), 1.0f);
        EXPECT_NEAR(line.theta, 90.0f, 1.0f);
    }

    cudaFree(d_img.ptr);
    cudaFree(d_lines);
    cudaFree(d_lineCnt);
    cudaFree(d_buffer);
}
