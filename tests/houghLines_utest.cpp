#include "houghLines/houghLines.h"
#include "benchmark/benchmark.h"
#include "Utils/RAII.h"

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <vector>

class TestFixture
{
public:

    TestFixture() {}
    ~TestFixture() {}

    TestFixture(const TestFixture&) = delete;
    TestFixture& operator=(const TestFixture&) = delete;

    template <typename F>
    void runTest(F&& testFn, int warmupCnt = 10, int runCnt = 100)
    {
        int width = 8192;
        int height = 1024;
        int lineSpacing = height / 100;
        int lineCnt = height / lineSpacing + 1;
        std::vector<uint8_t>h_img(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
        for (int y = 0; y < height; y += lineSpacing) {
            std::memset(h_img.data() + static_cast<size_t>(y) * width, 255, static_cast<size_t>(width));
        }

        PitchedMemory<uint8_t> d_imgMem(width, height);
        PitchedPtr<uint8_t> d_img = d_imgMem.get();
        ASSERT_EQ(cudaMemcpy2D(d_img.data, static_cast<size_t>(d_img.pitch), h_img.data(),
            static_cast<size_t>(width) * sizeof(uint8_t),
            static_cast<size_t>(width) * sizeof(uint8_t), static_cast<size_t>(height),
            cudaMemcpyHostToDevice), cudaSuccess);

        int maxLines = 256;
        LinearMemory<NppPointPolar> d_linesMem(maxLines);
        NppPointPolar* d_lines = d_linesMem.get();
        LinearMemory<int> d_lineCntMem(1);
        int* d_lineCnt = d_lineCntMem.get();
        ASSERT_EQ(cudaMemset(d_lines, 0, maxLines * sizeof(NppPointPolar)), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_lineCnt, 0, sizeof(int)), cudaSuccess);

        int bufferSize = 0;
        int minVotes = width * 9 / 10;
        NppPointPolar resolution{ 1.f, 1.f };
        ASSERT_EQ(testFn(d_img, resolution, minVotes, maxLines, d_lines, d_lineCnt,
            nullptr, &bufferSize), NPP_SUCCESS);
        LinearMemory<uint8_t> d_buffer(bufferSize);

        NppStatus status = NPP_ERROR;
        float ms = CPE::benchmarkMs([&] {
            status = testFn(d_img, resolution, minVotes, maxLines, d_lines, d_lineCnt,
                            d_buffer.get(), &bufferSize);
            }, runCnt, warmupCnt);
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
    }
};

TEST(calcHoughLinesV1, DetectLines)
{
    TestFixture testCase;
    testCase.runTest(CPE::calcHoughLinesV1);
}

TEST(calcHoughLinesV2, DetecLines)
{
    TestFixture testCase;
    testCase.runTest(CPE::calcHoughLinesV2);
}

TEST(calcHoughLinesV3, DetecLines)
{
    TestFixture testCase;
    testCase.runTest(CPE::calcHoughLinesV3);
}
