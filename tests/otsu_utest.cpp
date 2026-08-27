#include <gtest/gtest.h>

#include "otsu/otsu.h"
#include "benchmark/benchmark.h"
#include "utils/RAII.h"

class TestFixture
{
public:
    TestFixture() {}
    ~TestFixture() {}

    template <typename F>
    void runTest(F&& testFn, int warmupCnt = 10, int runCnt = 100)
    {
        int width = 8192;
        int height = 1024;
        int expectedThreshold = 127;
        std::vector<uint8_t> h_img(static_cast<size_t>(width) * static_cast<size_t>(height), expectedThreshold);
        for (int y = 0; y < height; y += height / 10) {
            std::memset(h_img.data() + static_cast<size_t>(y) * width, 255, static_cast<size_t>(width));
        }

        PitchedMemory<uint8_t> d_imgMem(width, height);
        PitchedPtr<uint8_t> d_img = d_imgMem.get();
        ASSERT_EQ(cudaMemcpy2D(d_img.data, static_cast<size_t>(d_img.pitch), h_img.data(),
            static_cast<size_t>(width) * sizeof(uint8_t),
            static_cast<size_t>(width) * sizeof(uint8_t), static_cast<size_t>(height),
            cudaMemcpyHostToDevice), cudaSuccess);
        LinearMemory<int> d_thresholdMem(1);

        int bufferBytes = 0;
        testFn(d_img, d_thresholdMem.get(), nullptr, bufferBytes);
        LinearMemory<uint8_t> d_buffer(bufferBytes);

        float ms = CPE::benchmarkMs([&] {
            bool success = testFn(d_img, d_thresholdMem.get(), d_buffer.get(), bufferBytes);
            ASSERT_TRUE(success);
            }, runCnt, warmupCnt);
        std::cout << "Avg. time for Otsu: " << ms << " ms" << std::endl;

        int threshold = 0;
        ASSERT_EQ(cudaMemcpy(&threshold, d_thresholdMem.get(), sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(threshold, expectedThreshold);
    }
};

TEST(otsuV1, Normal)
{
    TestFixture fixture;
    fixture.runTest(CPE::otsuV1, 1, 1);
}

TEST(otsuV2, Normal)
{
    TestFixture fixture;
    fixture.runTest(CPE::otsuV2, 1, 1);
}

TEST(otsuV3, Normal)
{
    TestFixture fixture;
    fixture.runTest(CPE::otsuV3, 1, 1);
}

TEST(otsuV4, Normal)
{
    TestFixture fixture;
    fixture.runTest(CPE::otsuV4, 1, 1);
}