#include "benchmark/benchmark.h"

#include <cuda_runtime.h>

namespace CPE 
{
float benchmarkMs(const std::function<void()>& body, int warmupCnt, int runCnt)
{
    for (int i = 0; i < warmupCnt; ++i) {
        body();
    }
    cudaDeviceSynchronize();

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < runCnt; ++i) {
        body();
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return runCnt > 0 ? ms / static_cast<float>(runCnt) : 0.0f;
}
}  // namespace core
