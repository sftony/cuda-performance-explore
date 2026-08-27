#include "otsu.h"

#include <cassert>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/util_type.cuh>

namespace
{
    __global__ void otsuKernel(PitchedPtr<uint8_t> img, int* threshold)
    {
        constexpr int HIST_SIZE = 256;
        assert(gridDim.x == 1 && gridDim.y == 1 && gridDim.z == 1);
        assert(blockDim.x == HIST_SIZE && blockDim.y == 1 && blockDim.z == 1);

        __shared__ int hist[HIST_SIZE];
        if (threadIdx.x < HIST_SIZE) {
            hist[threadIdx.x] = 0;
        }
        __syncthreads();

        int totalPixels = img.w * img.h;
        float sum = 0.f;
        for (int i = threadIdx.x; i < totalPixels; i += blockDim.x) {
            int y = i / img.w;
            int x = i % img.w;
            uint8_t pixelValue = img.row(y)[x];
            sum += static_cast<float>(pixelValue);
            atomicAdd(&hist[pixelValue], 1);
        }
        __syncthreads();

        using BlockReduce = cub::BlockReduce<float, HIST_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp_storage;
        float totalSum = BlockReduce(temp_storage).Sum(sum);
        if (threadIdx.x == 0) {
            int w1 = 0;
            float sum1 = 0;
            float maxVariance = 0;
            int bestThreshold = 0;
            for (int i = 0; i < HIST_SIZE; ++i) {
                w1 += hist[i];
                sum1 += static_cast<float>(i) * static_cast<float>(hist[i]);
                int w2 = totalPixels - w1;
                float sum2 = totalSum - sum1;
                float avg1 = (w1 > 0) ? sum1 / static_cast<float>(w1) : 0.f;
                float avg2 = (w2 > 0) ? sum2 / static_cast<float>(w2) : 0.f;
                float variance = static_cast<float>(w1) * static_cast<float>(w2) * (avg1 - avg2) * (avg1 - avg2);
                if (variance > maxVariance) {
                    maxVariance = variance;
                    bestThreshold = i;
                }
            }
            *threshold = bestThreshold;
        }
    }

    __global__ void calcHist(PitchedPtr<uint8_t> img, int* hist, int histSize)
    {
        assert(gridDim.y == 1 && gridDim.z == 1);
        assert(blockDim.y == 1 && blockDim.z == 1);

        int tid = threadIdx.x + blockIdx.x * blockDim.x;
        int totalPixels = img.w * img.h;
        float sum = 0.f;
        for (int i = tid; i < totalPixels; i += blockDim.x * gridDim.x) {
            int y = i / img.w;
            int x = i % img.w;
            uint8_t pixelValue = img.row(y)[x];
            sum += static_cast<float>(pixelValue);
            if (pixelValue < histSize) {
                atomicAdd(&hist[pixelValue], 1);
            }
        }
    }

    __global__ void calcHistV2(PitchedPtr<uint8_t> img, int* hist, int histSize)
    {
        constexpr int HIST_SIZE_LIMIT = 256;
        assert(gridDim.y == 1 && gridDim.z == 1);
        assert(blockDim.x >= HIST_SIZE_LIMIT && blockDim.y == 1 && blockDim.z == 1);
        assert(histSize <= HIST_SIZE_LIMIT);

        __shared__ int localHist[HIST_SIZE_LIMIT];
        if (threadIdx.x < histSize) {
            localHist[threadIdx.x] = 0;
        }
        __syncthreads();

        int tid = threadIdx.x + blockIdx.x * blockDim.x;
        int totalPixels = img.w * img.h;
        for (int i = tid; i < totalPixels; i += blockDim.x * gridDim.x) {
            int y = i / img.w;
            int x = i % img.w;
            uint8_t pixelValue = img.row(y)[x];
            if (pixelValue < histSize) {
                atomicAdd(&localHist[pixelValue], 1);
            }
        }
        __syncthreads();

        if(threadIdx.x < histSize) {
            int value = localHist[threadIdx.x];
            atomicAdd(&hist[threadIdx.x], value);
        }
    }

    __global__ void calcHistV3(PitchedPtr<uint8_t> img, int* hist, int histSize) 
    {
        constexpr int HIST_SIZE_LIMIT = 256;
        assert(gridDim.y == 1 && gridDim.z == 1);
        assert(blockDim.x == HIST_SIZE_LIMIT && blockDim.y == 1 && blockDim.z == 1);

        constexpr int threadsPerWarp = 32;
        constexpr int warpCnt = HIST_SIZE_LIMIT / threadsPerWarp;
        __shared__ int localHist[warpCnt * HIST_SIZE_LIMIT];
        for(int i = threadIdx.x; i < warpCnt * HIST_SIZE_LIMIT; i += blockDim.x) {
            localHist[i] = 0;
        }
        __syncthreads();

        int tid = threadIdx.x + blockIdx.x * blockDim.x;
        int totalPixels = img.w * img.h;
        int warpId = threadIdx.x / threadsPerWarp;
        for(int i = tid; i < totalPixels; i += blockDim.x * gridDim.x) {
            int y = i / img.w;
            int x = i % img.w;
            uint8_t pixelValue = img.row(y)[x];
            if (pixelValue < histSize) {
                atomicAdd(&localHist[warpId * HIST_SIZE_LIMIT + pixelValue], 1);
            }
        }
        __syncthreads();

        int value = 0;
        for (int i = 0; i < warpCnt; ++i) {
            value += localHist[i * HIST_SIZE_LIMIT + threadIdx.x];
        }
        atomicAdd(&hist[threadIdx.x], value);
    }

    __global__ void calcOtsuThreshold(const int* hist, int histSize, int* threshold)
    {
        constexpr int HIST_SIZE_LIMIT = 256;
        assert(gridDim.x == 1 && gridDim.y == 1 && gridDim.z == 1);
        assert(blockDim.x == HIST_SIZE_LIMIT && blockDim.y == 1 && blockDim.z == 1);

        int cnt = (threadIdx.x < histSize) ? hist[threadIdx.x] : 0;
        using BlockScanInt = cub::BlockScan<int, HIST_SIZE_LIMIT>;
        __shared__ typename BlockScanInt::TempStorage temp_storage_int;
        int w1 = 0;
        BlockScanInt(temp_storage_int).InclusiveSum(cnt, w1);

        float weightedSum = static_cast<float>(threadIdx.x * cnt);
        using BlockScanFloat = cub::BlockScan<float, HIST_SIZE_LIMIT>;
        __shared__ typename BlockScanFloat::TempStorage temp_storage_float;
        float sum1 = 0.f;
        BlockScanFloat(temp_storage_float).InclusiveSum(weightedSum, sum1);

        __shared__ int totalPixels;
        __shared__ float totalSum;
        if (threadIdx.x == histSize - 1) {
            totalPixels = w1;
            totalSum = sum1;
        }
        __syncthreads();

        int w2 = totalPixels - w1;
        float sum2 = totalSum - sum1;
        float avg1 = (w1 > 0) ? sum1 / static_cast<float>(w1) : 0.f;
        float avg2 = (w2 > 0) ? sum2 / static_cast<float>(w2) : 0.f;
        float variance = static_cast<float>(w1) * static_cast<float>(w2) * (avg1 - avg2) * (avg1 - avg2);

        using Item = cub::KeyValuePair<int, float>;
        using BlockReduceItem = cub::BlockReduce<Item, HIST_SIZE_LIMIT>;
        __shared__ typename BlockReduceItem::TempStorage temp_storage_item;
        Item candidate(threadIdx.x, variance);
        Item best = BlockReduceItem(temp_storage_item).Reduce(candidate, cub::ArgMax());
        if (threadIdx.x == 0) {
            *threshold = best.key;
        }
    }
}

namespace CPE
{
    bool otsuV1(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes)
    {
        if(img.data == nullptr || img.w <= 0 || img.h <= 0 || img.pitch < img.w || threshold == nullptr)
        {
            return false;
        }

        otsuKernel << <1, 256 >> > (img, threshold);
        bufferBytes = 0; // No additional buffer needed for this version
        return true;
    }

    bool otsuV2(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes)
    {
        int histCapacity = 256;
        if (buffer == nullptr) {
            bufferBytes = histCapacity * sizeof(int);
            return true;
        }
        else {
            if (img.data == nullptr || img.w <= 0 || img.h <= 0 || img.pitch < img.w || threshold == nullptr)
            {
                return false;
            }

            int blockSize = 256;
            int gridSize = (img.w * img.h + blockSize - 1) / blockSize;
            calcHist << <gridSize, blockSize >> > (img, reinterpret_cast<int*>(buffer), histCapacity);
            calcOtsuThreshold << <1, histCapacity >> > (reinterpret_cast<int*>(buffer), histCapacity, threshold);
            return true;
        }
    }

    bool otsuV3(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes)
    {
        int histCapacity = 256;
        if (buffer == nullptr) {
            bufferBytes = histCapacity * sizeof(int);
            return true;
        }
        else {
            if (img.data == nullptr || img.w <= 0 || img.h <= 0 || img.pitch < img.w || threshold == nullptr)
            {
                return false;
            }

            int blockSize = 256;
            int gridSize = (img.w * img.h + blockSize - 1) / blockSize;
            calcHistV2 << <gridSize, blockSize >> > (img, reinterpret_cast<int*>(buffer), histCapacity);
            calcOtsuThreshold << <1, histCapacity >> > (reinterpret_cast<int*>(buffer), histCapacity, threshold);
            return true;
        }
    }

    bool otsuV4(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes)
    {
        int histCapacity = 256;
        if (buffer == nullptr) {
            bufferBytes = histCapacity * sizeof(int);
            return true;
        }
        else {
            if (img.data == nullptr || img.w <= 0 || img.h <= 0 || img.pitch < img.w || threshold == nullptr)
            {
                return false;
            }

            int blockSize = 256;
            int gridSize = (img.w * img.h + blockSize - 1) / blockSize;
            calcHistV3 << <gridSize, blockSize >> > (img, reinterpret_cast<int*>(buffer), histCapacity);
            calcOtsuThreshold << <1, histCapacity >> > (reinterpret_cast<int*>(buffer), histCapacity, threshold);
            return true;
        }
    }
}