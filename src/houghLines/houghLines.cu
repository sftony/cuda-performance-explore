#include "houghLines.h"

#include <cub/device/device_radix_sort.cuh>
#include <nppi_filtering_functions.h>

#include <cassert>
#include <cmath>
#include <cuda/std/limits>

namespace
{
    constexpr float PI = 3.1415926f;

    __global__ void accumHoughTransformKernel(PitchedPtr<uint8_t> img,
                                              float rhoRes, float thetaRes,
                                              int rhoBins, int thetaBins, int* accumulator)
    {
        int threadId = blockIdx.x * blockDim.x + threadIdx.x;
        int warpId = threadId / warpSize;
        int lane = threadId % warpSize;
        int totalWarps = (gridDim.x * blockDim.x + warpSize - 1) / warpSize;
        int pixels = img.w * img.h;
        for (int pId = warpId; pId < pixels; pId += totalWarps) {
            int x = pId % img.w;
            int y = pId / img.w;
            if (img.row(y)[x] != 0) {
                float xf = static_cast<float>(x);
                float yf = static_cast<float>(y);
                for(int i = lane; i < thetaBins; i += warpSize) {
                    float radian = static_cast<float>(i) * thetaRes / 180.f * PI;
                    float rho = xf * cosf(radian) + yf * sinf(radian);
                    int rhoId = static_cast<int>(roundf(rho / rhoRes)) + (rhoBins / 2);
                    if (rhoId >= 0 && rhoId < rhoBins) {
                        atomicAdd(&accumulator[rhoId * thetaBins + i], 1);
                    }
                }
            }
        }
    }

    __global__ void accumHoughTransformKernelV2(PitchedPtr<uint8_t> img,
                                                float rhoRes, float thetaRes,
                                                int rhoBins, int thetaBins, int* accumulator)
    {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int totalPixels = img.w * img.h;
        if (tid < totalPixels) {
            int x = tid % img.w;
            int y = tid / img.w;
            if (img.row(y)[x] != 0) {
                float xf = static_cast<float>(x);
                float yf = static_cast<float>(y);
                for(int i = 0; i < thetaBins; ++i) {
                    float radian = static_cast<float>(i) * thetaRes / 180.f * PI;
                    float rho = xf * cosf(radian) + yf * sinf(radian);
                    int rhoId = static_cast<int>(roundf(rho / rhoRes)) + (rhoBins / 2);
                    if (rhoId >= 0 && rhoId < rhoBins) {
                        atomicAdd(&accumulator[rhoId * thetaBins + i], 1);
                    }
                }
            }
        }
    }

    template <typename T>
    __global__ void initSequential(int bufferSize, T* buffer)
    {
        int id = blockIdx.x * blockDim.x + threadIdx.x;
        if (id < bufferSize) {
            buffer[id] = id < cuda::std::numeric_limits<T>::max() ? static_cast<T>(id) : cuda::std::numeric_limits<T>::max();
        }
    }

    __global__ void findTopKLines(const int* votes, const int* location, int thetaBins, float thetaRes, 
                                  int rhoBins, float rhoRes, int elemCapacity, 
                                  int minVote, int lineCapacity, NppPointPolar* lines, int* lineCnt)
    {
        assert(blockDim.x == warpSize && blockDim.y == 1 && blockDim.z == 1);
        assert(gridDim.x == 1 && gridDim.y == 1 && gridDim.z == 1);

        int start = 0;
        for (int i = threadIdx.x; start < lineCapacity; i += warpSize) {
            bool isValid = (i < elemCapacity);
            bool peekLine = isValid ? votes[i] >= minVote : false;
            int rhoId = isValid ? location[i] / thetaBins : 0;
            float rho = static_cast<float>(rhoId - rhoBins / 2) * rhoRes;
            int thetaId = isValid ? location[i] % thetaBins : 0;
            float theta = static_cast<float>(thetaId) * thetaRes;

            unsigned mask = __ballot_sync(0xFFFFFFFF, isValid && peekLine);
            int shift = __popc(mask & ((1 << threadIdx.x) - 1));
            NppPointPolar line = { rho, theta };
            if (isValid && peekLine && (start + shift) < lineCapacity) {
                lines[start + shift] = line;
            }
            start += __popc(mask);
            if(mask != 0xFFFFFFFF) {
                break;
            }
            __syncwarp();
        }

        if (threadIdx.x == 0) {
            *lineCnt = start;
        }
    }
}

namespace CPE
{
    NppStatus calcHoughLinesV1(const PitchedPtr<uint8_t>& img, NppPointPolar resolution, 
                               int minVotes, int lineCapacity, NppPointPolar* lines,
                               int* lineCnt, uint8_t* buffer, int* bufferSize)
    {
        NppiSize imgSize = { img.w, img.h };
        if (buffer == nullptr) {
            // Query mode: no scratch buffer provided -> just report the size NPP needs.            
            return nppiFilterHoughLineGetBufferSize(imgSize, resolution, lineCapacity, bufferSize);
        }
        else {
            // Run mode: scratch buffer provided -> run the actual transform.
            return nppiFilterHoughLine_8u32f_C1R(img.data, img.pitch, imgSize, resolution, minVotes,
                lines, lineCapacity, lineCnt, reinterpret_cast<Npp8u*>(buffer));
        }
    }

    NppStatus calcHoughLinesV2(const PitchedPtr<uint8_t>& img, NppPointPolar resolution, 
                               int minVotes, int lineCapacity, NppPointPolar* lines,
                               int* lineCnt, uint8_t* buffer, int* bufferSize)
    {
        int thetaBins = static_cast<int>(std::ceilf(180.f / resolution.theta));
        int rhoBins = static_cast<int>(std::ceilf(2.f * std::sqrtf(img.w * img.w + img.h * img.h) / resolution.rho));
        if (buffer == nullptr) {

            size_t sortBufferSize = 0;
            int* dummyPtr = nullptr;
            cub::DeviceRadixSort::SortPairsDescending(nullptr, sortBufferSize, dummyPtr, dummyPtr, dummyPtr, dummyPtr, thetaBins * rhoBins);
            *bufferSize = thetaBins * rhoBins * sizeof(int) * 4 + static_cast<int>(sortBufferSize);
            return NPP_SUCCESS;
        }
        else {
            int blockSize = 256;
            int warpPerBlock = blockSize / 32;
            int gridSize = (img.w * img.h + warpPerBlock - 1) / warpPerBlock;
            int* votes = reinterpret_cast<int*>(buffer);
            cudaMemset(votes, 0, thetaBins * rhoBins * sizeof(int));
            accumHoughTransformKernel <<< gridSize, blockSize>>> (img, static_cast<float>(resolution.rho),
                static_cast<float>(resolution.theta), rhoBins, thetaBins, votes);

            int totalBins = thetaBins * rhoBins;
            int* location = votes + totalBins;
            initSequential <<< (totalBins + blockSize - 1) / blockSize, blockSize >>> (totalBins, location);

            int* sortedVotes = location + totalBins;
            int* sortedLocation = sortedVotes + totalBins;
            uint8_t* sortBuffer = reinterpret_cast<uint8_t*>(sortedLocation + totalBins);
            size_t sortBufferSize = static_cast<size_t>(*bufferSize - 4 * totalBins * sizeof(int));
            cub::DeviceRadixSort::SortPairsDescending(sortBuffer, sortBufferSize, votes, sortedVotes, location, sortedLocation, totalBins);

            findTopKLines <<< 1, 32 >>> (sortedVotes, sortedLocation, thetaBins, static_cast<float>(resolution.theta), 
                rhoBins, static_cast<float>(resolution.rho), totalBins, minVotes, lineCapacity, lines, lineCnt);

            return NPP_SUCCESS;
        }        
    }

    NppStatus calcHoughLinesV3(const PitchedPtr<uint8_t>& img, NppPointPolar resolution,
                               int minVotes, int lineCapacity, NppPointPolar* lines,
                               int* lineCnt, uint8_t* buffer, int* bufferSize)
    {
        int thetaBins = static_cast<int>(std::ceilf(180.f / resolution.theta));
        int rhoBins = static_cast<int>(std::ceilf(2.f * std::sqrtf(img.w * img.w + img.h * img.h) / resolution.rho));
        if (buffer == nullptr) {

            size_t sortBufferSize = 0;
            int* dummyPtr = nullptr;
            cub::DeviceRadixSort::SortPairsDescending(nullptr, sortBufferSize, dummyPtr, dummyPtr, dummyPtr, dummyPtr, thetaBins * rhoBins);
            *bufferSize = thetaBins * rhoBins * sizeof(int) * 4 + static_cast<int>(sortBufferSize);
            return NPP_SUCCESS;
        }
        else {
            //------------------------------different from calcHoughLinesV2------------------------------//
            int blockSize = 256;
            int gridSize = (img.w * img.h + blockSize - 1) / blockSize;
            int* votes = reinterpret_cast<int*>(buffer);
            cudaMemset(votes, 0, thetaBins * rhoBins * sizeof(int));
            accumHoughTransformKernelV2 << < gridSize, blockSize >> > (img, static_cast<float>(resolution.rho),
                static_cast<float>(resolution.theta), rhoBins, thetaBins, votes);
            //-------------------------------------------------------------------------------------------//

            int totalBins = thetaBins * rhoBins;
            int* location = votes + totalBins;
            initSequential << < (totalBins + blockSize - 1) / blockSize, blockSize >> > (totalBins, location);

            int* sortedVotes = location + totalBins;
            int* sortedLocation = sortedVotes + totalBins;
            uint8_t* sortBuffer = reinterpret_cast<uint8_t*>(sortedLocation + totalBins);
            size_t sortBufferSize = static_cast<size_t>(*bufferSize - 4 * totalBins * sizeof(int));
            cub::DeviceRadixSort::SortPairsDescending(sortBuffer, sortBufferSize, votes, sortedVotes, location, sortedLocation, totalBins);

            findTopKLines << < 1, 32 >> > (sortedVotes, sortedLocation, thetaBins, static_cast<float>(resolution.theta),
                rhoBins, static_cast<float>(resolution.rho), totalBins, minVotes, lineCapacity, lines, lineCnt);

            return NPP_SUCCESS;
        }
    }
}
