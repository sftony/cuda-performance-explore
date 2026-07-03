#pragma once

#include "Common/PitchedPtr.h"

#include <cuda_runtime.h>

template<typename T>
class LinearMemory
{
public:
    LinearMemory() = delete;
    LinearMemory(const LinearMemory&) = delete;
    LinearMemory& operator=(const LinearMemory&) = delete;


    LinearMemory(int elementCnt) 
    {
        if (cudaSuccess != cudaMalloc(&ptr, elementCnt * sizeof(T))) {
            throw std::runtime_error("Fail to malloc cuda linear memory.");
        }
        this->elementCnt = static_cast<size_t>(elementCnt);
    }
    ~LinearMemory() 
    {
        cudaError_t err = cudaFree(ptr);
        if (cudaSuccess != err) {
            printf("Fail to free cuda linear memory. Cuda error = %s", cudaGetErrorString(err));
        }
    }

    inline T* get() const { return ptr; }
    inline size_t length() const { return elementCnt; }

private:
    T* ptr;
    size_t elementCnt;
};

template<typename T>
class PitchedMemory
{
public:
    PitchedMemory() = delete;
    PitchedMemory(const PitchedMemory&) = delete;
    PitchedMemory& operator=(const PitchedMemory&) = delete;

    PitchedMemory(int width, int height)
    {
        size_t pitch = 0;
        if (cudaSuccess != cudaMallocPitch(&ptr.data, &pitch, static_cast<size_t>(width) * sizeof(T), static_cast<size_t>(height))) {
            throw std::runtime_error("Fail to malloc cuda pitched memory.");
        }
        ptr.w = width;
        ptr.h = height;
        ptr.pitch = static_cast<int>(pitch);
    }
    ~PitchedMemory()
    {
        cudaError_t err = cudaFree(ptr.data);
        if (cudaSuccess != err) {
            printf("Fail to free cuda pitched memory. Cuda error = %s", cudaGetErrorString(err));
        }
    }

    inline PitchedPtr<T> get() const { return ptr; }

private:
    PitchedPtr<T> ptr;
};