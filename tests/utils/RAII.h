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
        this->elementCnt = elementCnt;
    }
    ~LinearMemory() 
    {
        if (cudaSuccess != cudaFree(ptr)) {
            throw std::runtime_error("Fail to free cuda linear memory.");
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
        if (cudaSuccess != cudaMallocPitch(&ptr.data, &pitch, width * sizeof(T), height)) {
            throw std::runtime_error("Fail to malloc cuda pitched memory.");
        }
        ptr.w = width;
        ptr.h = height;
        ptr.pitch = static_cast<int>(pitch);
    }
    ~PitchedMemory()
    {
        if (cudaSuccess != cudaFree(ptr.data)) {
            throw std::runtime_error("Fail to free cuda pitched memory.");
        }
    }

    inline PitchedPtr<T> get() const { return ptr; }

private:
    PitchedPtr<T> ptr;
};