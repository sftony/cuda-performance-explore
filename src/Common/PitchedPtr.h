#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define FUNC_SPECIFIER __host__ __device__ __forceinline__
#else
#define FUNC_SPECIFIER inline
#endif

template <typename T>
class PitchedPtr
{
public:
    T* data = nullptr;
    int pitch = 0;
    int w = 0;
    int h = 0;

    FUNC_SPECIFIER T* row(int y) const
    {
        return reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(data) + static_cast<size_t>(y) * static_cast<size_t>(pitch));
    }
};