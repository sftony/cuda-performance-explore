#pragma once

#include <cstdint>

template <typename T>
class PitchedPtr
{
public:
    T* data = nullptr;
    int pitch = 0;
    int w = 0;
    int h = 0;

    inline T* row(int y) const
    {
        return reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(data) + static_cast<size_t>(y) * static_cast<size_t>(pitch));
    }
};