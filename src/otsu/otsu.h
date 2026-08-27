#pragma once

#include "Common/PitchedPtr.h"

namespace CPE
{
    bool otsuV1(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes);

    bool otsuV2(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes);

    bool otsuV3(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes);

    bool otsuV4(const PitchedPtr<uint8_t>& img, int* threshold, uint8_t* buffer, int& bufferBytes);
}