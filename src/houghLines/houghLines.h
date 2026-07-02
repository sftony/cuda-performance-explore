#pragma once

#include "Common/PitchedPtr.h"

#include <nppdefs.h>

namespace CPE
{
    NppStatus calcHoughLinesV1(const PitchedPtr<uint8_t>& img, NppPointPolar resolution, 
                               int minVotes, int lineCapacity, NppPointPolar* lines,
                               int* lineCnt, Npp8u* buffer, int* bufferSize);
}
