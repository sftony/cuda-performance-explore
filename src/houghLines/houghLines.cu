#include "houghLines.h"

#include <nppi_filtering_functions.h>

namespace CPE
{
    NppStatus calcHoughLinesV1(const PitchedPtr<uint8_t>& img, NppPointPolar resolution, 
                               int minVotes, int lineCapacity, NppPointPolar* lines,
                               int* lineCnt, Npp8u* buffer, int* bufferSize)
    {
        NppiSize imgSize = { img.w, img.h };
        if (buffer == nullptr) {
            // Query mode: no scratch buffer provided -> just report the size NPP needs.            
            return nppiFilterHoughLineGetBufferSize(imgSize, resolution, lineCapacity, bufferSize);
        }
        else {
            // Run mode: scratch buffer provided -> run the actual transform.
            return nppiFilterHoughLine_8u32f_C1R(img.data, img.pitch, imgSize, resolution, minVotes,
                lines, lineCapacity, lineCnt, buffer);
        }
    }
}
