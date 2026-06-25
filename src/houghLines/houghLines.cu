#include "houghLines.h"

#include <nppi_filtering_functions.h>

NppStatus houghLines(const Npp8u* pSrc, int nSrcStep, NppiSize oSizeROI,
                     NppPointPolar nDelta, int nThreshold,
                     NppPointPolar* pDeviceLines, int nMaxLineCount,
                     int* pDeviceLineCount, Npp8u* pDeviceBuffer, int* pBufferSize) 
{
    if (pDeviceBuffer == nullptr) {
        // Query mode: no scratch buffer provided -> just report the size NPP needs.
        return nppiFilterHoughLineGetBufferSize(oSizeROI, nDelta, nMaxLineCount, pBufferSize);
    }
    else {
        // Run mode: scratch buffer provided -> run the actual transform.
        return nppiFilterHoughLine_8u32f_C1R(pSrc, nSrcStep, oSizeROI, nDelta, nThreshold,
            pDeviceLines, nMaxLineCount, pDeviceLineCount,
            pDeviceBuffer);
    }
}
