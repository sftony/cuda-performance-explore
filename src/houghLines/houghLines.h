#pragma once

#include <nppdefs.h>

// Single allocation-free wrapper over NPP's Hough line transform. The behaviour
// is selected by pDeviceBuffer, so timing the run-mode call measures only the
// NPP kernel and never any setup cost:
//
//   * pDeviceBuffer == nullptr  -> query mode: writes the required scratch-buffer
//     size (in bytes) to *pBufferSize and returns. Allocates nothing.
//   * pDeviceBuffer != nullptr  -> run mode: calls nppiFilterHoughLine_8u32f_C1R
//     with the caller-provided scratch buffer. pBufferSize is ignored.
//
// All device buffers are caller-owned; only the Hough parameters are host values.
// Returns the NppStatus of the underlying NPP call.
//
//   pSrc             device ptr, 8-bit single-channel binary image (run mode)
//   nSrcStep         row stride of pSrcEdges in bytes (run mode)
//   oSizeROI         image size {width, height}
//   nDelta           rho/theta resolution {rho px, theta rad}; NPP requires
//                    0 < rho < 3 and 0.25 < theta < 3
//   nThreshold       minimum accumulator votes for a line (run mode)
//   pDeviceLines     device ptr, output NppPointPolar array (run mode)
//   nMaxLineCount    capacity of pDeviceLines
//   pDeviceLineCount device ptr to int; receives the number of detected lines (run mode)
//   pDeviceBuffer    device scratch buffer (run mode) or nullptr (query mode)
//   pBufferSize      query mode: receives the required scratch-buffer size in bytes
NppStatus houghLines(const Npp8u* pSrc, int nSrcStep, NppiSize oSizeROI,
                     NppPointPolar nDelta, int nThreshold,
                     NppPointPolar* pDeviceLines, int nMaxLineCount,
                     int* pDeviceLineCount, Npp8u* pDeviceBuffer, int* pBufferSize);
