#include "vectorAdd/vectorAdd.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace {

__global__ void vectorAddKernel(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

}  // namespace

void vectorAdd(const float* a, const float* b, float* out, int n) {
    vectorAddKernel << <(n + 255) / 256, 256 >> > (a, b, out, n);
}
