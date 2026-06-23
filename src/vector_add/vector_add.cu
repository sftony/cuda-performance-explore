#include "vector_add/vector_add.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace {

// Throws std::runtime_error if `err` is not cudaSuccess.
void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error during ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

__global__ void vector_add_kernel(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

}  // namespace

void vector_add(const float* a, const float* b, float* out, int n) {
    if (n <= 0) {
        return;
    }

    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_out = nullptr;

    try {
        check_cuda(cudaMalloc(&d_a, bytes), "cudaMalloc(d_a)");
        check_cuda(cudaMalloc(&d_b, bytes), "cudaMalloc(d_b)");
        check_cuda(cudaMalloc(&d_out, bytes), "cudaMalloc(d_out)");

        check_cuda(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(a->device)");
        check_cuda(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(b->device)");

        constexpr int kThreadsPerBlock = 256;
        const int blocks = (n + kThreadsPerBlock - 1) / kThreadsPerBlock;
        vector_add_kernel<<<blocks, kThreadsPerBlock>>>(d_a, d_b, d_out, n);
        check_cuda(cudaGetLastError(), "kernel launch");
        check_cuda(cudaDeviceSynchronize(), "kernel execution");

        check_cuda(cudaMemcpy(out, d_out, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(out->host)");
    } catch (...) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_out);
        throw;
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
}
