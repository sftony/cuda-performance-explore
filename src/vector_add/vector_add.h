#pragma once

// Computes out[i] = a[i] + b[i] for i in [0, n) on the GPU.
//
// a, b and out must each point to at least `n` floats. `out` may alias neither
// `a` nor `b`. Passing n == 0 is a no-op. Pointers are plain host pointers; the
// function handles all device memory transfers internally.
void vector_add(const float* a, const float* b, float* out, int n);
