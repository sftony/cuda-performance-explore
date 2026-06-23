#include "vector_add/vector_add.h"

#include <gtest/gtest.h>

#include <vector>

TEST(VectorAdd, AddsElementwise) {
    const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> b = {10.0f, 20.0f, 30.0f, 40.0f};
    std::vector<float> out(a.size(), 0.0f);

    vector_add(a.data(), b.data(), out.data(), static_cast<int>(a.size()));

    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_FLOAT_EQ(out[i], a[i] + b[i]) << "mismatch at index " << i;
    }
}

TEST(VectorAdd, MatchesCpuReferenceForLargeInput) {
    constexpr int n = 10000;
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> out(n, 0.0f);

    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i) * 0.5f;
        b[i] = static_cast<float>(n - i);
    }

    vector_add(a.data(), b.data(), out.data(), n);

    for (int i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(out[i], a[i] + b[i]) << "mismatch at index " << i;
    }
}

TEST(VectorAdd, HandlesEmptyInput) {
    // Must not crash or touch memory when n == 0.
    vector_add(nullptr, nullptr, nullptr, 0);
    SUCCEED();
}
