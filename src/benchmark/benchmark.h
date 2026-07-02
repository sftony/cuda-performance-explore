#pragma once

#include <functional>

namespace CPE {

float benchmarkMs(const std::function<void()>& body,
                  int timedRuns = 100, int warmupRuns = 10);

}  // namespace core
