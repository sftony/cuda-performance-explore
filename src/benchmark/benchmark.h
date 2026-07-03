#pragma once

#include <functional>

namespace CPE {

float benchmarkMs(const std::function<void()>& body,
                  int warmupCnt = 10, int runCnt = 100);

}  // namespace core
