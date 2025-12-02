#pragma once

#include <cstdio>
#include <cstdint>

#define UP_DIV(a, b) (((a)+(b-1))/(b))

namespace vkcompute {
enum class Precision { FP32, FP16 };
void printApiVersion(uint32_t apiVersion);
bool verifyFloatResult(const float* gpuResult,
                   const float* refResult,
                   size_t count,
                   float tolerance = 1e-2f,
                   bool verbose = true);
} // namespace vkcompute