#pragma once

#include <cstdio>
#include <cstdint>

#define UP_DIV(a, b) (((a)+(b-1))/(b))

namespace vkcompute {
enum class Precision { FP32, FP16 };
void printApiVersion(uint32_t apiVersion);
} // namespace vkcompute