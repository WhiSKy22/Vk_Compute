#pragma once

#include <cstdio>
#include <cstdint>

namespace vkcompute {
enum class Precision { FP32, FP16 };
void printApiVersion(uint32_t apiVersion);
} // namespace vkcompute