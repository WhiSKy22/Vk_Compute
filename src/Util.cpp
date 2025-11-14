#include "Vk_Compute/Util.hpp"

namespace vkcompute {
void printApiVersion(uint32_t apiVersion) {
    uint32_t variant = (apiVersion >> 29U) & 0x7U;        // 3 bits
    uint32_t major   = (apiVersion >> 22U) & 0x7FU;       // 7 bits
    uint32_t minor   = (apiVersion >> 12U) & 0x3FFU;      // 10 bits
    uint32_t patch   = apiVersion & 0xFFFU;               // 12 bits
    
    printf("Vulkan API Version: %u.\n", apiVersion);
    printf("  Variant: %u\n", variant);
    printf("  Major:   %u\n", major);
    printf("  Minor:   %u\n", minor);
    printf("  Patch:   %u\n", patch);
}
}