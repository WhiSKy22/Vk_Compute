#include "Vk_Compute/Util.hpp"
#include <iostream>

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

bool verifyFloatResult(const float* gpuResult, 
                   const float* refResult,
                   size_t count,
                   float tolerance) {
    float maxAbsError = 0.0f;
    float maxRelError = 0.0f;
    size_t maxAbsErrorIndex = 0;
    size_t maxRelErrorIndex = 0;
    size_t errorCount = 0;
    
    for (size_t i = 0; i < count; ++i) {
        float absError = std::abs(gpuResult[i] - refResult[i]);
        float relError = 0.0f;
        
        // Calculate relative error
        // Use absolute error when reference value is near zero to avoid division by zero
        if (std::abs(refResult[i]) > 1e-10f) {
            relError = absError / std::abs(refResult[i]);
        } else {
            relError = absError;
        }
        
        if (absError > maxAbsError) {
            maxAbsError = absError;
            maxAbsErrorIndex = i;
        }
        if (relError > maxRelError) {
            maxRelError = relError;
            maxRelErrorIndex = i;
        }
        
        if (relError > tolerance) {
            errorCount++;
            if (errorCount <= 5) {  // Print first 5 errors
                std::cout << "    Error at index " << i << ": GPU=" 
                          << gpuResult[i] << ", Ref=" << refResult[i] 
                          << ", abs_diff=" << absError 
                          << ", rel_error=" << (relError * 100.0f) << "%" << std::endl;
            }
        }
    }
    
    std::cout << "  Verification: " << (errorCount == 0 ? "PASSED" : "FAILED") << std::endl;
    std::cout << "  Max absolute error: " << maxAbsError << " at index " << maxAbsErrorIndex 
              << ": GPU=" << gpuResult[maxAbsErrorIndex] << ", Ref=" << refResult[maxAbsErrorIndex] << std::endl;
    std::cout << "  Max relative error: " << (maxRelError * 100.0f) << "% at index " << maxRelErrorIndex 
              << ": GPU=" << gpuResult[maxRelErrorIndex] << ", Ref=" << refResult[maxRelErrorIndex] << std::endl;
    if (errorCount > 0) {
        std::cout << "  Error count: " << errorCount << "/" << count 
                  << " (tolerance: " << (tolerance * 100.0f) << "%)" << std::endl;
    }
    
    return errorCount == 0;
}
}