#include "Vk_Compute/Util.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>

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
                   float tolerance,
                   bool verbose) { // [Changed] Add verbose param
    // Mixed tolerance: absErr <= atol + rtol * |ref|
    // Make atol modestly larger than pure machine epsilon so near-zero FP16/FP32 values
    // do not spuriously fail on relative error inflation.
    const float absToleranceFloor = std::max(1e-4f, tolerance * 5e-3f);
    float maxAbsError = 0.0f;
    float maxRelError = 0.0f;
    size_t maxAbsErrorIndex = 0;
    size_t maxRelErrorIndex = 0;
    size_t errorCount = 0;
    std::vector<size_t> errorIndices;
    
    for (size_t i = 0; i < count; ++i) {
        float absError = std::abs(gpuResult[i] - refResult[i]);
        float relError = 0.0f;
        
        float refAbs = std::abs(refResult[i]);
        float denom = std::max(refAbs, absToleranceFloor);
        relError = absError / denom;
        float allowedError = absToleranceFloor + tolerance * refAbs;
        
        if (absError > maxAbsError) {
            maxAbsError = absError;
            maxAbsErrorIndex = i; // Track index
        }
        if (relError > maxRelError) {
            maxRelError = relError;
            maxRelErrorIndex = i; // Track index
        }
        
        if (absError > allowedError) {
            errorCount++;
            if (errorIndices.size() < 10) {
                errorIndices.push_back(i);
            }
        }
    }
    
    // [Changed] Only print if verbose is true
    if (verbose) {
        std::cout << "  Verification: " << (errorCount == 0 ? "PASSED" : "FAILED") << std::endl;
        std::cout << "  Max absolute error: " << maxAbsError << " at index " << maxAbsErrorIndex 
                  << ": GPU=" << gpuResult[maxAbsErrorIndex] << ", Ref=" << refResult[maxAbsErrorIndex] << std::endl;
        std::cout << "  Max relative error: " << (maxRelError * 100.0f) << "% at index " << maxRelErrorIndex 
                  << ": GPU=" << gpuResult[maxRelErrorIndex] << ", Ref=" << refResult[maxRelErrorIndex] << std::endl;
        if (errorCount > 0) {
            std::cout << "  Error count: " << errorCount << "/" << count 
                      << " (rtol: " << (tolerance * 100.0f)
                      << "%, atol: " << absToleranceFloor << ")" << std::endl;
            
            std::cout << "  First " << errorIndices.size() << " errors details:" << std::endl;
            for (size_t idx : errorIndices) {
                float absErr = std::abs(gpuResult[idx] - refResult[idx]);
                float refAbs = std::abs(refResult[idx]);
                float denom = std::max(refAbs, absToleranceFloor);
                float relErr = absErr / denom;
                float allowedErr = absToleranceFloor + tolerance * refAbs;
                std::cout << "    Index " << idx 
                          << ": GPU=" << gpuResult[idx] 
                          << ", Ref=" << refResult[idx] 
                          << ", AbsErr=" << absErr 
                          << ", RelErr=" << (relErr * 100.0f) << "%"
                          << ", AllowedAbsErr=" << allowedErr
                          << std::endl;
            }
        }
    }
    
    return errorCount == 0;
}
}
