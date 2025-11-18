#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <cstring>

using namespace vkcompute;

struct TestDims {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

bool runCoopMatTest(const VkContext& ctx, const std::string& shaderName, 
                    const std::string& testName, uint32_t subgroupSize) {
    try {
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP32);
        
        TestDims dims{256, 256, 256};
        
        TensorSpec specA{"A", TensorScalarType::Float32, {dims.M, dims.K}, TensorUsage::Input};
        TensorSpec specB{"B", TensorScalarType::Float32, {dims.K, dims.N}, TensorUsage::Input};
        TensorSpec specC{"C", TensorScalarType::Float32, {dims.M, dims.N}, TensorUsage::Output};
        
        Tensor* A = runtime.createTensor(specA);
        Tensor* B = runtime.createTensor(specB);
        Tensor* C = runtime.createTensor(specC);
        
        std::vector<uint8_t> pushConstants(sizeof(TestDims));
        std::memcpy(pushConstants.data(), &dims, sizeof(TestDims));
        
        ComputeOpSpec opSpec{
            testName,
            "shaders/spv",
            shaderName,
            {A, B},
            {C},
            {4, 4, 1},  // Small dispatch for testing
            pushConstants,
            {subgroupSize, 1, 1}
        };
        
        ComputeOp* op = runtime.createOp(opSpec);
        
        std::vector<float> dataA(dims.M * dims.K, 1.0f);
        std::vector<float> dataB(dims.K * dims.N, 1.0f);
        
        runtime.beginRecord();
        runtime.enqueue(op);
        runtime.endRecord();
        
        runtime.loadInput(*A, dataA.data(), sizeof(float) * dataA.size());
        runtime.loadInput(*B, dataB.data(), sizeof(float) * dataB.size());
        
        runtime.inference();
        
        std::vector<float> result(dims.M * dims.N);
        runtime.loadOutput(*C, result.data(), sizeof(float) * result.size());
        
        std::cout << "  ✓ " << testName << " - SUCCESS" << std::endl;
        return true;
        
    } catch (const std::exception& e) {
        std::cout << "  ✗ " << testName << " - FAILED: " << e.what() << std::endl;
        return false;
    }
}

int main() {
    VkContext ctx(true);
    uint32_t subgroupSize = ctx.getSubgroupSize();
    
    std::cout << "=== Cooperative Matrix Capability Tests ===" << std::endl;
    std::cout << "Subgroup size: " << subgroupSize << std::endl;
    std::cout << "CoopMat support: " << (ctx.supportsCoopMat() ? "Yes" : "No") << std::endl;
    std::cout << std::endl;
    
    if (!ctx.supportsCoopMat()) {
        std::cout << "Cooperative Matrix not supported on this device." << std::endl;
        return 0;
    }
    
    // Test 1: Single coopmat variable
    std::cout << "Test 1: Single CoopMat Variable" << std::endl;
    runCoopMatTest(ctx, "single", "Single CoopMat", subgroupSize);
    std::cout << std::endl;
    
    // Test 2: Array of 2 coopmat
    std::cout << "Test 2: Array of 2 CoopMat" << std::endl;
    runCoopMatTest(ctx, "array2", "Array[2] CoopMat", subgroupSize);
    std::cout << std::endl;
    
    // Test 3: Array of 4 coopmat
    std::cout << "Test 3: Array of 4 CoopMat" << std::endl;
    runCoopMatTest(ctx, "array4", "Array[4] CoopMat", subgroupSize);
    std::cout << std::endl;
    
    // Test 4: Array of 8 coopmat
    std::cout << "Test 4: Array of 8 CoopMat" << std::endl;
    runCoopMatTest(ctx, "array8", "Array[8] CoopMat", subgroupSize);
    std::cout << std::endl;
    
    // Test 5: 2D array [2][2]
    std::cout << "Test 5: 2D Array [2][2] CoopMat" << std::endl;
    runCoopMatTest(ctx, "array2d22", "2D Array [2][2] CoopMat", subgroupSize);
    std::cout << std::endl;
    
    // Test 6: 2D array [3][3]
    std::cout << "Test 6: 2D Array [3][3] CoopMat" << std::endl;
    runCoopMatTest(ctx, "array2d33", "2D Array [3][3] CoopMat", subgroupSize);
    std::cout << std::endl;
    
    // Test 7: Multiple separate variables
    std::cout << "Test 7: Multiple Separate Variables (6 total)" << std::endl;
    runCoopMatTest(ctx, "amount6", "6 Separate CoopMat Variables", subgroupSize);
    std::cout << std::endl;
    
    // Test 8: Large 2D array [4][4]
    std::cout << "Test 8: 2D Array [4][4] CoopMat" << std::endl;
    runCoopMatTest(ctx, "array2d44", "2D Array [4][4] CoopMat", subgroupSize);
    std::cout << std::endl;
    
    std::cout << "=== Tests Complete ===" << std::endl;
    
    return 0;
}