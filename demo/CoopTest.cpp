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
                    const std::string& testName, uint32_t subgroupSize, Precision precision) {
    try {
        Runtime runtime(ctx);
        runtime.setPrecision(precision);
        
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
            {1, 1, 1},  // Small dispatch for testing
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

    // std::cout << "=== Testing Multiple Accumulators (C) ===" << std::endl;
    // runCoopMatTest(ctx, "amount_C", "Multiple C (FP32)", subgroupSize, Precision::FP32);
    // runCoopMatTest(ctx, "amount_C", "Multiple C (FP16)", subgroupSize, Precision::FP16);
    // std::cout << std::endl;

    // std::cout << "=== Testing Multiple A Matrices ===" << std::endl;
    // runCoopMatTest(ctx, "amount_A", "Multiple A (FP32)", subgroupSize, Precision::FP32);
    // runCoopMatTest(ctx, "amount_A", "Multiple A (FP16)", subgroupSize, Precision::FP16);
    // std::cout << std::endl;

    std::cout << "=== Testing Multiple B Matrices ===" << std::endl;
    runCoopMatTest(ctx, "amount_B", "Multiple B (FP32)", subgroupSize, Precision::FP32);
    runCoopMatTest(ctx, "amount_B", "Multiple B (FP16)", subgroupSize, Precision::FP16);
    std::cout << std::endl;

    std::cout << "=== Tests Complete ===" << std::endl;
    
    return 0;
}