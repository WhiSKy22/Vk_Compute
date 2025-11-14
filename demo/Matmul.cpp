#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <chrono>
#include <cstring>

using namespace vkcompute;

struct MatMulDims {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

void runMatMulTest(Runtime& runtime, const MatMulDims& dims, 
                   const std::string& shaderName, const std::string& testName,
                   uint32_t workgroupX, uint32_t workgroupY) {
    
    TensorSpec specA{"A", TensorScalarType::Float32, {dims.M, dims.K}, TensorUsage::Input};
    TensorSpec specB{"B", TensorScalarType::Float32, {dims.K, dims.N}, TensorUsage::Input};
    TensorSpec specC{"C", TensorScalarType::Float32, {dims.M, dims.N}, TensorUsage::Output};
    
    Tensor* A = runtime.createTensor(specA);
    Tensor* B = runtime.createTensor(specB);
    Tensor* C = runtime.createTensor(specC);
    
    // Prepare push constants
    std::vector<uint8_t> pushConstants(sizeof(MatMulDims));
    std::memcpy(pushConstants.data(), &dims, sizeof(MatMulDims));
    
    ComputeOpSpec matmulSpec{
        testName,
        "shaders/spv",
        shaderName,
        {A, B},
        {C},
        {workgroupX, workgroupY, 1},
        pushConstants
    };
    
    ComputeOp* matmul = runtime.createOp(matmulSpec);
    
    runtime.beginRecord();
    runtime.enqueue(matmul);
    runtime.endRecord();
    
    // Initialize matrices
    std::vector<float> dataA(dims.M * dims.K);
    std::vector<float> dataB(dims.K * dims.N);
    for (size_t i = 0; i < dataA.size(); ++i) dataA[i] = static_cast<float>(i % 10) / 10.0f;
    for (size_t i = 0; i < dataB.size(); ++i) dataB[i] = static_cast<float>(i % 10) / 10.0f;
    
    runtime.loadInput(*A, dataA.data(), sizeof(float) * dataA.size());
    runtime.loadInput(*B, dataB.data(), sizeof(float) * dataB.size());
    
    // Warm up
    runtime.inference();
    
    // Benchmark
    const int iterations = 10;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        runtime.inference();
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    double elapsed = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
    
    // Verify result
    std::vector<float> result(dims.M * dims.N);
    runtime.loadOutput(*C, result.data(), sizeof(float) * result.size());
    
    std::cout << testName << ":" << std::endl;
    std::cout << "  Matrix size: " << dims.M << "x" << dims.K << " * " 
              << dims.K << "x" << dims.N << std::endl;
    std::cout << "  Average time: " << elapsed << " ms" << std::endl;
    std::cout << "  First 5 results: ";
    for (int i = 0; i < 5 && i < (int)result.size(); ++i) {
        std::cout << result[i] << " ";
    }
    std::cout << std::endl << std::endl;
}

int main() {
    VkContext ctx(true);
    
    std::cout << "=== Device Capabilities ===" << std::endl;
    std::cout << "FP16 support: " << (ctx.supportsFP16() ? "Yes" : "No") << std::endl;
    std::cout << "Cooperative Matrix support: " << (ctx.supportsCoopMat() ? "Yes" : "No") << std::endl;
    std::cout << std::endl;
    
    MatMulDims dims{256, 256, 256};  // M, N, K
    
    // Test standard matmul
    {
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP32);
        uint32_t wgX = (dims.N + 15) / 16;
        uint32_t wgY = (dims.M + 15) / 16;
        runMatMulTest(runtime, dims, "matmul", "Standard MatMul (FP32)", wgX, wgY);
    }
    
    // Test cooperative matrix matmul
    // if (ctx.supportsCoopMat()) {
    //     Runtime runtime(ctx);
    //     runtime.setPrecision(Precision::FP32);
    //     uint32_t wgX = (dims.N + 15) / 16;
    //     uint32_t wgY = (dims.M + 15) / 16;
    //     runMatMulTest(runtime, dims, "matmul_coop", "CoopMat MatMul (FP32)", wgX, wgY);
    // } else {
    //     std::cout << "Cooperative Matrix not supported, skipping CoopMat test." << std::endl;
    // }
    
    // Test FP16 if supported
    if (ctx.supportsFP16()) {
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        uint32_t wgX = (dims.N + 15) / 16;
        uint32_t wgY = (dims.M + 15) / 16;
        runMatMulTest(runtime, dims, "matmul", "Standard MatMul (FP16)", wgX, wgY);
        
        if (ctx.supportsCoopMat()) {
            Runtime runtime2(ctx);
            runtime2.setPrecision(Precision::FP16);
            runMatMulTest(runtime2, dims, "matmul_coop", "CoopMat MatMul (FP16)", wgX, wgY);
        }
    }
    
    return 0;
}