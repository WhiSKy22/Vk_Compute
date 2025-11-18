#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <chrono>
#include <cstring>
#include <cmath>
#include <random>

using namespace vkcompute;

struct MatMulDims {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

// CPU reference implementation for verification
void cpuMatMul(const std::vector<float>& A, const std::vector<float>& B, 
               std::vector<float>& C, const MatMulDims& dims) {
    for (uint32_t i = 0; i < dims.M; ++i) {
        for (uint32_t j = 0; j < dims.N; ++j) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < dims.K; ++k) {
                sum += A[i * dims.K + k] * B[k * dims.N + j];
            }
            C[i * dims.N + j] = sum;
        }
    }
}

// Verify GPU results against CPU reference
bool verifyResults(const std::vector<float>& gpuResult, 
                   const std::vector<float>& cpuResult,
                   float tolerance = 1e-2f) {
    if (gpuResult.size() != cpuResult.size()) {
        return false;
    }
    
    float maxAbsError = 0.0f;
    float maxRelError = 0.0f;
    size_t errorCount = 0;
    
    for (size_t i = 0; i < gpuResult.size(); ++i) {
        float absError = std::abs(gpuResult[i] - cpuResult[i]);
        float relError = 0.0f;
        
        // Calculate relative error
        // Use absolute error when reference value is near zero to avoid division by zero
        if (std::abs(cpuResult[i]) > 1e-10f) {
            relError = absError / std::abs(cpuResult[i]);
        } else {
            relError = absError;
        }
        
        maxAbsError = std::max(maxAbsError, absError);
        maxRelError = std::max(maxRelError, relError);
        
        if (relError > tolerance) {
            errorCount++;
            if (errorCount <= 5) {  // Print first 5 errors
                std::cout << "    Error at index " << i << ": GPU=" 
                          << gpuResult[i] << ", CPU=" << cpuResult[i] 
                          << ", abs_diff=" << absError 
                          << ", rel_error=" << (relError * 100.0f) << "%" << std::endl;
            }
        }
    }
    
    std::cout << "  Verification: " << (errorCount == 0 ? "PASSED" : "FAILED") << std::endl;
    std::cout << "  Max absolute error: " << maxAbsError << std::endl;
    std::cout << "  Max relative error: " << (maxRelError * 100.0f) << "%" << std::endl;
    if (errorCount > 0) {
        std::cout << "  Error count: " << errorCount << "/" << gpuResult.size() 
                  << " (tolerance: " << (tolerance * 100.0f) << "%)" << std::endl;
    }
    
    return errorCount == 0;
}

void runMatMulTest(Runtime& runtime, const MatMulDims& dims,
                   const std::vector<float>& dataA, const std::vector<float>& dataB,
                   const std::vector<float>& cpuResult,
                   const std::string& shaderName, const std::string& testName,
                   Shape3D groupCount, Shape3D localSize = {0, 0, 0}) {
    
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
        {groupCount.x, groupCount.y, groupCount.z},
        pushConstants,
        localSize
    };
    
    ComputeOp* matmul = runtime.createOp(matmulSpec);
    
    runtime.beginRecord();
    runtime.enqueue(matmul);
    runtime.endRecord();
    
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
    
    // Calculate GFLOPS: 2*M*N*K operations (multiply-add)
    double gflops = (1.0 * dims.M * dims.N * dims.K) / (elapsed * 1e6);
    
    // Get GPU result
    std::vector<float> result(dims.M * dims.N);
    runtime.loadOutput(*C, result.data(), sizeof(float) * result.size());
    
    std::cout << testName << ":" << std::endl;
    std::cout << "  Matrix size: " << dims.M << "x" << dims.K << " * " 
              << dims.K << "x" << dims.N << std::endl;
    std::cout << "  Group count: (" << groupCount.x << ", " << groupCount.y << ", " << groupCount.z << ")" << std::endl;
    std::cout << "  Average time: " << elapsed << " ms" << std::endl;
    std::cout << "  Performance: " << gflops << " GFLOPS" << std::endl;
    std::cout << "  First 5 results: ";
    for (int i = 0; i < 5 && i < (int)result.size(); ++i) {
        std::cout << result[i] << " ";
    }
    std::cout << std::endl;
    
    // Verify results
    verifyResults(result, cpuResult);
    std::cout << std::endl;
}

int main() {
    VkContext ctx(true);
    uint32_t subgroupSize = ctx.getSubgroupSize();

    std::cout << "=== Device Capabilities ===" << std::endl;
    std::cout << "FP16 support: " << (ctx.supportsFP16() ? "Yes" : "No") << std::endl;
    std::cout << "Cooperative Matrix support: " << (ctx.supportsCoopMat() ? "Yes" : "No") << std::endl;
    std::cout << std::endl;
    
    MatMulDims dims{1024, 1024, 1024};  // M, N, K
    
    // Prepare shared input data
    std::cout << "Preparing test data..." << std::endl;
    std::vector<float> dataA(dims.M * dims.K);
    std::vector<float> dataB(dims.K * dims.N);
    {
        // Initialize random number generator
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        
        for (size_t i = 0; i < dataA.size(); ++i) dataA[i] = dis(gen);
        for (size_t i = 0; i < dataB.size(); ++i) dataB[i] = dis(gen);
    }
    
    // Compute CPU reference result
    std::cout << "Computing CPU reference result..." << std::endl;
    std::vector<float> cpuResult(dims.M * dims.N);
    auto cpuStart = std::chrono::high_resolution_clock::now();
    cpuMatMul(dataA, dataB, cpuResult, dims);
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuTime = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
    std::cout << "CPU computation time: " << cpuTime << " ms" << std::endl;
    std::cout << std::endl;
    
    std::cout << "=== FP32 Tests ===" << std::endl;
    
    // Test standard matmul (FP32)
    {
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP32);
        Shape3D lSize{16, 16, 1};
        Shape3D gCount{UP_DIV(dims.N, 16), UP_DIV(dims.M, 16), 1};
        runMatMulTest(runtime, dims, dataA, dataB, cpuResult, 
                      "matmul", "Standard MatMul (FP32)", gCount, lSize);
    }
    
    // Test cooperative matrix matmul v0 (FP32)
    if (ctx.supportsCoopMat()) {
        {
            // uint32_t tileN = 64;
            // uint32_t tileM = 64;
            // Runtime runtime(ctx);
            // runtime.setPrecision(Precision::FP32);
            // uint32_t wgX = UP_DIV(dims.N, tileN);
            // uint32_t wgY = UP_DIV(dims.M, tileM);
            // runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
            //               "matmul_coop_v0", "CoopMat MatMul v0 (FP32)", 
            //               {wgX, wgY, 1}, {subgroupSize, 1, 1});
        }
        
        {
            // Test cooperative matrix matmul v1 (FP32) - with tiling
            // Runtime runtime2(ctx);
            // runtime2.setPrecision(Precision::FP32);
            // uint32_t tileM = 64;
            // uint32_t tileN = 16;
            // uint32_t tileMv1 = 1;  // TILE_M in shader
            // uint32_t tileNv1 = 2;  // TILE_N in shader
            // uint32_t wgXv1 = UP_DIV(dims.N, tileN * tileNv1);
            // uint32_t wgYv1 = UP_DIV(dims.M, tileM * tileMv1);
            // runMatMulTest(runtime2, dims, dataA, dataB, cpuResult,
            //               "matmul_coop_v1", "CoopMat MatMul v1 (FP32) - Tiled", 
            //               {wgXv1, wgYv1, 1}, {subgroupSize, 1, 1});
        }
    } else {
        std::cout << "Cooperative Matrix not supported, skipping CoopMat tests." << std::endl;
    }

    // Test FP16 if supported
    if (ctx.supportsFP16()) {
        std::cout << "=== FP16 Tests ===" << std::endl;
        
        // Standard matmul (FP16)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP16);
            Shape3D lSize{16, 16, 1};
            Shape3D gCount{UP_DIV(dims.N, 16), UP_DIV(dims.M, 16), 1};
            runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                          "matmul", "Standard MatMul (FP16)", gCount, lSize);
        }
        
        if (ctx.supportsCoopMat()) {
            {
                uint32_t tileM = 16;
                uint32_t tileN = 16;
                uint32_t tileMv1 = 1;  // TILE_M in shader
                uint32_t tileNv1 = 1;  // TILE_N in shader
                // CoopMat v0 (FP16)
                Runtime runtime(ctx);
                runtime.setPrecision(Precision::FP16);
                uint32_t wgX = UP_DIV(dims.N, tileN);
                uint32_t wgY = UP_DIV(dims.M, tileM);
                runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                              "matmul_coop_v0", "CoopMat MatMul v0 (FP16)", 
                              {wgX, wgY, 1}, {subgroupSize, 1, 1});
            }
            
            {
                uint32_t tileM = 16;
                uint32_t tileN = 16;
                uint32_t tileMv1 = 8;  // TILE_M in shader
                uint32_t tileNv1 = 8;  // TILE_N in shader
                // CoopMat v1 (FP16) - with tiling
                Runtime runtime2(ctx);
                runtime2.setPrecision(Precision::FP16);
                uint32_t wgXv1 = UP_DIV(dims.N, tileN * tileNv1);
                uint32_t wgYv1 = UP_DIV(dims.M, tileM * tileMv1);
                runMatMulTest(runtime2, dims, dataA, dataB, cpuResult,
                              "matmul_coop_v1", "CoopMat MatMul v1 (FP16) - Tiled", 
                              {wgXv1, wgYv1, 1}, {subgroupSize, 1, 1});
            }
        }
    }
    
    return 0;
}