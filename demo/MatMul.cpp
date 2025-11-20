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

template<typename T>
std::vector<T> reorderMatrix(const std::vector<T>& src, uint32_t M, uint32_t K, uint32_t TM, uint32_t TK) {
    std::vector<T> dst(M * K);
    uint32_t tilesM = (M + TM - 1) / TM;
    uint32_t tilesK = (K + TK - 1) / TK;
    
    for (uint32_t tileRow = 0; tileRow < tilesM; ++tileRow) {
        for (uint32_t tileCol = 0; tileCol < tilesK; ++tileCol) {
            for (uint32_t i = 0; i < TM; ++i) {
                for (uint32_t j = 0; j < TK; ++j) {
                    uint32_t srcRow = tileRow * TM + i;
                    uint32_t srcCol = tileCol * TK + j;
                    
                    if (srcRow < M && srcCol < K) {
                        uint32_t srcIdx = srcRow * K + srcCol;
                        uint32_t dstIdx = (tileRow * tilesK + tileCol) * TM * TK + i * TK + j;
                        dst[dstIdx] = src[srcIdx];
                    }
                }
            }
        }
    }
    return dst;
}

template<typename T>
std::vector<T> reorderMatrixWorkgroup(const std::vector<T>& src, uint32_t M, uint32_t K, uint32_t TM, uint32_t TK) {
    std::vector<T> dst(src.size());
    uint32_t tilesM = (M + TM - 1) / TM;
    uint32_t tilesK = (K + TK - 1) / TK;
    
    uint32_t dstOffset = 0;
    
    for (uint32_t tm = 0; tm < tilesM; ++tm) {
        for (uint32_t tk = 0; tk < tilesK; ++tk) {
            // Copy block [tm*TM : (tm+1)*TM, tk*TK : (tk+1)*TK]
            for (uint32_t i = 0; i < TM; ++i) {
                uint32_t row = tm * TM + i;
                if (row >= M) {
                    // Padding with zeros
                    for (uint32_t j = 0; j < TK; ++j) dst[dstOffset++] = 0;
                    continue;
                }
                
                for (uint32_t j = 0; j < TK; ++j) {
                    uint32_t col = tk * TK + j;
                    if (col < K) {
                        dst[dstOffset++] = src[row * K + col];
                    } else {
                        dst[dstOffset++] = 0;
                    }
                }
            }
        }
    }
    return dst;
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
    size_t maxAbsErrorIndex = 0;
    size_t maxRelErrorIndex = 0;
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
                          << gpuResult[i] << ", CPU=" << cpuResult[i] 
                          << ", abs_diff=" << absError 
                          << ", rel_error=" << (relError * 100.0f) << "%" << std::endl;
            }
        }
    }
    
    std::cout << "  Verification: " << (errorCount == 0 ? "PASSED" : "FAILED") << std::endl;
    std::cout << "  Max absolute error: " << maxAbsError << " at index " << maxAbsErrorIndex 
              << ": GPU=" << gpuResult[maxAbsErrorIndex] << ", CPU=" << cpuResult[maxAbsErrorIndex] << std::endl;
    std::cout << "  Max relative error: " << (maxRelError * 100.0f) << "% at index " << maxRelErrorIndex 
              << ": GPU=" << gpuResult[maxRelErrorIndex] << ", CPU=" << cpuResult[maxRelErrorIndex] << std::endl;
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
        std::uniform_real_distribution<float> dis(-1.0f, 2.0f);
        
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
    {
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP32);

        uint32_t localSizeX = 16;
        uint32_t localSizeY = 16;
        Shape3D lSize{localSizeX, localSizeY, 1};
        Shape3D gCount{UP_DIV(dims.N, localSizeX), UP_DIV(dims.M, localSizeY), 1};

        runMatMulTest(runtime, dims, dataA, dataB, cpuResult, 
                      "matmul", "Naive MatMul (FP32)", gCount, lSize);
    }

    if (ctx.supportsCoopMat()) {
        if (true)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP32);

            uint32_t coopN = 64;
            uint32_t coopM = 64;
            uint32_t wgX = UP_DIV(dims.N, coopN);
            uint32_t wgY = UP_DIV(dims.M, coopM);

            runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                          "matmul_coop_v0", "Naive CoopMat MatMul (FP32)", 
                          {wgX, wgY, 1}, {subgroupSize, 1, 1});
        }

        if (false)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP32);

            uint32_t coopM = 64;
            uint32_t coopN = 16;
            uint32_t tileM = 1;
            uint32_t tileN = 1;
            uint32_t wgXv1 = UP_DIV(dims.N, coopN * tileN);
            uint32_t wgYv1 = UP_DIV(dims.M, coopM * tileM);

            runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                          "matmul_coop_v1", "Tiled CoopMat MatMul (FP32)",
                          {wgXv1, wgYv1, 1}, {subgroupSize, 1, 1});
        }

        if (true)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP32);

            uint32_t coopM = 64;
            uint32_t coopN = 64;
            uint32_t coopK = 8;
            uint32_t wgX = UP_DIV(dims.N, coopN);
            uint32_t wgY = UP_DIV(dims.M, coopM);
            std::vector<float> dataA_reordered_fp32 = reorderMatrix(dataA, dims.M, dims.K, coopM, coopK);
            std::vector<float> dataB_reordered_fp32 = reorderMatrix(dataB, dims.K, dims.N, coopK, coopN);

            runMatMulTest(runtime, dims, dataA_reordered_fp32, dataB_reordered_fp32, cpuResult,
                          "matmul_coop_v2", "Reordered CoopMat MatMul (FP32)",
                          {wgX, wgY, 1}, {subgroupSize, 1, 1});
        }

        if (true)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP32);

            uint32_t coopM = 64;
            uint32_t coopN = 64;
            // Each WG processes 2 tiles in N dimension
            uint32_t wgX = UP_DIV(dims.N, coopN * 2);
            uint32_t wgY = UP_DIV(dims.M, coopM);

            runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                          "matmul_coop_v3", "Cache Reuse CoopMat MatMul (FP32)",
                          {wgX, wgY, 1}, {subgroupSize, 1, 1});
        }

        if (true)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP32);

            // Optimized v5 Configuration:
            // Workgroup computes a 128x128 tile using 4 subgroups (2x2).
            // Reuse: A is reused 2x, B is reused 2x.
            uint32_t wgTileM = 128;
            uint32_t wgTileN = 128;
            
            uint32_t wgX = UP_DIV(dims.N, wgTileN);
            uint32_t wgY = UP_DIV(dims.M, wgTileM);

            // Local Size = 4 * SubgroupSize (e.g., 4 * 64 = 256 threads)
            runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                          "matmul_coop_v4", "SharedMem 2x2 Reuse (FP32)",
                          {wgX, wgY, 1}, {subgroupSize * 4, 1, 1});
        }

        if (true)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP32);

            // 配置：每个Workgroup 4个Subgroup (2x2排列)
            // 这种方式不使用Shared Memory，仅增加Workgroup内的线程并发
            // X 永远是最内层的维度
            uint32_t subgroupsX = 2;
            uint32_t subgroupsY = 4;
            uint32_t totalSubgroups = subgroupsX * subgroupsY;
            
            uint32_t coopM = 64;
            uint32_t coopN = 64;
            
            // Workgroup 处理的总尺寸
            uint32_t wgTileM = subgroupsY * coopM; // 128
            uint32_t wgTileN = subgroupsX * coopN; // 128
            
            // 计算 Workgroup 数量 (Grid Size)
            uint32_t wgX = UP_DIV(dims.N, wgTileN);
            uint32_t wgY = UP_DIV(dims.M, wgTileM);

            // Local Size = SubgroupSize * Subgroup数量
            runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                          "matmul_coop_v5", "Multi-Subgroup (2x2) No-SharedMem (FP32)",
                          {wgX, wgY, 1}, {subgroupSize * totalSubgroups, 1, 1});
        }

        if (true)
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP32);

            uint32_t subgroupsX = 2;
            uint32_t subgroupsY = 2;
            uint32_t totalSubgroups = subgroupsX * subgroupsY;
            
            uint32_t coopM = 64;
            uint32_t coopN = 64;
            uint32_t coopK = 8;
            
            uint32_t wgTileM = subgroupsY * coopM; // 128
            uint32_t wgTileN = subgroupsX * coopN; // 128
            
            uint32_t wgX = UP_DIV(dims.N, wgTileN);
            uint32_t wgY = UP_DIV(dims.M, wgTileM);

            // 数据重排
            std::vector<float> dataA_reordered = reorderMatrix(dataA, dims.M, dims.K, coopM, coopK);
            std::vector<float> dataB_reordered = reorderMatrix(dataB, dims.K, dims.N, coopK, coopN);

            runMatMulTest(runtime, dims, dataA_reordered, dataB_reordered, cpuResult,
                          "matmul_coop_v6", "Multi-Subgroup (2x2) + Reordered (FP32)",
                          {wgX, wgY, 1}, {subgroupSize * totalSubgroups, 1, 1});
        }
    } else {
        std::cout << "Cooperative Matrix not supported, skipping CoopMat tests." << std::endl;
    }

    // Test FP16 if supported
    if (ctx.supportsFP16()) {
        std::cout << "=== FP16 Tests ===" << std::endl;
        {
            Runtime runtime(ctx);
            runtime.setPrecision(Precision::FP16);

            Shape3D lSize{16, 16, 1};
            Shape3D gCount{UP_DIV(dims.N, 16), UP_DIV(dims.M, 16), 1};

            runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                          "matmul", "Naive MatMul (FP16)", gCount, lSize);
        }
        
        if (ctx.supportsCoopMat()) {
            if (true)
            {
                Runtime runtime(ctx);
                runtime.setPrecision(Precision::FP16);

                uint32_t coopM = 64;
                uint32_t coopN = 16;
                uint32_t wgX = UP_DIV(dims.N, coopN);
                uint32_t wgY = UP_DIV(dims.M, coopM);

                runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                              "matmul_coop_v0", "Naive CoopMat MatMul (FP16)", 
                              {wgX, wgY, 1}, {subgroupSize, 1, 1});
            }

            if (false)
            {
                Runtime runtime2(ctx);
                runtime2.setPrecision(Precision::FP16);

                uint32_t coopM = 64;
                uint32_t coopN = 16;
                uint32_t tileM = 4;
                uint32_t tileN = 2;
                uint32_t wgX = UP_DIV(dims.N, coopN * tileN);
                uint32_t wgY = UP_DIV(dims.M, coopM * tileM);

                runMatMulTest(runtime2, dims, dataA, dataB, cpuResult,
                              "matmul_coop_v1", "Tiled CoopMat MatMul (FP16)", 
                              {wgX, wgY, 1}, {subgroupSize, 1, 1});
            }

            if (true)
            {
                Runtime runtime(ctx);
                runtime.setPrecision(Precision::FP16);

                uint32_t coopM = 64;
                uint32_t coopN = 64;
                uint32_t coopK = 16;
                uint32_t wgX = UP_DIV(dims.N, coopN);
                uint32_t wgY = UP_DIV(dims.M, coopM);
                std::vector<float> dataA_reordered = reorderMatrix(dataA, dims.M, dims.K, coopM, coopK);
                std::vector<float> dataB_reordered = reorderMatrix(dataB, dims.K, dims.N, coopK, coopN);

                runMatMulTest(runtime, dims, dataA_reordered, dataB_reordered, cpuResult,
                            "matmul_coop_v2", "Reordered CoopMat MatMul (FP16)", 
                            {wgX, wgY, 1}, {subgroupSize, 1, 1});
            }

            if (true)
            {
                Runtime runtime(ctx);
                runtime.setPrecision(Precision::FP16);

                uint32_t coopM = 64;
                uint32_t coopN = 64;
                // Each WG processes 2 tiles in N dimension
                uint32_t wgX = UP_DIV(dims.N, coopN * 2);
                uint32_t wgY = UP_DIV(dims.M, coopM);

                runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                              "matmul_coop_v3", "Cache Reuse CoopMat MatMul (FP16)", 
                              {wgX, wgY, 1}, {subgroupSize, 1, 1});
            }

            if (true)
            {
                Runtime runtime(ctx);
                runtime.setPrecision(Precision::FP16);

                // Optimized v4 Configuration (Simplified):
                uint32_t wgTileM = 64;
                uint32_t wgTileN = 128;
                
                uint32_t wgX = UP_DIV(dims.N, wgTileN);
                uint32_t wgY = UP_DIV(dims.M, wgTileM);

                runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                            "matmul_coop_v4", "SharedMem CoopMat MatMul (FP16)",
                            {wgX, wgY, 1}, {subgroupSize * 2, 1, 1});
            }

            if (true)
            {
                Runtime runtime(ctx);
                runtime.setPrecision(Precision::FP16);

                // 配置：每个Workgroup 8个Subgroup (2x4排列)
                uint32_t subgroupsX = 4;
                uint32_t subgroupsY = 4;
                uint32_t totalSubgroups = subgroupsX * subgroupsY;
                
                uint32_t coopM = 64;
                uint32_t coopN = 64;
                
                // Workgroup 处理的总尺寸
                uint32_t wgTileM = subgroupsY * coopM; 
                uint32_t wgTileN = subgroupsX * coopN; 
                
                // 计算 Workgroup 数量 (Grid Size)
                uint32_t wgX = UP_DIV(dims.N, wgTileN);
                uint32_t wgY = UP_DIV(dims.M, wgTileM);

                // Local Size = SubgroupSize * Subgroup数量
                runMatMulTest(runtime, dims, dataA, dataB, cpuResult,
                              "matmul_coop_v5", "Multi-Subgroup (2x4) No-SharedMem (FP16)",
                              {wgX, wgY, 1}, {subgroupSize * totalSubgroups, 1, 1});
            }

            if (true)
            {
                Runtime runtime(ctx);
                runtime.setPrecision(Precision::FP16);

                uint32_t subgroupsX = 1;
                uint32_t subgroupsY = 2;
                uint32_t totalSubgroups = subgroupsX * subgroupsY;
                
                uint32_t coopM = 64;
                uint32_t coopN = 64;
                uint32_t coopK = 16; 
                
                uint32_t wgTileM = subgroupsY * coopM; // 256
                uint32_t wgTileN = subgroupsX * coopN; // 128
                
                uint32_t wgX = UP_DIV(dims.N, wgTileN);
                uint32_t wgY = UP_DIV(dims.M, wgTileM);

                // A: (256 x 16)
                std::vector<float> dataA_reordered = reorderMatrixWorkgroup(dataA, dims.M, dims.K, wgTileM, coopK);
                // B: (16 x 128)
                std::vector<float> dataB_reordered = reorderMatrixWorkgroup(dataB, dims.K, dims.N, coopK, wgTileN);

                runMatMulTest(runtime, dims, dataA_reordered, dataB_reordered, cpuResult,
                              "matmul_coop_v6", "WG-Level Tiling (2x4) (FP16)",
                              {wgX, wgY, 1}, {subgroupSize * totalSubgroups, 1, 1});
            }
        } else {
        std::cout << "Cooperative Matrix not supported, skipping CoopMat tests." << std::endl;
        }
    }

    return 0;
}