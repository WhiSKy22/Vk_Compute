#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <chrono>
#include <cstring>
#include <cmath>
#include <random>
#include <algorithm>

using namespace vkcompute;

// Align value to the nearest multiple of alignment
uint32_t alignTo(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// CPU Helper: Pack A (MxK) -> A_C4 (K/4 x M x 4)
std::vector<float> packMatrixA_C4(const std::vector<float>& src, uint32_t M, uint32_t K) {
    // Assume K is divisible by 4 for simplicity in this demo, or we pad K to 4
    uint32_t K_aligned = alignTo(K, 4);
    uint32_t K_out = K_aligned / 4;
    
    std::vector<float> dst(K_out * M * 4, 0.0f);
    
    for (uint32_t k_out = 0; k_out < K_out; ++k_out) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k_in = 0; k_in < 4; ++k_in) {
                uint32_t k = k_out * 4 + k_in;
                float val = 0.0f;
                if (k < K) {
                    val = src[m * K + k]; // Src is Row-Major (MxK)
                }
                // Dst Index: k_out * (M*4) + m*4 + k_in
                dst[k_out * (M * 4) + m * 4 + k_in] = val;
            }
        }
    }
    return dst;
}

// CPU Helper: Unpack C_C4 (N/4 x M x 4) -> C (MxN)
std::vector<float> unpackMatrixC_C4(const std::vector<float>& src, uint32_t M, uint32_t N) {
    uint32_t N_aligned = alignTo(N, 4);
    uint32_t N_out = N_aligned / 4;
    
    std::vector<float> dst(M * N, 0.0f);
    
    for (uint32_t n_out = 0; n_out < N_out; ++n_out) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n_in = 0; n_in < 4; ++n_in) {
                uint32_t n = n_out * 4 + n_in;
                if (n < N) {
                    // Src Index: n_out * (M*4) + m*4 + n_in
                    float val = src[n_out * (M * 4) + m * 4 + n_in];
                    dst[m * N + n] = val;
                }
            }
        }
    }
    return dst;
}

// CPU Helper: Pack B (KxN) -> B_Coop (K_pad/16 x N_pad/64 x 16 x 64)
// This is identical to the previous packMatrixB, just ensuring padding logic matches
std::vector<float> packMatrixB_Coop(const std::vector<float>& src, uint32_t K, uint32_t N, uint32_t paddedK, uint32_t paddedN) {
    const uint32_t COOP_K = 16;
    const uint32_t COOP_N = 64;
    
    std::vector<float> dst(paddedK * paddedN, 0.0f);
    uint32_t tilesK = paddedK / COOP_K;
    uint32_t tilesN = paddedN / COOP_N;
    
    uint32_t dstOffset = 0;
    
    for (uint32_t tk = 0; tk < tilesK; ++tk) {
        for (uint32_t tn = 0; tn < tilesN; ++tn) {
            for (uint32_t row = 0; row < COOP_K; ++row) {
                uint32_t srcRow = tk * COOP_K + row;
                uint32_t srcColStart = tn * COOP_N;
                
                // Copy 64 elements (COOP_N)
                for (uint32_t col = 0; col < COOP_N; ++col) {
                    uint32_t srcCol = srcColStart + col;
                    float val = 0.0f;
                    if (srcRow < K && srcCol < N) {
                        val = src[srcRow * N + srcCol];
                    }
                    dst[dstOffset + col] = val;
                }
                dstOffset += COOP_N;
            }
        }
    }
    return dst;
}

int main() {
    try {
        VkContext ctx(false);
        std::cout << "Device subgroup size is " << ctx.getSubgroupSize() << "." << std::endl;
        if (!ctx.supportsFP16() || !ctx.supportsCoopMat()) {
            std::cerr << "Device does not support FP16 or Cooperative Matrix." << std::endl;
            return -1;
        }

        std::cout << "GPU: " << ctx.physicalDevice() << std::endl;

        // 1. Define Dimensions
        uint32_t M = 4000;
        uint32_t N = 4000;
        uint32_t K = 4000;

        std::cout << "Problem Size: M=" << M << ", N=" << N << ", K=" << K << std::endl;

        // 2. Calculate Padded Dimensions for CoopMat
        uint32_t padM = alignTo(M, 64);
        uint32_t padN = alignTo(N, 64);
        uint32_t padK = alignTo(K, 16);

        std::cout << "Padded Size:  M=" << padM << ", N=" << padN << ", K=" << padK << std::endl;

        // 3. Prepare Host Data
        std::vector<float> hostA_raw(M * K);
        std::vector<float> hostB_raw(K * N);
        
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        for(auto& v : hostA_raw) v = dis(gen);
        for(auto& v : hostB_raw) v = dis(gen);

        // CPU Pre-processing
        // A: Raw -> C4
        std::vector<float> hostA_c4 = packMatrixA_C4(hostA_raw, M, K);
        // B: Raw -> Coop (Packed)
        std::vector<float> hostB_coop = packMatrixB_Coop(hostB_raw, K, N, padK, padN);

        // 4. Setup Runtime
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        runtime.enableTimeProfile();

        // 5. Create Tensors
        // A_C4: Input in C4 layout
        // Size: K_out * M * 4. Since K_out = align(K,4)/4, size is approx M*K.
        // We use the size of the vector we created.
        TensorSpec specA_C4{"A_C4", TensorScalarType::Float32, {static_cast<uint32_t>(hostA_c4.size())}, TensorUsage::Input};
        
        // A_Coop: Intermediate packed layout
        TensorSpec specA_Coop{"A_Coop", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
        
        // B_Coop: Input packed layout
        TensorSpec specB_Coop{"B_Coop", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
        
        // Result_Coop: Intermediate result
        TensorSpec specResult_Coop{"Result_Coop", TensorScalarType::Float32, {padM, padN}, TensorUsage::Inter};
        
        // Result_C4: Final Output in C4 layout
        // Size: N_out * M * 4
        uint32_t N_aligned = alignTo(N, 4);
        TensorSpec specResult_C4{"Result_C4", TensorScalarType::Float32, {N_aligned/4 * M * 4}, TensorUsage::Output};

        Tensor* tA_C4 = runtime.createTensor(specA_C4);
        Tensor* tA_Coop = runtime.createTensor(specA_Coop);
        Tensor* tB_Coop = runtime.createTensor(specB_Coop);
        Tensor* tResult_Coop = runtime.createTensor(specResult_Coop);
        Tensor* tResult_C4 = runtime.createTensor(specResult_C4);

        // 6. Upload Data
        runtime.loadInput(*tA_C4, hostA_c4.data(), hostA_c4.size() * sizeof(float));
        runtime.loadInput(*tB_Coop, hostB_coop.data(), hostB_coop.size() * sizeof(float));

        // 7. Create Operators

        // --- Op 1: Transform A (C4 -> Coop) ---
        struct TransformPushConsts {
            uint32_t M; uint32_t K; uint32_t padM; uint32_t padK;
        } pc1 = {M, K, padM, padK};
        
        std::vector<uint8_t> pc1Data(sizeof(pc1));
        std::memcpy(pc1Data.data(), &pc1, sizeof(pc1));

        ComputeOpSpec op1Spec{
            "A_c4_to_coop",
            "shaders/spv",
            "c4_to_coop",
            {tA_C4},     // Input
            {tA_Coop},   // Output
            {padK / 16, padM / 64, 1}, // Dispatch
            pc1Data,
            {ctx.getSubgroupSize() * 4, 1, 1}, // Local Size
            {
                {3, 64}, // TILE_M
                {4, 16}  // TILE_K
            }
        };
        ComputeOp* op1 = runtime.createOp(op1Spec);

        // --- Op 2: MatMul (Coop * Coop -> Coop) ---
        struct MatMulPushConsts {
            uint32_t M; uint32_t N; uint32_t K;
        } pc2 = {padM, padN, padK};

        std::vector<uint8_t> pc2Data(sizeof(pc2));
        std::memcpy(pc2Data.data(), &pc2, sizeof(pc2));

        ComputeOpSpec op2Spec{
            "matmul_coop",
            "shaders/spv",
            "matmul_coop_fully_packed",
            {tA_Coop, tB_Coop},
            {tResult_Coop},
            {padN / 64, padM / 64, 1},
            pc2Data,
            {ctx.getSubgroupSize(), 1, 1}
        };
        ComputeOp* op2 = runtime.createOp(op2Spec);

        // --- Op 3: Transform Result (Coop -> C4) ---
        struct TransformOutPushConsts {
            uint32_t M; uint32_t N; uint32_t padM; uint32_t padN;
        } pc3 = {M, N, padM, padN};

        std::vector<uint8_t> pc3Data(sizeof(pc3));
        std::memcpy(pc3Data.data(), &pc3, sizeof(pc3));

        uint32_t N_out = alignTo(N, 4) / 4;

        uint32_t dispatchX = UP_DIV(N_out, 32);
        uint32_t dispatchY = UP_DIV(M, 32);

        // 动态计算 Local Size
        // 目标：总线程数保持 256 (32x8 的原始配置)，但让 X 维度对齐 SubgroupSize
        uint32_t subgroupSize = ctx.getSubgroupSize();
        uint32_t targetThreadCount = 256;
        
        // 确保 subgroupSize 是合理的 (防止获取失败返回0的情况)
        if (subgroupSize == 0) subgroupSize = 32; 

        uint32_t localX = subgroupSize;
        // 如果 subgroupSize > 256 (极少见)，则限制为 256
        if (localX > targetThreadCount) localX = targetThreadCount;
        
        uint32_t localY = targetThreadCount / localX;
        // 确保至少为 1
        if (localY == 0) localY = 1;

        ComputeOpSpec op3Spec{
            "Result_coop_to_c4",
            "shaders/spv",
            "coop_to_c4", // 确保重新编译了 shader
            {tResult_Coop}, // Input
            {tResult_C4},   // Output
            {dispatchX, dispatchY, 1}, 
            pc3Data,
            {localX, localY, 1} // 这里传入动态计算的值
        };
        ComputeOp* op3 = runtime.createOp(op3Spec);

        // 8. Record & Benchmark
        runtime.beginRecord();
        runtime.enqueue(op1);
        runtime.enqueue(op2);
        runtime.enqueue(op3);
        runtime.endRecord();

        std::cout << "Warming up..." << std::endl;
        runtime.inference();

        std::cout << "Benchmarking (C4->Coop + MatMul + Coop->C4)..." << std::endl;
        int iterations = 20;
        auto start = std::chrono::high_resolution_clock::now();
        for(int i=0; i<iterations; ++i) {
            runtime.inference();
        }
        auto end = std::chrono::high_resolution_clock::now();
        
        double elapsedMs = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
        double gflops = (2.0 * M * N * K) / (elapsedMs * 1e6);
        
        std::cout << "Avg Time: " << elapsedMs << " ms" << std::endl;
        std::cout << "Performance: " << gflops << " GFLOPS" << std::endl;

        runtime.showPerf();

        std::cout << "\nLayout Transform Bandwidth Analysis:" << std::endl;
        auto stats = runtime.getPerfStats();
        for (const auto& stat : stats) {
            if (stat.name == "A_c4_to_coop") {
                // Op1: Read A_C4 -> Write A_Coop
                // Bandwidth = (Read Bytes + Write Bytes) / Time
                double totalBytes = (double)tA_C4->size() + (double)tA_Coop->size();
                double gb = totalBytes / (1024.0 * 1024.0 * 1024.0);
                double sec = stat.durationMs / 1000.0;
                std::cout << "  [A_c4_to_coop]      Time: " << stat.durationMs << " ms, BW: " 
                          << (gb / sec) << " GB/s" << std::endl;
            } 
            else if (stat.name == "Result_coop_to_c4") {
                // Op3: Read Result_Coop -> Write Result_C4
                double totalBytes = (double)tResult_Coop->size() + (double)tResult_C4->size();
                double gb = totalBytes / (1024.0 * 1024.0 * 1024.0);
                double sec = stat.durationMs / 1000.0;
                std::cout << "  [Result_coop_to_c4] Time: " << stat.durationMs << " ms, BW: " 
                          << (gb / sec) << " GB/s" << std::endl;
            }
        }
        std::cout << "----------------------------------------" << std::endl;

        // 9. Verify
        std::vector<float> resultC4(tResult_C4->elementCount());
        runtime.loadOutput(*tResult_C4, resultC4.data(), resultC4.size() * sizeof(float));
        
        // Unpack C4 back to Raw for verification
        std::vector<float> resultRaw = unpackMatrixC_C4(resultC4, M, N);

        // Compute Reference (CPU or GPU Naive)
        // For speed, let's use the GPU Naive reference from previous demo logic
        std::cout << "Computing Reference..." << std::endl;
        std::vector<float> refResult(M * N);
        {
            Runtime refRuntime(ctx);
            refRuntime.setPrecision(Precision::FP16);
            TensorSpec specA{"Ref_A", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
            TensorSpec specB{"Ref_B", TensorScalarType::Float32, {K, N}, TensorUsage::Input};
            TensorSpec specC{"Ref_C", TensorScalarType::Float32, {M, N}, TensorUsage::Output};
            Tensor* tA = refRuntime.createTensor(specA);
            Tensor* tB = refRuntime.createTensor(specB);
            Tensor* tC = refRuntime.createTensor(specC);
            refRuntime.loadInput(*tA, hostA_raw.data(), hostA_raw.size() * sizeof(float));
            refRuntime.loadInput(*tB, hostB_raw.data(), hostB_raw.size() * sizeof(float));
            
            struct { uint32_t M; uint32_t N; uint32_t K; } dims = {M, N, K};
            std::vector<uint8_t> pc(sizeof(dims));
            std::memcpy(pc.data(), &dims, sizeof(dims));
            
            ComputeOpSpec refOpSpec{
                "ref_matmul", "shaders/spv", "matmul",
                {tA, tB}, {tC},
                {UP_DIV(N, 16), UP_DIV(M, 16), 1}, pc, {16, 16, 1}
            };
            ComputeOp* refOp = refRuntime.createOp(refOpSpec);
            refRuntime.beginRecord(); refRuntime.enqueue(refOp); refRuntime.endRecord();
            refRuntime.inference();
            refRuntime.loadOutput(*tC, refResult.data(), refResult.size() * sizeof(float));
        }

        verifyFloatResult(resultRaw.data(), refResult.data(), resultRaw.size(), 0.05f);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}