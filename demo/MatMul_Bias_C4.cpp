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

// --- Helper Functions ---
uint32_t alignTo(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::vector<float> packMatrixA_C4(const std::vector<float>& src, uint32_t M, uint32_t K) {
    uint32_t K_aligned = alignTo(K, 4);
    uint32_t K_out = K_aligned / 4;
    std::vector<float> dst(K_out * M * 4, 0.0f);
    for (uint32_t k_out = 0; k_out < K_out; ++k_out) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < 4; ++i) {
                uint32_t k = k_out * 4 + i;
                if (k < K) dst[k_out * (M * 4) + m * 4 + i] = src[m * K + k];
            }
        }
    }
    return dst;
}

std::vector<float> unpackMatrixC_C4(const std::vector<float>& src, uint32_t M, uint32_t N) {
    uint32_t N_aligned = alignTo(N, 4);
    uint32_t N_out = N_aligned / 4;
    std::vector<float> dst(M * N, 0.0f);
    for (uint32_t n_out = 0; n_out < N_out; ++n_out) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < 4; ++i) {
                uint32_t n = n_out * 4 + i;
                if (n < N) dst[m * N + n] = src[n_out * (M * 4) + m * 4 + i];
            }
        }
    }
    return dst;
}

std::vector<float> packMatrixB_Coop(const std::vector<float>& src, uint32_t K, uint32_t N, uint32_t paddedK, uint32_t paddedN, uint32_t COOP_K, uint32_t COOP_N) {
    std::vector<float> dst(paddedK * paddedN, 0.0f);
    uint32_t tilesK = paddedK / COOP_K;
    uint32_t tilesN = paddedN / COOP_N;
    
    uint32_t dstOffset = 0;
    for (uint32_t tk = 0; tk < tilesK; ++tk) {
        for (uint32_t tn = 0; tn < tilesN; ++tn) {
            for (uint32_t row = 0; row < COOP_K; ++row) {
                for (uint32_t col = 0; col < COOP_N; ++col) {
                    uint32_t k = tk * COOP_K + row;
                    uint32_t n = tn * COOP_N + col;
                    if (k < K && n < N) dst[dstOffset] = src[k * N + n];
                    dstOffset++;
                }
            }
        }
    }
    return dst;
}

int main(int argc, char** argv) {
    try {
        VkContext ctx(false);
        if (!ctx.supportsFP16() || !ctx.supportsCoopMat()) {
            std::cerr << "Device does not support FP16 or Cooperative Matrix." << std::endl;
            return -1;
        }

        Precision precision = Precision::FP16;

        // 1. Define Dimensions
        uint32_t M = 128;
        uint32_t K = 2560;
        uint32_t N = 151936;

        if (argc > 1) M = std::atoi(argv[1]);
        if (argc > 2) K = std::atoi(argv[2]);
        if (argc > 3) N = std::atoi(argv[3]);

        std::cout << "MatMul Bias Demo: M=" << M << ", N=" << N << ", K=" << K << std::endl;

        uint32_t COOP_M = 64;
        uint32_t COOP_N = 32;
        uint32_t COOP_K = 16;

        uint32_t padM = alignTo(M, COOP_M);
        uint32_t padN = alignTo(N, COOP_N);
        uint32_t padK = alignTo(K, COOP_K);

        // 2. Prepare Host Data
        std::vector<float> hostA_raw(M * K);
        std::vector<float> hostB_raw(K * N);
        std::vector<float> hostBias(padN); // Bias is padded to match alignment
        
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        for(auto& v : hostA_raw) v = dis(gen);
        for(auto& v : hostB_raw) v = dis(gen);
        for(auto& v : hostBias)  v = dis(gen);

        // Pre-process Layouts
        std::vector<float> hostA_c4 = packMatrixA_C4(hostA_raw, M, K);
        std::vector<float> hostB_coop = packMatrixB_Coop(hostB_raw, K, N, padK, padN, COOP_K, COOP_N);

        // 3. Setup Runtime
        Runtime runtime(ctx);
        runtime.setPrecision(precision);
        runtime.enableTimeProfile();

        // 4. Create Tensors
        TensorSpec specA_C4{"A_C4", TensorScalarType::Float32, {static_cast<uint32_t>(hostA_c4.size())}, TensorUsage::Input};
        TensorSpec specA_Coop{"A_Coop", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
        TensorSpec specB_Coop{"B_Coop", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
        TensorSpec specBias{"Bias", TensorScalarType::Float32, {padN}, TensorUsage::Input};
        TensorSpec specResult_Coop{"Result_Coop", TensorScalarType::Float32, {padM, padN}, TensorUsage::Inter};
        uint32_t N_out = alignTo(N, 4) / 4;
        TensorSpec specResult_C4{"Result_C4", TensorScalarType::Float32, {N_out * M * 4}, TensorUsage::Output};

        Tensor* tA_C4 = runtime.createTensor(specA_C4);
        Tensor* tA_Coop = runtime.createTensor(specA_Coop);
        Tensor* tB_Coop = runtime.createTensor(specB_Coop);
        Tensor* tBias = runtime.createTensor(specBias);
        Tensor* tResult_Coop = runtime.createTensor(specResult_Coop);
        Tensor* tResult_C4 = runtime.createTensor(specResult_C4);

        // 5. Upload Data
        runtime.loadInput(*tA_C4, hostA_c4.data(), hostA_c4.size() * sizeof(float));
        runtime.loadInput(*tB_Coop, hostB_coop.data(), hostB_coop.size() * sizeof(float));
        runtime.loadInput(*tBias, hostBias.data(), hostBias.size() * sizeof(float));

        // 6. Create Operators
        
        // Op 1: C4 -> Coop (A)
        struct PushConstsX { uint M; uint K; uint padM; uint padK; };
        std::vector<uint8_t> pc1Data(sizeof(PushConstsX));
        PushConstsX pc1{M, K, padM, padK};
        std::memcpy(pc1Data.data(), &pc1, sizeof(PushConstsX));

        // Configurable Tile Sizes for Transfer
        // Use COOP dimensions for transfer tile sizes
        uint32_t transTileM = COOP_M;
        uint32_t transTileK = COOP_K;
        uint32_t transLocalX = ctx.getSubgroupSize() * 4;

        ComputeOpSpec op1Spec{
            "c4_to_coop", "shaders/spv", "c4_to_coop",
            {tA_C4}, {tA_Coop},
            {padK / transTileK, padM / transTileM, 1}, // Dynamic dispatch based on tile size
            pc1Data,
            {transLocalX, 1, 1}, // Local size
            {
                // ID 0, 1, 2 are reserved/overwritten by localSize in ComputeOp
                {3, transTileM},  // TILE_M
                {4, transTileK}   // TILE_K
            }
        };
        ComputeOp* op1 = runtime.createOp(op1Spec);

        // Op 2: MatMul + Bias (Coop)
        struct PushConstsMatMul { uint M; uint N; uint K; };
        std::vector<uint8_t> pc2Data(sizeof(PushConstsMatMul));
        PushConstsMatMul pc2{padM, padN, padK};
        std::memcpy(pc2Data.data(), &pc2, sizeof(PushConstsMatMul));

        ComputeOpSpec op2Spec{
            "matmul_coop_bias", 
            "shaders/spv", 
            "matmul_bias_coop_fully_packed", 
            {tA_Coop, tB_Coop, tBias}, 
            {tResult_Coop},
            {padN / COOP_N, padM / COOP_M, 1},
            pc2Data,
            {ctx.getSubgroupSize(), 1, 1},
            {{3, COOP_M}, {4, COOP_N}, {5, COOP_K}}
        };
        ComputeOp* op2 = runtime.createOp(op2Spec);

        // Op 3: Coop -> C4 (Result) + ReLU Fusion
        struct PushConstsY { uint M; uint N; uint padM; uint padN; };
        std::vector<uint8_t> pc3Data(sizeof(PushConstsY));
        PushConstsY pc3{M, N, padM, padN};
        std::memcpy(pc3Data.data(), &pc3, sizeof(PushConstsY));

        // Activation Mode: 0=None, 1=ReLU, 2=ReLU6
        int activationMode = 0;

        // Restore dynamic local size calculation
        uint32_t subgroupSize = ctx.getSubgroupSize();
        uint32_t targetThreadCount = 256;
        if (subgroupSize == 0) subgroupSize = 32; 
        uint32_t localX = subgroupSize;
        if (localX > targetThreadCount) localX = targetThreadCount;
        uint32_t localY = targetThreadCount / localX;
        if (localY == 0) localY = 1;

        ComputeOpSpec op3Spec{
            "coop_to_c4_relu", 
            "shaders/spv", 
            "coop_to_c4", // 使用修改后的 shader
            {tResult_Coop}, {tResult_C4},
            {padN / 32, padM / 32, 1}, // Restore original dispatch size
            pc3Data,
            {localX, localY, 1}, // Restore original local size
            {{3, activationMode}}     // Specialization Constant ID 3
        };
        ComputeOp* op3 = runtime.createOp(op3Spec);

        // 7. Execute & Benchmark
        runtime.beginRecord();
        runtime.enqueue(op1);
        runtime.enqueue(op2);
        runtime.enqueue(op3);
        runtime.endRecord();

        std::cout << "Warming up..." << std::endl;
        runtime.inference();

        std::cout << "Benchmarking (C4->Coop + MatMulBias + Coop->C4)..." << std::endl;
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

        // 8. Verify using GPU Reference
        std::vector<float> gpuResultPacked(tResult_C4->elementCount());
        runtime.loadOutput(*tResult_C4, gpuResultPacked.data(), gpuResultPacked.size() * sizeof(float));
        std::vector<float> gpuResult = unpackMatrixC_C4(gpuResultPacked, M, N);

        std::cout << "Computing Reference on GPU ..." << std::endl;
        std::vector<float> refResult(M * N);
        {
            Runtime refRuntime(ctx);
            refRuntime.setPrecision(precision);
            
            TensorSpec specA{"Ref_A", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
            TensorSpec specB{"Ref_B", TensorScalarType::Float32, {K, N}, TensorUsage::Input};
            TensorSpec specBiasRef{"Ref_Bias", TensorScalarType::Float32, {N}, TensorUsage::Input};
            TensorSpec specC{"Ref_C", TensorScalarType::Float32, {M, N}, TensorUsage::Output};
            
            Tensor* tA = refRuntime.createTensor(specA);
            Tensor* tB = refRuntime.createTensor(specB);
            Tensor* tBiasRef = refRuntime.createTensor(specBiasRef);
            Tensor* tC = refRuntime.createTensor(specC);
            
            refRuntime.loadInput(*tA, hostA_raw.data(), hostA_raw.size() * sizeof(float));
            refRuntime.loadInput(*tB, hostB_raw.data(), hostB_raw.size() * sizeof(float));
            // Note: hostBias is padded to padN, but naive shader expects N. 
            // We should upload only N elements or ensure shader handles padding.
            // Here we upload N elements from the start of hostBias.
            refRuntime.loadInput(*tBiasRef, hostBias.data(), N * sizeof(float));
            
            // [Modified] Added OffsetY to the struct
            struct { uint32_t M; uint32_t N; uint32_t K; uint32_t OffsetY; } dims = {M, N, K, 0};
            std::vector<uint8_t> pc(sizeof(dims));
            
            // Split into tiles along M to avoid TDR (Timeout Detection and Recovery)
            // We dispatch row-blocks sequentially.
            uint32_t groupsM = UP_DIV(M, 16);
            uint32_t groupsN = UP_DIV(N, 16);
            
            for (uint32_t gy = 0; gy < groupsM; ++gy) {
                // [Modified] Update OffsetY for current tile
                dims.OffsetY = gy * 16; 
                std::memcpy(pc.data(), &dims, sizeof(dims));

                ComputeOpSpec refOpSpec{
                    "ref_matmul_bias_tile_" + std::to_string(gy), 
                    "shaders/spv", 
                    "matmul_bias",
                    {tA, tB, tBiasRef}, {tC},
                    {groupsN, 1, 1}, // Dispatch 1 group in Y (16 rows)
                    pc, 
                    {16, 16, 1},
                };
                
                ComputeOp* refOp = refRuntime.createOp(refOpSpec);
                
                refRuntime.beginRecord();
                refRuntime.enqueue(refOp);
                refRuntime.endRecord();
                
                refRuntime.inference(); // Submit and wait for each tile
            }
            
            refRuntime.loadOutput(*tC, refResult.data(), refResult.size() * sizeof(float));

            // Apply Activation manually on CPU for reference to match the fused operator
            if (activationMode == 1) { // ReLU
                for (auto& v : refResult) {
                    if (v < 0.0f) v = 0.0f;
                }
            } else if (activationMode == 2) { // ReLU6
                for (auto& v : refResult) {
                    if (v < 0.0f) v = 0.0f;
                    if (v > 6.0f) v = 6.0f;
                }
            }
        }

        verifyFloatResult(gpuResult.data(), refResult.data(), M * N, 1e-2f);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}