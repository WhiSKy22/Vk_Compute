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

// --- Helper Functions (Same as MatMul_C4) ---

uint32_t alignTo(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::vector<float> packMatrixA_C4(const std::vector<float>& src, uint32_t M, uint32_t K) {
    uint32_t K_aligned = alignTo(K, 4);
    uint32_t K_out = K_aligned / 4;
    std::vector<float> dst(K_out * M * 4, 0.0f);
    for (uint32_t k_out = 0; k_out < K_out; ++k_out) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k_in = 0; k_in < 4; ++k_in) {
                uint32_t k = k_out * 4 + k_in;
                float val = (k < K) ? src[m * K + k] : 0.0f;
                dst[k_out * (M * 4) + m * 4 + k_in] = val;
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
            for (uint32_t n_in = 0; n_in < 4; ++n_in) {
                uint32_t n = n_out * 4 + n_in;
                if (n < N) {
                    dst[m * N + n] = src[n_out * (M * 4) + m * 4 + n_in];
                }
            }
        }
    }
    return dst;
}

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
                for (uint32_t col = 0; col < COOP_N; ++col) {
                    uint32_t srcCol = srcColStart + col;
                    float val = (srcRow < K && srcCol < N) ? src[srcRow * N + srcCol] : 0.0f;
                    dst[dstOffset + col] = val;
                }
                dstOffset += COOP_N;
            }
        }
    }
    return dst;
}

// --- Main ---

int main() {
    try {
        VkContext ctx(false); 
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

        uint32_t padM = alignTo(M, 64);
        uint32_t padN = alignTo(N, 64);
        uint32_t padK = alignTo(K, 16);

        // 2. Prepare Host Data
        std::vector<float> hostA_raw(M * K);
        std::vector<float> hostB_raw(K * N);
        
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        for(auto& v : hostA_raw) v = dis(gen);
        for(auto& v : hostB_raw) v = dis(gen);

        // CPU Pre-processing
        std::vector<float> hostA_c4 = packMatrixA_C4(hostA_raw, M, K);
        std::vector<float> hostB_coop = packMatrixB_Coop(hostB_raw, K, N, padK, padN);

        // 3. Setup Runtime
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        runtime.enableTimeProfile();

        // 4. Create Tensors
        TensorSpec specA_C4{"A_C4", TensorScalarType::Float32, {static_cast<uint32_t>(hostA_c4.size())}, TensorUsage::Input};
        TensorSpec specB_Coop{"B_Coop", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
        
        uint32_t N_aligned = alignTo(N, 4);
        TensorSpec specResult_C4{"Result_C4", TensorScalarType::Float32, {N_aligned/4 * M * 4}, TensorUsage::Output};

        Tensor* tA_C4 = runtime.createTensor(specA_C4);
        Tensor* tB_Coop = runtime.createTensor(specB_Coop);
        Tensor* tResult_C4 = runtime.createTensor(specResult_C4);

        runtime.loadInput(*tA_C4, hostA_c4.data(), hostA_c4.size() * sizeof(float));
        runtime.loadInput(*tB_Coop, hostB_coop.data(), hostB_coop.size() * sizeof(float));

        // 5. Create Fused Operator
        struct FusedPushConsts {
            uint32_t M; uint32_t N; uint32_t K;
            uint32_t padM; uint32_t padN; uint32_t padK;
        } pcFused = {M, N, K, padM, padN, padK};

        std::vector<uint8_t> pcData(sizeof(pcFused));
        std::memcpy(pcData.data(), &pcFused, sizeof(pcFused));

        ComputeOpSpec fusedOpSpec{
            "matmul_fused_c4",
            "shaders/spv",
            "matmul_fused_c4",
            {tA_C4, tB_Coop},       // Inputs
            {tResult_C4},           // Output
            {padN / 64, padM / 64, 1}, // Dispatch: One workgroup per 64x64 tile
            pcData,
            {64, 1, 1} // Local Size: 64
        };
        ComputeOp* fusedOp = runtime.createOp(fusedOpSpec);

        // 6. Record & Benchmark
        runtime.beginRecord();
        runtime.enqueue(fusedOp);
        runtime.endRecord();

        std::cout << "Warming up..." << std::endl;
        runtime.inference();

        std::cout << "Benchmarking Fused Kernel..." << std::endl;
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

        // 7. Verify
        std::vector<float> resultC4(tResult_C4->elementCount());
        runtime.loadOutput(*tResult_C4, resultC4.data(), resultC4.size() * sizeof(float));
        
        std::vector<float> resultRaw = unpackMatrixC_C4(resultC4, M, N);

        std::cout << "Computing Reference (GPU Naive)..." << std::endl;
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