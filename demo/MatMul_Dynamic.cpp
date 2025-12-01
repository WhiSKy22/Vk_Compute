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

// Unpad matrix to retrieve original data (for verification)
std::vector<float> unpadMatrix(const std::vector<float>& src, uint32_t M, uint32_t N, uint32_t paddedM, uint32_t paddedN) {
    std::vector<float> dst(M * N);
    for (uint32_t r = 0; r < M; ++r) {
        std::memcpy(dst.data() + r * N, src.data() + r * paddedN, N * sizeof(float));
    }
    return dst;
}

// Pad a matrix with zeros to match aligned dimensions (Host side helper for B)
std::vector<float> padMatrixHost(const std::vector<float>& src, uint32_t M, uint32_t N, uint32_t paddedM, uint32_t paddedN) {
    std::vector<float> dst(paddedM * paddedN, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        std::memcpy(dst.data() + r * paddedN, src.data() + r * N, N * sizeof(float));
    }
    return dst;
}

// Pack Matrix B into tiles for CoopMat consumption
std::vector<float> packMatrixB(const std::vector<float>& src, uint32_t paddedK, uint32_t paddedN) {
    const uint32_t COOP_K = 16;
    const uint32_t COOP_N = 64;
    
    std::vector<float> dst(paddedK * paddedN);
    uint32_t tilesK = paddedK / COOP_K;
    uint32_t tilesN = paddedN / COOP_N;
    
    uint32_t dstOffset = 0;
    
    for (uint32_t tk = 0; tk < tilesK; ++tk) {
        for (uint32_t tn = 0; tn < tilesN; ++tn) {
            for (uint32_t row = 0; row < COOP_K; ++row) {
                uint32_t srcRow = tk * COOP_K + row;
                uint32_t srcColStart = tn * COOP_N;
                uint32_t srcIdx = srcRow * paddedN + srcColStart;
                std::memcpy(dst.data() + dstOffset, src.data() + srcIdx, COOP_N * sizeof(float));
                dstOffset += COOP_N;
            }
        }
    }
    return dst;
}

int main() {
    try {
        VkContext ctx(false); 
        if (!ctx.supportsFP16() || !ctx.supportsCoopMat()) {
            std::cerr << "Device does not support FP16 or Cooperative Matrix." << std::endl;
            return -1;
        }

        std::cout << "GPU: " << ctx.physicalDevice() << std::endl;

        // 1. Define Arbitrary Dimensions
        uint32_t M = 3000; 
        uint32_t N = 3000;
        uint32_t K = 3000;

        std::cout << "Problem Size: M=" << M << ", N=" << N << ", K=" << K << std::endl;

        // 2. Calculate Padded Dimensions
        uint32_t padM = alignTo(M, 64);
        uint32_t padN = alignTo(N, 64);
        uint32_t padK = alignTo(K, 16);

        std::cout << "Padded Size:  M=" << padM << ", N=" << padN << ", K=" << padK << std::endl;

        // 3. Prepare Host Data
        std::vector<float> hostA(M * K);
        std::vector<float> hostB(K * N);
        
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        for(auto& v : hostA) v = dis(gen);
        for(auto& v : hostB) v = dis(gen);

        // B is Static: Pad AND Pack it once on Host
        std::vector<float> hostB_padded = padMatrixHost(hostB, K, N, padK, padN);
        std::vector<float> hostB_packed = packMatrixB(hostB_padded, padK, padN);

        // 4. Setup Runtime
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);

        // 5. Create Tensors
        // A_Raw: The original input (MxK)
        TensorSpec specA_Raw{"A_Raw", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
        // A_Padded: The intermediate padded tensor (padMxpadK)
        TensorSpec specA_Padded{"A_Padded", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
        
        TensorSpec specB{"B", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
        TensorSpec specC{"C", TensorScalarType::Float32, {padM, padN}, TensorUsage::Output};

        Tensor* tensorA_Raw = runtime.createTensor(specA_Raw);
        Tensor* tensorA_Padded = runtime.createTensor(specA_Padded);
        Tensor* tensorB = runtime.createTensor(specB);
        Tensor* tensorC = runtime.createTensor(specC);

        // 6. Upload Data
        // Upload Raw A (simulating input from previous stage)
        runtime.loadInput(*tensorA_Raw, hostA.data(), hostA.size() * sizeof(float));
        // Upload Packed B
        runtime.loadInput(*tensorB, hostB_packed.data(), hostB_packed.size() * sizeof(float));

        // 7. Create Operators

        // --- Op 1: Pad & Pack (A_Raw -> A_Packed) ---
        // New Shader: pad_pack_matrix_fp16.comp
        struct PadPushConsts {
            uint32_t srcM; uint32_t srcK; uint32_t dstM; uint32_t dstK;
        } padPC = {M, K, padM, padK};
        
        std::vector<uint8_t> padPCData(sizeof(padPC));
        std::memcpy(padPCData.data(), &padPC, sizeof(padPC));

        ComputeOpSpec padOpSpec{
            "pad_pack_matrix",
            "shaders/spv",
            "pad_pack_matrix", // Maps to pad_pack_matrix_fp16.spv
            {tensorA_Raw},     // Input
            {tensorA_Padded},  // Output (Now this contains Packed data)
            {padK / 16, padM / 64, 1}, // Dispatch: One workgroup per 64x16 tile
            padPCData,
            {16, 8, 1} // Local Size: 128 threads
        };
        ComputeOp* opPad = runtime.createOp(padOpSpec);

        // --- Op 2: MatMul Fully Packed (A_Packed * B_Packed -> C) ---
        // New Shader: matmul_coop_fully_packed_fp16.comp
        struct MatMulPushConsts {
            uint32_t M; uint32_t N; uint32_t K;
        } mmPC = {padM, padN, padK};

        std::vector<uint8_t> mmPCData(sizeof(mmPC));
        std::memcpy(mmPCData.data(), &mmPC, sizeof(mmPC));

        ComputeOpSpec mmOpSpec{
            "matmul_fully_packed",
            "shaders/spv",
            "matmul_coop_fully_packed",
            {tensorA_Padded, tensorB},
            {tensorC},
            {padN / 64, padM / 64, 1},
            mmPCData,
            {ctx.getSubgroupSize(), 1, 1}
        };
        ComputeOp* opMatMul = runtime.createOp(mmOpSpec);

        // 8. Record & Benchmark
        // We record BOTH operations into the same command buffer
        runtime.beginRecord();
        runtime.enqueue(opPad);
        runtime.enqueue(opMatMul);
        runtime.endRecord();

        std::cout << "Warming up..." << std::endl;
        runtime.inference();

        std::cout << "Benchmarking (Pad&Pack + MatMul)..." << std::endl;
        int iterations = 20;
        auto start = std::chrono::high_resolution_clock::now();
        for(int i=0; i<iterations; ++i) {
            runtime.inference();
        }
        auto end = std::chrono::high_resolution_clock::now();
        
        double elapsedMs = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
        
        // GFLOPS calculation still based on useful work (M*N*K)
        double gflops = (2.0 * M * N * K) / (elapsedMs * 1e6);
        
        std::cout << "Avg Time: " << elapsedMs << " ms" << std::endl;
        std::cout << "Performance (Effective, including Pad overhead): " << gflops << " GFLOPS" << std::endl;

        // 9. Verify
        std::vector<float> resultPadded(padM * padN);
        runtime.loadOutput(*tensorC, resultPadded.data(), resultPadded.size() * sizeof(float));
        
        std::vector<float> result = unpadMatrix(resultPadded, M, N, padM, padN);
        
        float ref = 0.0f;
        for(int k=0; k<K; ++k) ref += hostA[k] * hostB[k * N];
        
        std::cout << "Verification (C[0,0]): GPU=" << result[0] << ", CPU_Ref=" << ref << std::endl;
        if (std::abs(result[0] - ref) / (std::abs(ref) + 1e-5) > 0.05) {
            std::cout << "WARNING: Result mismatch likely!" << std::endl;
        } else {
            std::cout << "Verification Passed (Spot Check)." << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}