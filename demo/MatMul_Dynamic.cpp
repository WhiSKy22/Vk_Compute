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

struct MatMulDims {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

// Align value to the nearest multiple of alignment
uint32_t alignTo(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// [Removed] Unpad matrix on CPU is no longer needed for the main path
// std::vector<float> unpadMatrix(...) { ... }

// Pad a matrix with zeros to match aligned dimensions (Host side helper for B)
// ...existing code...
std::vector<float> padMatrixHost(const std::vector<float>& src, uint32_t M, uint32_t N, uint32_t paddedM, uint32_t paddedN) {
    std::vector<float> dst(paddedM * paddedN, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        std::memcpy(dst.data() + r * paddedN, src.data() + r * N, N * sizeof(float));
    }
    return dst;
}

// Pack Matrix B into tiles for CoopMat consumption
// ...existing code...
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
        uint32_t M = 4000;
        uint32_t N = 4000;
        uint32_t K = 4000;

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
        runtime.enableTimeProfile();

        // 5. Create Tensors
        // A_Raw: The original input (MxK)
        TensorSpec specA_Raw{"A_Raw", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
        // A_Padded: The intermediate padded tensor (padMxpadK)
        TensorSpec specA_Padded{"A_Padded", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
        
        TensorSpec specB{"B", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
        
        // C_Padded: Intermediate result from MatMul (padM x padN)
        TensorSpec specC_Padded{"C_Padded", TensorScalarType::Float32, {padM, padN}, TensorUsage::Inter};
        
        // C_Final: The final unpadded output (M x N)
        TensorSpec specC_Final{"C_Final", TensorScalarType::Float32, {M, N}, TensorUsage::Output};

        Tensor* tensorA_Raw = runtime.createTensor(specA_Raw);
        Tensor* tensorA_Padded = runtime.createTensor(specA_Padded);
        Tensor* tensorB = runtime.createTensor(specB);
        Tensor* tensorC_Padded = runtime.createTensor(specC_Padded);
        Tensor* tensorC_Final = runtime.createTensor(specC_Final);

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

        // --- Op 2: MatMul Fully Packed (A_Packed * B_Packed -> C_Padded) ---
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
            {tensorC_Padded},
            {padN / 64, padM / 64, 1},
            mmPCData,
            {ctx.getSubgroupSize(), 1, 1}
        };
        ComputeOp* opMatMul = runtime.createOp(mmOpSpec);

        // --- Op 3: Unpad (C_Padded -> C_Final) ---
        // New Shader: unpad_matrix_fp16.comp
        struct UnpadPushConsts {
            uint32_t srcM; uint32_t srcN; uint32_t dstM; uint32_t dstN;
        } unpadPC = {padM, padN, M, N};

        std::vector<uint8_t> unpadPCData(sizeof(unpadPC));
        std::memcpy(unpadPCData.data(), &unpadPC, sizeof(unpadPC));

        ComputeOpSpec unpadOpSpec{
            "unpad_matrix",
            "shaders/spv",
            "unpad_matrix", // Maps to unpad_matrix_fp16.spv
            {tensorC_Padded}, // Input
            {tensorC_Final},  // Output
            {UP_DIV(N, 16), UP_DIV(M, 16), 1}, // Dispatch
            unpadPCData,
            {16, 16, 1} // Local Size
        };
        ComputeOp* opUnpad = runtime.createOp(unpadOpSpec);

        // 8. Record & Benchmark
        // We record ALL operations into the same command buffer
        runtime.beginRecord();
        runtime.enqueue(opPad);
        runtime.enqueue(opMatMul);
        runtime.enqueue(opUnpad); // Include Unpad in the pipeline
        runtime.endRecord();

        std::cout << "Warming up..." << std::endl;
        runtime.inference();

        std::cout << "Benchmarking (Pad&Pack + MatMul + Unpad)..." << std::endl;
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
        std::cout << "Performance (Effective, including Pad/Unpad overhead): " << gflops << " GFLOPS" << std::endl;

        runtime.showPerf();

        // 9. Verify
        // Download the final unpadded result directly
        std::vector<float> result(M * N);
        runtime.loadOutput(*tensorC_Final, result.data(), result.size() * sizeof(float));
        
        // Calculate reference using Naive FP32 Shader on GPU
        std::cout << "Computing Reference using Naive FP16 Shader..." << std::endl;
        std::vector<float> refResult(M * N);
        {
            // Create a temporary runtime for reference calculation
            Runtime refRuntime(ctx);
            refRuntime.setPrecision(Precision::FP16);

            TensorSpec specA{"Ref_A", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
            TensorSpec specB{"Ref_B", TensorScalarType::Float32, {K, N}, TensorUsage::Input};
            TensorSpec specC{"Ref_C", TensorScalarType::Float32, {M, N}, TensorUsage::Output};

            Tensor* tA = refRuntime.createTensor(specA);
            Tensor* tB = refRuntime.createTensor(specB);
            Tensor* tC = refRuntime.createTensor(specC);

            refRuntime.loadInput(*tA, hostA.data(), hostA.size() * sizeof(float));
            refRuntime.loadInput(*tB, hostB.data(), hostB.size() * sizeof(float));

            MatMulDims dims{M, N, K};
            std::vector<uint8_t> pc(sizeof(dims));
            std::memcpy(pc.data(), &dims, sizeof(dims));

            uint32_t localX = 16;
            uint32_t localY = 16;
            
            ComputeOpSpec refOpSpec{
                "ref_matmul",
                "shaders/spv",
                "matmul", // Uses the standard naive matmul shader
                {tA, tB},
                {tC},
                {UP_DIV(N, localX), UP_DIV(M, localY), 1},
                pc,
                {localX, localY, 1}
            };

            ComputeOp* refOp = refRuntime.createOp(refOpSpec);
            
            refRuntime.beginRecord();
            refRuntime.enqueue(refOp);
            refRuntime.endRecord();

            refRuntime.inference();

            refRuntime.loadOutput(*tC, refResult.data(), refResult.size() * sizeof(float));
        }

        // Verify results (FP16 vs FP32 reference, using 5% tolerance)
        verifyFloatResult(result.data(), refResult.data(), result.size(), 0.05f);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}