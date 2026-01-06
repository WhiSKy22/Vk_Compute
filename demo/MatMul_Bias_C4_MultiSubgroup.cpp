#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <chrono>
#include <cstring>
#include <cmath>
#include <random>
#include <algorithm>
#include <iomanip>
#include <sstream>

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

enum class ShaderMode {
    SingleSubgroup, // 1 Subgroup per Workgroup (64x64 tile)
    MultiSubgroup   // 4 Subgroups per Workgroup (128x128 tile)
};

struct PerfResult {
    double avgTimeMs;
    double gflops;
    bool verified;
};

PerfResult runBenchmark(VkContext& ctx, 
                        uint32_t M, uint32_t N, uint32_t K, 
                        ShaderMode mode,
                        const std::vector<float>& hostA_raw,
                        const std::vector<float>& hostB_raw,
                        const std::vector<float>& hostBias_raw,
                        bool verify = false) {
    // Align to 128 for both modes to ensure fair comparison and compatibility with MultiSubgroup
    uint32_t padM = alignTo(M, 128);
    uint32_t padN = alignTo(N, 128);
    uint32_t padK = alignTo(K, 16);

    // Pre-process Layouts
    std::vector<float> hostA_c4 = packMatrixA_C4(hostA_raw, M, K);
    std::vector<float> hostB_coop = packMatrixB_Coop(hostB_raw, K, N, padK, padN);
    
    // Pad Bias
    std::vector<float> hostBias = hostBias_raw;
    hostBias.resize(padN, 0.0f);

    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);
    // runtime.enableTimeProfile(); // Optional: enable for detailed profiling

    // Create Tensors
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

    // Upload Data
    runtime.loadInput(*tA_C4, hostA_c4.data(), hostA_c4.size() * sizeof(float));
    runtime.loadInput(*tB_Coop, hostB_coop.data(), hostB_coop.size() * sizeof(float));
    runtime.loadInput(*tBias, hostBias.data(), hostBias.size() * sizeof(float));

    // --- Op 1: C4 -> Coop (A) ---
    struct PushConstsX { uint M; uint K; uint padM; uint padK; };
    std::vector<uint8_t> pc1Data(sizeof(PushConstsX));
    PushConstsX pc1{M, K, padM, padK};
    std::memcpy(pc1Data.data(), &pc1, sizeof(PushConstsX));

    ComputeOpSpec op1Spec{
        "c4_to_coop", "shaders/spv", "c4_to_coop",
        {tA_C4}, {tA_Coop},
        {padK / 16, padM / 64, 1}, pc1Data,
        {ctx.getSubgroupSize() * 4, 1, 1}, // Local Size
        {
            {3, 64},
        }
    };
    ComputeOp* op1 = runtime.createOp(op1Spec);

    // --- Op 2: MatMul + Bias ---
    struct PushConstsMatMul { uint M; uint N; uint K; };
    std::vector<uint8_t> pc2Data(sizeof(PushConstsMatMul));
    PushConstsMatMul pc2{padM, padN, padK};
    std::memcpy(pc2Data.data(), &pc2, sizeof(PushConstsMatMul));

    ComputeOpSpec op2Spec;
    if (mode == ShaderMode::SingleSubgroup) {
        op2Spec = {
            "matmul_coop_bias_single", 
            "shaders/spv", 
            "matmul_bias_coop_fully_packed", 
            {tA_Coop, tB_Coop, tBias}, 
            {tResult_Coop},
            {padN / 64, padM / 64, 1}, // 64x64 per WG
            pc2Data,
            {ctx.getSubgroupSize(), 1, 1} // 1 Subgroup
        };
    } else {
        op2Spec = {
            "matmul_coop_bias_multi", 
            "shaders/spv", 
            "matmul_bias_coop_multisubgroup", 
            {tA_Coop, tB_Coop, tBias}, 
            {tResult_Coop},
            {padN / 128, padM / 128, 1}, // 128x128 per WG
            pc2Data,
            {ctx.getSubgroupSize(), 4, 1} // 4 Subgroups (2x2)
        };
    }
    ComputeOp* op2 = runtime.createOp(op2Spec);

    // --- Op 3: Coop -> C4 (Result) ---
    struct PushConstsY { uint M; uint N; uint padM; uint padN; };
    std::vector<uint8_t> pc3Data(sizeof(PushConstsY));
    PushConstsY pc3{M, N, padM, padN};
    std::memcpy(pc3Data.data(), &pc3, sizeof(PushConstsY));

    uint32_t subgroupSize = ctx.getSubgroupSize();
    uint32_t targetThreadCount = 256;
    if (subgroupSize == 0) subgroupSize = 32; 
    uint32_t localX = subgroupSize;
    if (localX > targetThreadCount) localX = targetThreadCount;
    uint32_t localY = targetThreadCount / localX;
    if (localY == 0) localY = 1;

    ComputeOpSpec op3Spec{
        "coop_to_c4", "shaders/spv", "coop_to_c4",
        {tResult_Coop}, {tResult_C4},
        {padN / 32, padM / 32, 1}, pc3Data,
        {localX, localY, 1}
    };
    ComputeOp* op3 = runtime.createOp(op3Spec);

    // --- Execution ---
    runtime.beginRecord();
    runtime.enqueue(op1);
    runtime.enqueue(op2);
    runtime.enqueue(op3);
    runtime.endRecord();

    // Warmup
    runtime.inference();

    // Benchmark
    int iterations = 20;
    auto start = std::chrono::high_resolution_clock::now();
    for(int i=0; i<iterations; ++i) {
        runtime.inference();
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    double elapsedMs = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
    double gflops = (2.0 * M * N * K) / (elapsedMs * 1e6);

    bool passed = true;
    if (verify) {
        std::vector<float> gpuResultPacked(tResult_C4->elementCount());
        runtime.loadOutput(*tResult_C4, gpuResultPacked.data(), gpuResultPacked.size() * sizeof(float));
        std::vector<float> gpuResult = unpackMatrixC_C4(gpuResultPacked, M, N);

        // Compute Reference
        Runtime refRuntime(ctx);
        refRuntime.setPrecision(Precision::FP16);
        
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
        refRuntime.loadInput(*tBiasRef, hostBias_raw.data(), N * sizeof(float));
        
        struct { uint32_t M; uint32_t N; uint32_t K; } dims = {M, N, K};
        std::vector<uint8_t> pc(sizeof(dims));
        std::memcpy(pc.data(), &dims, sizeof(dims));
        
        ComputeOpSpec refOpSpec{
            "ref_matmul_bias", "shaders/spv", "matmul_bias",
            {tA, tB, tBiasRef}, {tC},
            {UP_DIV(N, 16), UP_DIV(M, 16), 1}, pc, {16, 16, 1}
        };
        ComputeOp* refOp = refRuntime.createOp(refOpSpec);
        
        refRuntime.beginRecord(); 
        refRuntime.enqueue(refOp); 
        refRuntime.endRecord();
        
        refRuntime.inference();
        std::vector<float> refResult(M * N);
        refRuntime.loadOutput(*tC, refResult.data(), refResult.size() * sizeof(float));

        passed = verifyFloatResult(gpuResult.data(), refResult.data(), M * N, 1e-2f, false);
    }

    return {elapsedMs, gflops, passed};
}

int main() {
    try {
        VkContext ctx(false);
        if (!ctx.supportsFP16() || !ctx.supportsCoopMat()) {
            std::cerr << "Device does not support FP16 or Cooperative Matrix." << std::endl;
            return -1;
        }

        struct TestCase {
            std::string name;
            uint32_t M, N, K;
        };

        std::vector<TestCase> tests = {
            {"Small",  256,  256,  256},
            {"Medium", 2048, 2048, 2048},
            {"Large",  4096, 4096, 4096}
        };

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "| Case   | Size (MxNxK)       | Mode           | Time (ms) | GFLOPS  | Verify |" << std::endl;
        std::cout << "|--------|--------------------|----------------|-----------|---------|--------|" << std::endl;

        for (const auto& test : tests) {
            // Generate Data once per size
            std::vector<float> hostA(test.M * test.K);
            std::vector<float> hostB(test.K * test.N);
            std::vector<float> hostBias(test.N);
            
            std::mt19937 gen(42);
            std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
            for(auto& v : hostA) v = dis(gen);
            for(auto& v : hostB) v = dis(gen);
            for(auto& v : hostBias) v = dis(gen);

            std::stringstream ssSize;
            ssSize << test.M << "x" << test.N << "x" << test.K;
            std::string sizeStr = ssSize.str();


            // Run Single Subgroup
            {
                auto res = runBenchmark(ctx, test.M, test.N, test.K, ShaderMode::SingleSubgroup, hostA, hostB, hostBias, true);
                std::cout << "| " << std::left  << std::setw(6)  << test.name << " | "
                          << std::left  << std::setw(18) << sizeStr << " | "
                          << std::left  << std::setw(14) << "SingleSubgroup" << " | "
                          << std::right << std::setw(9)  << res.avgTimeMs << " | "
                          << std::right << std::setw(7)  << res.gflops << " | "
                          << std::left  << std::setw(6)  << (res.verified ? "PASS" : "FAIL") << " |" << std::endl;
            }

            // Run Multi Subgroup
            {
                auto res = runBenchmark(ctx, test.M, test.N, test.K, ShaderMode::MultiSubgroup, hostA, hostB, hostBias, true);
                std::cout << "| " << std::left  << std::setw(6)  << "" << " | "
                          << std::left  << std::setw(18) << "" << " | "
                          << std::left  << std::setw(14) << "MultiSubgroup" << " | "
                          << std::right << std::setw(9)  << res.avgTimeMs << " | "
                          << std::right << std::setw(7)  << res.gflops << " | "
                          << std::left  << std::setw(6)  << (res.verified ? "PASS" : "FAIL") << " |" << std::endl;
            }
            std::cout << "|--------|--------------------|----------------|-----------|---------|--------|" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}