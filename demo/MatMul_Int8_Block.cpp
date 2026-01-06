#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/Util.hpp"
#include <vector>
#include <iostream>
#include <chrono>
#include <random>
#include <cstring>
#include <cmath>
#include <limits>
#include <cstdlib>

using namespace vkcompute;

// Helper to align up to multiple
static uint32_t alignTo(uint32_t v, uint32_t a) { return (v + a - 1) / a * a; }

static std::vector<float> unpackMatrixC_C4(const std::vector<float>& src, uint32_t M, uint32_t N) {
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

// Pack B (int8) in row-major KxN; dequant on device to coop layout.
int main(int argc, char** argv) {
    try {
        VkContext ctx(false);
        if (!ctx.supportsFP16() || !ctx.supportsCoopMat()) {
            std::cerr << "Device lacks FP16/CoopMat" << std::endl;
            return -1;
        }

        // Dimensions. OC=N, IC=K.
        // Defaults
        uint32_t M = 1024;
        uint32_t K = 2560;
        uint32_t N = 4096;
        bool useInt4 = true;
        uint32_t blockSize = 128;

        if (argc > 1) M = std::atoi(argv[1]);
        if (argc > 2) K = std::atoi(argv[2]);
        if (argc > 3) N = std::atoi(argv[3]);
        if (argc > 4) useInt4 = bool(std::atoi(argv[4]));
        if (argc > 5) blockSize = std::atoi(argv[5]);

        uint32_t blocksPerRow = (K + blockSize - 1) / blockSize;

        uint32_t COOP_M = 64;
        uint32_t COOP_N = 64;
        uint32_t COOP_K = 16;

        uint32_t padM = alignTo(M, COOP_M);
        uint32_t padK = alignTo(K, COOP_K);
        uint32_t padN = alignTo(N, COOP_N);

        std::cout << "MatMul Int8 Block Demo: M=" << M << " N=" << N << " K=" << K << std::endl;

        if (useInt4) std::cout << "Mode: Int4" << std::endl;
        else std::cout << "Mode: Int8" << std::endl;

        // Host data
        std::vector<float> hostA(M * K);
        std::vector<int8_t> hostB_q;
        size_t bqSize = useInt4 ? ((static_cast<size_t>(K) * N + 1) / 2) : static_cast<size_t>(K) * N;
        hostB_q.resize(bqSize);

        std::vector<float> hostScale(N * blocksPerRow);
        std::vector<float> hostZp(N * blocksPerRow);
        std::vector<float> hostBias(padN, 0.1f);

        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        std::uniform_real_distribution<float> sdis(0.01f, 0.2f);

        for (auto& v : hostA) v = dis(gen);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) {
                if (useInt4) {
                    // Generate 4-bit value (0..15)
                    int8_t v4 = static_cast<int8_t>(std::abs(dis(gen)) * 15.0f) % 16;
                    size_t idx = k * N + n;
                    size_t byteIdx = idx / 2;
                    if (idx % 2 == 0) {
                        hostB_q[byteIdx] = (v4 << 4);
                    } else {
                        hostB_q[byteIdx] |= (v4 & 0xF);
                    }
                } else {
                    float r = dis(gen) * 2.5f;
                    hostB_q[k * N + n] = static_cast<int8_t>(std::round(r));
                }
            }
        }
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t blk = 0; blk < blocksPerRow; ++blk) {
                hostScale[n * blocksPerRow + blk] = sdis(gen);
                hostZp[n * blocksPerRow + blk] = dis(gen) * 4.0f; // treat as zero-points offset
            }
        }

        // Transpose Scale and Zp for optimized shader access pattern [blocksPerRow, N]
        std::vector<float> hostScale_opt(N * blocksPerRow);
        std::vector<float> hostZp_opt(N * blocksPerRow);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t blk = 0; blk < blocksPerRow; ++blk) {
                hostScale_opt[blk * N + n] = hostScale[n * blocksPerRow + blk];
                hostZp_opt[blk * N + n] = hostZp[n * blocksPerRow + blk];
            }
        }

        // Runtime setup
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        runtime.enableTimeProfile();

        // Tensor specs
        TensorSpec specA{"A", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
        TensorSpec specBq{"Bq", TensorScalarType::Int8, {(uint32_t)bqSize}, TensorUsage::Input};
        TensorSpec specScale{"Scale", TensorScalarType::Float32, {N * blocksPerRow}, TensorUsage::Input};
        TensorSpec specZp{"Zp", TensorScalarType::Float32, {N * blocksPerRow}, TensorUsage::Input};
        // New specs for optimized layout
        TensorSpec specScaleOpt{"ScaleOpt", TensorScalarType::Float32, {N * blocksPerRow}, TensorUsage::Input};
        TensorSpec specZpOpt{"ZpOpt", TensorScalarType::Float32, {N * blocksPerRow}, TensorUsage::Input};

        TensorSpec specBcoop{"B_coop", TensorScalarType::Float32, {padK, padN}, TensorUsage::Inter};
        TensorSpec specAcoop{"A_coop", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
        TensorSpec specBias{"Bias", TensorScalarType::Float32, {padN}, TensorUsage::Input};
        TensorSpec specCcoop{"C_coop", TensorScalarType::Float32, {padM, padN}, TensorUsage::Inter};
        uint32_t N_out = alignTo(N, 4) / 4;
        TensorSpec specC4{"C4", TensorScalarType::Float32, {N_out * M * 4}, TensorUsage::Output};

        Tensor* tA = runtime.createTensor(specA);
        Tensor* tBq = runtime.createTensor(specBq);
        Tensor* tScale = runtime.createTensor(specScale);
        Tensor* tZp = runtime.createTensor(specZp);
        // Create optimized tensors
        Tensor* tScaleOpt = runtime.createTensor(specScaleOpt);
        Tensor* tZpOpt = runtime.createTensor(specZpOpt);

        Tensor* tBcoop = runtime.createTensor(specBcoop);
        Tensor* tAcoop = runtime.createTensor(specAcoop);
        Tensor* tBias = runtime.createTensor(specBias);
        Tensor* tCcoop = runtime.createTensor(specCcoop);
        Tensor* tC4 = runtime.createTensor(specC4);

        runtime.loadInput(*tA, hostA.data(), hostA.size() * sizeof(float));
        runtime.loadInput(*tBq, hostB_q.data(), hostB_q.size());
        runtime.loadInput(*tScale, hostScale.data(), hostScale.size() * sizeof(float));
        runtime.loadInput(*tZp, hostZp.data(), hostZp.size() * sizeof(float));
        // Load optimized data
        runtime.loadInput(*tScaleOpt, hostScale_opt.data(), hostScale_opt.size() * sizeof(float));
        runtime.loadInput(*tZpOpt, hostZp_opt.data(), hostZp_opt.size() * sizeof(float));
        runtime.loadInput(*tBias, hostBias.data(), hostBias.size() * sizeof(float));

        // Op0: A float -> coop pack reuse existing c4_to_coop
        // For simplicity use same path as MatMul_Bias_C4: first convert to C4 then coop.
        // Minimal re-use: directly use A as contiguous (M,K) and pack on GPU? Here reuse C4 path not present; skip A packing for demo.
        // Use existing matmul expects A coop already. We'll just pretend A is already coop shaped and upload zero-padded? Simplify: we bypass op and rely on CPU? -> instead build trivial copy shader? For brevity, reuse existing c4_to_coop requires C4 input. We'll quick pack A to C4 on CPU like original demo.

        // Simple CPU pack to C4
        auto packA_C4 = [&](const std::vector<float>& src) {
            uint32_t K_al = alignTo(K, 4);
            uint32_t K_out = K_al / 4;
            std::vector<float> dst(K_out * M * 4, 0.0f);
            for (uint32_t k4 = 0; k4 < K_out; ++k4) {
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t i = 0; i < 4; ++i) {
                        uint32_t k = k4 * 4 + i;
                        if (k < K) dst[k4 * (M * 4) + m * 4 + i] = src[m * K + k];
                    }
                }
            }
            return dst;
        };
        std::vector<float> hostA_c4 = packA_C4(hostA);

        TensorSpec specA_C4{"A_C4", TensorScalarType::Float32, {static_cast<uint32_t>(hostA_c4.size())}, TensorUsage::Input};
        Tensor* tA_C4 = runtime.createTensor(specA_C4);
        runtime.loadInput(*tA_C4, hostA_c4.data(), hostA_c4.size() * sizeof(float));

        // Reuse existing c4_to_coop shader for A
        struct { uint M; uint K; uint padM; uint padK; } pcA{M, K, padM, padK};
        std::vector<uint8_t> pcAdata(sizeof(pcA));
        std::memcpy(pcAdata.data(), &pcA, sizeof(pcA));
        ComputeOpSpec opA{
            "c4_to_coop", "shaders/spv", "c4_to_coop",
            {tA_C4}, {tAcoop},
            {padK / COOP_K, padM / COOP_M, 1}, pcAdata,
            {ctx.getSubgroupSize() * 4, 1, 1},
            {{3, COOP_M}, {4, COOP_K}}
        };
        ComputeOp* op0 = runtime.createOp(opA);

        // Op1: int8 block -> coop fp16
        struct { uint K; uint N; uint padK; uint padN; uint blockSize; } pcB{K, N, padK, padN, blockSize};
        std::vector<uint8_t> pcBdata(sizeof(pcB));
        std::memcpy(pcBdata.data(), &pcB, sizeof(pcB));
        ComputeOpSpec opB{
            "int8_block_to_coop", "shaders/spv", useInt4 ? "int4_block_to_coop" : "int8_block_to_coop",
            {tBq, tScaleOpt, tZpOpt}, {tBcoop}, // Use tScaleOpt and tZpOpt
            {padN / COOP_N, padK / COOP_K, 1}, pcBdata,
            {256, 1, 1},
            {{3, COOP_K}, {4, COOP_N}}
        };
        ComputeOp* op1 = runtime.createOp(opB);

        // Op2: matmul coop bias
        struct { uint M; uint N; uint K; } pcMat{padM, padN, padK};
        std::vector<uint8_t> pcMatData(sizeof(pcMat));
        std::memcpy(pcMatData.data(), &pcMat, sizeof(pcMat));
        ComputeOpSpec op2{
            "matmul_coop_bias", "shaders/spv", "matmul_bias_coop_fully_packed",
            {tAcoop, tBcoop, tBias}, {tCcoop},
            {padN / COOP_N, padM / COOP_M, 1}, pcMatData,
            {ctx.getSubgroupSize(), 1, 1},
            {{3, COOP_M}, {4, COOP_N}, {5, COOP_K}}
        };
        ComputeOp* op2p = runtime.createOp(op2);

        // Op3: coop to c4 + relu
        struct { uint M; uint N; uint padM; uint padN; } pcOut{M, N, padM, padN};
        std::vector<uint8_t> pcOutData(sizeof(pcOut));
        std::memcpy(pcOutData.data(), &pcOut, sizeof(pcOut));
        int activationMode = 0; // ReLU
        ComputeOpSpec op3{
            "coop_to_c4_relu", "shaders/spv", "coop_to_c4",
            {tCcoop}, {tC4},
            {padN / 32, padM / 32, 1}, pcOutData,
            {ctx.getSubgroupSize(), 4, 1},
            {{3, (uint32_t)activationMode}}
        };
        ComputeOp* op3p = runtime.createOp(op3);

        runtime.beginRecord();
        runtime.enqueue(op0);
        runtime.enqueue(op1);
        runtime.enqueue(op2p);
        runtime.enqueue(op3p);
        runtime.endRecord();

        // Warmup
        runtime.inference();

        // Benchmark
        int iterations = 20;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            runtime.inference();
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iterations;
        double gflops = (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K)) / (elapsedMs * 1e6);
        std::cout << "Perf: avg " << elapsedMs << " ms, " << gflops << " GFLOPS" << std::endl;

        runtime.showPerf();
        // Calculate bandwidth for int8_block_to_coop
        auto stats = runtime.getPerfStats();
        double op1TimeMs = 0.0;
        for (const auto& s : stats) {
            if (s.name == "int8_block_to_coop") {
                op1TimeMs = s.durationMs;
                break;
            }
        }

        if (op1TimeMs > 0.0) {
            // Inputs: Bq (1 byte or 0.5 byte), Scale (2 bytes), Zp (2 bytes)
            // Output: Bcoop (2 bytes)
            // Note: Scale and Zp are loaded as Float32 but stored as FP16 in runtime if precision is FP16.
            // tBq is Int8 (1 byte).
            size_t bqSize = useInt4 ? ((size_t)K * N / 2) : ((size_t)K * N);
            size_t bytesRead = bqSize + (size_t)N * blocksPerRow * 2 + (size_t)N * blocksPerRow * 2;
            size_t bytesWrite = (size_t)padK * padN * 2;
            size_t totalBytes = bytesRead + bytesWrite;
            double bwGBs = (double)totalBytes / (1024.0 * 1024.0 * 1024.0) / (op1TimeMs / 1000.0);
            std::cout << "int8_block_to_coop Bandwidth: " << bwGBs << " GB/s (" << op1TimeMs << " ms)" << std::endl;
        }

        // Calculate bandwidth for c4_to_coop and coop_to_c4
        double op0TimeMs = 0.0;
        double op3TimeMs = 0.0;
        for (const auto& s : stats) {
            if (s.name == "c4_to_coop") op0TimeMs = s.durationMs;
            if (s.name == "coop_to_c4_relu") op3TimeMs = s.durationMs;
        }

        if (op0TimeMs > 0.0) {
            // Input: A_C4 (M * alignTo(K, 4))
            // Output: A_coop (padM * padK)
            size_t K_c4 = alignTo(K, 4);
            size_t bytesRead = (size_t)M * K_c4 * 2; // FP16
            size_t bytesWrite = (size_t)padM * padK * 2; // FP16
            double bwGBs = (double)(bytesRead + bytesWrite) / (1024.0 * 1024.0 * 1024.0) / (op0TimeMs / 1000.0);
            std::cout << "c4_to_coop Bandwidth: " << bwGBs << " GB/s (" << op0TimeMs << " ms)" << std::endl;
        }

        if (op3TimeMs > 0.0) {
            // Input: C_coop (padM * padN)
            // Output: C4 (M * alignTo(N, 4))
            size_t N_c4 = alignTo(N, 4);
            size_t bytesRead = (size_t)padM * padN * 2; // FP16
            size_t bytesWrite = (size_t)M * N_c4 * 2; // FP16
            double bwGBs = (double)(bytesRead + bytesWrite) / (1024.0 * 1024.0 * 1024.0) / (op3TimeMs / 1000.0);
            std::cout << "coop_to_c4 Bandwidth: " << bwGBs << " GB/s (" << op3TimeMs << " ms)" << std::endl;
        }

        std::vector<float> outPacked(tC4->elementCount());
        runtime.loadOutput(*tC4, outPacked.data(), outPacked.size() * sizeof(float));
        std::vector<float> gpu = unpackMatrixC_C4(outPacked, M, N);

        // --------------------------------------------------------------------
        // GPU FP16 Reference Verification
        // --------------------------------------------------------------------
        std::cout << "Running FP16 Reference on GPU..." << std::endl;

        // 1. Dequantize B to FP32 on GPU (Int8 Block -> FP16 Linear)
        // Create tB_ref (K, N) as Intermediate tensor
        TensorSpec specB_ref{"B_ref", TensorScalarType::Float32, {K, N}, TensorUsage::Inter};
        Tensor* tB_ref = runtime.createTensor(specB_ref);

        // Create Dequant Op
        struct { uint K; uint N; uint blockSize; } pcDequant { K, N, blockSize };
        std::vector<uint8_t> pcDequantData(sizeof(pcDequant));
        std::memcpy(pcDequantData.data(), &pcDequant, sizeof(pcDequant));
        
        ComputeOpSpec opDequantSpec {
            "dequant_ref", "shaders/spv", useInt4 ? "int4_block_to_linear" : "int8_block_to_linear",
            {tBq, tScale, tZp}, {tB_ref},
            {(K * N + 255) / 256, 1, 1},
            pcDequantData,
            {256, 1, 1}
        };
        ComputeOp* opDequant = runtime.createOp(opDequantSpec);

        // 2. Create Ref Op (FP16)
        // Reuse tA (M, K) and tBias (padN) from existing runtime which are already loaded.
        
        // Create tC_ref (M, N)
        TensorSpec specC_ref{"C_ref", TensorScalarType::Float32, {M, N}, TensorUsage::Output};
        Tensor* tC_ref = runtime.createTensor(specC_ref);

        // Runtime is already in FP16 mode.
        // We use "matmul_bias" which resolves to "matmul_bias_fp16.spv" in FP16 mode.

        // [Modified] Added OffsetY to the struct
        struct { uint32_t M; uint32_t N; uint32_t K; uint32_t OffsetY; } pcRef = {M, N, K, 0};
        std::vector<uint8_t> pcRefData(sizeof(pcRef));

        // Local size 16x16
        uint32_t localX = 16;
        uint32_t localY = 16;

        // 3. Run Ref (Dequant + MatMul)
        
        // [Fix] Step 1: Run Dequant first (once) and submit immediately
        runtime.beginRecord();
        runtime.enqueue(opDequant);
        runtime.endRecord();
        runtime.inference();

        // Split into tiles along M to avoid TDR (Timeout Detection and Recovery)
        // We dispatch row-blocks sequentially.
        uint32_t groupsM = (M + localY - 1) / localY;
        uint32_t groupsN = (N + localX - 1) / localX;

        for (uint32_t gy = 0; gy < groupsM; ++gy) {
            // [Modified] Update OffsetY for current tile
            pcRef.OffsetY = gy * localY;
            std::memcpy(pcRefData.data(), &pcRef, sizeof(pcRef));

            ComputeOpSpec opRefSpec {
                "matmul_ref_tile_" + std::to_string(gy), 
                "shaders/spv", "matmul_bias", 
                {tA, tB_ref, tBias}, {tC_ref},
                {groupsN, 1, 1},
                pcRefData,
                {localX, localY, 1}
            };
            ComputeOp* opRef = runtime.createOp(opRefSpec);
            
            // [Fix] Step 2: Submit and wait for each tile individually to avoid TDR
            runtime.beginRecord();
            runtime.enqueue(opRef);
            runtime.endRecord();
            runtime.inference();
        }
        
        // 4. Read back
        std::vector<float> ref(M * N);
        runtime.loadOutput(*tC_ref, ref.data(), ref.size() * sizeof(float));

        // 5. Apply Activation on CPU (O(M*N)) - The reference shader does not have activation
        if (activationMode == 1) { // ReLU
            for (auto& v : ref) if (v < 0.0f) v = 0.0f;
        } else if (activationMode == 2) { // ReLU6
            for (auto& v : ref) {
                if (v < 0.0f) v = 0.0f; 
                if (v > 6.0f) v = 6.0f;
            }
        }

        // 7. Compare
        std::cout << "Check vs GPU FP16 Ref:" << std::endl;
        verifyFloatResult(gpu.data(), ref.data(), ref.size(), 0.1f);

        std::cout << "Int8 block demo done." << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}