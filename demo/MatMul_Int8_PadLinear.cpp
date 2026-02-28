#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/Util.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace vkcompute;

static uint32_t alignTo(uint32_t v, uint32_t a) {
    return (v + a - 1) / a * a;
}

static std::vector<float> packMatrixA_C4(const std::vector<float>& src, uint32_t M, uint32_t K) {
    const uint32_t K_aligned = alignTo(K, 4);
    const uint32_t K_out = K_aligned / 4;
    std::vector<float> dst(static_cast<size_t>(K_out) * M * 4u, 0.0f);

    for (uint32_t k4 = 0; k4 < K_out; ++k4) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t k = k4 * 4 + i;
                if (k < K) {
                    dst[static_cast<size_t>(k4) * (M * 4u) + m * 4u + i] = src[static_cast<size_t>(m) * K + k];
                }
            }
        }
    }
    return dst;
}

static std::vector<float> unpackMatrixC_C4(const std::vector<float>& src, uint32_t M, uint32_t N) {
    const uint32_t N_aligned = alignTo(N, 4);
    const uint32_t N_out = N_aligned / 4;
    std::vector<float> dst(static_cast<size_t>(M) * N, 0.0f);

    for (uint32_t nOut = 0; nOut < N_out; ++nOut) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t n = nOut * 4 + i;
                if (n < N) {
                    dst[static_cast<size_t>(m) * N + n] = src[static_cast<size_t>(nOut) * (M * 4u) + m * 4u + i];
                }
            }
        }
    }
    return dst;
}

struct QuantizedInput {
    std::vector<int8_t> bqKN;
    std::vector<int8_t> bqNK;
    std::vector<float> scaleKN;
    std::vector<float> zpKN;
    std::vector<float> scaleNK;
    std::vector<float> zpNK;
    uint32_t blocksPerRowK{0};
    uint32_t blocksPerRowPadK{0};
};

static inline void setPackedInt4(std::vector<int8_t>& dst, size_t idx, uint8_t nibble) {
    const size_t byteIdx = idx >> 1;
    uint8_t cur = static_cast<uint8_t>(dst[byteIdx]);
    nibble &= 0xFu;
    if ((idx & 1u) == 0u) {
        cur = static_cast<uint8_t>((cur & 0x0Fu) | (nibble << 4));
    } else {
        cur = static_cast<uint8_t>((cur & 0xF0u) | nibble);
    }
    dst[byteIdx] = static_cast<int8_t>(cur);
}

static QuantizedInput buildQuantizedInput(bool useInt4,
                                          uint32_t K,
                                          uint32_t N,
                                          uint32_t padK,
                                          uint32_t padN,
                                          uint32_t blockSize,
                                          std::mt19937& gen) {
    QuantizedInput q;

    q.blocksPerRowK = (K + blockSize - 1) / blockSize;
    q.blocksPerRowPadK = (padK + blockSize - 1) / blockSize;

    const size_t knElems = static_cast<size_t>(K) * N;
    const size_t nkElemsPadded = static_cast<size_t>(padN) * padK;

    if (useInt4) {
        q.bqKN.assign((knElems + 1) / 2, static_cast<int8_t>(0));
        q.bqNK.assign((nkElemsPadded + 1) / 2, static_cast<int8_t>(0));
    } else {
        q.bqKN.assign(knElems, static_cast<int8_t>(0));
        q.bqNK.assign(nkElemsPadded, static_cast<int8_t>(0));
    }

    q.scaleKN.assign(static_cast<size_t>(N) * q.blocksPerRowK, 0.0f);
    q.zpKN.assign(static_cast<size_t>(N) * q.blocksPerRowK, 0.0f);
    q.scaleNK.assign(static_cast<size_t>(padN) * q.blocksPerRowPadK, 0.0f);
    q.zpNK.assign(static_cast<size_t>(padN) * q.blocksPerRowPadK, 0.0f);

    std::uniform_real_distribution<float> valueDist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scaleDist(0.01f, 0.2f);

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t blk = 0; blk < q.blocksPerRowK; ++blk) {
            const float s = scaleDist(gen);
            const float z = valueDist(gen) * 4.0f;

            q.scaleKN[static_cast<size_t>(n) * q.blocksPerRowK + blk] = s;
            q.zpKN[static_cast<size_t>(n) * q.blocksPerRowK + blk] = z;
            q.scaleNK[static_cast<size_t>(n) * q.blocksPerRowPadK + blk] = s;
            q.zpNK[static_cast<size_t>(n) * q.blocksPerRowPadK + blk] = z;
        }
    }

    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t n = 0; n < N; ++n) {
            if (useInt4) {
                const uint8_t v4 = static_cast<uint8_t>(std::abs(valueDist(gen)) * 15.0f) & 0xFu;
                const size_t idxKN = static_cast<size_t>(k) * N + n;
                const size_t idxNK = static_cast<size_t>(n) * padK + k;
                setPackedInt4(q.bqKN, idxKN, v4);
                setPackedInt4(q.bqNK, idxNK, v4);
            } else {
                const int8_t v8 = static_cast<int8_t>(std::round(valueDist(gen) * 2.5f));
                q.bqKN[static_cast<size_t>(k) * N + n] = v8;
                q.bqNK[static_cast<size_t>(n) * padK + k] = v8;
            }
        }
    }

    return q;
}

static double calcDequantBandwidthGBs(bool useInt4,
                                      uint32_t padK,
                                      uint32_t padN,
                                      uint32_t blocksPerRowPadK,
                                      double opTimeMs) {
    if (opTimeMs <= 0.0) {
        return 0.0;
    }

    const size_t qBytes = useInt4
        ? (static_cast<size_t>(padK) * padN + 1) / 2
        : static_cast<size_t>(padK) * padN;
    const size_t scaleBytes = static_cast<size_t>(padN) * blocksPerRowPadK * 2; // fp16 storage
    const size_t zpBytes = static_cast<size_t>(padN) * blocksPerRowPadK * 2;    // fp16 storage
    const size_t outBytes = static_cast<size_t>(padK) * padN * 2;               // fp16 storage
    const size_t totalBytes = qBytes + scaleBytes + zpBytes + outBytes;

    return static_cast<double>(totalBytes) / (1024.0 * 1024.0 * 1024.0) / (opTimeMs / 1000.0);
}

struct RunResult {
    std::vector<float> gpu;
    double avgMs{0.0};
    double gflops{0.0};
    double dequantMs{0.0};
    double dequantBW{0.0};
};

static RunResult runMainCase(const VkContext& ctx,
                             bool useInt4,
                             uint32_t M,
                             uint32_t K,
                             uint32_t N,
                             uint32_t padM,
                             uint32_t padK,
                             uint32_t padN,
                             uint32_t COOP_M,
                             uint32_t COOP_N,
                             uint32_t COOP_K,
                             uint32_t blockSize,
                             uint32_t blocksPerRowPadK,
                             uint32_t transLocalSizeX,
                             int iterations,
                             const std::vector<float>& hostA_C4,
                             const std::vector<int8_t>& hostB_q,
                             const std::vector<float>& hostScale,
                             const std::vector<float>& hostZp) {
    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);
    runtime.enableTimeProfile();

    TensorSpec specA_C4{"A_C4", TensorScalarType::Float32, {static_cast<uint32_t>(hostA_C4.size())}, TensorUsage::Input};
    TensorSpec specBq{"Bq", TensorScalarType::Int8, {static_cast<uint32_t>(hostB_q.size())}, TensorUsage::Input};
    TensorSpec specScale{"Scale", TensorScalarType::Float32, {static_cast<uint32_t>(hostScale.size())}, TensorUsage::Input};
    TensorSpec specZp{"Zp", TensorScalarType::Float32, {static_cast<uint32_t>(hostZp.size())}, TensorUsage::Input};

    TensorSpec specAcoop{"A_coop", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
    TensorSpec specBLinear{"B_linear", TensorScalarType::Float32, {padK, padN}, TensorUsage::Inter};
    TensorSpec specCPad{"C_pad", TensorScalarType::Float32, {padM, padN}, TensorUsage::Inter};

    const uint32_t N_out = alignTo(N, 4) / 4;
    TensorSpec specC4{"C4", TensorScalarType::Float32, {N_out * M * 4}, TensorUsage::Output};

    Tensor* tA_C4 = runtime.createTensor(specA_C4);
    Tensor* tBq = runtime.createTensor(specBq);
    Tensor* tScale = runtime.createTensor(specScale);
    Tensor* tZp = runtime.createTensor(specZp);
    Tensor* tAcoop = runtime.createTensor(specAcoop);
    Tensor* tBLinear = runtime.createTensor(specBLinear);
    Tensor* tCPad = runtime.createTensor(specCPad);
    Tensor* tC4 = runtime.createTensor(specC4);

    runtime.loadInput(*tA_C4, hostA_C4.data(), hostA_C4.size() * sizeof(float));
    runtime.loadInput(*tBq, hostB_q.data(), hostB_q.size());
    runtime.loadInput(*tScale, hostScale.data(), hostScale.size() * sizeof(float));
    runtime.loadInput(*tZp, hostZp.data(), hostZp.size() * sizeof(float));

    struct {
        uint32_t M;
        uint32_t K;
        uint32_t padM;
        uint32_t padK;
    } pcA{M, K, padM, padK};
    std::vector<uint8_t> pcAData(sizeof(pcA));
    std::memcpy(pcAData.data(), &pcA, sizeof(pcA));

    ComputeOpSpec opA{
        "c4_to_coop",
        "shaders/spv",
        "c4_to_coop",
        {tA_C4},
        {tAcoop},
        {padK / COOP_K, padM / COOP_M, 1},
        pcAData,
        {ctx.getSubgroupSize() * 4, 1, 1},
        {{3, COOP_M}, {4, COOP_K}}
    };
    ComputeOp* op0 = runtime.createOp(opA);

    struct {
        uint32_t K;
        uint32_t N;
        uint32_t padK;
        uint32_t padN;
        uint32_t blockSize;
    } pcB{K, N, padK, padN, blockSize};
    std::vector<uint8_t> pcBData(sizeof(pcB));
    std::memcpy(pcBData.data(), &pcB, sizeof(pcB));

    ComputeOpSpec opB{
        "pad_trans_to_linear",
        "shaders/spv",
        useInt4 ? "int4_pad_trans_to_linear" : "int8_pad_trans_to_linear",
        {tBq, tScale, tZp},
        {tBLinear},
        {padN / COOP_N, padK / COOP_K, 1},
        pcBData,
        {transLocalSizeX, 1, 1},
        {{3, COOP_K}, {4, COOP_N}}
    };
    ComputeOp* op1 = runtime.createOp(opB);

    struct {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pcMat{padM, padN, padK};
    std::vector<uint8_t> pcMatData(sizeof(pcMat));
    std::memcpy(pcMatData.data(), &pcMat, sizeof(pcMat));

    ComputeOpSpec opMat{
        "matmul_a_block_b_linear",
        "shaders/spv",
        "matmul_coop_a_block_b_linear",
        {tAcoop, tBLinear},
        {tCPad},
        {padN / COOP_N, padM / COOP_M, 1},
        pcMatData,
        {ctx.getSubgroupSize(), 1, 1}
    };
    ComputeOp* op2 = runtime.createOp(opMat);

    struct {
        uint32_t M;
        uint32_t N;
        uint32_t padM;
        uint32_t padN;
    } pcOut{M, N, padM, padN};
    std::vector<uint8_t> pcOutData(sizeof(pcOut));
    std::memcpy(pcOutData.data(), &pcOut, sizeof(pcOut));

    ComputeOpSpec opOut{
        "coop_to_c4",
        "shaders/spv",
        "coop_to_c4",
        {tCPad},
        {tC4},
        {padN / 32, padM / 32, 1},
        pcOutData,
        {ctx.getSubgroupSize(), 4, 1},
        {{3, 0u}}
    };
    ComputeOp* op3 = runtime.createOp(opOut);

    runtime.beginRecord();
    runtime.enqueue(op0);
    runtime.enqueue(op1);
    runtime.enqueue(op2);
    runtime.enqueue(op3);
    runtime.endRecord();

    runtime.inference();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        runtime.inference();
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    RunResult result;
    result.avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iterations;
    result.gflops = (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K)) /
                    (result.avgMs * 1e6);

    const auto stats = runtime.getPerfStats();
    for (const auto& s : stats) {
        if (s.name == "pad_trans_to_linear") {
            result.dequantMs = s.durationMs;
            break;
        }
    }
    result.dequantBW = calcDequantBandwidthGBs(useInt4, padK, padN, blocksPerRowPadK, result.dequantMs);

    std::cout << "Perf: avg " << result.avgMs << " ms, " << result.gflops << " GFLOPS" << std::endl;
    runtime.showPerf();
    if (result.dequantMs > 0.0) {
        std::cout << "pad_trans_to_linear Bandwidth: " << result.dequantBW
                  << " GB/s (" << result.dequantMs << " ms)" << std::endl;
    }

    std::vector<float> outPacked(tC4->elementCount());
    runtime.loadOutput(*tC4, outPacked.data(), outPacked.size() * sizeof(float));
    result.gpu = unpackMatrixC_C4(outPacked, M, N);

    return result;
}

static std::vector<float> runGpuReference(const VkContext& ctx,
                                          bool useInt4,
                                          uint32_t M,
                                          uint32_t K,
                                          uint32_t N,
                                          uint32_t blockSize,
                                          const std::vector<float>& hostA,
                                          const std::vector<int8_t>& hostBqKN,
                                          const std::vector<float>& hostScaleKN,
                                          const std::vector<float>& hostZpKN) {
    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);

    TensorSpec specA{"A", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
    TensorSpec specBq{"Bq", TensorScalarType::Int8, {static_cast<uint32_t>(hostBqKN.size())}, TensorUsage::Input};

    const uint32_t blocksPerRowK = (K + blockSize - 1) / blockSize;
    TensorSpec specScale{"Scale", TensorScalarType::Float32, {N * blocksPerRowK}, TensorUsage::Input};
    TensorSpec specZp{"Zp", TensorScalarType::Float32, {N * blocksPerRowK}, TensorUsage::Input};

    TensorSpec specBRef{"B_ref", TensorScalarType::Float32, {K, N}, TensorUsage::Inter};
    TensorSpec specCRef{"C_ref", TensorScalarType::Float32, {M, N}, TensorUsage::Output};

    Tensor* tA = runtime.createTensor(specA);
    Tensor* tBq = runtime.createTensor(specBq);
    Tensor* tScale = runtime.createTensor(specScale);
    Tensor* tZp = runtime.createTensor(specZp);
    Tensor* tBRef = runtime.createTensor(specBRef);
    Tensor* tCRef = runtime.createTensor(specCRef);

    runtime.loadInput(*tA, hostA.data(), hostA.size() * sizeof(float));
    runtime.loadInput(*tBq, hostBqKN.data(), hostBqKN.size());
    runtime.loadInput(*tScale, hostScaleKN.data(), hostScaleKN.size() * sizeof(float));
    runtime.loadInput(*tZp, hostZpKN.data(), hostZpKN.size() * sizeof(float));

    struct {
        uint32_t K;
        uint32_t N;
        uint32_t blockSize;
    } pcDequant{K, N, blockSize};
    std::vector<uint8_t> pcDequantData(sizeof(pcDequant));
    std::memcpy(pcDequantData.data(), &pcDequant, sizeof(pcDequant));

    ComputeOpSpec opDequantSpec{
        "dequant_ref",
        "shaders/spv",
        useInt4 ? "int4_block_to_linear" : "int8_block_to_linear",
        {tBq, tScale, tZp},
        {tBRef},
        {(K * N + 255) / 256, 1, 1},
        pcDequantData,
        {256, 1, 1}
    };
    ComputeOp* opDequant = runtime.createOp(opDequantSpec);

    runtime.beginRecord();
    runtime.enqueue(opDequant);
    runtime.endRecord();
    runtime.inference();

    struct {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pcRef{M, N, K};
    std::vector<uint8_t> pcRefData(sizeof(pcRef));
    std::memcpy(pcRefData.data(), &pcRef, sizeof(pcRef));

    const uint32_t localX = 16;
    const uint32_t localY = 16;
    const uint32_t groupsN = UP_DIV(N, localX);
    const uint32_t groupsM = UP_DIV(M, localY);

    ComputeOpSpec opRefSpec{
        "matmul_ref",
        "shaders/spv",
        "matmul",
        {tA, tBRef},
        {tCRef},
        {groupsN, groupsM, 1},
        pcRefData,
        {localX, localY, 1}
    };
    ComputeOp* opRef = runtime.createOp(opRefSpec);

    runtime.beginRecord();
    runtime.enqueue(opRef);
    runtime.endRecord();
    runtime.inference();

    std::vector<float> ref(M * N);
    runtime.loadOutput(*tCRef, ref.data(), ref.size() * sizeof(float));
    return ref;
}

int main(int argc, char** argv) {
    try {
        VkContext ctx(false);
        if (!ctx.supportsFP16() || !ctx.supportsCoopMat()) {
            std::cerr << "Device lacks FP16/CoopMat" << std::endl;
            return -1;
        }

        uint32_t M = 512;
        uint32_t K = 2560;
        uint32_t N = 9728;
        bool useInt4 = true;
        uint32_t blockSize = 128;
        int iterations = 20;
        uint32_t transLocalSizeX = 128;

        if (argc > 1) M = static_cast<uint32_t>(std::atoi(argv[1]));
        if (argc > 2) K = static_cast<uint32_t>(std::atoi(argv[2]));
        if (argc > 3) N = static_cast<uint32_t>(std::atoi(argv[3]));
        if (argc > 4) useInt4 = std::atoi(argv[4]) != 0;
        if (argc > 5) blockSize = static_cast<uint32_t>(std::max(1, std::atoi(argv[5])));
        if (argc > 6) iterations = std::max(1, std::atoi(argv[6]));
        if (argc > 7) transLocalSizeX = static_cast<uint32_t>(std::max(1, std::atoi(argv[7])));

        const uint32_t COOP_M = 64;
        const uint32_t COOP_N = 64;
        const uint32_t COOP_K = 16;

        const uint32_t padM = alignTo(M, COOP_M);
        const uint32_t padK = alignTo(K, COOP_K);
        const uint32_t padN = alignTo(N, COOP_N);

        std::cout << "MatMul Int8 PadLinear Demo: M=" << M
                  << " N=" << N
                  << " K=" << K
                  << " iters=" << iterations
                  << " blockSize=" << blockSize
                  << " transLocalSizeX=" << transLocalSizeX
                  << std::endl;
        std::cout << "Mode: " << (useInt4 ? "Int4" : "Int8") << std::endl;

        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

        std::vector<float> hostA(static_cast<size_t>(M) * K);
        for (auto& v : hostA) {
            v = dis(gen);
        }
        std::vector<float> hostA_C4 = packMatrixA_C4(hostA, M, K);

        QuantizedInput q = buildQuantizedInput(useInt4, K, N, padK, padN, blockSize, gen);

        std::cout << "Running padN x padK dequant+transpose path..." << std::endl;
        RunResult run = runMainCase(
            ctx,
            useInt4,
            M,
            K,
            N,
            padM,
            padK,
            padN,
            COOP_M,
            COOP_N,
            COOP_K,
            blockSize,
            q.blocksPerRowPadK,
            transLocalSizeX,
            iterations,
            hostA_C4,
            q.bqNK,
            q.scaleNK,
            q.zpNK);

        std::cout << "\n=== Summary ===" << std::endl;
        std::cout << "End2End avg: " << run.avgMs << " ms, " << run.gflops << " GFLOPS" << std::endl;
        std::cout << "Dequant+Transpose: " << run.dequantMs << " ms, " << run.dequantBW << " GB/s" << std::endl;

        std::cout << "Running FP16 reference..." << std::endl;
        std::vector<float> ref = runGpuReference(ctx,
                                                 useInt4,
                                                 M,
                                                 K,
                                                 N,
                                                 blockSize,
                                                 hostA,
                                                 q.bqKN,
                                                 q.scaleKN,
                                                 q.zpKN);

        std::cout << "Check vs FP16 Ref:" << std::endl;
        bool ok = verifyFloatResult(run.gpu.data(), ref.data(), ref.size(), 0.1f);
        if (!ok) {
            std::cerr << "Verification failed." << std::endl;
            return -2;
        }

        std::cout << "MatMul Int8 PadLinear demo done." << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
