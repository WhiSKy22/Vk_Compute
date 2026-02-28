#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace vkcompute;

namespace {

uint32_t alignTo(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::vector<float> packMatrixA_C4(const std::vector<float>& src, uint32_t M, uint32_t K) {
    uint32_t K_aligned = alignTo(K, 4);
    uint32_t K_out = K_aligned / 4;
    std::vector<float> dst(static_cast<size_t>(K_out) * M * 4, 0.0f);

    for (uint32_t k_out = 0; k_out < K_out; ++k_out) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k_in = 0; k_in < 4; ++k_in) {
                uint32_t k = k_out * 4 + k_in;
                if (k < K) {
                    dst[static_cast<size_t>(k_out) * (M * 4) + m * 4 + k_in] = src[static_cast<size_t>(m) * K + k];
                }
            }
        }
    }

    return dst;
}

std::vector<float> unpackMatrixC_C4(const std::vector<float>& src, uint32_t M, uint32_t N) {
    uint32_t N_aligned = alignTo(N, 4);
    uint32_t N_out = N_aligned / 4;
    std::vector<float> dst(static_cast<size_t>(M) * N, 0.0f);

    for (uint32_t n_out = 0; n_out < N_out; ++n_out) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n_in = 0; n_in < 4; ++n_in) {
                uint32_t n = n_out * 4 + n_in;
                if (n < N) {
                    dst[static_cast<size_t>(m) * N + n] = src[static_cast<size_t>(n_out) * (M * 4) + m * 4 + n_in];
                }
            }
        }
    }

    return dst;
}

std::vector<float> packMatrixB_Coop(const std::vector<float>& src, uint32_t K, uint32_t N, uint32_t padK, uint32_t padN) {
    const uint32_t COOP_K = 16;
    const uint32_t COOP_N = 64;

    std::vector<float> dst(static_cast<size_t>(padK) * padN, 0.0f);
    uint32_t tilesK = padK / COOP_K;
    uint32_t tilesN = padN / COOP_N;

    size_t dstOffset = 0;
    for (uint32_t tk = 0; tk < tilesK; ++tk) {
        for (uint32_t tn = 0; tn < tilesN; ++tn) {
            for (uint32_t row = 0; row < COOP_K; ++row) {
                uint32_t srcRow = tk * COOP_K + row;
                uint32_t srcColStart = tn * COOP_N;
                for (uint32_t col = 0; col < COOP_N; ++col) {
                    uint32_t srcCol = srcColStart + col;
                    if (srcRow < K && srcCol < N) {
                        dst[dstOffset + col] = src[static_cast<size_t>(srcRow) * N + srcCol];
                    }
                }
                dstOffset += COOP_N;
            }
        }
    }

    return dst;
}

std::vector<float> padMatrixRowMajor(const std::vector<float>& src,
                                     uint32_t srcRows,
                                     uint32_t srcCols,
                                     uint32_t dstRows,
                                     uint32_t dstCols) {
    std::vector<float> dst(static_cast<size_t>(dstRows) * dstCols, 0.0f);
    for (uint32_t r = 0; r < srcRows; ++r) {
        std::memcpy(dst.data() + static_cast<size_t>(r) * dstCols,
                    src.data() + static_cast<size_t>(r) * srcCols,
                    srcCols * sizeof(float));
    }
    return dst;
}

double toGBps(size_t totalBytes, double durationMs) {
    if (durationMs <= 0.0) {
        return 0.0;
    }
    double gb = static_cast<double>(totalBytes) / (1024.0 * 1024.0 * 1024.0);
    return gb / (durationMs / 1000.0);
}

double findOpTimeMs(const std::vector<PerfStats>& stats, const std::string& name) {
    for (const auto& s : stats) {
        if (s.name == name) {
            return s.durationMs;
        }
    }
    return 0.0;
}

struct DiffStats {
    double maxAbs{0.0};
    double meanAbs{0.0};
};

DiffStats compareArrays(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats out;
    if (a.size() != b.size() || a.empty()) {
        out.maxAbs = std::numeric_limits<double>::infinity();
        out.meanAbs = std::numeric_limits<double>::infinity();
        return out;
    }

    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        out.maxAbs = std::max(out.maxAbs, d);
        sum += d;
    }
    out.meanAbs = sum / static_cast<double>(a.size());
    return out;
}

struct RunResult {
    std::string title;
    std::vector<float> output;
    double avgMs{0.0};
    double gflops{0.0};
    double preTransformMs{0.0};
    double matmulMs{0.0};
    double postTransformMs{0.0};
    double preTransformBW{0.0};
    double postTransformBW{0.0};
};

RunResult runBaselineBlockLinear(const VkContext& ctx,
                                 const std::vector<float>& hostA_raw,
                                 const std::vector<float>& hostB_raw,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t padM,
                                 uint32_t padN,
                                 uint32_t padK,
                                 int iterations) {
    RunResult result;
    result.title = "Baseline blockLinear (MatMul_C4 style)";

    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);
    runtime.enableTimeProfile();

    std::vector<float> hostA_c4 = packMatrixA_C4(hostA_raw, M, K);
    std::vector<float> hostB_coop = packMatrixB_Coop(hostB_raw, K, N, padK, padN);

    TensorSpec specA_C4{"A_C4", TensorScalarType::Float32, {static_cast<uint32_t>(hostA_c4.size())}, TensorUsage::Input};
    TensorSpec specA_Coop{"A_Coop", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
    TensorSpec specB_Coop{"B_Coop", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
    TensorSpec specC_Coop{"C_Coop", TensorScalarType::Float32, {padM, padN}, TensorUsage::Inter};

    uint32_t N_aligned = alignTo(N, 4);
    TensorSpec specC_C4{"C_C4", TensorScalarType::Float32, {N_aligned / 4 * M * 4}, TensorUsage::Output};

    Tensor* tA_C4 = runtime.createTensor(specA_C4);
    Tensor* tA_Coop = runtime.createTensor(specA_Coop);
    Tensor* tB_Coop = runtime.createTensor(specB_Coop);
    Tensor* tC_Coop = runtime.createTensor(specC_Coop);
    Tensor* tC_C4 = runtime.createTensor(specC_C4);

    runtime.loadInput(*tA_C4, hostA_c4.data(), hostA_c4.size() * sizeof(float));
    runtime.loadInput(*tB_Coop, hostB_coop.data(), hostB_coop.size() * sizeof(float));

    struct TransformInPC {
        uint32_t M;
        uint32_t K;
        uint32_t padM;
        uint32_t padK;
    } pc1{M, K, padM, padK};

    std::vector<uint8_t> pc1Data(sizeof(pc1));
    std::memcpy(pc1Data.data(), &pc1, sizeof(pc1));

    ComputeOpSpec op1Spec{
        "baseline_c4_to_coop",
        "shaders/spv",
        "c4_to_coop",
        {tA_C4},
        {tA_Coop},
        {padK / 16, padM / 64, 1},
        pc1Data,
        {ctx.getSubgroupSize() * 4, 1, 1},
        {
            {3, 64},
            {4, 16},
        },
    };

    struct MatMulPC {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pc2{padM, padN, padK};

    std::vector<uint8_t> pc2Data(sizeof(pc2));
    std::memcpy(pc2Data.data(), &pc2, sizeof(pc2));

    ComputeOpSpec op2Spec{
        "baseline_matmul",
        "shaders/spv",
        "matmul_coop_fully_packed",
        {tA_Coop, tB_Coop},
        {tC_Coop},
        {padN / 64, padM / 64, 1},
        pc2Data,
        {ctx.getSubgroupSize(), 1, 1},
    };

    struct TransformOutPC {
        uint32_t M;
        uint32_t N;
        uint32_t padM;
        uint32_t padN;
    } pc3{M, N, padM, padN};

    std::vector<uint8_t> pc3Data(sizeof(pc3));
    std::memcpy(pc3Data.data(), &pc3, sizeof(pc3));

    uint32_t N_out = alignTo(N, 4) / 4;
    uint32_t dispatchX = UP_DIV(N_out, 32);
    uint32_t dispatchY = UP_DIV(M, 32);

    uint32_t subgroupSize = ctx.getSubgroupSize();
    if (subgroupSize == 0) {
        subgroupSize = 32;
    }
    uint32_t localX = std::min(subgroupSize, 256u);
    uint32_t localY = std::max(1u, 256u / localX);

    ComputeOpSpec op3Spec{
        "baseline_coop_to_c4",
        "shaders/spv",
        "coop_to_c4",
        {tC_Coop},
        {tC_C4},
        {dispatchX, dispatchY, 1},
        pc3Data,
        {localX, localY, 1},
    };

    ComputeOp* op1 = runtime.createOp(op1Spec);
    ComputeOp* op2 = runtime.createOp(op2Spec);
    ComputeOp* op3 = runtime.createOp(op3Spec);

    runtime.beginRecord();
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

    result.avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iterations;
    result.gflops = (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K)) / (result.avgMs * 1e6);

    auto stats = runtime.getPerfStats();
    result.preTransformMs = findOpTimeMs(stats, "baseline_c4_to_coop");
    result.matmulMs = findOpTimeMs(stats, "baseline_matmul");
    result.postTransformMs = findOpTimeMs(stats, "baseline_coop_to_c4");

    size_t preBytes = tA_C4->size() + tA_Coop->size();
    size_t postBytes = tC_Coop->size() + tC_C4->size();
    result.preTransformBW = toGBps(preBytes, result.preTransformMs);
    result.postTransformBW = toGBps(postBytes, result.postTransformMs);

    std::vector<float> outC4(tC_C4->elementCount());
    runtime.loadOutput(*tC_C4, outC4.data(), outC4.size() * sizeof(float));
    result.output = unpackMatrixC_C4(outC4, M, N);

    std::cout << "\n[" << result.title << "]" << std::endl;
    runtime.showPerf();

    return result;
}

RunResult runLinearPadded(const VkContext& ctx,
                          const std::vector<float>& hostA_raw,
                          const std::vector<float>& hostB_raw,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          uint32_t padM,
                          uint32_t padN,
                          uint32_t padK,
                          int iterations) {
    RunResult result;
    result.title = "New non-blockLinear (row-major padded)";

    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);
    runtime.enableTimeProfile();

    std::vector<float> hostB_pad = padMatrixRowMajor(hostB_raw, K, N, padK, padN);

    TensorSpec specA_raw{"A_raw", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
    TensorSpec specA_pad{"A_pad", TensorScalarType::Float32, {padM, padK}, TensorUsage::Inter};
    TensorSpec specB_pad{"B_pad", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
    TensorSpec specC_pad{"C_pad", TensorScalarType::Float32, {padM, padN}, TensorUsage::Inter};
    TensorSpec specC_out{"C_out", TensorScalarType::Float32, {M, N}, TensorUsage::Output};

    Tensor* tA_raw = runtime.createTensor(specA_raw);
    Tensor* tA_pad = runtime.createTensor(specA_pad);
    Tensor* tB_pad = runtime.createTensor(specB_pad);
    Tensor* tC_pad = runtime.createTensor(specC_pad);
    Tensor* tC_out = runtime.createTensor(specC_out);

    runtime.loadInput(*tA_raw, hostA_raw.data(), hostA_raw.size() * sizeof(float));
    runtime.loadInput(*tB_pad, hostB_pad.data(), hostB_pad.size() * sizeof(float));

    struct PadPC {
        uint32_t srcM;
        uint32_t srcK;
        uint32_t dstM;
        uint32_t dstK;
    } padPC{M, K, padM, padK};

    std::vector<uint8_t> padPCData(sizeof(padPC));
    std::memcpy(padPCData.data(), &padPC, sizeof(padPC));

    ComputeOpSpec opPadSpec{
        "linear_pad_input",
        "shaders/spv",
        "pad_matrix",
        {tA_raw},
        {tA_pad},
        {UP_DIV(padK, 16), UP_DIV(padM, 16), 1},
        padPCData,
        {16, 16, 1},
    };

    struct MatMulPC {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } mmPC{padM, padN, padK};

    std::vector<uint8_t> mmPCData(sizeof(mmPC));
    std::memcpy(mmPCData.data(), &mmPC, sizeof(mmPC));

    ComputeOpSpec opMatMulSpec{
        "linear_matmul",
        "shaders/spv",
        "matmul_coop_linear_padded",
        {tA_pad, tB_pad},
        {tC_pad},
        {padN / 64, padM / 64, 1},
        mmPCData,
        {ctx.getSubgroupSize(), 1, 1},
    };

    struct UnpadPC {
        uint32_t srcM;
        uint32_t srcN;
        uint32_t dstM;
        uint32_t dstN;
    } unpadPC{padM, padN, M, N};

    std::vector<uint8_t> unpadPCData(sizeof(unpadPC));
    std::memcpy(unpadPCData.data(), &unpadPC, sizeof(unpadPC));

    ComputeOpSpec opUnpadSpec{
        "linear_unpad_output",
        "shaders/spv",
        "unpad_matrix",
        {tC_pad},
        {tC_out},
        {UP_DIV(N, 16), UP_DIV(M, 16), 1},
        unpadPCData,
        {16, 16, 1},
    };

    ComputeOp* opPad = runtime.createOp(opPadSpec);
    ComputeOp* opMatMul = runtime.createOp(opMatMulSpec);
    ComputeOp* opUnpad = runtime.createOp(opUnpadSpec);

    runtime.beginRecord();
    runtime.enqueue(opPad);
    runtime.enqueue(opMatMul);
    runtime.enqueue(opUnpad);
    runtime.endRecord();

    runtime.inference();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        runtime.inference();
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    result.avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iterations;
    result.gflops = (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K)) / (result.avgMs * 1e6);

    auto stats = runtime.getPerfStats();
    result.preTransformMs = findOpTimeMs(stats, "linear_pad_input");
    result.matmulMs = findOpTimeMs(stats, "linear_matmul");
    result.postTransformMs = findOpTimeMs(stats, "linear_unpad_output");

    size_t preBytes = tA_raw->size() + tA_pad->size();
    size_t postBytes = tC_pad->size() + tC_out->size();
    result.preTransformBW = toGBps(preBytes, result.preTransformMs);
    result.postTransformBW = toGBps(postBytes, result.postTransformMs);

    result.output.resize(tC_out->elementCount());
    runtime.loadOutput(*tC_out, result.output.data(), result.output.size() * sizeof(float));

    std::cout << "\n[" << result.title << "]" << std::endl;
    runtime.showPerf();

    return result;
}

std::vector<float> runReference(const VkContext& ctx,
                                const std::vector<float>& hostA_raw,
                                const std::vector<float>& hostB_raw,
                                uint32_t M,
                                uint32_t N,
                                uint32_t K) {
    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);

    TensorSpec specA{"Ref_A", TensorScalarType::Float32, {M, K}, TensorUsage::Input};
    TensorSpec specB{"Ref_B", TensorScalarType::Float32, {K, N}, TensorUsage::Input};
    TensorSpec specC{"Ref_C", TensorScalarType::Float32, {M, N}, TensorUsage::Output};

    Tensor* tA = runtime.createTensor(specA);
    Tensor* tB = runtime.createTensor(specB);
    Tensor* tC = runtime.createTensor(specC);

    runtime.loadInput(*tA, hostA_raw.data(), hostA_raw.size() * sizeof(float));
    runtime.loadInput(*tB, hostB_raw.data(), hostB_raw.size() * sizeof(float));

    struct MatMulPC {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pc{M, N, K};

    std::vector<uint8_t> pcData(sizeof(pc));
    std::memcpy(pcData.data(), &pc, sizeof(pc));

    ComputeOpSpec opSpec{
        "ref_matmul",
        "shaders/spv",
        "matmul",
        {tA, tB},
        {tC},
        {UP_DIV(N, 16), UP_DIV(M, 16), 1},
        pcData,
        {16, 16, 1},
    };

    ComputeOp* op = runtime.createOp(opSpec);
    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();
    runtime.inference();

    std::vector<float> ref(tC->elementCount());
    runtime.loadOutput(*tC, ref.data(), ref.size() * sizeof(float));
    return ref;
}

} // namespace

int main(int argc, char** argv) {
    try {
        VkContext ctx(false);
        std::cout << "Device subgroup size is " << ctx.getSubgroupSize() << "." << std::endl;

        if (!ctx.supportsFP16() || !ctx.supportsCoopMat()) {
            std::cerr << "Device does not support FP16 or Cooperative Matrix." << std::endl;
            return -1;
        }

        uint32_t M = 4000;
        uint32_t K = 4000;
        uint32_t N = 4000;
        int iterations = 20;

        if (argc > 1) M = static_cast<uint32_t>(std::atoi(argv[1]));
        if (argc > 2) K = static_cast<uint32_t>(std::atoi(argv[2]));
        if (argc > 3) N = static_cast<uint32_t>(std::atoi(argv[3]));
        if (argc > 4) iterations = std::atoi(argv[4]);
        if (iterations <= 0) iterations = 20;

        uint32_t padM = alignTo(M, 64);
        uint32_t padN = alignTo(N, 64);
        uint32_t padK = alignTo(K, 16);

        std::cout << "GPU: " << ctx.physicalDevice() << std::endl;
        std::cout << "Problem Size: M=" << M << ", N=" << N << ", K=" << K
                  << ", iterations=" << iterations << std::endl;
        std::cout << "Padded Size:  M=" << padM << ", N=" << padN << ", K=" << padK << std::endl;

        std::vector<float> hostA_raw(static_cast<size_t>(M) * K);
        std::vector<float> hostB_raw(static_cast<size_t>(K) * N);

        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        for (auto& v : hostA_raw) v = dis(gen);
        for (auto& v : hostB_raw) v = dis(gen);

        std::cout << "Running baseline path..." << std::endl;
        RunResult baseline = runBaselineBlockLinear(ctx, hostA_raw, hostB_raw, M, N, K, padM, padN, padK, iterations);

        std::cout << "Running non-blockLinear path..." << std::endl;
        RunResult linear = runLinearPadded(ctx, hostA_raw, hostB_raw, M, N, K, padM, padN, padK, iterations);

        std::cout << "Computing reference..." << std::endl;
        std::vector<float> ref = runReference(ctx, hostA_raw, hostB_raw, M, N, K);

        std::cout << "\nVerification:" << std::endl;
        bool okBaseline = verifyFloatResult(baseline.output.data(), ref.data(), ref.size(), 0.05f);
        bool okLinear = verifyFloatResult(linear.output.data(), ref.data(), ref.size(), 0.05f);

        DiffStats cross = compareArrays(baseline.output, linear.output);

        std::cout << "\n=== Comparison Summary ===" << std::endl;
        std::cout << "Baseline total: " << baseline.avgMs << " ms, " << baseline.gflops << " GFLOPS" << std::endl;
        std::cout << "  pre-transform: " << baseline.preTransformMs << " ms, BW " << baseline.preTransformBW << " GB/s" << std::endl;
        std::cout << "  matmul:        " << baseline.matmulMs << " ms" << std::endl;
        std::cout << "  post-transform:" << baseline.postTransformMs << " ms, BW " << baseline.postTransformBW << " GB/s" << std::endl;

        std::cout << "Linear total:   " << linear.avgMs << " ms, " << linear.gflops << " GFLOPS" << std::endl;
        std::cout << "  pre-transform: " << linear.preTransformMs << " ms, BW " << linear.preTransformBW << " GB/s" << std::endl;
        std::cout << "  matmul:        " << linear.matmulMs << " ms" << std::endl;
        std::cout << "  post-transform:" << linear.postTransformMs << " ms, BW " << linear.postTransformBW << " GB/s" << std::endl;

        if (linear.avgMs > 0.0) {
            std::cout << "Speedup (baseline/linear): " << (baseline.avgMs / linear.avgMs) << "x" << std::endl;
        }

        std::cout << "Output diff (baseline vs linear): maxAbs=" << cross.maxAbs
                  << ", meanAbs=" << cross.meanAbs << std::endl;

        if (!okBaseline || !okLinear) {
            std::cerr << "Verification failed." << std::endl;
            return -2;
        }

        std::cout << "Verification passed." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
}
