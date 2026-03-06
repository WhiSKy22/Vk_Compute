#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/VkContext.hpp"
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

static uint32_t alignTo(uint32_t v, uint32_t a) {
    return (v + a - 1) / a * a;
}

static std::vector<float> packMatrixA_Coop(const std::vector<float>& src,
                                           uint32_t M, uint32_t K,
                                           uint32_t padM, uint32_t padK,
                                           uint32_t tileM, uint32_t tileK) {
    std::vector<float> dst(static_cast<size_t>(padM) * padK, 0.0f);
    uint32_t tilesM = padM / tileM;
    uint32_t tilesK = padK / tileK;
    size_t dstOffset = 0;
    for (uint32_t tm = 0; tm < tilesM; ++tm) {
        for (uint32_t tk = 0; tk < tilesK; ++tk) {
            for (uint32_t row = 0; row < tileM; ++row) {
                for (uint32_t col = 0; col < tileK; ++col) {
                    uint32_t m = tm * tileM + row;
                    uint32_t k = tk * tileK + col;
                    if (m < M && k < K) {
                        dst[dstOffset] = src[static_cast<size_t>(m) * K + k];
                    }
                    ++dstOffset;
                }
            }
        }
    }
    return dst;
}

// B packing: [K_tiles, N_tiles, tileK, tileN], tile-local row-major.
static std::vector<float> packMatrixB_Coop_KN(const std::vector<float>& src,
                                              uint32_t K, uint32_t N,
                                              uint32_t padK, uint32_t padN,
                                              uint32_t tileK, uint32_t tileN) {
    std::vector<float> dst(static_cast<size_t>(padK) * padN, 0.0f);
    uint32_t tilesK = padK / tileK;
    uint32_t tilesN = padN / tileN;
    size_t dstOffset = 0;
    for (uint32_t tk = 0; tk < tilesK; ++tk) {
        for (uint32_t tn = 0; tn < tilesN; ++tn) {
            for (uint32_t row = 0; row < tileK; ++row) {
                for (uint32_t col = 0; col < tileN; ++col) {
                    uint32_t k = tk * tileK + row;
                    uint32_t n = tn * tileN + col;
                    if (k < K && n < N) {
                        dst[dstOffset] = src[static_cast<size_t>(k) * N + n];
                    }
                    ++dstOffset;
                }
            }
        }
    }
    return dst;
}

struct CaseResult {
    std::vector<float> output;
    double avgMs{0.0};
    double gflops{0.0};
    double gpuOpMs{0.0};
};

static CaseResult runCase(const VkContext& ctx,
                          const std::string& opName,
                          const std::string& shaderName,
                          const std::vector<float>& hostA_packed,
                          const std::vector<float>& hostB_packed,
                          uint32_t M, uint32_t N, uint32_t K,
                          uint32_t padM, uint32_t padN, uint32_t padK,
                          uint32_t tileM, uint32_t tileN,
                          int iterations,
                          Shape3D localSize) {
    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);
    runtime.enableTimeProfile();

    TensorSpec specA{"A_packed", TensorScalarType::Float32, {padM, padK}, TensorUsage::Input};
    TensorSpec specB{"B_packed", TensorScalarType::Float32, {padK, padN}, TensorUsage::Input};
    TensorSpec specC{"C_padded", TensorScalarType::Float32, {padM, padN}, TensorUsage::Output};

    Tensor* tA = runtime.createTensor(specA);
    Tensor* tB = runtime.createTensor(specB);
    Tensor* tC = runtime.createTensor(specC);

    runtime.loadInput(*tA, hostA_packed.data(), hostA_packed.size() * sizeof(float));
    runtime.loadInput(*tB, hostB_packed.data(), hostB_packed.size() * sizeof(float));

    struct PushConsts {
        uint32_t M;
        uint32_t N;
        uint32_t K;
    } pc{padM, padN, padK};

    std::vector<uint8_t> pcData(sizeof(pc));
    std::memcpy(pcData.data(), &pc, sizeof(pc));

    ComputeOpSpec opSpec{
        opName,
        "shaders/spv",
        shaderName,
        {tA, tB},
        {tC},
        {padN / tileN, padM / tileM, 1},
        pcData,
        localSize
    };
    ComputeOp* op = runtime.createOp(opSpec);

    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();

    runtime.inference();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        runtime.inference();
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    CaseResult result;
    result.avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iterations;
    result.gflops = (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K)) /
                    (result.avgMs * 1e6);

    auto stats = runtime.getPerfStats();
    for (const auto& s : stats) {
        if (s.name == opName) {
            result.gpuOpMs = s.durationMs;
            break;
        }
    }

    result.output.resize(tC->elementCount());
    runtime.loadOutput(*tC, result.output.data(), result.output.size() * sizeof(float));
    return result;
}

struct DiffStats {
    double maxAbs{0.0};
    double meanAbs{0.0};
};

static DiffStats compareTopLeft(const std::vector<float>& a,
                                const std::vector<float>& b,
                                uint32_t M, uint32_t N, uint32_t padN) {
    DiffStats stats;
    double sum = 0.0;
    size_t count = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            size_t idx = static_cast<size_t>(m) * padN + n;
            double d = std::abs(static_cast<double>(a[idx]) - static_cast<double>(b[idx]));
            stats.maxAbs = std::max(stats.maxAbs, d);
            sum += d;
            ++count;
        }
    }
    if (count > 0) {
        stats.meanAbs = sum / static_cast<double>(count);
    }
    return stats;
}

int main(int argc, char** argv) {
    try {
        VkContext ctx(false);
        if (!ctx.supportsFP16()) {
            std::cerr << "Device does not support FP16." << std::endl;
            return -1;
        }

        uint32_t M = 1024;
        uint32_t K = 2560;
        uint32_t N = 4096;
        int iterations = 20;

        if (argc > 1) M = static_cast<uint32_t>(std::atoi(argv[1]));
        if (argc > 2) K = static_cast<uint32_t>(std::atoi(argv[2]));
        if (argc > 3) N = static_cast<uint32_t>(std::atoi(argv[3]));
        if (argc > 4) iterations = std::atoi(argv[4]);
        if (iterations <= 0) iterations = 20;

        const uint32_t TILE_M = 64;
        const uint32_t TILE_N_MANUAL = 32;
        const uint32_t TILE_N_COOP = 64;
        const uint32_t TILE_K = 16;

        uint32_t padM = alignTo(M, TILE_M);
        // Keep padN aligned to coop tile width so both manual/cooperative paths are valid.
        uint32_t padN = alignTo(N, TILE_N_COOP);
        uint32_t padK = alignTo(K, TILE_K);

        uint32_t subgroupSize = ctx.getSubgroupSize();
        std::cout << "MatMul Manual Fully-Packed Demo: M=" << M
                  << ", N=" << N
                  << ", K=" << K
                  << ", iters=" << iterations << std::endl;
        std::cout << "Padded: M=" << padM << ", N=" << padN << ", K=" << padK << std::endl;
        std::cout << "Device subgroup size: " << subgroupSize << std::endl;
        if (subgroupSize != 64) {
            std::cout << "Warning: manual kernel is tuned for local_size_x=64." << std::endl;
        }

        std::vector<float> hostA_raw(static_cast<size_t>(M) * K);
        std::vector<float> hostB_raw(static_cast<size_t>(K) * N);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        for (auto& v : hostA_raw) v = dis(gen);
        for (auto& v : hostB_raw) v = dis(gen);

        std::cout << "Packing A/B(manual) on CPU..." << std::endl;
        std::vector<float> hostA_packed = packMatrixA_Coop(hostA_raw, M, K, padM, padK, TILE_M, TILE_K);
        std::vector<float> hostB_packed_manual =
            packMatrixB_Coop_KN(hostB_raw, K, N, padK, padN, TILE_K, TILE_N_MANUAL);

        std::cout << "Running manual shader..." << std::endl;
        CaseResult manual = runCase(ctx,
                                    "matmul_manual_fully_packed",
                                    "matmul_manual_fully_packed",
                                    hostA_packed,
                                    hostB_packed_manual,
                                    M, N, K,
                                    padM, padN, padK,
                                    TILE_M, TILE_N_MANUAL,
                                    iterations,
                                    {0, 0, 0});

        std::cout << "\n=== Throughput ===" << std::endl;
        std::cout << "[manual] avg: " << manual.avgMs << " ms, " << manual.gflops << " GFLOPS";
        if (manual.gpuOpMs > 0.0) std::cout << " (GPU op: " << manual.gpuOpMs << " ms)";
        std::cout << std::endl;

        if (ctx.supportsCoopMat()) {
            std::cout << "Packing B(coop baseline) on CPU..." << std::endl;
            std::vector<float> hostB_packed_coop =
                packMatrixB_Coop_KN(hostB_raw, K, N, padK, padN, TILE_K, TILE_N_COOP);
            std::cout << "Running cooperative-matrix baseline..." << std::endl;
            CaseResult coop = runCase(ctx,
                                      "matmul_coop_fully_packed",
                                      "matmul_coop_fully_packed",
                                      hostA_packed,
                                      hostB_packed_coop,
                                      M, N, K,
                                      padM, padN, padK,
                                      TILE_M, TILE_N_COOP,
                                      iterations,
                                      {subgroupSize, 1, 1});

            DiffStats diff = compareTopLeft(manual.output, coop.output, M, N, padN);

            std::cout << "[coop]   avg: " << coop.avgMs << " ms, " << coop.gflops << " GFLOPS";
            if (coop.gpuOpMs > 0.0) std::cout << " (GPU op: " << coop.gpuOpMs << " ms)";
            std::cout << std::endl;

            if (manual.avgMs > 0.0) {
                std::cout << "Relative speed (coop/manual): " << (coop.avgMs / manual.avgMs) << "x" << std::endl;
            }

            std::cout << "Diff(top-left MxN): maxAbs=" << diff.maxAbs
                      << ", meanAbs=" << diff.meanAbs << std::endl;
            const double warnTolerance = 2e-2;
            const double failTolerance = 2e-1;
            if (diff.maxAbs > warnTolerance) {
                std::cout << "Verification warning: maxAbs > " << warnTolerance << std::endl;
            }
            if (diff.maxAbs > failTolerance) {
                std::cerr << "Verification failed: maxAbs > " << failTolerance << std::endl;
                return -2;
            }
            std::cout << "Verification passed." << std::endl;
        } else {
            std::cout << "Cooperative matrix not supported: skip baseline comparison." << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}
