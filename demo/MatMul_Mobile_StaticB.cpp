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
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace vkcompute;

namespace {

struct GemmDims {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

struct VerifyStats {
    double maxAbs{0.0};
    double meanAbs{0.0};
    uint32_t badCount{0};
    uint32_t worstM{0};
    uint32_t worstN{0};
    float worstGpu{0.0f};
    float worstRef{0.0f};
};

struct KernelConfig {
    uint32_t colsPerThread{4};
    std::string shaderName{"matmul_mobile_ntk_cpt4"};
    std::string opName{"matmul_mobile_ntk_cpt4"};
};

uint32_t parseU32Arg(int argc, char** argv, int index, uint32_t defaultValue) {
    if (index >= argc) {
        return defaultValue;
    }
    char* endPtr = nullptr;
    unsigned long parsed = std::strtoul(argv[index], &endPtr, 10);
    if (endPtr == argv[index] || *endPtr != '\0') {
        return defaultValue;
    }
    if (parsed > std::numeric_limits<uint32_t>::max()) {
        return defaultValue;
    }
    return static_cast<uint32_t>(parsed);
}

int parseIntArg(int argc, char** argv, int index, int defaultValue) {
    if (index >= argc) {
        return defaultValue;
    }
    char* endPtr = nullptr;
    long parsed = std::strtol(argv[index], &endPtr, 10);
    if (endPtr == argv[index] || *endPtr != '\0') {
        return defaultValue;
    }
    if (parsed > std::numeric_limits<int>::max() || parsed < std::numeric_limits<int>::min()) {
        return defaultValue;
    }
    return static_cast<int>(parsed);
}

std::vector<float> reorderB_KN_to_NK(const std::vector<float>& bKN, uint32_t K, uint32_t N) {
    std::vector<float> bNK(static_cast<size_t>(N) * K);
    for (uint32_t k = 0; k < K; ++k) {
        const size_t srcRow = static_cast<size_t>(k) * N;
        for (uint32_t n = 0; n < N; ++n) {
            bNK[static_cast<size_t>(n) * K + k] = bKN[srcRow + n];
        }
    }
    return bNK;
}

std::vector<float> reorderB_KN_to_NK_Block(const std::vector<float>& bKN,
                                           uint32_t K,
                                           uint32_t N,
                                           uint32_t blockCols) {
    uint32_t nBlocks = UP_DIV(N, blockCols);
    std::vector<float> packed(static_cast<size_t>(nBlocks) * K * blockCols, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        uint32_t block = n / blockCols;
        uint32_t lane = n % blockCols;
        for (uint32_t k = 0; k < K; ++k) {
            size_t dst = (static_cast<size_t>(block) * K + k) * blockCols + lane;
            packed[dst] = bKN[static_cast<size_t>(k) * N + n];
        }
    }
    return packed;
}

double findOpTimeMs(const std::vector<PerfStats>& stats, const std::string& opName) {
    for (const auto& s : stats) {
        if (s.name == opName) {
            return s.durationMs;
        }
    }
    return 0.0;
}

VerifyStats verifySampled(const std::vector<float>& aMK,
                          const std::vector<float>& bKN,
                          const std::vector<float>& cMN,
                          const GemmDims& dims,
                          uint32_t sampleCount) {
    VerifyStats stats;
    if (dims.M == 0 || dims.N == 0 || dims.K == 0 || cMN.empty()) {
        return stats;
    }

    std::mt19937 gen(20260304);
    std::uniform_int_distribution<uint32_t> disM(0, dims.M - 1);
    std::uniform_int_distribution<uint32_t> disN(0, dims.N - 1);

    double absSum = 0.0;
    for (uint32_t i = 0; i < sampleCount; ++i) {
        uint32_t m = disM(gen);
        uint32_t n = disN(gen);

        float ref = 0.0f;
        const size_t aBase = static_cast<size_t>(m) * dims.K;
        for (uint32_t k = 0; k < dims.K; ++k) {
            ref += aMK[aBase + k] * bKN[static_cast<size_t>(k) * dims.N + n];
        }

        float gpu = cMN[static_cast<size_t>(m) * dims.N + n];
        double absErr = std::abs(static_cast<double>(gpu) - static_cast<double>(ref));
        double threshold = 0.03 + 0.03 * std::abs(static_cast<double>(ref));

        if (absErr > stats.maxAbs) {
            stats.maxAbs = absErr;
            stats.worstM = m;
            stats.worstN = n;
            stats.worstGpu = gpu;
            stats.worstRef = ref;
        }
        absSum += absErr;
        if (absErr > threshold) {
            stats.badCount++;
        }
    }

    stats.meanAbs = absSum / static_cast<double>(sampleCount);
    return stats;
}

void printUsage() {
    std::cout
        << "Usage: ./MatMul_Mobile_StaticB [M K N [iters] [warmup] [verify] [localX] [localY] [samples] [colsPerThread]]\n"
        << "  M,K,N    : GEMM shape (A[M,K] * B[K,N] = C[M,N])\n"
        << "  iters    : benchmark iterations (default 20)\n"
        << "  warmup   : warmup iterations (default 3)\n"
        << "  verify   : 0/1 sampled verification (default 1)\n"
        << "  localX/Y : workgroup size (default 8x8)\n"
        << "  samples  : sampled verify points (default 256)\n"
        << "  colsPerThread: 1(naive) / 4 / 8 (default 4)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--help") {
            printUsage();
            return 0;
        }

        GemmDims dims{
            parseU32Arg(argc, argv, 1, 4096),
            parseU32Arg(argc, argv, 3, 4096),
            parseU32Arg(argc, argv, 2, 4096),
        };
        int iterations = std::max(1, parseIntArg(argc, argv, 4, 20));
        int warmup = std::max(0, parseIntArg(argc, argv, 5, 3));
        bool enableVerify = parseIntArg(argc, argv, 6, 1) != 0;
        uint32_t localX = std::max<uint32_t>(1, parseU32Arg(argc, argv, 7, 8));
        uint32_t localY = std::max<uint32_t>(1, parseU32Arg(argc, argv, 8, 8));
        uint32_t sampleCount = std::max<uint32_t>(1, parseU32Arg(argc, argv, 9, 256));
        uint32_t colsPerThread = parseU32Arg(argc, argv, 10, 4);
        if (colsPerThread != 1 && colsPerThread != 4 && colsPerThread != 8) {
            std::cerr << "Unsupported colsPerThread=" << colsPerThread
                      << ", fallback to 4." << std::endl;
            colsPerThread = 4;
        }

        KernelConfig kernel;
        kernel.colsPerThread = colsPerThread;
        if (colsPerThread == 1) {
            kernel.shaderName = "matmul_mobile_ntk_naive";
            kernel.opName = "matmul_mobile_ntk_naive";
        } else if (colsPerThread == 4) {
            kernel.shaderName = "matmul_mobile_ntk_cpt4";
            kernel.opName = "matmul_mobile_ntk_cpt4";
        } else {
            kernel.shaderName = "matmul_mobile_ntk_cpt8";
            kernel.opName = "matmul_mobile_ntk_cpt8";
        }

        VkContext ctx(false);
        if (!ctx.supportsFP16()) {
            std::cerr << "Device does not support FP16." << std::endl;
            return -1;
        }

        std::cout << "MatMul Mobile Static-B Demo (Naive, FP16)\n";
        std::cout << "Shape: A[" << dims.M << "," << dims.K << "] * B[" << dims.K << "," << dims.N
                  << "] -> C[" << dims.M << "," << dims.N << "]\n";
        if (kernel.colsPerThread == 1) {
            std::cout << "Weight layout on GPU: B_NK[" << dims.N << "," << dims.K << "]\n";
        } else {
            std::cout << "Weight layout on GPU: B_NK_Block[ceil(N/" << kernel.colsPerThread
                      << "), K, " << kernel.colsPerThread << "]\n";
        }
        uint32_t dispatchCols = UP_DIV(dims.N, kernel.colsPerThread);
        std::cout << "Kernel: " << kernel.shaderName
                  << ", colsPerThread=" << kernel.colsPerThread << "\n";
        std::cout << "Dispatch: group=(" << UP_DIV(dispatchCols, localX) << ", " << UP_DIV(dims.M, localY)
                  << ", 1), local=(" << localX << ", " << localY << ", 1)\n";

        std::vector<float> hostA(static_cast<size_t>(dims.M) * dims.K);
        std::vector<float> hostB_KN(static_cast<size_t>(dims.K) * dims.N);

        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        for (auto& v : hostA) {
            v = dis(gen);
        }
        for (auto& v : hostB_KN) {
            v = dis(gen);
        }

        auto reorderStart = std::chrono::high_resolution_clock::now();
        std::vector<float> hostB_NK;
        if (kernel.colsPerThread == 1) {
            hostB_NK = reorderB_KN_to_NK(hostB_KN, dims.K, dims.N);
        } else {
            hostB_NK = reorderB_KN_to_NK_Block(hostB_KN, dims.K, dims.N, kernel.colsPerThread);
        }
        auto reorderEnd = std::chrono::high_resolution_clock::now();
        double reorderMs = std::chrono::duration<double, std::milli>(reorderEnd - reorderStart).count();
        if (kernel.colsPerThread == 1) {
            std::cout << "CPU reorder B(K,N)->B(N,K): " << reorderMs << " ms\n";
        } else {
            std::cout << "CPU reorder B(K,N)->B(blocked): " << reorderMs << " ms\n";
        }

        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        runtime.enableTimeProfile(true);

        TensorSpec specA{"A", TensorScalarType::Float32, {dims.M, dims.K}, TensorUsage::Input};
        TensorSpec specB{"B_NK", TensorScalarType::Float32, {static_cast<uint32_t>(hostB_NK.size())}, TensorUsage::Input};
        TensorSpec specC{"C", TensorScalarType::Float32, {dims.M, dims.N}, TensorUsage::Output};

        Tensor* tA = runtime.createTensor(specA);
        Tensor* tB = runtime.createTensor(specB);
        Tensor* tC = runtime.createTensor(specC);

        runtime.loadInput(*tA, hostA.data(), hostA.size() * sizeof(float));
        runtime.loadInput(*tB, hostB_NK.data(), hostB_NK.size() * sizeof(float));

        struct PushConsts {
            uint32_t M;
            uint32_t N;
            uint32_t K;
        } pc{dims.M, dims.N, dims.K};

        std::vector<uint8_t> pcData(sizeof(pc));
        std::memcpy(pcData.data(), &pc, sizeof(pc));

        ComputeOpSpec opSpec{
            kernel.opName,
            "shaders/spv",
            kernel.shaderName,
            {tA, tB},
            {tC},
            {UP_DIV(dispatchCols, localX), UP_DIV(dims.M, localY), 1},
            pcData,
            {localX, localY, 1},
        };

        ComputeOp* op = runtime.createOp(opSpec);
        runtime.beginRecord();
        runtime.enqueue(op);
        runtime.endRecord();

        for (int i = 0; i < warmup; ++i) {
            runtime.inference();
        }

        auto benchStart = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            runtime.inference();
        }
        auto benchEnd = std::chrono::high_resolution_clock::now();

        double avgWallMs = std::chrono::duration<double, std::milli>(benchEnd - benchStart).count() /
                           static_cast<double>(iterations);
        double gflopsWall =
            (2.0 * static_cast<double>(dims.M) * dims.N * dims.K) / (avgWallMs * 1e6);

        double gpuOpMs = findOpTimeMs(runtime.getPerfStats(), kernel.opName);
        double gflopsGpu = 0.0;
        if (gpuOpMs > 0.0) {
            gflopsGpu = (2.0 * static_cast<double>(dims.M) * dims.N * dims.K) / (gpuOpMs * 1e6);
        }

        std::vector<float> hostC(static_cast<size_t>(dims.M) * dims.N);
        runtime.loadOutput(*tC, hostC.data(), hostC.size() * sizeof(float));

        std::cout << "Result[0..4]: ";
        for (int i = 0; i < 5 && i < static_cast<int>(hostC.size()); ++i) {
            std::cout << hostC[i] << " ";
        }
        std::cout << "\n";

        std::cout << "Avg Wall Time: " << avgWallMs << " ms\n";
        std::cout << "Perf (Wall): " << gflopsWall << " GFLOPS\n";
        if (gpuOpMs > 0.0) {
            std::cout << "GPU Op Time: " << gpuOpMs << " ms\n";
            std::cout << "Perf (GPU Op): " << gflopsGpu << " GFLOPS\n";
        } else {
            std::cout << "GPU Op Time: unavailable (timestamp query not found)\n";
        }

        if (enableVerify) {
            VerifyStats verify = verifySampled(hostA, hostB_KN, hostC, dims, sampleCount);
            std::cout << "Verify(samples=" << sampleCount << "): maxAbs=" << verify.maxAbs
                      << ", meanAbs=" << verify.meanAbs
                      << ", bad=" << verify.badCount << "\n";
            if (verify.badCount > 0) {
                std::cout << "Worst sample @ (m=" << verify.worstM << ", n=" << verify.worstN
                          << "): gpu=" << verify.worstGpu << ", ref=" << verify.worstRef << "\n";
            }
        } else {
            std::cout << "Verify: skipped\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
}
