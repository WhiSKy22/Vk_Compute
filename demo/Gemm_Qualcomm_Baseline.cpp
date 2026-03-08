#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/Util.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vkcompute;

namespace {

struct GemmDims {
    uint32_t M = 2560;
    uint32_t N = 2560;
    uint32_t K = 2560;
};

struct GemmDimsWithK4Base {
    uint32_t M = 2560;
    uint32_t N = 2560;
    uint32_t K = 2560;
    uint32_t K4Base = 0;
};

struct Options {
    GemmDims dims{};
    int iterations = 10;
    int warmup = 2;
    int verifyMode = 1;      // 0: off, 1: sparse-layout, 2: sampled-numeric, 3: full-numeric
    int sampleCount = 256;   // valid when verifyMode=2
    int kernelMode = 4;      // 0: naive, 1: shared-tiled, 2: regblk4x4-colmajorB, 3: reorder-sg64, 4: regblk4x4-rowmajorB, 5: regblk4x4-rowmajorB-K4N32Pack, 6: regblk4x4-A32K4-BK4N32Pack, 7: regblk8x4-A64K4-BK4N32Pack, 8: regblk8x4-rowmajorB-noPack, 9: regblk8x4-A64K4-onlyPackA, 10: regblk8x4-BK4N32-onlyPackB
    uint32_t localX = 16;
    uint32_t localY = 16;
};

enum class ALayoutMode {
    MK = 0,      // [M, K], row-major
    M32K4 = 1,   // [M/32, K/4, 32, 4]
    M64K4 = 2    // [M/64, K/4, 64, 4]
};

enum class BLayoutMode {
    NK = 0,      // [N, K], col-major w.r.t GEMM notation
    KN = 1,      // [K, N], row-major
    K4N32 = 2    // [K/4, N/32, 4, 32]
};

uint16_t floatToHalf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 31) & 0x1u;
    uint32_t exponent = (bits >> 23) & 0xFFu;
    uint32_t mantissa = bits & 0x7FFFFFu;

    uint16_t sign16 = static_cast<uint16_t>(sign << 15);
    if (exponent == 255) {
        uint16_t exp16 = 0x1Fu;
        uint16_t mant16 = mantissa ? static_cast<uint16_t>((mantissa >> 13) | 0x200) : 0;
        return sign16 | static_cast<uint16_t>(exp16 << 10) | mant16;
    }

    int32_t newExp = static_cast<int32_t>(exponent) - 127 + 15;
    if (newExp >= 31) {
        return sign16 | 0x7C00u;
    }
    if (newExp <= 0) {
        if (newExp < -10) {
            return sign16;
        }
        mantissa |= 0x800000u;
        int32_t shift = 14 - newExp;
        uint16_t mant16 = static_cast<uint16_t>(mantissa >> shift);
        if ((mantissa >> (shift - 1)) & 0x1u) {
            mant16 = static_cast<uint16_t>(mant16 + 1);
        }
        return sign16 | mant16;
    }
    uint16_t exp16 = static_cast<uint16_t>(newExp);
    uint16_t mant16 = static_cast<uint16_t>(mantissa >> 13);
    if (mantissa & 0x00001000u) {
        mant16 = static_cast<uint16_t>(mant16 + 1);
        if (mant16 == 0x400) {
            mant16 = 0;
            exp16 = static_cast<uint16_t>(exp16 + 1);
            if (exp16 == 31) {
                return sign16 | 0x7C00u;
            }
        }
    }
    return sign16 | static_cast<uint16_t>(exp16 << 10) | mant16;
}

float halfToFloat(uint16_t value) {
    uint32_t sign = (value >> 15) & 0x1u;
    uint32_t exponent = (value >> 10) & 0x1Fu;
    uint32_t mantissa = value & 0x3FFu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign << 31;
        } else {
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            uint32_t exp32 = 127 - 15 - exponent;
            bits = (sign << 31) | (exp32 << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1F) {
        bits = (sign << 31) | 0x7F800000u | (mantissa << 13);
    } else {
        uint32_t exp32 = exponent - 15 + 127;
        bits = (sign << 31) | (exp32 << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint32_t lcg(uint32_t x) {
    return x * 1664525u + 1013904223u;
}

float signedUnitFromBits(uint32_t x) {
    uint32_t v = (x >> 8) & 0xFFFFu;
    return static_cast<float>(v) / 32768.0f - 1.0f;
}

void fillInputsFp16(const GemmDims& dims, std::vector<uint16_t>& aHalf, std::vector<uint16_t>& bHalf) {
    const size_t sizeA = static_cast<size_t>(dims.M) * dims.K;
    const size_t sizeB = static_cast<size_t>(dims.N) * dims.K; // B col-major [N, K]
    aHalf.resize(sizeA);
    bHalf.resize(sizeB);

    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            uint32_t seed = lcg((m + 1u) * 2246822519u ^ (k + 1u) * 3266489917u);
            float v = signedUnitFromBits(seed);
            aHalf[static_cast<size_t>(m) * dims.K + k] = floatToHalf(v);
        }
    }

    for (uint32_t n = 0; n < dims.N; ++n) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            uint32_t seed = lcg((n + 1u) * 668265263u ^ (k + 1u) * 374761393u);
            float v = signedUnitFromBits(seed);
            bHalf[static_cast<size_t>(n) * dims.K + k] = floatToHalf(v);
        }
    }
}

std::vector<uint16_t> reorderA_MK_to_KM(const std::vector<uint16_t>& aMK, const GemmDims& dims) {
    std::vector<uint16_t> aKM(static_cast<size_t>(dims.K) * dims.M);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            aKM[static_cast<size_t>(k) * dims.M + m] = aMK[static_cast<size_t>(m) * dims.K + k];
        }
    }
    return aKM;
}

size_t packedAIndexM32K4(const GemmDims& dims, uint32_t m, uint32_t k) {
    const uint32_t M32 = 32u;
    const uint32_t K4 = 4u;
    const uint32_t mOuter = m / M32;
    const uint32_t mIn32 = m % M32;
    const uint32_t kOuter = k / K4;
    const uint32_t kIn4 = k % K4;
    const uint32_t kOuterCount = dims.K / K4;
    return ((((static_cast<size_t>(mOuter) * kOuterCount) + kOuter) * M32 + mIn32) * K4 + kIn4);
}

std::vector<uint16_t> reorderA_MK_to_M32K4(const std::vector<uint16_t>& aMK, const GemmDims& dims) {
    if (dims.M % 32u != 0u || dims.K % 4u != 0u) {
        throw std::runtime_error("A M32K4 packing requires M % 32 == 0 and K % 4 == 0.");
    }
    std::vector<uint16_t> aPacked(static_cast<size_t>(dims.M) * dims.K);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            size_t dst = packedAIndexM32K4(dims, m, k);
            size_t src = static_cast<size_t>(m) * dims.K + k;
            aPacked[dst] = aMK[src];
        }
    }
    return aPacked;
}

size_t packedAIndexM64K4(const GemmDims& dims, uint32_t m, uint32_t k) {
    const uint32_t M64 = 64u;
    const uint32_t K4 = 4u;
    const uint32_t mOuter = m / M64;
    const uint32_t mIn64 = m % M64;
    const uint32_t kOuter = k / K4;
    const uint32_t kIn4 = k % K4;
    const uint32_t kOuterCount = dims.K / K4;
    return ((((static_cast<size_t>(mOuter) * kOuterCount) + kOuter) * M64 + mIn64) * K4 + kIn4);
}

std::vector<uint16_t> reorderA_MK_to_M64K4(const std::vector<uint16_t>& aMK, const GemmDims& dims) {
    if (dims.M % 64u != 0u || dims.K % 4u != 0u) {
        throw std::runtime_error("A M64K4 packing requires M % 64 == 0 and K % 4 == 0.");
    }
    std::vector<uint16_t> aPacked(static_cast<size_t>(dims.M) * dims.K);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            size_t dst = packedAIndexM64K4(dims, m, k);
            size_t src = static_cast<size_t>(m) * dims.K + k;
            aPacked[dst] = aMK[src];
        }
    }
    return aPacked;
}

std::vector<uint16_t> reorderB_NK_to_KN(const std::vector<uint16_t>& bNK, const GemmDims& dims) {
    std::vector<uint16_t> bKN(static_cast<size_t>(dims.K) * dims.N);
    for (uint32_t n = 0; n < dims.N; ++n) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            bKN[static_cast<size_t>(k) * dims.N + n] = bNK[static_cast<size_t>(n) * dims.K + k];
        }
    }
    return bKN;
}

size_t packedBIndexK4N32(const GemmDims& dims, uint32_t k, uint32_t n) {
    const uint32_t K4 = 4u;
    const uint32_t N32 = 32u;
    const uint32_t kOuter = k / K4;
    const uint32_t kIn4 = k % K4;
    const uint32_t nOuter = n / N32;
    const uint32_t nIn32 = n % N32;
    const uint32_t nOuterCount = dims.N / N32;
    return ((((static_cast<size_t>(kOuter) * nOuterCount) + nOuter) * K4 + kIn4) * N32 + nIn32);
}

std::vector<uint16_t> reorderB_NK_to_K4N32(const std::vector<uint16_t>& bNK, const GemmDims& dims) {
    if (dims.K % 4u != 0u || dims.N % 32u != 0u) {
        throw std::runtime_error("B K4N32 packing requires K % 4 == 0 and N % 32 == 0.");
    }
    std::vector<uint16_t> bPacked(static_cast<size_t>(dims.K) * dims.N);
    for (uint32_t k = 0; k < dims.K; ++k) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            size_t dst = packedBIndexK4N32(dims, k, n);
            size_t src = static_cast<size_t>(n) * dims.K + k;
            bPacked[dst] = bNK[src];
        }
    }
    return bPacked;
}

float dotReference(const std::vector<uint16_t>& aHalf,
                   const std::vector<uint16_t>& bHalf,
                   const GemmDims& dims,
                   uint32_t row,
                   uint32_t col) {
    // Use FP16 inputs, FP32 accumulation, FP16 output cast.
    float sum = 0.0f;
    const size_t aBase = static_cast<size_t>(row) * dims.K;
    const size_t bBase = static_cast<size_t>(col) * dims.K;
    for (uint32_t k = 0; k < dims.K; ++k) {
        sum += halfToFloat(aHalf[aBase + k]) * halfToFloat(bHalf[bBase + k]);
    }
    return halfToFloat(floatToHalf(sum));
}

double resolveRecordedOpsMs(const std::vector<PerfStats>& stats,
                            const std::vector<std::string>& opNames) {
    if (opNames.empty()) {
        return -1.0;
    }
    double totalMs = 0.0;
    size_t foundCount = 0;
    for (const auto& opName : opNames) {
        for (const auto& s : stats) {
            if (s.name == opName) {
                totalMs += s.durationMs;
                foundCount++;
                break;
            }
        }
    }
    if (foundCount > 0) {
        return totalMs;
    }
    if (!stats.empty()) {
        return stats.front().durationMs;
    }
    return -1.0;
}

bool verifyWithAbsTolerance(const float* got,
                            const float* ref,
                            size_t count,
                            float absTolerance) {
    size_t errorCount = 0;
    float maxAbsError = 0.0f;
    size_t maxAbsIndex = 0;
    std::vector<size_t> errorIndices;
    for (size_t i = 0; i < count; ++i) {
        float absError = std::abs(got[i] - ref[i]);
        if (absError > maxAbsError) {
            maxAbsError = absError;
            maxAbsIndex = i;
        }
        if (absError > absTolerance) {
            errorCount++;
            if (errorIndices.size() < 10) {
                errorIndices.push_back(i);
            }
        }
    }

    std::cout << "  Verification: " << (errorCount == 0 ? "PASSED" : "FAILED") << std::endl;
    std::cout << "  Max absolute error: " << maxAbsError << " at index " << maxAbsIndex
              << ": GPU=" << got[maxAbsIndex] << ", Ref=" << ref[maxAbsIndex] << std::endl;
    std::cout << "  Abs tolerance: " << absTolerance << std::endl;
    if (errorCount > 0) {
        std::cout << "  Error count: " << errorCount << "/" << count << std::endl;
        std::cout << "  First " << errorIndices.size() << " errors details:" << std::endl;
        for (size_t idx : errorIndices) {
            std::cout << "    Index " << idx
                      << ": GPU=" << got[idx]
                      << ", Ref=" << ref[idx]
                      << ", AbsErr=" << std::abs(got[idx] - ref[idx]) << std::endl;
        }
    }
    return errorCount == 0;
}

float numericAbsTolerance(const GemmDims& dims) {
    return std::max(3e-2f, static_cast<float>(dims.K) * 3e-4f);
}

bool verifySampled(const std::vector<float>& gpu,
                   const std::vector<uint16_t>& aHalf,
                   const std::vector<uint16_t>& bHalf,
                   const GemmDims& dims,
                   int sampleCount) {
    sampleCount = std::max(sampleCount, 1);
    std::vector<float> ref(sampleCount, 0.0f);
    std::vector<float> got(sampleCount, 0.0f);

    uint32_t state = 0x12345678u;
    for (int i = 0; i < sampleCount; ++i) {
        state = lcg(state);
        uint32_t row = state % dims.M;
        state = lcg(state);
        uint32_t col = state % dims.N;
        size_t idx = static_cast<size_t>(row) * dims.N + col;
        got[i] = gpu[idx];
        ref[i] = dotReference(aHalf, bHalf, dims, row, col);
    }

    float absTol = numericAbsTolerance(dims);
    std::cout << "Verification mode: sampled numeric (" << sampleCount << " points)" << std::endl;
    return verifyWithAbsTolerance(got.data(), ref.data(), ref.size(), absTol);
}

bool verifyFull(const std::vector<float>& gpu,
                const std::vector<uint16_t>& aHalf,
                const std::vector<uint16_t>& bHalf,
                const GemmDims& dims) {
    const size_t total = static_cast<size_t>(dims.M) * dims.N;
    std::vector<float> ref(total, 0.0f);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            ref[static_cast<size_t>(m) * dims.N + n] = dotReference(aHalf, bHalf, dims, m, n);
        }
    }
    float absTol = numericAbsTolerance(dims);
    std::cout << "Verification mode: full numeric (" << dims.M << "x" << dims.N << ")" << std::endl;
    return verifyWithAbsTolerance(gpu.data(), ref.data(), total, absTol);
}

bool verifySparseLayout(Runtime& runtime,
                        Tensor& A,
                        Tensor& B,
                        Tensor& C,
                        const GemmDims& dims,
                        ALayoutMode aLayout,
                        BLayoutMode bLayout) {
    const size_t sizeA = static_cast<size_t>(dims.M) * dims.K;
    const size_t sizeB = static_cast<size_t>(dims.N) * dims.K;
    const size_t sizeC = static_cast<size_t>(dims.M) * dims.N;
    const uint32_t pivotK = dims.K / 2;

    std::vector<uint16_t> aSparse(sizeA, 0);
    std::vector<uint16_t> bSparse(sizeB, 0);
    std::vector<float> rowFactors(dims.M, 0.0f);
    std::vector<float> colFactors(dims.N, 0.0f);
    std::vector<float> out(sizeC, 0.0f);

    for (uint32_t m = 0; m < dims.M; ++m) {
        float v = static_cast<float>(static_cast<int>(m % 23) - 11) / 8.0f;
        uint16_t h = floatToHalf(v);
        if (aLayout == ALayoutMode::M32K4) {
            aSparse[packedAIndexM32K4(dims, m, pivotK)] = h;
        } else if (aLayout == ALayoutMode::M64K4) {
            aSparse[packedAIndexM64K4(dims, m, pivotK)] = h;
        } else {
            aSparse[static_cast<size_t>(m) * dims.K + pivotK] = h;
        }
        rowFactors[m] = halfToFloat(h);
    }
    for (uint32_t n = 0; n < dims.N; ++n) {
        float v = static_cast<float>(static_cast<int>(n % 19) - 9) / 7.0f;
        uint16_t h = floatToHalf(v);
        if (bLayout == BLayoutMode::KN) {
            bSparse[static_cast<size_t>(pivotK) * dims.N + n] = h;
        } else if (bLayout == BLayoutMode::K4N32) {
            bSparse[packedBIndexK4N32(dims, pivotK, n)] = h;
        } else {
            bSparse[static_cast<size_t>(n) * dims.K + pivotK] = h;
        }
        colFactors[n] = halfToFloat(h);
    }

    runtime.loadInput(A, aSparse.data(), aSparse.size() * sizeof(uint16_t));
    runtime.loadInput(B, bSparse.data(), bSparse.size() * sizeof(uint16_t));
    runtime.inference();
    runtime.loadOutput(C, out.data(), out.size() * sizeof(float));

    const float absTol = 2e-3f;
    size_t errorCount = 0;
    float maxAbsError = 0.0f;
    size_t maxAbsIndex = 0;
    std::vector<size_t> errorIndices;
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            size_t idx = static_cast<size_t>(m) * dims.N + n;
            float ref = halfToFloat(floatToHalf(rowFactors[m] * colFactors[n]));
            float absError = std::abs(out[idx] - ref);
            if (absError > maxAbsError) {
                maxAbsError = absError;
                maxAbsIndex = idx;
            }
            if (absError > absTol) {
                errorCount++;
                if (errorIndices.size() < 10) {
                    errorIndices.push_back(idx);
                }
            }
        }
    }

    std::cout << "Verification mode: sparse-layout (pivot k=" << pivotK << ", full C check)" << std::endl;
    std::cout << "  Verification: " << (errorCount == 0 ? "PASSED" : "FAILED") << std::endl;
    std::cout << "  Max absolute error: " << maxAbsError << " at index " << maxAbsIndex << std::endl;
    std::cout << "  Abs tolerance: " << absTol << std::endl;
    if (errorCount > 0) {
        std::cout << "  Error count: " << errorCount << "/" << sizeC << std::endl;
        std::cout << "  First " << errorIndices.size() << " errors details:" << std::endl;
        for (size_t idx : errorIndices) {
            uint32_t m = static_cast<uint32_t>(idx / dims.N);
            uint32_t n = static_cast<uint32_t>(idx % dims.N);
            float ref = halfToFloat(floatToHalf(rowFactors[m] * colFactors[n]));
            std::cout << "    Index " << idx
                      << " (m=" << m << ", n=" << n << ")"
                      << ": GPU=" << out[idx]
                      << ", Ref=" << ref
                      << ", AbsErr=" << std::abs(out[idx] - ref) << std::endl;
        }
    }
    return errorCount == 0;
}

void printUsage() {
    std::cout << "Usage: ./Gemm_Qualcomm_Baseline [M N K [kernelMode] [iters] [warmup] [verifyMode] [sampleCount]]\n"
              << "  verifyMode: 0=off, 1=sparse-layout(default), 2=sampled-numeric, 3=full-numeric\n"
              << "  kernelMode: 0=naive, 1=shared-tiled, 2=regblk4x4-colmajorB, 3=reorder-sg64, 4=regblk4x4-rowmajorB(default), 5=regblk4x4-rowmajorB-K4N32Pack, 6=regblk4x4-A32K4-BK4N32Pack, 7=regblk8x4-A64K4-BK4N32Pack, 8=regblk8x4-rowmajorB-noPack, 9=regblk8x4-A64K4-onlyPackA, 10=regblk8x4-BK4N32-onlyPackB\n"
              << "  Note: kernelMode=2/3/4/5/6/7/8/9/10 require aligned shapes: M%64==0, N%32==0, K%4==0\n"
              << "  Defaults: M=N=K=2560, kernelMode=4, iters=10, warmup=2, verifyMode=1, sampleCount=256\n";
}

Options parseOptions(int argc, char** argv) {
    Options opt;
    if (argc == 1) {
        return opt;
    }
    if (argc < 4) {
        throw std::runtime_error("Need either no args or at least M N K.");
    }
    opt.dims.M = static_cast<uint32_t>(std::stoul(argv[1]));
    opt.dims.N = static_cast<uint32_t>(std::stoul(argv[2]));
    opt.dims.K = static_cast<uint32_t>(std::stoul(argv[3]));
    if (argc >= 5) {
        opt.kernelMode = std::stoi(argv[4]);
    }
    if (argc >= 6) {
        opt.iterations = std::stoi(argv[5]);
    }
    if (argc >= 7) {
        opt.warmup = std::stoi(argv[6]);
    }
    if (argc >= 8) {
        opt.verifyMode = std::stoi(argv[7]);
    }
    if (argc >= 9) {
        opt.sampleCount = std::stoi(argv[8]);
    }
    if (opt.iterations <= 0 || opt.warmup < 0 || opt.verifyMode < 0 || opt.verifyMode > 3 ||
        opt.sampleCount <= 0 || opt.kernelMode < 0 || opt.kernelMode > 10) {
        throw std::runtime_error("Invalid options.");
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options opt = parseOptions(argc, argv);
        if (opt.kernelMode >= 2 && opt.kernelMode <= 10 &&
            ((opt.dims.M % 64u) != 0u || (opt.dims.N % 32u) != 0u || (opt.dims.K % 4u) != 0u)) {
            throw std::runtime_error("kernelMode=2/3/4/5/6/7/8/9/10 requires M%64==0, N%32==0, K%4==0.");
        }

        VkContext ctx(false);
        if (!ctx.supportsFP16()) {
            throw std::runtime_error("Device does not support FP16.");
        }

        std::cout << "=== GEMM Baseline (Qualcomm Mobile) ===" << std::endl;
        std::cout << "M=" << opt.dims.M << ", N=" << opt.dims.N << ", K=" << opt.dims.K << std::endl;
        ALayoutMode aLayout = ALayoutMode::MK;
        BLayoutMode bLayout = BLayoutMode::NK;
        if (opt.kernelMode == 3 || opt.kernelMode == 4) {
            bLayout = BLayoutMode::KN;
        } else if (opt.kernelMode == 5) {
            bLayout = BLayoutMode::K4N32;
        } else if (opt.kernelMode == 6) {
            aLayout = ALayoutMode::M32K4;
            bLayout = BLayoutMode::K4N32;
        } else if (opt.kernelMode == 7) {
            aLayout = ALayoutMode::M64K4;
            bLayout = BLayoutMode::K4N32;
        } else if (opt.kernelMode == 8) {
            bLayout = BLayoutMode::KN;
        } else if (opt.kernelMode == 9) {
            aLayout = ALayoutMode::M64K4;
            bLayout = BLayoutMode::KN;
        } else if (opt.kernelMode == 10) {
            bLayout = BLayoutMode::K4N32;
        }
        if (opt.kernelMode == 3 || opt.kernelMode == 4 || opt.kernelMode == 8) {
            std::cout << "Layout: A row-major [M,K], B row-major [K,N], C row-major [M,N]" << std::endl;
        } else if (opt.kernelMode == 5) {
            std::cout << "Layout: A row-major [M,K], B packed [K/4, N/32, K4, N32], C row-major [M,N]" << std::endl;
        } else if (opt.kernelMode == 6) {
            std::cout << "Layout: A packed [M/32, K/4, M32, K4], B packed [K/4, N/32, K4, N32], C row-major [M,N]" << std::endl;
        } else if (opt.kernelMode == 7) {
            std::cout << "Layout: A packed [M/64, K/4, M64, K4], B packed [K/4, N/32, K4, N32], C row-major [M,N]" << std::endl;
        } else if (opt.kernelMode == 9) {
            std::cout << "Layout: A packed [M/64, K/4, M64, K4], B row-major [K,N], C row-major [M,N]" << std::endl;
        } else if (opt.kernelMode == 10) {
            std::cout << "Layout: A row-major [M,K], B packed [K/4, N/32, K4, N32], C row-major [M,N]" << std::endl;
        } else {
            std::cout << "Layout: A row-major [M,K], B col-major [N,K], C row-major [M,N]" << std::endl;
        }
        std::string kernelModeName = "naive";
        if (opt.kernelMode == 1) {
            kernelModeName = "shared-tiled";
        } else if (opt.kernelMode == 2) {
            kernelModeName = "regblk4x4-colmajorB";
        } else if (opt.kernelMode == 3) {
            kernelModeName = "reorder-sg64";
        } else if (opt.kernelMode == 4) {
            kernelModeName = "regblk4x4-rowmajorB";
        } else if (opt.kernelMode == 5) {
            kernelModeName = "regblk4x4-rowmajorB-K4N32Pack";
        } else if (opt.kernelMode == 6) {
            kernelModeName = "regblk4x4-A32K4-BK4N32Pack";
        } else if (opt.kernelMode == 7) {
            kernelModeName = "regblk8x4-A64K4-BK4N32Pack";
        } else if (opt.kernelMode == 8) {
            kernelModeName = "regblk8x4-rowmajorB-noPack";
        } else if (opt.kernelMode == 9) {
            kernelModeName = "regblk8x4-A64K4-onlyPackA";
        } else if (opt.kernelMode == 10) {
            kernelModeName = "regblk8x4-BK4N32-onlyPackB";
        }
        std::cout << "Kernel mode: " << kernelModeName << std::endl;
        std::cout << "Subgroup size: " << ctx.getSubgroupSize() << std::endl;
        std::cout << "CoopMat support: " << (ctx.supportsCoopMat() ? "Yes" : "No")
                  << " (not used in baseline)" << std::endl;

        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        runtime.enableTimeProfile(true);

        std::vector<uint32_t> shapeA = {opt.dims.M, opt.dims.K};
        if (aLayout == ALayoutMode::M32K4) {
            shapeA = {opt.dims.M / 32u, opt.dims.K / 4u, 32u, 4u};
        } else if (aLayout == ALayoutMode::M64K4) {
            shapeA = {opt.dims.M / 64u, opt.dims.K / 4u, 64u, 4u};
        }
        TensorSpec specA{"A", TensorScalarType::Float32, shapeA, TensorUsage::Input};
        std::vector<uint32_t> shapeB = {opt.dims.N, opt.dims.K};
        if (bLayout == BLayoutMode::KN) {
            shapeB = {opt.dims.K, opt.dims.N};
        } else if (bLayout == BLayoutMode::K4N32) {
            shapeB = {opt.dims.K / 4u, opt.dims.N / 32u, 4u, 32u};
        }
        TensorSpec specB{"B", TensorScalarType::Float32, shapeB, TensorUsage::Input};
        TensorSpec specC{"C", TensorScalarType::Float32, {opt.dims.M, opt.dims.N}, TensorUsage::Output};

        Tensor* A = runtime.createTensor(specA);
        Tensor* B = runtime.createTensor(specB);
        Tensor* C = runtime.createTensor(specC);

        std::vector<uint8_t> pushConstants(sizeof(GemmDims));
        std::memcpy(pushConstants.data(), &opt.dims, sizeof(GemmDims));

        Shape3D lSize{opt.localX, opt.localY, 1};
        std::string opName = "gemm_naive_colmajor_b";
        std::string shaderName = "gemm_naive_colmajor_b";
        if (opt.kernelMode == 1) {
            lSize = {16, 16, 1};
            opName = "gemm_shared_tiled_colmajor_b";
            shaderName = "gemm_shared_tiled_colmajor_b";
        } else if (opt.kernelMode == 2) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk4x4_colmajor_b";
            shaderName = "gemm_regblk4x4_colmajor_b";
        } else if (opt.kernelMode == 3) {
            lSize = {64, 1, 1};
            opName = "gemm_reorder_sg64_colmajor_b";
            shaderName = "gemm_reorder_sg64_colmajor_b";
        } else if (opt.kernelMode == 4) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk4x4_rowmajor_b";
            shaderName = "gemm_regblk4x4_rowmajor_b";
        } else if (opt.kernelMode == 5) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk4x4_rowmajor_b_k4n32pack";
            shaderName = "gemm_regblk4x4_rowmajor_b_k4n32pack";
        } else if (opt.kernelMode == 6) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk4x4_a32k4_bk4n32pack";
            shaderName = "gemm_regblk4x4_a32k4_bk4n32pack";
        } else if (opt.kernelMode == 7) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk8x4_a64k4_bk4n32pack";
            shaderName = "gemm_regblk8x4_a64k4_bk4n32pack";
        } else if (opt.kernelMode == 8) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk8x4_rowmajor_b";
            shaderName = "gemm_regblk8x4_rowmajor_b";
        } else if (opt.kernelMode == 9) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk8x4_a64k4_rowmajor_b";
            shaderName = "gemm_regblk8x4_a64k4_rowmajor_b";
        } else if (opt.kernelMode == 10) {
            lSize = {8, 8, 1};
            opName = "gemm_regblk8x4_rowmajor_a_bk4n32pack";
            shaderName = "gemm_regblk8x4_rowmajor_a_bk4n32pack";
        }
        uint32_t tileNPerWG = lSize.x;
        uint32_t tileMPerWG = lSize.y;
        if (opt.kernelMode == 2 || opt.kernelMode == 4 || opt.kernelMode == 5 || opt.kernelMode == 6) {
            tileNPerWG *= 4;
            tileMPerWG *= 4;
        } else if (opt.kernelMode == 7 || opt.kernelMode == 8 || opt.kernelMode == 9 || opt.kernelMode == 10) {
            tileNPerWG *= 4;
            tileMPerWG *= 8;
        } else if (opt.kernelMode == 3) {
            tileMPerWG = 16;
        }
        Shape3D gCount{UP_DIV(opt.dims.N, tileNPerWG), UP_DIV(opt.dims.M, tileMPerWG), 1};
        std::vector<ComputeOp*> scheduledOps;
        std::vector<std::string> timedOpNames;
        auto createAndScheduleOp = [&](const ComputeOpSpec& spec) {
            ComputeOp* op = runtime.createOp(spec);
            scheduledOps.push_back(op);
            timedOpNames.push_back(op->spec().name);
        };

        if (opt.kernelMode == 7) {
            constexpr uint32_t kMainK4 = 512u; // 2048 / 4
            const uint32_t kVec4 = opt.dims.K / 4u;

            if (kVec4 >= kMainK4) {
                ComputeOpSpec mainSpec{
                    "gemm_regblk8x4_a64k4_bk4n32pack_main2048",
                    "shaders/spv",
                    "gemm_regblk8x4_a64k4_bk4n32pack_main2048",
                    {A, B},
                    {C},
                    gCount,
                    pushConstants,
                    lSize
                };
                createAndScheduleOp(mainSpec);

                if (kVec4 > kMainK4) {
                    GemmDimsWithK4Base tailDims{opt.dims.M, opt.dims.N, opt.dims.K, kMainK4};
                    std::vector<uint8_t> tailPushConstants(sizeof(GemmDimsWithK4Base));
                    std::memcpy(tailPushConstants.data(), &tailDims, sizeof(GemmDimsWithK4Base));

                    ComputeOpSpec tailSpec{
                        "gemm_regblk8x4_a64k4_bk4n32pack_tail",
                        "shaders/spv",
                        "gemm_regblk8x4_a64k4_bk4n32pack_tail",
                        {A, B, C},
                        {},
                        gCount,
                        tailPushConstants,
                        lSize
                    };
                    createAndScheduleOp(tailSpec);
                }
            } else {
                ComputeOpSpec fallbackSpec{
                    opName,
                    "shaders/spv",
                    shaderName,
                    {A, B},
                    {C},
                    gCount,
                    pushConstants,
                    lSize
                };
                createAndScheduleOp(fallbackSpec);
            }
        } else {
            ComputeOpSpec gemmSpec{
                opName,
                "shaders/spv",
                shaderName,
                {A, B},
                {C},
                gCount,
                pushConstants,
                lSize
            };
            createAndScheduleOp(gemmSpec);
        }

        runtime.beginRecord();
        for (const auto* op : scheduledOps) {
            runtime.enqueue(op);
        }
        runtime.endRecord();

        std::vector<uint16_t> aHalf;
        std::vector<uint16_t> bHalf;
        fillInputsFp16(opt.dims, aHalf, bHalf);
        std::vector<uint16_t> aUpload;
        if (aLayout == ALayoutMode::M32K4) {
            aUpload = reorderA_MK_to_M32K4(aHalf, opt.dims);
        } else if (aLayout == ALayoutMode::M64K4) {
            aUpload = reorderA_MK_to_M64K4(aHalf, opt.dims);
        } else {
            aUpload = aHalf;
        }
        std::vector<uint16_t> bUpload;
        if (bLayout == BLayoutMode::KN) {
            bUpload = reorderB_NK_to_KN(bHalf, opt.dims);
        } else if (bLayout == BLayoutMode::K4N32) {
            bUpload = reorderB_NK_to_K4N32(bHalf, opt.dims);
        } else {
            bUpload = bHalf;
        }
        runtime.loadInput(*A, aUpload.data(), aUpload.size() * sizeof(uint16_t));
        runtime.loadInput(*B, bUpload.data(), bUpload.size() * sizeof(uint16_t));

        for (int i = 0; i < opt.warmup; ++i) {
            runtime.inference();
        }

        double totalMs = 0.0;
        int measured = 0;
        for (int i = 0; i < opt.iterations; ++i) {
            runtime.inference();
            auto stats = runtime.getPerfStats();
            double opMs = resolveRecordedOpsMs(stats, timedOpNames);
            if (opMs >= 0.0) {
                totalMs += opMs;
                measured++;
            }
        }
        if (measured == 0) {
            throw std::runtime_error("Failed to collect timing stats.");
        }
        double avgMs = totalMs / static_cast<double>(measured);
        double gflops = (2.0 * static_cast<double>(opt.dims.M) * opt.dims.N * opt.dims.K) / (avgMs * 1e6);

        std::vector<float> cHost(static_cast<size_t>(opt.dims.M) * opt.dims.N, 0.0f);
        runtime.loadOutput(*C, cHost.data(), cHost.size() * sizeof(float));

        std::cout << "Dispatch: (" << gCount.x << ", " << gCount.y << ", " << gCount.z << "), "
                  << "Local: (" << lSize.x << ", " << lSize.y << ", " << lSize.z << ")" << std::endl;
        std::cout << "Avg GPU time: " << avgMs << " ms" << std::endl;
        std::cout << "Throughput: " << gflops << " GFLOPS" << std::endl;
        std::cout << "C[0..4]: ";
        for (int i = 0; i < 5 && i < static_cast<int>(cHost.size()); ++i) {
            std::cout << cHost[i] << " ";
        }
        std::cout << std::endl;

        bool passed = true;
        if (opt.verifyMode == 1) {
            passed = verifySparseLayout(runtime, *A, *B, *C, opt.dims, aLayout, bLayout);
        } else if (opt.verifyMode == 2) {
            passed = verifySampled(cHost, aHalf, bHalf, opt.dims, opt.sampleCount);
        } else if (opt.verifyMode == 3) {
            passed = verifyFull(cHost, aHalf, bHalf, opt.dims);
        } else {
            std::cout << "Verification mode: off" << std::endl;
        }

        if (!passed) {
            std::cerr << "Verification failed." << std::endl;
            return 2;
        }
        std::cout << "Done." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        printUsage();
        return 1;
    }
}
