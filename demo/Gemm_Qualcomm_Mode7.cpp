#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/Util.hpp"
#include "Vk_Compute/VkContext.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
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

struct GemmDimsWithMainBlocks {
    uint32_t M = 2560;
    uint32_t N = 2560;
    uint32_t K = 2560;
    uint32_t KBlock4096 = 0;
    uint32_t KBlock2048 = 0;
    uint32_t KBlock1024 = 0;
    uint32_t KBlock512 = 0;
};

struct GemmDimsWithMainBlocksAndSmall {
    uint32_t M = 2560;
    uint32_t N = 2560;
    uint32_t K = 2560;
    uint32_t KBlock4096 = 0;
    uint32_t KBlock2048 = 0;
    uint32_t KBlock1024 = 0;
    uint32_t KBlock512 = 0;
    uint32_t KBlock256 = 0;
    uint32_t KBlock128 = 0;
    uint32_t KBlock64 = 0;
};

struct Options {
    GemmDims dims{};
    int iterations = 10;
    int warmup = 2;
    int verifyMode = 1;    // 0: off, 1: sparse-layout, 2: sampled-numeric, 3: full-numeric
    int sampleCount = 256; // used when verifyMode=2
    int splitMode = 0;     // 0:auto(legacy), 1:single, 2:2048+tail, 3:2048*k+tail, 4:4096..512+tail, 5:single-shader 4096..64+tail, 6:single-shader 2048*k+tail, 7:single-shader 4096..512+tail, 8..17: single-shader fixed 512/1024/2048/4096/256/128/64/32/16/8 block + tail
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
    float sum = 0.0f;
    const size_t aBase = static_cast<size_t>(row) * dims.K;
    const size_t bBase = static_cast<size_t>(col) * dims.K;
    for (uint32_t k = 0; k < dims.K; ++k) {
        sum += halfToFloat(aHalf[aBase + k]) * halfToFloat(bHalf[bBase + k]);
    }
    return halfToFloat(floatToHalf(sum));
}

double findOpTimeMs(const std::vector<PerfStats>& stats, const std::string& name) {
    for (const auto& s : stats) {
        if (s.name == name) {
            return s.durationMs;
        }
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

bool verifySparseLayout(Runtime& runtime, Tensor& A, Tensor& B, Tensor& C, const GemmDims& dims) {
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
        aSparse[packedAIndexM64K4(dims, m, pivotK)] = h;
        rowFactors[m] = halfToFloat(h);
    }
    for (uint32_t n = 0; n < dims.N; ++n) {
        float v = static_cast<float>(static_cast<int>(n % 19) - 9) / 7.0f;
        uint16_t h = floatToHalf(v);
        bSparse[packedBIndexK4N32(dims, pivotK, n)] = h;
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
    std::cout << "Usage: ./Gemm_Qualcomm_Mode7 [M N K [splitMode] [iters] [warmup] [verifyMode] [sampleCount]]\n"
              << "  verifyMode: 0=off, 1=sparse-layout(default), 2=sampled-numeric, 3=full-numeric\n"
              << "  splitMode: 0=auto(default, legacy split), 1=single-kernel, 2=split(main2048+tail), 3=split(main2048*k_block_num+tail), 4=split(main4096/2048/1024/512+tail), 5=single-shader(main4096/2048/1024/512/256/128/64+tail), 6=single-shader(main2048*k_block_num+tail), 7=single-shader(main4096/2048/1024/512+tail), 8=single-shader(main512*k_block_num+tail), 9=single-shader(main1024*k_block_num+tail), 10=single-shader(main2048*k_block_num+tail,fixed), 11=single-shader(main4096*k_block_num+tail), 12=single-shader(main256*k_block_num+tail), 13=single-shader(main128*k_block_num+tail), 14=single-shader(main64*k_block_num+tail), 15=single-shader(main32*k_block_num+tail), 16=single-shader(main16*k_block_num+tail), 17=single-shader(main8*k_block_num+tail)\n"
              << "  Note: requires aligned shapes: M%64==0, N%32==0, K%4==0\n"
              << "  Defaults: M=N=K=2560, iters=10, warmup=2, verifyMode=1, sampleCount=256, splitMode=0\n";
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
        opt.splitMode = std::stoi(argv[4]);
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
        opt.sampleCount <= 0 || opt.splitMode < 0 || opt.splitMode > 17) {
        throw std::runtime_error("Invalid options.");
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options opt = parseOptions(argc, argv);
        if ((opt.dims.M % 64u) != 0u || (opt.dims.N % 32u) != 0u || (opt.dims.K % 4u) != 0u) {
            throw std::runtime_error("Mode7 requires M%64==0, N%32==0, K%4==0.");
        }

        constexpr uint32_t kMainK4 = 512u; // 2048 / 4
        const uint32_t kVec4 = opt.dims.K / 4u;
        bool useSplit = false;
        bool useMultiBlockMain2048 = false;
        bool useMultiLevelMain = false;
        bool useSingleShaderMultiLevel = false;
        bool useSingleShader2048xk = false;
        bool useSingleShaderMain4096To512 = false;
        bool useSingleShaderFixedBlock = false;
        uint32_t fixedBlockMainK = 0u;
        uint32_t fixedBlockMainK4 = 0u;
        uint32_t fixedBlockNum = 0u;
        std::string fixedBlockShaderName;
        std::string fixedBlockOpName;
        uint32_t kBlockNum2048 = 0u;
        uint32_t kBlockNum4096 = 0u;
        uint32_t kBlockNum1024 = 0u;
        uint32_t kBlockNum512 = 0u;
        uint32_t kBlockNum256 = 0u;
        uint32_t kBlockNum128 = 0u;
        uint32_t kBlockNum64 = 0u;
        uint32_t kMainCoveredK4 = 0u;
        if (opt.splitMode == 0) {
            useSplit = (kVec4 >= kMainK4);
        } else if (opt.splitMode == 1) {
            useSplit = false;
        } else if (opt.splitMode == 2) {
            if (kVec4 < kMainK4) {
                throw std::runtime_error("splitMode=2 requires K>=2048.");
            }
            useSplit = true;
        } else if (opt.splitMode == 3) {
            if (kVec4 < kMainK4) {
                throw std::runtime_error("splitMode=3 requires K>=2048.");
            }
            useSplit = true;
            useMultiBlockMain2048 = true;
            kBlockNum2048 = kVec4 / kMainK4;
            kMainCoveredK4 = kBlockNum2048 * kMainK4;
        } else if (opt.splitMode == 4) {
            // Hierarchical block decomposition:
            // K = 4096 * b4096 + 2048 * b2048 + 1024 * b1024 + 512 * b512 + tail
            useSplit = true;
            useMultiLevelMain = true;
            uint32_t remainK4 = kVec4;
            constexpr uint32_t k4Per4096 = 1024u;
            constexpr uint32_t k4Per2048 = 512u;
            constexpr uint32_t k4Per1024 = 256u;
            constexpr uint32_t k4Per512 = 128u;
            kBlockNum4096 = remainK4 / k4Per4096;
            remainK4 -= kBlockNum4096 * k4Per4096;
            kBlockNum2048 = remainK4 / k4Per2048;
            remainK4 -= kBlockNum2048 * k4Per2048;
            kBlockNum1024 = remainK4 / k4Per1024;
            remainK4 -= kBlockNum1024 * k4Per1024;
            kBlockNum512 = remainK4 / k4Per512;
            remainK4 -= kBlockNum512 * k4Per512;
            kMainCoveredK4 = kVec4 - remainK4;
        } else if (opt.splitMode == 5) {
            // Single-shader hierarchical decomposition:
            // K = 4096*b4096 + 2048*b2048 + 1024*b1024 + 512*b512 + 256*b256 + 128*b128 + 64*b64 + tail
            useSplit = false;
            useSingleShaderMultiLevel = true;
            uint32_t remainK4 = kVec4;
            constexpr uint32_t k4Per4096 = 1024u;
            constexpr uint32_t k4Per2048 = 512u;
            constexpr uint32_t k4Per1024 = 256u;
            constexpr uint32_t k4Per512 = 128u;
            constexpr uint32_t k4Per256 = 64u;
            constexpr uint32_t k4Per128 = 32u;
            constexpr uint32_t k4Per64 = 16u;
            kBlockNum4096 = remainK4 / k4Per4096;
            remainK4 -= kBlockNum4096 * k4Per4096;
            kBlockNum2048 = remainK4 / k4Per2048;
            remainK4 -= kBlockNum2048 * k4Per2048;
            kBlockNum1024 = remainK4 / k4Per1024;
            remainK4 -= kBlockNum1024 * k4Per1024;
            kBlockNum512 = remainK4 / k4Per512;
            remainK4 -= kBlockNum512 * k4Per512;
            kBlockNum256 = remainK4 / k4Per256;
            remainK4 -= kBlockNum256 * k4Per256;
            kBlockNum128 = remainK4 / k4Per128;
            remainK4 -= kBlockNum128 * k4Per128;
            kBlockNum64 = remainK4 / k4Per64;
            remainK4 -= kBlockNum64 * k4Per64;
            kMainCoveredK4 = kVec4 - remainK4;
        } else if (opt.splitMode == 6) {
            // Single-shader 2048-block decomposition:
            // K = 2048 * k_block_num + tail
            useSplit = false;
            useSingleShader2048xk = true;
            kBlockNum2048 = kVec4 / kMainK4;
            kMainCoveredK4 = kBlockNum2048 * kMainK4;
        } else if (opt.splitMode == 7) {
            // Single-shader splitMode4-style decomposition:
            // K = 4096 * b4096 + 2048 * b2048 + 1024 * b1024 + 512 * b512 + tail
            useSplit = false;
            useSingleShaderMain4096To512 = true;
            uint32_t remainK4 = kVec4;
            constexpr uint32_t k4Per4096 = 1024u;
            constexpr uint32_t k4Per2048 = 512u;
            constexpr uint32_t k4Per1024 = 256u;
            constexpr uint32_t k4Per512 = 128u;
            kBlockNum4096 = remainK4 / k4Per4096;
            remainK4 -= kBlockNum4096 * k4Per4096;
            kBlockNum2048 = remainK4 / k4Per2048;
            remainK4 -= kBlockNum2048 * k4Per2048;
            kBlockNum1024 = remainK4 / k4Per1024;
            remainK4 -= kBlockNum1024 * k4Per1024;
            kBlockNum512 = remainK4 / k4Per512;
            remainK4 -= kBlockNum512 * k4Per512;
            kMainCoveredK4 = kVec4 - remainK4;
        } else if (opt.splitMode >= 8 && opt.splitMode <= 17) {
            // Single-shader fixed-block decomposition:
            // K = BLOCK * block_num + tail
            useSplit = false;
            useSingleShaderFixedBlock = true;
            if (opt.splitMode == 8) {
                fixedBlockMainK = 512u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_512blk";
                fixedBlockOpName = "mode7_single_512blk";
            } else if (opt.splitMode == 9) {
                fixedBlockMainK = 1024u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_1024blk";
                fixedBlockOpName = "mode7_single_1024blk";
            } else if (opt.splitMode == 10) {
                fixedBlockMainK = 2048u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_2048xk";
                fixedBlockOpName = "mode7_single_2048blk";
            } else if (opt.splitMode == 11) {
                fixedBlockMainK = 4096u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_4096blk";
                fixedBlockOpName = "mode7_single_4096blk";
            } else if (opt.splitMode == 12) {
                fixedBlockMainK = 256u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_256blk";
                fixedBlockOpName = "mode7_single_256blk";
            } else if (opt.splitMode == 13) {
                fixedBlockMainK = 128u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_128blk";
                fixedBlockOpName = "mode7_single_128blk";
            } else if (opt.splitMode == 14) {
                fixedBlockMainK = 64u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_64blk";
                fixedBlockOpName = "mode7_single_64blk";
            } else if (opt.splitMode == 15) {
                fixedBlockMainK = 32u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_32blk";
                fixedBlockOpName = "mode7_single_32blk";
            } else if (opt.splitMode == 16) {
                fixedBlockMainK = 16u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_16blk";
                fixedBlockOpName = "mode7_single_16blk";
            } else {
                fixedBlockMainK = 8u;
                fixedBlockShaderName = "gemm_regblk8x4_a64k4_bk4n32pack_single_8blk";
                fixedBlockOpName = "mode7_single_8blk";
            }
            fixedBlockMainK4 = fixedBlockMainK / 4u;
            fixedBlockNum = kVec4 / fixedBlockMainK4;
            kMainCoveredK4 = fixedBlockNum * fixedBlockMainK4;
        }

        VkContext ctx(false);
        if (!ctx.supportsFP16()) {
            throw std::runtime_error("Device does not support FP16.");
        }

        std::cout << "=== GEMM Mode7 Dedicated Test (Qualcomm Mobile) ===" << std::endl;
        std::cout << "M=" << opt.dims.M << ", N=" << opt.dims.N << ", K=" << opt.dims.K << std::endl;
        std::cout << "Kernel: regblk8x4-A64K4-BK4N32Pack" << std::endl;
        std::cout << "Layout: A packed [M/64, K/4, M64, K4], B packed [K/4, N/32, K4, N32], C row-major [M,N]"
                  << std::endl;
        std::string splitModeName = "single-kernel";
        if (useSingleShaderFixedBlock) {
            splitModeName = "single-shader(main" + std::to_string(fixedBlockMainK) + "*k_block_num+tail)";
        } else if (useSingleShaderMain4096To512) {
            splitModeName = "single-shader(main4096/2048/1024/512+tail)";
        } else if (useSingleShader2048xk) {
            splitModeName = "single-shader(main2048*k_block_num+tail)";
        } else if (useSingleShaderMultiLevel) {
            splitModeName = "single-shader(main4096/2048/1024/512/256/128/64+tail)";
        } else if (useSplit && useMultiLevelMain) {
            splitModeName = "split(main4096/2048/1024/512+tail)";
        } else if (useSplit && useMultiBlockMain2048) {
            splitModeName = "split(main2048*k_block_num+tail)";
        } else if (useSplit) {
            splitModeName = "split(main2048+tail)";
        }
        std::cout << "Split mode: " << splitModeName << std::endl;
        if (useSingleShaderFixedBlock) {
            std::cout << "  k_block_num_" << fixedBlockMainK << "=" << fixedBlockNum
                      << ", main_K=" << (kMainCoveredK4 * 4u)
                      << ", tail_K=" << ((kVec4 - kMainCoveredK4) * 4u) << std::endl;
        } else if (useSingleShader2048xk || useMultiBlockMain2048) {
            std::cout << "  k_block_num_2048=" << kBlockNum2048
                      << ", main_K=" << (kMainCoveredK4 * 4u)
                      << ", tail_K=" << ((kVec4 - kMainCoveredK4) * 4u) << std::endl;
        } else if (useSingleShaderMain4096To512) {
            std::cout << "  k_block_num_4096=" << kBlockNum4096
                      << ", k_block_num_2048=" << kBlockNum2048
                      << ", k_block_num_1024=" << kBlockNum1024
                      << ", k_block_num_512=" << kBlockNum512
                      << ", main_K=" << (kMainCoveredK4 * 4u)
                      << ", tail_K=" << ((kVec4 - kMainCoveredK4) * 4u) << std::endl;
        } else if (useMultiLevelMain) {
            std::cout << "  k_block_num_4096=" << kBlockNum4096
                      << ", k_block_num_2048=" << kBlockNum2048
                      << ", k_block_num_1024=" << kBlockNum1024
                      << ", k_block_num_512=" << kBlockNum512
                      << ", main_K=" << (kMainCoveredK4 * 4u)
                      << ", tail_K=" << ((kVec4 - kMainCoveredK4) * 4u) << std::endl;
        } else if (useSingleShaderMultiLevel) {
            std::cout << "  k_block_num_4096=" << kBlockNum4096
                      << ", k_block_num_2048=" << kBlockNum2048
                      << ", k_block_num_1024=" << kBlockNum1024
                      << ", k_block_num_512=" << kBlockNum512
                      << ", k_block_num_256=" << kBlockNum256
                      << ", k_block_num_128=" << kBlockNum128
                      << ", k_block_num_64=" << kBlockNum64
                      << ", main_K=" << (kMainCoveredK4 * 4u)
                      << ", tail_K=" << ((kVec4 - kMainCoveredK4) * 4u) << std::endl;
        }
        std::cout << "Subgroup size: " << ctx.getSubgroupSize() << std::endl;
        std::cout << "CoopMat support: " << (ctx.supportsCoopMat() ? "Yes" : "No")
                  << " (not used in this demo)" << std::endl;

        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        runtime.enableTimeProfile(true);

        TensorSpec specA{
            "A",
            TensorScalarType::Float32,
            {opt.dims.M / 64u, opt.dims.K / 4u, 64u, 4u},
            TensorUsage::Input
        };
        TensorSpec specB{
            "B",
            TensorScalarType::Float32,
            {opt.dims.K / 4u, opt.dims.N / 32u, 4u, 32u},
            TensorUsage::Input
        };
        TensorSpec specC{"C", TensorScalarType::Float32, {opt.dims.M, opt.dims.N}, TensorUsage::Output};

        Tensor* A = runtime.createTensor(specA);
        Tensor* B = runtime.createTensor(specB);
        Tensor* C = runtime.createTensor(specC);

        const Shape3D lSize{8, 8, 1};
        const uint32_t tileNPerWG = 32u;
        const uint32_t tileMPerWG = 64u;
        const Shape3D gCount{UP_DIV(opt.dims.N, tileNPerWG), UP_DIV(opt.dims.M, tileMPerWG), 1};

        std::vector<uint8_t> basePushConstants(sizeof(GemmDims));
        std::memcpy(basePushConstants.data(), &opt.dims, sizeof(GemmDims));

        std::vector<ComputeOp*> scheduledOps;
        std::vector<std::string> timedOpNames;
        auto createAndScheduleOp = [&](const ComputeOpSpec& spec) {
            ComputeOp* op = runtime.createOp(spec);
            scheduledOps.push_back(op);
            timedOpNames.push_back(op->spec().name);
        };

        if (useSplit) {
            uint32_t tailK4Base = 0u;
            if (useMultiLevelMain) {
                tailK4Base = kMainCoveredK4;
                if (kMainCoveredK4 > 0u) {
                    GemmDimsWithMainBlocks mainDims{
                        opt.dims.M,
                        opt.dims.N,
                        opt.dims.K,
                        kBlockNum4096,
                        kBlockNum2048,
                        kBlockNum1024,
                        kBlockNum512
                    };
                    std::vector<uint8_t> mainPushConstants(sizeof(GemmDimsWithMainBlocks));
                    std::memcpy(mainPushConstants.data(), &mainDims, sizeof(GemmDimsWithMainBlocks));

                    ComputeOpSpec mainSpec{
                        "mode7_main_multi",
                        "shaders/spv",
                        "gemm_regblk8x4_a64k4_bk4n32pack_main_multi",
                        {A, B},
                        {C},
                        gCount,
                        mainPushConstants,
                        lSize
                    };
                    createAndScheduleOp(mainSpec);
                }
            } else {
                std::string mainOpName = useMultiBlockMain2048 ? "mode7_main2048xk" : "mode7_main2048";
                std::string mainShaderName = useMultiBlockMain2048
                    ? "gemm_regblk8x4_a64k4_bk4n32pack_main2048xk"
                    : "gemm_regblk8x4_a64k4_bk4n32pack_main2048";
                ComputeOpSpec mainSpec{
                    mainOpName,
                    "shaders/spv",
                    mainShaderName,
                    {A, B},
                    {C},
                    gCount,
                    basePushConstants,
                    lSize
                };
                createAndScheduleOp(mainSpec);
                tailK4Base = useMultiBlockMain2048 ? kMainCoveredK4 : kMainK4;
            }

            if (kVec4 > tailK4Base) {
                GemmDimsWithK4Base tailDims{opt.dims.M, opt.dims.N, opt.dims.K, tailK4Base};
                std::vector<uint8_t> tailPushConstants(sizeof(GemmDimsWithK4Base));
                std::memcpy(tailPushConstants.data(), &tailDims, sizeof(GemmDimsWithK4Base));

                ComputeOpSpec tailSpec{
                    "mode7_tail",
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
        } else if (useSingleShaderMultiLevel) {
            GemmDimsWithMainBlocksAndSmall mainDims{
                opt.dims.M,
                opt.dims.N,
                opt.dims.K,
                kBlockNum4096,
                kBlockNum2048,
                kBlockNum1024,
                kBlockNum512,
                kBlockNum256,
                kBlockNum128,
                kBlockNum64
            };
            std::vector<uint8_t> mainPushConstants(sizeof(GemmDimsWithMainBlocksAndSmall));
            std::memcpy(mainPushConstants.data(), &mainDims, sizeof(GemmDimsWithMainBlocksAndSmall));

            ComputeOpSpec singleMultiSpec{
                "mode7_single_multi",
                "shaders/spv",
                "gemm_regblk8x4_a64k4_bk4n32pack_single_multi",
                {A, B},
                {C},
                gCount,
                mainPushConstants,
                lSize
            };
            createAndScheduleOp(singleMultiSpec);
        } else if (useSingleShader2048xk) {
            ComputeOpSpec single2048xkSpec{
                "mode7_single_2048xk",
                "shaders/spv",
                "gemm_regblk8x4_a64k4_bk4n32pack_single_2048xk",
                {A, B},
                {C},
                gCount,
                basePushConstants,
                lSize
            };
            createAndScheduleOp(single2048xkSpec);
        } else if (useSingleShaderMain4096To512) {
            GemmDimsWithMainBlocks mainDims{
                opt.dims.M,
                opt.dims.N,
                opt.dims.K,
                kBlockNum4096,
                kBlockNum2048,
                kBlockNum1024,
                kBlockNum512
            };
            std::vector<uint8_t> mainPushConstants(sizeof(GemmDimsWithMainBlocks));
            std::memcpy(mainPushConstants.data(), &mainDims, sizeof(GemmDimsWithMainBlocks));

            ComputeOpSpec singleMainMultiSpec{
                "mode7_single_main_multi",
                "shaders/spv",
                "gemm_regblk8x4_a64k4_bk4n32pack_single_main_multi",
                {A, B},
                {C},
                gCount,
                mainPushConstants,
                lSize
            };
            createAndScheduleOp(singleMainMultiSpec);
        } else if (useSingleShaderFixedBlock) {
            ComputeOpSpec fixedBlockSpec{
                fixedBlockOpName,
                "shaders/spv",
                fixedBlockShaderName,
                {A, B},
                {C},
                gCount,
                basePushConstants,
                lSize
            };
            createAndScheduleOp(fixedBlockSpec);
        } else {
            ComputeOpSpec singleSpec{
                "mode7_single",
                "shaders/spv",
                "gemm_regblk8x4_a64k4_bk4n32pack",
                {A, B},
                {C},
                gCount,
                basePushConstants,
                lSize
            };
            createAndScheduleOp(singleSpec);
        }

        runtime.beginRecord();
        for (const auto* op : scheduledOps) {
            runtime.enqueue(op);
        }
        runtime.endRecord();

        std::vector<uint16_t> aHalf;
        std::vector<uint16_t> bHalf;
        fillInputsFp16(opt.dims, aHalf, bHalf);
        std::vector<uint16_t> aUpload = reorderA_MK_to_M64K4(aHalf, opt.dims);
        std::vector<uint16_t> bUpload = reorderB_NK_to_K4N32(bHalf, opt.dims);

        runtime.loadInput(*A, aUpload.data(), aUpload.size() * sizeof(uint16_t));
        runtime.loadInput(*B, bUpload.data(), bUpload.size() * sizeof(uint16_t));

        for (int i = 0; i < opt.warmup; ++i) {
            runtime.inference();
        }

        double totalMs = 0.0;
        int measured = 0;
        std::vector<double> perOpSumMs(timedOpNames.size(), 0.0);
        std::vector<int> perOpHitCount(timedOpNames.size(), 0);
        for (int i = 0; i < opt.iterations; ++i) {
            runtime.inference();
            auto stats = runtime.getPerfStats();

            double iterSum = 0.0;
            bool validIter = true;
            for (size_t opIdx = 0; opIdx < timedOpNames.size(); ++opIdx) {
                double ms = findOpTimeMs(stats, timedOpNames[opIdx]);
                if (ms < 0.0) {
                    validIter = false;
                    break;
                }
                perOpSumMs[opIdx] += ms;
                perOpHitCount[opIdx]++;
                iterSum += ms;
            }
            if (validIter) {
                totalMs += iterSum;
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
        std::cout << "Avg GPU time (scheduled ops sum): " << avgMs << " ms" << std::endl;
        for (size_t opIdx = 0; opIdx < timedOpNames.size(); ++opIdx) {
            if (perOpHitCount[opIdx] > 0) {
                double opAvg = perOpSumMs[opIdx] / static_cast<double>(perOpHitCount[opIdx]);
                std::cout << "  " << timedOpNames[opIdx] << ": " << opAvg << " ms" << std::endl;
            }
        }
        std::cout << "Throughput: " << gflops << " GFLOPS" << std::endl;
        std::cout << "C[0..4]: ";
        for (int i = 0; i < 5 && i < static_cast<int>(cHost.size()); ++i) {
            std::cout << cHost[i] << " ";
        }
        std::cout << std::endl;

        bool passed = true;
        if (opt.verifyMode == 1) {
            passed = verifySparseLayout(runtime, *A, *B, *C, opt.dims);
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
