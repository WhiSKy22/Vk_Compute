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

struct PackADims {
    uint32_t M = 2560;
    uint32_t K = 2560;
};

struct PackBDims {
    uint32_t N = 2560;
    uint32_t K = 2560;
};

struct UnpackCDims {
    uint32_t M = 2560;
    uint32_t N = 2560;
};

struct Options {
    GemmDims dims{};
    int iterations = 10;
    int warmup = 2;
    int verifyMode = 2;    // 0: off, 1: sparse-e2e, 2: sampled(default), 3: full
    int sampleCount = 256; // valid when verifyMode=2
    int activation = 0;    // 0: none, 1: relu, 2: relu6
};

struct TransferTraffic {
    double readBytes = 0.0;
    double writeBytes = 0.0;

    double totalBytes() const {
        return readBytes + writeBytes;
    }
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

const char* activationName(int activation) {
    switch (activation) {
    case 0:
        return "none";
    case 1:
        return "relu";
    case 2:
        return "relu6";
    default:
        return "unknown";
    }
}

float applyActivationFloat(float value, int activation) {
    if (activation == 1) {
        return std::max(value, 0.0f);
    }
    if (activation == 2) {
        return std::min(std::max(value, 0.0f), 6.0f);
    }
    return value;
}

void fillInputsFp16(const GemmDims& dims,
                    std::vector<uint16_t>& aMKHalf,
                    std::vector<uint16_t>& bNKHalf,
                    std::vector<uint16_t>& biasHalf) {
    const size_t sizeA = static_cast<size_t>(dims.M) * dims.K; // A row-major [M, K]
    const size_t sizeB = static_cast<size_t>(dims.N) * dims.K; // B row-major [N, K]
    aMKHalf.resize(sizeA);
    bNKHalf.resize(sizeB);
    biasHalf.resize(dims.N);

    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            uint32_t seed = lcg((m + 1u) * 2246822519u ^ (k + 1u) * 3266489917u);
            float v = signedUnitFromBits(seed);
            aMKHalf[static_cast<size_t>(m) * dims.K + k] = floatToHalf(v);
        }
    }

    for (uint32_t n = 0; n < dims.N; ++n) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            uint32_t seed = lcg((n + 1u) * 668265263u ^ (k + 1u) * 374761393u);
            float v = signedUnitFromBits(seed);
            bNKHalf[static_cast<size_t>(n) * dims.K + k] = floatToHalf(v);
        }
    }

    for (uint32_t n = 0; n < dims.N; ++n) {
        uint32_t seed = lcg((n + 1u) * 2654435761u ^ 0x9E3779B9u);
        float v = signedUnitFromBits(seed) * 0.5f;
        biasHalf[n] = floatToHalf(v);
    }
}

size_t realAIndexK4M4(const GemmDims& dims, uint32_t m, uint32_t k) {
    const uint32_t k4 = k / 4u;
    const uint32_t kIn4 = k % 4u;
    return ((static_cast<size_t>(k4) * dims.M + m) * 4u + kIn4);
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

size_t realCIndexN4M4(const GemmDims& dims, uint32_t m, uint32_t n) {
    const uint32_t n4 = n / 4u;
    const uint32_t nIn4 = n % 4u;
    return ((static_cast<size_t>(n4) * dims.M + m) * 4u + nIn4);
}

std::vector<uint16_t> reorderA_MK_to_K4M4(const std::vector<uint16_t>& aMK, const GemmDims& dims) {
    if (dims.K % 4u != 0u) {
        throw std::runtime_error("A K4M4 layout requires K % 4 == 0.");
    }
    std::vector<uint16_t> out(static_cast<size_t>(dims.M) * dims.K, 0);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            out[realAIndexK4M4(dims, m, k)] = aMK[static_cast<size_t>(m) * dims.K + k];
        }
    }
    return out;
}

std::vector<uint16_t> reorderA_MK_to_M64K4(const std::vector<uint16_t>& aMK, const GemmDims& dims) {
    if (dims.M % 64u != 0u || dims.K % 4u != 0u) {
        throw std::runtime_error("A M64K4 packing requires M % 64 == 0 and K % 4 == 0.");
    }
    std::vector<uint16_t> out(static_cast<size_t>(dims.M) * dims.K, 0);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            out[packedAIndexM64K4(dims, m, k)] = aMK[static_cast<size_t>(m) * dims.K + k];
        }
    }
    return out;
}

std::vector<uint16_t> reorderB_NK_to_K4N32(const std::vector<uint16_t>& bNK, const GemmDims& dims) {
    if (dims.K % 4u != 0u || dims.N % 32u != 0u) {
        throw std::runtime_error("B K4N32 packing requires K % 4 == 0 and N % 32 == 0.");
    }
    std::vector<uint16_t> out(static_cast<size_t>(dims.K) * dims.N, 0);
    for (uint32_t k = 0; k < dims.K; ++k) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            out[packedBIndexK4N32(dims, k, n)] = bNK[static_cast<size_t>(n) * dims.K + k];
        }
    }
    return out;
}

std::vector<float> reorderC_MN_to_N4M4(const std::vector<float>& cMN, const GemmDims& dims) {
    std::vector<float> out(static_cast<size_t>(dims.M) * dims.N, 0.0f);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            out[realCIndexN4M4(dims, m, n)] = cMN[static_cast<size_t>(m) * dims.N + n];
        }
    }
    return out;
}

std::vector<float> halfVectorToFloat(const std::vector<uint16_t>& halfData) {
    std::vector<float> out(halfData.size(), 0.0f);
    for (size_t i = 0; i < halfData.size(); ++i) {
        out[i] = halfToFloat(halfData[i]);
    }
    return out;
}

float dotReference(const std::vector<uint16_t>& aMKHalf,
                   const std::vector<uint16_t>& bNKHalf,
                   const GemmDims& dims,
                   uint32_t row,
                   uint32_t col) {
    float sum = 0.0f;
    const size_t aBase = static_cast<size_t>(row) * dims.K;
    const size_t bBase = static_cast<size_t>(col) * dims.K;
    for (uint32_t k = 0; k < dims.K; ++k) {
        sum += halfToFloat(aMKHalf[aBase + k]) * halfToFloat(bNKHalf[bBase + k]);
    }
    return halfToFloat(floatToHalf(sum));
}

float elementReferenceWithBiasActivation(const std::vector<uint16_t>& aMKHalf,
                                         const std::vector<uint16_t>& bNKHalf,
                                         const std::vector<uint16_t>& biasHalf,
                                         const GemmDims& dims,
                                         uint32_t row,
                                         uint32_t col,
                                         int activation) {
    float y = dotReference(aMKHalf, bNKHalf, dims, row, col) + halfToFloat(biasHalf[col]);
    y = applyActivationFloat(y, activation);
    return halfToFloat(floatToHalf(y));
}

double findOpTimeMs(const std::vector<PerfStats>& stats, const std::string& name) {
    for (const auto& s : stats) {
        if (s.name == name) {
            return s.durationMs;
        }
    }
    return -1.0;
}

TransferTraffic transferTrafficBytes(const std::string& opName, const GemmDims& dims) {
    constexpr double fp16Bytes = 2.0;
    TransferTraffic traffic{};

    if (opName == "pack_a") {
        const double oneSide = static_cast<double>(dims.M) * dims.K * fp16Bytes;
        traffic.readBytes = oneSide;
        traffic.writeBytes = oneSide;
    } else if (opName == "pack_b") {
        const double oneSide = static_cast<double>(dims.N) * dims.K * fp16Bytes;
        traffic.readBytes = oneSide;
        traffic.writeBytes = oneSide;
    } else if (opName == "unpack_c") {
        const double oneSide = static_cast<double>(dims.M) * dims.N * fp16Bytes;
        traffic.readBytes = oneSide;
        traffic.writeBytes = oneSide;
    }

    return traffic;
}

double bytesPerMsToGBs(double bytes, double ms) {
    if (ms <= 0.0) {
        return 0.0;
    }
    return bytes / (ms * 1e6);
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

bool verifyPackStage(const std::string& name,
                     const std::vector<float>& gpu,
                     const std::vector<uint16_t>& refHalf) {
    std::vector<float> ref = halfVectorToFloat(refHalf);
    std::cout << "Verification stage: " << name << std::endl;
    return verifyWithAbsTolerance(gpu.data(), ref.data(), ref.size(), 0.0f);
}

bool verifyUnpackStage(const std::vector<float>& cMidMN,
                       const std::vector<float>& cRealN4M4,
                       const GemmDims& dims) {
    std::vector<float> ref = reorderC_MN_to_N4M4(cMidMN, dims);
    std::cout << "Verification stage: unpack C ([M,N] -> [N/4,M,4])" << std::endl;
    return verifyWithAbsTolerance(cRealN4M4.data(), ref.data(), ref.size(), 0.0f);
}

bool verifySampledGemm(const std::vector<float>& cMidMN,
                       const std::vector<uint16_t>& aMKHalf,
                       const std::vector<uint16_t>& bNKHalf,
                       const std::vector<uint16_t>& biasHalf,
                       const GemmDims& dims,
                       int sampleCount,
                       int activation) {
    sampleCount = std::max(sampleCount, 1);
    std::vector<float> ref(sampleCount, 0.0f);
    std::vector<float> got(sampleCount, 0.0f);

    uint32_t state = 0x12345678u;
    for (int i = 0; i < sampleCount; ++i) {
        state = lcg(state);
        uint32_t row = state % dims.M;
        state = lcg(state);
        uint32_t col = state % dims.N;
        got[i] = cMidMN[static_cast<size_t>(row) * dims.N + col];
        ref[i] = elementReferenceWithBiasActivation(aMKHalf, bNKHalf, biasHalf, dims, row, col, activation);
    }

    std::cout << "Verification mode: sampled GEMM numeric (" << sampleCount << " points)" << std::endl;
    return verifyWithAbsTolerance(got.data(), ref.data(), ref.size(), numericAbsTolerance(dims));
}

bool verifyFullGemm(const std::vector<float>& cMidMN,
                    const std::vector<uint16_t>& aMKHalf,
                    const std::vector<uint16_t>& bNKHalf,
                    const std::vector<uint16_t>& biasHalf,
                    const GemmDims& dims,
                    int activation) {
    const size_t total = static_cast<size_t>(dims.M) * dims.N;
    std::vector<float> ref(total, 0.0f);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            ref[static_cast<size_t>(m) * dims.N + n] =
                elementReferenceWithBiasActivation(aMKHalf, bNKHalf, biasHalf, dims, m, n, activation);
        }
    }
    std::cout << "Verification mode: full GEMM numeric (" << dims.M << "x" << dims.N << ")" << std::endl;
    return verifyWithAbsTolerance(cMidMN.data(), ref.data(), total, numericAbsTolerance(dims));
}

bool verifySparseE2E(Runtime& runtime,
                     Tensor& AReal,
                     Tensor& BReal,
                     Tensor& Bias,
                     Tensor& APack,
                     Tensor& BPack,
                     Tensor& CMid,
                     Tensor& CReal,
                     const std::vector<uint16_t>& biasHalf,
                     const GemmDims& dims,
                     int activation) {
    const size_t sizeA = static_cast<size_t>(dims.M) * dims.K;
    const size_t sizeB = static_cast<size_t>(dims.N) * dims.K;
    const size_t sizeC = static_cast<size_t>(dims.M) * dims.N;
    const uint32_t pivotK = dims.K / 2u;

    std::vector<uint16_t> aSparseMK(sizeA, 0);
    std::vector<uint16_t> bSparseNK(sizeB, 0);
    std::vector<float> rowFactors(dims.M, 0.0f);
    std::vector<float> colFactors(dims.N, 0.0f);

    for (uint32_t m = 0; m < dims.M; ++m) {
        float v = static_cast<float>(static_cast<int>(m % 23u) - 11) / 8.0f;
        uint16_t h = floatToHalf(v);
        aSparseMK[static_cast<size_t>(m) * dims.K + pivotK] = h;
        rowFactors[m] = halfToFloat(h);
    }
    for (uint32_t n = 0; n < dims.N; ++n) {
        float v = static_cast<float>(static_cast<int>(n % 19u) - 9) / 7.0f;
        uint16_t h = floatToHalf(v);
        bSparseNK[static_cast<size_t>(n) * dims.K + pivotK] = h;
        colFactors[n] = halfToFloat(h);
    }

    std::vector<uint16_t> aSparseReal = reorderA_MK_to_K4M4(aSparseMK, dims);

    runtime.loadInput(AReal, aSparseReal.data(), aSparseReal.size() * sizeof(uint16_t));
    runtime.loadInput(BReal, bSparseNK.data(), bSparseNK.size() * sizeof(uint16_t));
    runtime.loadInput(Bias, biasHalf.data(), biasHalf.size() * sizeof(uint16_t));
    runtime.inference();

    std::vector<float> aPackOut(sizeA, 0.0f);
    std::vector<float> bPackOut(sizeB, 0.0f);
    std::vector<float> cMidOut(sizeC, 0.0f);
    std::vector<float> cRealOut(sizeC, 0.0f);
    runtime.loadOutput(APack, aPackOut.data(), aPackOut.size() * sizeof(float));
    runtime.loadOutput(BPack, bPackOut.data(), bPackOut.size() * sizeof(float));
    runtime.loadOutput(CMid, cMidOut.data(), cMidOut.size() * sizeof(float));
    runtime.loadOutput(CReal, cRealOut.data(), cRealOut.size() * sizeof(float));

    bool packAOk = verifyPackStage("pack A (sparse)", aPackOut, reorderA_MK_to_M64K4(aSparseMK, dims));
    bool packBOk = verifyPackStage("pack B (sparse)", bPackOut, reorderB_NK_to_K4N32(bSparseNK, dims));
    bool unpackOk = verifyUnpackStage(cMidOut, cRealOut, dims);

    std::vector<float> ref(sizeC, 0.0f);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            float y = halfToFloat(floatToHalf(rowFactors[m] * colFactors[n] + halfToFloat(biasHalf[n])));
            y = applyActivationFloat(y, activation);
            ref[static_cast<size_t>(m) * dims.N + n] = halfToFloat(floatToHalf(y));
        }
    }

    std::cout << "Verification mode: sparse-e2e (pivot k=" << pivotK << ", full C_mid check)" << std::endl;
    bool gemmOk = verifyWithAbsTolerance(cMidOut.data(), ref.data(), ref.size(), 2e-3f);
    return packAOk && packBOk && unpackOk && gemmOk;
}

void printUsage() {
    std::cout << "Usage: ./Gemm_Qualcomm_Single64Blk [M N K [iters] [warmup] [verifyMode] [sampleCount] [activation]]\n"
              << "  verifyMode: 0=off, 1=sparse-e2e, 2=sampled(default), 3=full\n"
              << "  activation: 0=none(default), 1=relu, 2=relu6\n"
              << "  Note: requires aligned shapes: M%64==0, N%32==0, K%4==0\n"
              << "  Defaults: M=N=K=2560, iters=10, warmup=2, verifyMode=2, sampleCount=256, activation=0\n";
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
        opt.iterations = std::stoi(argv[4]);
    }
    if (argc >= 6) {
        opt.warmup = std::stoi(argv[5]);
    }
    if (argc >= 7) {
        opt.verifyMode = std::stoi(argv[6]);
    }
    if (argc >= 8) {
        opt.sampleCount = std::stoi(argv[7]);
    }
    if (argc >= 9) {
        opt.activation = std::stoi(argv[8]);
    }
    if (opt.dims.M == 0u || opt.dims.N == 0u || opt.dims.K == 0u ||
        opt.iterations <= 0 || opt.warmup < 0 || opt.verifyMode < 0 || opt.verifyMode > 3 ||
        opt.sampleCount <= 0 || opt.activation < 0 || opt.activation > 2) {
        throw std::runtime_error("Invalid options.");
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options opt = parseOptions(argc, argv);
        if ((opt.dims.M % 64u) != 0u || (opt.dims.N % 32u) != 0u || (opt.dims.K % 4u) != 0u) {
            throw std::runtime_error("E2E mode requires M%64==0, N%32==0, K%4==0.");
        }

        VkContext ctx(false);
        if (!ctx.supportsFP16()) {
            throw std::runtime_error("Device does not support FP16.");
        }

        std::cout << "=== GEMM Single64Blk E2E Test (Qualcomm Mobile) ===" << std::endl;
        std::cout << "M=" << opt.dims.M << ", N=" << opt.dims.N << ", K=" << opt.dims.K << std::endl;
        std::cout << "Pipeline: packA + packB + gemm_m8n4 + unpackC" << std::endl;
        std::cout << "A(real): [K/4, M, 4], B(real): [N, K], Bias: [N], C(real): [N/4, M, 4]" << std::endl;
        std::cout << "Activation: " << activationName(opt.activation) << " (" << opt.activation << ")" << std::endl;
        std::cout << "Subgroup size: " << ctx.getSubgroupSize() << std::endl;
        std::cout << "CoopMat support: " << (ctx.supportsCoopMat() ? "Yes" : "No")
                  << " (not used in this demo)" << std::endl;

        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP16);
        runtime.enableTimeProfile(true);

        TensorSpec specAReal{
            "A_real",
            TensorScalarType::Float32,
            {opt.dims.K / 4u, opt.dims.M, 4u},
            TensorUsage::Input
        };
        TensorSpec specBReal{
            "B_real",
            TensorScalarType::Float32,
            {opt.dims.N, opt.dims.K},
            TensorUsage::Input
        };
        TensorSpec specBias{
            "Bias",
            TensorScalarType::Float32,
            {opt.dims.N},
            TensorUsage::Input
        };
        TensorSpec specAPack{
            "A_pack",
            TensorScalarType::Float32,
            {opt.dims.M / 64u, opt.dims.K / 4u, 64u, 4u},
            TensorUsage::Output
        };
        TensorSpec specBPack{
            "B_pack",
            TensorScalarType::Float32,
            {opt.dims.K / 4u, opt.dims.N / 32u, 4u, 32u},
            TensorUsage::Output
        };
        TensorSpec specCMid{
            "C_mid",
            TensorScalarType::Float32,
            {opt.dims.M, opt.dims.N},
            TensorUsage::Output
        };
        TensorSpec specCReal{
            "C_real",
            TensorScalarType::Float32,
            {opt.dims.N / 4u, opt.dims.M, 4u},
            TensorUsage::Output
        };

        Tensor* AReal = runtime.createTensor(specAReal);
        Tensor* BReal = runtime.createTensor(specBReal);
        Tensor* Bias = runtime.createTensor(specBias);
        Tensor* APack = runtime.createTensor(specAPack);
        Tensor* BPack = runtime.createTensor(specBPack);
        Tensor* CMid = runtime.createTensor(specCMid);
        Tensor* CReal = runtime.createTensor(specCReal);

        const Shape3D packALSize{16, 16, 1};
        const Shape3D packBLSize{16, 8, 1};
        const Shape3D gemmLSize{8, 8, 1};
        const Shape3D unpackLSize{16, 16, 1};

        const Shape3D gPackA{UP_DIV(opt.dims.K / 4u, packALSize.x), UP_DIV(opt.dims.M, packALSize.y), 1};
        const Shape3D gPackB{UP_DIV(opt.dims.N / 4u, packBLSize.x), UP_DIV(opt.dims.K, packBLSize.y), 1};
        const Shape3D gGemm{UP_DIV(opt.dims.N, 32u), UP_DIV(opt.dims.M, 64u), 1};
        const Shape3D gUnpack{UP_DIV(opt.dims.N / 4u, unpackLSize.x), UP_DIV(opt.dims.M, unpackLSize.y), 1};

        PackADims packADims{opt.dims.M, opt.dims.K};
        PackBDims packBDims{opt.dims.N, opt.dims.K};
        UnpackCDims unpackCDims{opt.dims.M, opt.dims.N};

        std::vector<uint8_t> packAPush(sizeof(PackADims));
        std::vector<uint8_t> packBPush(sizeof(PackBDims));
        std::vector<uint8_t> gemmPush(sizeof(GemmDims));
        std::vector<uint8_t> unpackPush(sizeof(UnpackCDims));
        std::memcpy(packAPush.data(), &packADims, sizeof(PackADims));
        std::memcpy(packBPush.data(), &packBDims, sizeof(PackBDims));
        std::memcpy(gemmPush.data(), &opt.dims, sizeof(GemmDims));
        std::memcpy(unpackPush.data(), &unpackCDims, sizeof(UnpackCDims));

        ComputeOpSpec packASpec{
            "pack_a",
            "shaders/spv",
            "pack_a_k4m4_to_m64k4",
            {AReal},
            {APack},
            gPackA,
            packAPush,
            packALSize
        };
        ComputeOpSpec packBSpec{
            "pack_b",
            "shaders/spv",
            "pack_b_nk_to_k4n32",
            {BReal},
            {BPack},
            gPackB,
            packBPush,
            packBLSize
        };
        ComputeOpSpec gemmSpec{
            "gemm_m8n4",
            "shaders/spv",
            "gemm_m8n4",
            {APack, BPack, Bias},
            {CMid},
            gGemm,
            gemmPush,
            gemmLSize,
            {{3u, static_cast<uint32_t>(opt.activation)}}
        };
        ComputeOpSpec unpackSpec{
            "unpack_c",
            "shaders/spv",
            "unpack_c_mn_to_n4m4",
            {CMid},
            {CReal},
            gUnpack,
            unpackPush,
            unpackLSize
        };

        ComputeOp* opPackA = runtime.createOp(packASpec);
        ComputeOp* opPackB = runtime.createOp(packBSpec);
        ComputeOp* opGemm = runtime.createOp(gemmSpec);
        ComputeOp* opUnpack = runtime.createOp(unpackSpec);

        std::vector<const ComputeOp*> scheduledOps{opPackA, opPackB, opGemm, opUnpack};
        std::vector<std::string> timedOpNames{
            opPackA->spec().name,
            opPackB->spec().name,
            opGemm->spec().name,
            opUnpack->spec().name
        };

        runtime.beginRecord();
        for (const auto* op : scheduledOps) {
            runtime.enqueue(op);
        }
        runtime.endRecord();

        std::vector<uint16_t> aMKHalf;
        std::vector<uint16_t> bNKHalf;
        std::vector<uint16_t> biasHalf;
        fillInputsFp16(opt.dims, aMKHalf, bNKHalf, biasHalf);

        std::vector<uint16_t> aRealUpload = reorderA_MK_to_K4M4(aMKHalf, opt.dims);
        runtime.loadInput(*AReal, aRealUpload.data(), aRealUpload.size() * sizeof(uint16_t));
        runtime.loadInput(*BReal, bNKHalf.data(), bNKHalf.size() * sizeof(uint16_t));
        runtime.loadInput(*Bias, biasHalf.data(), biasHalf.size() * sizeof(uint16_t));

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

        const size_t sizeA = static_cast<size_t>(opt.dims.M) * opt.dims.K;
        const size_t sizeB = static_cast<size_t>(opt.dims.N) * opt.dims.K;
        const size_t sizeC = static_cast<size_t>(opt.dims.M) * opt.dims.N;
        std::vector<float> cMidHost(sizeC, 0.0f);
        std::vector<float> cRealHost(sizeC, 0.0f);
        runtime.loadOutput(*CMid, cMidHost.data(), cMidHost.size() * sizeof(float));
        runtime.loadOutput(*CReal, cRealHost.data(), cRealHost.size() * sizeof(float));

        std::cout << "Dispatch packA: (" << gPackA.x << ", " << gPackA.y << ", " << gPackA.z << "), "
                  << "Local: (" << packALSize.x << ", " << packALSize.y << ", " << packALSize.z << ")\n";
        std::cout << "Dispatch packB: (" << gPackB.x << ", " << gPackB.y << ", " << gPackB.z << "), "
                  << "Local: (" << packBLSize.x << ", " << packBLSize.y << ", " << packBLSize.z << ")\n";
        std::cout << "Dispatch gemm : (" << gGemm.x << ", " << gGemm.y << ", " << gGemm.z << "), "
                  << "Local: (" << gemmLSize.x << ", " << gemmLSize.y << ", " << gemmLSize.z << ")\n";
        std::cout << "Dispatch unpack: (" << gUnpack.x << ", " << gUnpack.y << ", " << gUnpack.z << "), "
                  << "Local: (" << unpackLSize.x << ", " << unpackLSize.y << ", " << unpackLSize.z << ")\n";

        std::cout << "Avg GPU time (E2E op sum): " << avgMs << " ms" << std::endl;
        for (size_t opIdx = 0; opIdx < timedOpNames.size(); ++opIdx) {
            if (perOpHitCount[opIdx] > 0) {
                double opAvg = perOpSumMs[opIdx] / static_cast<double>(perOpHitCount[opIdx]);
                std::cout << "  " << timedOpNames[opIdx] << ": " << opAvg << " ms";

                TransferTraffic traffic = transferTrafficBytes(timedOpNames[opIdx], opt.dims);
                if (traffic.totalBytes() > 0.0) {
                    double readMB = traffic.readBytes / 1e6;
                    double writeMB = traffic.writeBytes / 1e6;
                    double totalMB = traffic.totalBytes() / 1e6;
                    double bandwidthGBs = bytesPerMsToGBs(traffic.totalBytes(), opAvg);
                    std::cout << ", traffic(R/W/T)="
                              << readMB << "/" << writeMB << "/" << totalMB << " MB"
                              << ", bandwidth=" << bandwidthGBs << " GB/s";
                }
                std::cout << std::endl;
            }
        }
        std::cout << "Throughput (E2E): " << gflops << " GFLOPS" << std::endl;
        std::cout << "C_mid logical row-major [0..4]: ";
        for (int i = 0; i < 5 && i < static_cast<int>(cMidHost.size()); ++i) {
            std::cout << cMidHost[i] << " ";
        }
        std::cout << std::endl;

        bool passed = true;
        if (opt.verifyMode == 1) {
            passed = verifySparseE2E(
                runtime,
                *AReal,
                *BReal,
                *Bias,
                *APack,
                *BPack,
                *CMid,
                *CReal,
                biasHalf,
                opt.dims,
                opt.activation);
        } else if (opt.verifyMode == 2 || opt.verifyMode == 3) {
            std::vector<float> aPackHost(sizeA, 0.0f);
            std::vector<float> bPackHost(sizeB, 0.0f);
            runtime.loadOutput(*APack, aPackHost.data(), aPackHost.size() * sizeof(float));
            runtime.loadOutput(*BPack, bPackHost.data(), bPackHost.size() * sizeof(float));

            bool packAOk = verifyPackStage(
                "pack A ([K/4,M,4] -> [M/64,K/4,64,4])",
                aPackHost,
                reorderA_MK_to_M64K4(aMKHalf, opt.dims));
            bool packBOk = verifyPackStage(
                "pack B ([N,K] -> [K/4,N/32,4,32])",
                bPackHost,
                reorderB_NK_to_K4N32(bNKHalf, opt.dims));
            bool unpackOk = verifyUnpackStage(cMidHost, cRealHost, opt.dims);

            bool gemmOk = (opt.verifyMode == 2)
                ? verifySampledGemm(cMidHost, aMKHalf, bNKHalf, biasHalf, opt.dims, opt.sampleCount, opt.activation)
                : verifyFullGemm(cMidHost, aMKHalf, bNKHalf, biasHalf, opt.dims, opt.activation);
            passed = packAOk && packBOk && unpackOk && gemmOk;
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
