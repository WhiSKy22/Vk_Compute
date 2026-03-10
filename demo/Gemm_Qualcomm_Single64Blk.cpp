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

struct DequantBDims {
    uint32_t N = 2560;
    uint32_t K = 2560;
    uint32_t blockSize = 128;
    uint32_t KBlocks = 20;
};

struct Options {
    GemmDims dims{};
    int weightBits = 8;
    int precisionBits = 16;
    uint32_t blockSize = 128;
    int iterations = 10;
    int warmup = 2;
    int verifyMode = 2;
    int sampleCount = 256;
    int activation = 0;
};

struct TransferTraffic {
    double readBytes = 0.0;
    double writeBytes = 0.0;

    double totalBytes() const {
        return readBytes + writeBytes;
    }
};

struct QuantizedB {
    std::vector<int8_t> weightInt8;
    std::vector<uint8_t> weightInt4Packed;
    std::vector<float> meta;
    std::vector<float> dequant;
    uint32_t KBlocks = 0;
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

float roundToHalfFloat(float value) {
    return halfToFloat(floatToHalf(value));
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

const char* precisionName(int precisionBits) {
    return precisionBits == 32 ? "fp32" : "fp16";
}

std::string quantModeName(int weightBits, int precisionBits) {
    if (weightBits == 4) {
        return precisionBits == 32 ? "W4A32" : "W4A16";
    }
    return precisionBits == 32 ? "W8A32" : "W8A16";
}

const char* dequantShaderName(int weightBits) {
    return weightBits == 4 ? "int4_weight_to_pack" : "int8_weight_to_pack";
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

size_t quantMetaIndex(uint32_t n, uint32_t kb, uint32_t elem, uint32_t kBlocks) {
    return ((static_cast<size_t>(n) * kBlocks + kb) * 2u + elem);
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

float getCValueFromN4M4(const std::vector<float>& cN4M4, const GemmDims& dims, uint32_t m, uint32_t n) {
    return cN4M4[realCIndexN4M4(dims, m, n)];
}

template <typename T>
std::vector<T> reorderA_MK_to_K4M4(const std::vector<T>& aMK, const GemmDims& dims) {
    if (dims.K % 4u != 0u) {
        throw std::runtime_error("A K4M4 layout requires K % 4 == 0.");
    }
    std::vector<T> out(static_cast<size_t>(dims.M) * dims.K, T{});
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            out[realAIndexK4M4(dims, m, k)] = aMK[static_cast<size_t>(m) * dims.K + k];
        }
    }
    return out;
}

template <typename T>
std::vector<T> reorderA_MK_to_M64K4(const std::vector<T>& aMK, const GemmDims& dims) {
    if (dims.M % 64u != 0u || dims.K % 4u != 0u) {
        throw std::runtime_error("A M64K4 packing requires M % 64 == 0 and K % 4 == 0.");
    }
    std::vector<T> out(static_cast<size_t>(dims.M) * dims.K, T{});
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            out[packedAIndexM64K4(dims, m, k)] = aMK[static_cast<size_t>(m) * dims.K + k];
        }
    }
    return out;
}

template <typename T>
std::vector<T> reorderB_NK_to_K4N32(const std::vector<T>& bNK, const GemmDims& dims) {
    if (dims.K % 4u != 0u || dims.N % 32u != 0u) {
        throw std::runtime_error("B K4N32 packing requires K % 4 == 0 and N % 32 == 0.");
    }
    std::vector<T> out(static_cast<size_t>(dims.K) * dims.N, T{});
    for (uint32_t k = 0; k < dims.K; ++k) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            out[packedBIndexK4N32(dims, k, n)] = bNK[static_cast<size_t>(n) * dims.K + k];
        }
    }
    return out;
}

float maybeRoundByPrecision(float value, int precisionBits) {
    return precisionBits == 16 ? roundToHalfFloat(value) : value;
}

void fillAAndBias(const GemmDims& dims,
                  int precisionBits,
                  std::vector<float>& aMK,
                  std::vector<float>& bias) {
    const size_t sizeA = static_cast<size_t>(dims.M) * dims.K;
    aMK.resize(sizeA);
    bias.resize(dims.N);

    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            uint32_t seed = lcg((m + 1u) * 2246822519u ^ (k + 1u) * 3266489917u);
            float v = signedUnitFromBits(seed);
            aMK[static_cast<size_t>(m) * dims.K + k] = maybeRoundByPrecision(v, precisionBits);
        }
    }

    for (uint32_t n = 0; n < dims.N; ++n) {
        uint32_t seed = lcg((n + 1u) * 2654435761u ^ 0x9E3779B9u);
        float v = signedUnitFromBits(seed) * 0.5f;
        bias[n] = maybeRoundByPrecision(v, precisionBits);
    }
}

int8_t clampInt4(int32_t value) {
    value = std::max(-8, std::min(7, value));
    return static_cast<int8_t>(value);
}

void setQuantizedWeight(QuantizedB& quant,
                        const GemmDims& dims,
                        int weightBits,
                        uint32_t n,
                        uint32_t k,
                        int8_t q) {
    const size_t flatIndex = static_cast<size_t>(n) * dims.K + k;
    if (weightBits == 8) {
        quant.weightInt8[flatIndex] = q;
        return;
    }

    const size_t byteIndex = flatIndex >> 1u;
    const uint8_t nibble = static_cast<uint8_t>(static_cast<int>(q) + 8) & 0xFu;
    uint8_t packed = quant.weightInt4Packed[byteIndex];
    if ((k & 1u) == 0u) {
        packed = static_cast<uint8_t>((packed & 0xF0u) | nibble);
    } else {
        packed = static_cast<uint8_t>((packed & 0x0Fu) | (nibble << 4u));
    }
    quant.weightInt4Packed[byteIndex] = packed;
}

int getQuantizedWeight(const QuantizedB& quant,
                       const GemmDims& dims,
                       int weightBits,
                       uint32_t n,
                       uint32_t k) {
    const size_t flatIndex = static_cast<size_t>(n) * dims.K + k;
    if (weightBits == 8) {
        return static_cast<int>(quant.weightInt8[flatIndex]);
    }

    const uint8_t packed = quant.weightInt4Packed[flatIndex >> 1u];
    const uint8_t nibble = (k & 1u) == 0u
        ? static_cast<uint8_t>(packed & 0xFu)
        : static_cast<uint8_t>(packed >> 4u);
    return static_cast<int>(nibble) - 8;
}

float dequantValue(int q, float scale, float offset, int precisionBits) {
    return maybeRoundByPrecision(static_cast<float>(q) * scale + offset, precisionBits);
}

QuantizedB buildQuantizedB(const GemmDims& dims, int weightBits, uint32_t blockSize, int precisionBits) {
    QuantizedB quant;
    quant.KBlocks = dims.K / blockSize;
    quant.meta.resize(static_cast<size_t>(dims.N) * quant.KBlocks * 2u, 0.0f);
    quant.dequant.resize(static_cast<size_t>(dims.N) * dims.K, 0.0f);

    if (weightBits == 8) {
        quant.weightInt8.resize(static_cast<size_t>(dims.N) * dims.K, 0);
    } else {
        quant.weightInt4Packed.assign(static_cast<size_t>(dims.N) * dims.K / 2u, 0);
    }

    for (uint32_t n = 0; n < dims.N; ++n) {
        for (uint32_t kb = 0; kb < quant.KBlocks; ++kb) {
            uint32_t seed = lcg((n + 1u) * 668265263u ^ (kb + 1u) * 374761393u ^ static_cast<uint32_t>(weightBits));
            float scale = 0.01f + static_cast<float>((seed >> 8) & 0xFFFFu) / 65535.0f * 0.05f;
            float offset = signedUnitFromBits(seed ^ 0x9E3779B9u) * 0.125f;
            quant.meta[quantMetaIndex(n, kb, 0u, quant.KBlocks)] = maybeRoundByPrecision(scale, precisionBits);
            quant.meta[quantMetaIndex(n, kb, 1u, quant.KBlocks)] = maybeRoundByPrecision(offset, precisionBits);
        }
    }

    for (uint32_t n = 0; n < dims.N; ++n) {
        for (uint32_t k = 0; k < dims.K; ++k) {
            uint32_t seed = lcg((n + 1u) * 2246822519u ^ (k + 1u) * 3266489917u ^ static_cast<uint32_t>(weightBits * 17));
            int32_t q = 0;
            if (weightBits == 8) {
                q = static_cast<int32_t>((seed >> 24) & 0x7Fu) - 64;
            } else {
                q = static_cast<int32_t>((seed >> 28) & 0xFu);
                if (q >= 8) {
                    q -= 16;
                }
                q = static_cast<int32_t>(clampInt4(q));
            }

            setQuantizedWeight(quant, dims, weightBits, n, k, static_cast<int8_t>(q));

            const uint32_t kb = k / blockSize;
            const float scale = quant.meta[quantMetaIndex(n, kb, 0u, quant.KBlocks)];
            const float offset = quant.meta[quantMetaIndex(n, kb, 1u, quant.KBlocks)];
            quant.dequant[static_cast<size_t>(n) * dims.K + k] =
                dequantValue(q, scale, offset, precisionBits);
        }
    }

    return quant;
}

QuantizedB buildSparseQuantizedB(const GemmDims& dims,
                                 int weightBits,
                                 uint32_t blockSize,
                                 int precisionBits,
                                 std::vector<float>& colFactors) {
    QuantizedB quant;
    quant.KBlocks = dims.K / blockSize;
    quant.meta.resize(static_cast<size_t>(dims.N) * quant.KBlocks * 2u, 0.0f);
    quant.dequant.resize(static_cast<size_t>(dims.N) * dims.K, 0.0f);
    colFactors.resize(dims.N, 0.0f);

    if (weightBits == 8) {
        quant.weightInt8.assign(static_cast<size_t>(dims.N) * dims.K, 0);
    } else {
        quant.weightInt4Packed.assign(static_cast<size_t>(dims.N) * dims.K / 2u, 0);
    }

    const uint32_t pivotK = dims.K / 2u;
    const uint32_t pivotBlock = pivotK / blockSize;
    for (uint32_t n = 0; n < dims.N; ++n) {
        float col = static_cast<float>(static_cast<int>(n % 19u) - 9) / 7.0f;
        float scale = maybeRoundByPrecision(col, precisionBits);
        float offset = maybeRoundByPrecision(0.0f, precisionBits);
        quant.meta[quantMetaIndex(n, pivotBlock, 0u, quant.KBlocks)] = scale;
        quant.meta[quantMetaIndex(n, pivotBlock, 1u, quant.KBlocks)] = offset;
        setQuantizedWeight(quant, dims, weightBits, n, pivotK, 1);
        quant.dequant[static_cast<size_t>(n) * dims.K + pivotK] =
            dequantValue(1, scale, offset, precisionBits);
        colFactors[n] = quant.dequant[static_cast<size_t>(n) * dims.K + pivotK];
    }

    return quant;
}

void loadQuantizedWeight(Runtime& runtime, Tensor& tensor, const QuantizedB& quant, int weightBits) {
    if (weightBits == 8) {
        runtime.loadInput(tensor, quant.weightInt8.data(), quant.weightInt8.size() * sizeof(int8_t));
        return;
    }
    runtime.loadInput(tensor, quant.weightInt4Packed.data(), quant.weightInt4Packed.size() * sizeof(uint8_t));
}

size_t quantizedWeightBytes(const QuantizedB& quant, int weightBits) {
    return weightBits == 8
        ? quant.weightInt8.size() * sizeof(int8_t)
        : quant.weightInt4Packed.size() * sizeof(uint8_t);
}

float dotReference(const std::vector<float>& aMK,
                   const std::vector<float>& bNK,
                   const GemmDims& dims,
                   uint32_t row,
                   uint32_t col,
                   int precisionBits) {
    float sum = 0.0f;
    const size_t aBase = static_cast<size_t>(row) * dims.K;
    const size_t bBase = static_cast<size_t>(col) * dims.K;
    for (uint32_t k = 0; k < dims.K; ++k) {
        sum += aMK[aBase + k] * bNK[bBase + k];
    }
    return maybeRoundByPrecision(sum, precisionBits);
}

float elementReferenceWithBiasActivation(const std::vector<float>& aMK,
                                         const std::vector<float>& bNK,
                                         const std::vector<float>& bias,
                                         const GemmDims& dims,
                                         uint32_t row,
                                         uint32_t col,
                                         int activation,
                                         int precisionBits) {
    float y = dotReference(aMK, bNK, dims, row, col, precisionBits) + bias[col];
    y = applyActivationFloat(y, activation);
    return maybeRoundByPrecision(y, precisionBits);
}

double findOpTimeMs(const std::vector<PerfStats>& stats, const std::string& name) {
    for (const auto& s : stats) {
        if (s.name == name) {
            return s.durationMs;
        }
    }
    return -1.0;
}

TransferTraffic transferTrafficBytes(const std::string& opName, const Options& opt) {
    const double realBytes = opt.precisionBits == 32 ? 4.0 : 2.0;
    TransferTraffic traffic{};

    if (opName == "pack_a") {
        const double oneSide = static_cast<double>(opt.dims.M) * opt.dims.K * realBytes;
        traffic.readBytes = oneSide;
        traffic.writeBytes = oneSide;
    } else if (opName == "int8_weight_to_pack" || opName == "int4_weight_to_pack") {
        const double weightBytes = opName == "int8_weight_to_pack"
            ? static_cast<double>(opt.dims.N) * opt.dims.K
            : static_cast<double>(opt.dims.N) * opt.dims.K / 2.0;
        const double metaBytes = static_cast<double>(opt.dims.N) * (opt.dims.K / opt.blockSize) * 2.0 * realBytes;
        const double outBytes = static_cast<double>(opt.dims.N) * opt.dims.K * realBytes;
        traffic.readBytes = weightBytes + metaBytes;
        traffic.writeBytes = outBytes;
    }

    return traffic;
}

double bytesPerMsToGBs(double bytes, double ms) {
    if (ms <= 0.0) {
        return 0.0;
    }
    double seconds = ms / 1000.0;
    return bytes / (1024.0 * 1024.0 * 1024.0) / seconds;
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

float numericAbsTolerance(const GemmDims& dims, int weightBits, int precisionBits) {
    if (precisionBits == 32) {
        const float perK = weightBits == 8 ? 2.5e-6f : 1.5e-6f;
        return std::max(2e-3f, static_cast<float>(dims.K) * perK);
    }
    const float perK = weightBits == 8 ? 8e-4f : 3e-4f;
    return std::max(3e-2f, static_cast<float>(dims.K) * perK);
}

bool verifyPackStage(const std::string& name,
                     const std::vector<float>& gpu,
                     const std::vector<float>& ref,
                     float absTolerance = 0.0f) {
    std::cout << "Verification stage: " << name << std::endl;
    return verifyWithAbsTolerance(gpu.data(), ref.data(), ref.size(), absTolerance);
}

bool verifySampledGemm(const std::vector<float>& cRealN4M4,
                       const std::vector<float>& aMK,
                       const std::vector<float>& bNK,
                       const std::vector<float>& bias,
                       const GemmDims& dims,
                       int sampleCount,
                       int activation,
                       int weightBits,
                       int precisionBits) {
    sampleCount = std::max(sampleCount, 1);
    std::vector<float> ref(sampleCount, 0.0f);
    std::vector<float> got(sampleCount, 0.0f);

    uint32_t state = 0x12345678u;
    for (int i = 0; i < sampleCount; ++i) {
        state = lcg(state);
        uint32_t row = state % dims.M;
        state = lcg(state);
        uint32_t col = state % dims.N;
        got[i] = getCValueFromN4M4(cRealN4M4, dims, row, col);
        ref[i] = elementReferenceWithBiasActivation(aMK, bNK, bias, dims, row, col, activation, precisionBits);
    }

    std::cout << "Verification mode: sampled GEMM numeric (" << sampleCount << " points)" << std::endl;
    return verifyWithAbsTolerance(got.data(), ref.data(), ref.size(), numericAbsTolerance(dims, weightBits, precisionBits));
}

bool verifyFullGemm(const std::vector<float>& cRealN4M4,
                    const std::vector<float>& aMK,
                    const std::vector<float>& bNK,
                    const std::vector<float>& bias,
                    const GemmDims& dims,
                    int activation,
                    int weightBits,
                    int precisionBits) {
    const size_t total = static_cast<size_t>(dims.M) * dims.N;
    std::vector<float> refN4M4(total, 0.0f);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            refN4M4[realCIndexN4M4(dims, m, n)] =
                elementReferenceWithBiasActivation(aMK, bNK, bias, dims, m, n, activation, precisionBits);
        }
    }
    std::cout << "Verification mode: full GEMM numeric (" << dims.M << "x" << dims.N
              << ", output [N/4,M,4])" << std::endl;
    return verifyWithAbsTolerance(cRealN4M4.data(), refN4M4.data(), total, numericAbsTolerance(dims, weightBits, precisionBits));
}

bool verifySparseE2E(Runtime& runtime,
                     Tensor& AReal,
                     Tensor& BQuant,
                     Tensor& DequantMeta,
                     Tensor& Bias,
                     Tensor& APack,
                     Tensor& BPack,
                     Tensor& CReal,
                     const std::vector<float>& bias,
                     const GemmDims& dims,
                     int activation,
                     int weightBits,
                     uint32_t blockSize,
                     int precisionBits) {
    const size_t sizeA = static_cast<size_t>(dims.M) * dims.K;
    const size_t sizeB = static_cast<size_t>(dims.N) * dims.K;
    const size_t sizeC = static_cast<size_t>(dims.M) * dims.N;
    const uint32_t pivotK = dims.K / 2u;

    std::vector<float> aSparseMK(sizeA, 0.0f);
    std::vector<float> rowFactors(dims.M, 0.0f);
    std::vector<float> colFactors;

    for (uint32_t m = 0; m < dims.M; ++m) {
        float v = static_cast<float>(static_cast<int>(m % 23u) - 11) / 8.0f;
        float r = maybeRoundByPrecision(v, precisionBits);
        aSparseMK[static_cast<size_t>(m) * dims.K + pivotK] = r;
        rowFactors[m] = r;
    }

    QuantizedB sparseB = buildSparseQuantizedB(dims, weightBits, blockSize, precisionBits, colFactors);
    std::vector<float> aSparseReal = reorderA_MK_to_K4M4(aSparseMK, dims);

    runtime.loadInput(AReal, aSparseReal.data(), aSparseReal.size() * sizeof(float));
    loadQuantizedWeight(runtime, BQuant, sparseB, weightBits);
    runtime.loadInput(DequantMeta, sparseB.meta.data(), sparseB.meta.size() * sizeof(float));
    runtime.loadInput(Bias, bias.data(), bias.size() * sizeof(float));
    runtime.inference();

    std::vector<float> aPackOut(sizeA, 0.0f);
    std::vector<float> bPackOut(sizeB, 0.0f);
    std::vector<float> cRealOut(sizeC, 0.0f);
    runtime.loadOutput(APack, aPackOut.data(), aPackOut.size() * sizeof(float));
    runtime.loadOutput(BPack, bPackOut.data(), bPackOut.size() * sizeof(float));
    runtime.loadOutput(CReal, cRealOut.data(), cRealOut.size() * sizeof(float));

    bool packAOk = verifyPackStage("pack A (sparse)", aPackOut, reorderA_MK_to_M64K4(aSparseMK, dims));
    const float packBTol = precisionBits == 32 ? 1e-5f : 2e-3f;
    bool packBOk = verifyPackStage("dequant+pack B (sparse)", bPackOut, reorderB_NK_to_K4N32(sparseB.dequant, dims), packBTol);

    std::vector<float> refN4M4(sizeC, 0.0f);
    for (uint32_t m = 0; m < dims.M; ++m) {
        for (uint32_t n = 0; n < dims.N; ++n) {
            float y = maybeRoundByPrecision(rowFactors[m] * colFactors[n] + bias[n], precisionBits);
            y = applyActivationFloat(y, activation);
            refN4M4[realCIndexN4M4(dims, m, n)] = maybeRoundByPrecision(y, precisionBits);
        }
    }

    std::cout << "Verification mode: sparse-e2e (pivot k=" << pivotK
              << ", fused output [N/4,M,4] full check)" << std::endl;
    const float sparseTol = precisionBits == 32 ? 1e-5f : 2e-3f;
    bool gemmOk = verifyWithAbsTolerance(cRealOut.data(), refN4M4.data(), refN4M4.size(), sparseTol);
    return packAOk && packBOk && gemmOk;
}

void printUsage() {
    std::cout
        << "Usage: ./Gemm_Qualcomm_Single64Blk [--precision 16|32] [M N K weightBits blockSize [iters] [warmup] [verifyMode] [sampleCount] [activation]]\n"
        << "  --precision: 16(default), 32\n"
        << "  weightBits: 8=W8A16/W8A32(default W8A16), 4=W4A16/W4A32\n"
        << "  verifyMode: 0=off, 1=sparse-e2e, 2=sampled(default), 3=full\n"
        << "  activation: 0=none(default), 1=relu, 2=relu6\n"
        << "  Note: requires M%64==0, N%32==0, K%4==0, blockSize>0, K%blockSize==0\n"
        << "  Defaults: precision=16, M=N=K=2560, weightBits=8, blockSize=128, iters=10, warmup=2, verifyMode=2, sampleCount=256, activation=0\n";
}

Options parseOptions(int argc, char** argv) {
    Options opt;
    std::vector<std::string> positionalArgs;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--precision") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for --precision.");
            }
            opt.precisionBits = std::stoi(argv[++i]);
            continue;
        }
        constexpr const char* kPrefix = "--precision=";
        if (arg.rfind(kPrefix, 0) == 0) {
            opt.precisionBits = std::stoi(arg.substr(std::strlen(kPrefix)));
            continue;
        }
        positionalArgs.push_back(arg);
    }
    if (positionalArgs.empty()) {
        if (opt.precisionBits != 16 && opt.precisionBits != 32) {
            throw std::runtime_error("Invalid precision.");
        }
        return opt;
    }
    if (positionalArgs.size() < 5 || positionalArgs.size() > 10) {
        throw std::runtime_error("Need either no args or at least M N K weightBits blockSize.");
    }
    opt.dims.M = static_cast<uint32_t>(std::stoul(positionalArgs[0]));
    opt.dims.N = static_cast<uint32_t>(std::stoul(positionalArgs[1]));
    opt.dims.K = static_cast<uint32_t>(std::stoul(positionalArgs[2]));
    opt.weightBits = std::stoi(positionalArgs[3]);
    opt.blockSize = static_cast<uint32_t>(std::stoul(positionalArgs[4]));
    if (positionalArgs.size() >= 6) {
        opt.iterations = std::stoi(positionalArgs[5]);
    }
    if (positionalArgs.size() >= 7) {
        opt.warmup = std::stoi(positionalArgs[6]);
    }
    if (positionalArgs.size() >= 8) {
        opt.verifyMode = std::stoi(positionalArgs[7]);
    }
    if (positionalArgs.size() >= 9) {
        opt.sampleCount = std::stoi(positionalArgs[8]);
    }
    if (positionalArgs.size() >= 10) {
        opt.activation = std::stoi(positionalArgs[9]);
    }
    if (opt.dims.M == 0u || opt.dims.N == 0u || opt.dims.K == 0u ||
        (opt.weightBits != 4 && opt.weightBits != 8) ||
        (opt.precisionBits != 16 && opt.precisionBits != 32) ||
        opt.blockSize == 0u ||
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
            throw std::runtime_error("This demo requires M%64==0, N%32==0, K%4==0.");
        }
        if ((opt.dims.K % opt.blockSize) != 0u) {
            throw std::runtime_error("This demo requires K%blockSize==0.");
        }

        VkContext ctx(false);
        if (opt.precisionBits == 16 && !ctx.supportsFP16()) {
            throw std::runtime_error("Device does not support FP16.");
        }
        if (!ctx.supportsInt8()) {
            throw std::runtime_error("Device does not support the 8-bit storage required by quantized weights.");
        }

        const uint32_t kBlocks = opt.dims.K / opt.blockSize;
        std::cout << "=== GEMM Single64Blk Quantized E2E Test (Qualcomm Mobile) ===" << std::endl;
        std::cout << "Mode=" << quantModeName(opt.weightBits, opt.precisionBits)
                  << ", weightBits=" << opt.weightBits
                  << ", precision=" << precisionName(opt.precisionBits)
                  << ", blockSize=" << opt.blockSize << std::endl;
        std::cout << "M=" << opt.dims.M << ", N=" << opt.dims.N << ", K=" << opt.dims.K << std::endl;
        std::cout << "Pipeline: packA + " << dequantShaderName(opt.weightBits) << " + gemm_m8n4(fused C layout writeback)" << std::endl;
        std::cout << "A(real): [K/4, M, 4], Weight(q): [N, K], DequantMeta: [N, " << kBlocks << ", 2], C(real): [N/4, M, 4]" << std::endl;
        std::cout << "B(pack " << precisionName(opt.precisionBits) << "): [K/4, N/32, 4, 32]" << std::endl;
        std::cout << "Activation: " << activationName(opt.activation) << " (" << opt.activation << ")" << std::endl;
        std::cout << "Subgroup size: " << ctx.getSubgroupSize() << std::endl;
        std::cout << "CoopMat support: " << (ctx.supportsCoopMat() ? "Yes" : "No")
                  << " (not used in this demo)" << std::endl;

        Runtime runtime(ctx);
        runtime.setPrecision(opt.precisionBits == 32 ? Precision::FP32 : Precision::FP16);
        runtime.enableTimeProfile(true);

        const uint32_t weightShapeK = opt.weightBits == 4 ? (opt.dims.K / 2u) : opt.dims.K;
        TensorSpec specAReal{
            "A_real",
            TensorScalarType::Float32,
            {opt.dims.K / 4u, opt.dims.M, 4u},
            TensorUsage::Input
        };
        TensorSpec specWeight{
            "Weight_q",
            TensorScalarType::Int8,
            {opt.dims.N, weightShapeK},
            TensorUsage::Input
        };
        TensorSpec specMeta{
            "DequantMeta",
            TensorScalarType::Float32,
            {opt.dims.N, kBlocks, 2u},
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
        TensorSpec specCReal{
            "C_real",
            TensorScalarType::Float32,
            {opt.dims.N / 4u, opt.dims.M, 4u},
            TensorUsage::Output
        };

        Tensor* AReal = runtime.createTensor(specAReal);
        Tensor* Weight = runtime.createTensor(specWeight);
        Tensor* DequantMeta = runtime.createTensor(specMeta);
        Tensor* Bias = runtime.createTensor(specBias);
        Tensor* APack = runtime.createTensor(specAPack);
        Tensor* BPack = runtime.createTensor(specBPack);
        Tensor* CReal = runtime.createTensor(specCReal);

        const Shape3D packALSize{64, 1, 1};
        const Shape3D dequantBLSize{16, 8, 1};
        const Shape3D gemmLSize{8, 8, 1};

        const Shape3D gPackA{opt.dims.K / 4u, UP_DIV(opt.dims.M, 64u), 1};
        const Shape3D gDequantB{UP_DIV(opt.dims.N / 4u, dequantBLSize.x), UP_DIV(opt.dims.K / 4u, dequantBLSize.y), 1};
        const Shape3D gGemm{UP_DIV(opt.dims.N, 32u), UP_DIV(opt.dims.M, 64u), 1};

        PackADims packADims{opt.dims.M, opt.dims.K};
        DequantBDims dequantBDims{opt.dims.N, opt.dims.K, opt.blockSize, kBlocks};

        std::vector<uint8_t> packAPush(sizeof(PackADims));
        std::vector<uint8_t> dequantBPush(sizeof(DequantBDims));
        std::vector<uint8_t> gemmPush(sizeof(GemmDims));
        std::memcpy(packAPush.data(), &packADims, sizeof(PackADims));
        std::memcpy(dequantBPush.data(), &dequantBDims, sizeof(DequantBDims));
        std::memcpy(gemmPush.data(), &opt.dims, sizeof(GemmDims));

        ComputeOpSpec packASpec{
            "pack_a",
            "shaders/spv",
            "pack_a_k4m4_to_m64k4_sg64",
            {AReal},
            {APack},
            gPackA,
            packAPush,
            packALSize
        };
        ComputeOpSpec dequantBSpec{
            dequantShaderName(opt.weightBits),
            "shaders/spv",
            dequantShaderName(opt.weightBits),
            {Weight, DequantMeta},
            {BPack},
            gDequantB,
            dequantBPush,
            dequantBLSize
        };
        ComputeOpSpec gemmSpec{
            "gemm_m8n4",
            "shaders/spv",
            "gemm_m8n4",
            {APack, BPack, Bias},
            {CReal},
            gGemm,
            gemmPush,
            gemmLSize,
            {{3u, static_cast<uint32_t>(opt.activation)}}
        };

        ComputeOp* opPackA = runtime.createOp(packASpec);
        ComputeOp* opDequantB = runtime.createOp(dequantBSpec);
        ComputeOp* opGemm = runtime.createOp(gemmSpec);

        std::vector<const ComputeOp*> scheduledOps{opPackA, opDequantB, opGemm};
        std::vector<std::string> timedOpNames{
            opPackA->spec().name,
            opDequantB->spec().name,
            opGemm->spec().name
        };

        runtime.beginRecord();
        for (const auto* op : scheduledOps) {
            runtime.enqueue(op);
        }
        runtime.endRecord();

        std::vector<float> aMK;
        std::vector<float> bias;
        fillAAndBias(opt.dims, opt.precisionBits, aMK, bias);
        QuantizedB quantB = buildQuantizedB(opt.dims, opt.weightBits, opt.blockSize, opt.precisionBits);

        std::vector<float> aRealUpload = reorderA_MK_to_K4M4(aMK, opt.dims);
        runtime.loadInput(*AReal, aRealUpload.data(), aRealUpload.size() * sizeof(float));
        loadQuantizedWeight(runtime, *Weight, quantB, opt.weightBits);
        runtime.loadInput(*DequantMeta, quantB.meta.data(), quantB.meta.size() * sizeof(float));
        runtime.loadInput(*Bias, bias.data(), bias.size() * sizeof(float));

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
        std::vector<float> cRealHost(sizeC, 0.0f);
        runtime.loadOutput(*CReal, cRealHost.data(), cRealHost.size() * sizeof(float));

        std::cout << "Dispatch packA: (" << gPackA.x << ", " << gPackA.y << ", " << gPackA.z << "), "
                  << "Local: (" << packALSize.x << ", " << packALSize.y << ", " << packALSize.z << ")\n";
        std::cout << "Dispatch dequantB: (" << gDequantB.x << ", " << gDequantB.y << ", " << gDequantB.z << "), "
                  << "Local: (" << dequantBLSize.x << ", " << dequantBLSize.y << ", " << dequantBLSize.z << ")\n";
        std::cout << "Dispatch gemm : (" << gGemm.x << ", " << gGemm.y << ", " << gGemm.z << "), "
                  << "Local: (" << gemmLSize.x << ", " << gemmLSize.y << ", " << gemmLSize.z << ")\n";

        std::cout << "Avg GPU time (E2E op sum): " << avgMs << " ms" << std::endl;
        for (size_t opIdx = 0; opIdx < timedOpNames.size(); ++opIdx) {
            if (perOpHitCount[opIdx] > 0) {
                double opAvg = perOpSumMs[opIdx] / static_cast<double>(perOpHitCount[opIdx]);
                std::cout << "  " << timedOpNames[opIdx] << ": " << opAvg << " ms";

                TransferTraffic traffic = transferTrafficBytes(timedOpNames[opIdx], opt);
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
        std::cout << "Quantized weight bytes: " << quantizedWeightBytes(quantB, opt.weightBits) << std::endl;
        const size_t dequantMetaStorageBytes =
            quantB.meta.size() * static_cast<size_t>(opt.precisionBits == 32 ? sizeof(float) : sizeof(uint16_t));
        std::cout << "Dequant meta bytes (" << precisionName(opt.precisionBits) << "): "
                  << dequantMetaStorageBytes << std::endl;
        std::cout << "C_real logical row0 [n=0..4]: ";
        for (uint32_t n = 0; n < 5u && n < opt.dims.N; ++n) {
            std::cout << getCValueFromN4M4(cRealHost, opt.dims, 0u, n) << " ";
        }
        std::cout << std::endl;

        bool passed = true;
        if (opt.verifyMode == 1) {
            passed = verifySparseE2E(
                runtime,
                *AReal,
                *Weight,
                *DequantMeta,
                *Bias,
                *APack,
                *BPack,
                *CReal,
                bias,
                opt.dims,
                opt.activation,
                opt.weightBits,
                opt.blockSize,
                opt.precisionBits);
        } else if (opt.verifyMode == 2 || opt.verifyMode == 3) {
            std::vector<float> aPackHost(sizeA, 0.0f);
            std::vector<float> bPackHost(sizeB, 0.0f);
            runtime.loadOutput(*APack, aPackHost.data(), aPackHost.size() * sizeof(float));
            runtime.loadOutput(*BPack, bPackHost.data(), bPackHost.size() * sizeof(float));

            bool packAOk = verifyPackStage(
                "pack A ([K/4,M,4] -> [M/64,K/4,64,4])",
                aPackHost,
                reorderA_MK_to_M64K4(aMK, opt.dims));
            const float packBTolerance = opt.precisionBits == 32 ? 1e-5f : 2e-3f;
            bool packBOk = verifyPackStage(
                "dequant+pack B ([N,K] q + meta -> [K/4,N/32,4,32])",
                bPackHost,
                reorderB_NK_to_K4N32(quantB.dequant, opt.dims),
                packBTolerance);

            bool gemmOk = (opt.verifyMode == 2)
                ? verifySampledGemm(
                    cRealHost, aMK, quantB.dequant, bias, opt.dims, opt.sampleCount, opt.activation, opt.weightBits, opt.precisionBits)
                : verifyFullGemm(
                    cRealHost, aMK, quantB.dequant, bias, opt.dims, opt.activation, opt.weightBits, opt.precisionBits);
            passed = packAOk && packBOk && gemmOk;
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
