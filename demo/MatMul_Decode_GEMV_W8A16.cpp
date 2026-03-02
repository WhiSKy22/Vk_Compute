#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/Util.hpp"
#include "Vk_Compute/VkContext.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vkcompute;

namespace {

constexpr uint32_t kDefaultN = 4096;
constexpr uint32_t kDefaultK = 11008;
constexpr uint32_t kDefaultBlockSize = 128;
constexpr uint32_t kDefaultIterations = 50;
constexpr uint32_t kDefaultWarmup = 5;

struct Options {
    uint32_t N{kDefaultN};
    uint32_t K{kDefaultK};
    uint32_t blockSize{kDefaultBlockSize};
    uint32_t iterations{kDefaultIterations};
    uint32_t warmup{kDefaultWarmup};
    bool verify{false};
    uint32_t activation{0};
    Precision precision{Precision::FP16};
};

uint32_t parseU32NonZero(const char* arg, const char* name) {
    try {
        size_t consumed = 0;
        unsigned long parsed = std::stoul(arg, &consumed, 10);
        if (consumed != std::strlen(arg) || parsed == 0 || parsed > UINT32_MAX) {
            throw std::runtime_error("");
        }
        return static_cast<uint32_t>(parsed);
    } catch (...) {
        throw std::runtime_error(std::string("Invalid ") + name + ": " + arg);
    }
}

bool parseBool01(const char* arg, const char* name) {
    try {
        size_t consumed = 0;
        unsigned long parsed = std::stoul(arg, &consumed, 10);
        if (consumed != std::strlen(arg) || parsed > 1) {
            throw std::runtime_error("");
        }
        return parsed != 0;
    } catch (...) {
        throw std::runtime_error(std::string("Invalid ") + name + ": " + arg + " (expected 0 or 1)");
    }
}

uint32_t parseActivationMode(const char* arg, const char* name) {
    try {
        size_t consumed = 0;
        unsigned long parsed = std::stoul(arg, &consumed, 10);
        if (consumed != std::strlen(arg) || parsed > 2) {
            throw std::runtime_error("");
        }
        return static_cast<uint32_t>(parsed);
    } catch (...) {
        throw std::runtime_error(std::string("Invalid ") + name + ": " + arg + " (expected 0/1/2)");
    }
}

const char* activationName(uint32_t activation) {
    switch (activation) {
    case 0: return "None";
    case 1: return "ReLU";
    case 2: return "ReLU6";
    default: return "Unknown";
    }
}

Precision parsePrecisionMode(const char* arg, const char* name) {
    try {
        size_t consumed = 0;
        unsigned long parsed = std::stoul(arg, &consumed, 10);
        if (consumed != std::strlen(arg)) {
            throw std::runtime_error("");
        }
        if (parsed == 16ul) return Precision::FP16;
        if (parsed == 32ul) return Precision::FP32;
        throw std::runtime_error("");
    } catch (...) {
        throw std::runtime_error(std::string("Invalid ") + name + ": " + arg + " (expected 16 or 32)");
    }
}

const char* precisionName(Precision precision) {
    return precision == Precision::FP16 ? "FP16" : "FP32";
}

Options parseOptions(int argc, char** argv) {
    Options options;
    if (argc == 1) {
        return options;
    }

    if (argc < 4 || argc > 9) {
        throw std::runtime_error(
            "Usage: ./MatMul_Decode_GEMV_W8A16 [N K blockSize [iters] [warmup] [verify] [activation] [precision]]");
    }

    options.N = parseU32NonZero(argv[1], "N");
    options.K = parseU32NonZero(argv[2], "K");
    options.blockSize = parseU32NonZero(argv[3], "blockSize");

    if (argc >= 5) {
        options.iterations = parseU32NonZero(argv[4], "iters");
    }
    if (argc >= 6) {
        options.warmup = parseU32NonZero(argv[5], "warmup");
    }
    if (argc >= 7) {
        options.verify = parseBool01(argv[6], "verify");
    }
    if (argc >= 8) {
        options.activation = parseActivationMode(argv[7], "activation");
    }
    if (argc >= 9) {
        options.precision = parsePrecisionMode(argv[8], "precision");
    }

    return options;
}

double toBandwidthGBs(uint64_t bytes, double avgTimeMs) {
    const double seconds = avgTimeMs / 1000.0;
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0) / seconds;
}

double fetchLastOpMs(Runtime& runtime, const std::string& expectedOpName) {
    auto stats = runtime.getPerfStats();
    if (stats.empty()) {
        throw std::runtime_error("No GPU perf stats collected.");
    }
    for (const auto& stat : stats) {
        if (stat.name == expectedOpName) {
            return stat.durationMs;
        }
    }
    return stats.front().durationMs;
}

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

uint32_t packScaleOffset(float scale, float offset) {
    uint32_t lo = static_cast<uint32_t>(floatToHalf(scale));
    uint32_t hi = static_cast<uint32_t>(floatToHalf(offset));
    return (hi << 16) | lo;
}

void unpackScaleOffset(uint32_t packed, float& scale, float& offset) {
    uint16_t scaleHalf = static_cast<uint16_t>(packed & 0xFFFFu);
    uint16_t offsetHalf = static_cast<uint16_t>((packed >> 16) & 0xFFFFu);
    scale = halfToFloat(scaleHalf);
    offset = halfToFloat(offsetHalf);
}

void fillActivation(std::vector<float>& xFloat, std::vector<uint16_t>& xHalf, uint32_t K) {
    xFloat.assign(K, 0.0f);
    xHalf.assign(K, 0);
    for (uint32_t i = 0; i < K; ++i) {
        int v = static_cast<int>(i % 13) - 6;
        float f = static_cast<float>(v) / 7.0f;
        xFloat[i] = f;
        xHalf[i] = floatToHalf(f);
    }
}

void fillBias(std::vector<float>& biasFloat, std::vector<uint16_t>& biasHalf, uint32_t N) {
    biasFloat.assign(N, 0.0f);
    biasHalf.assign(N, 0);
    for (uint32_t i = 0; i < N; ++i) {
        int v = static_cast<int>(i % 17) - 8;
        float b = static_cast<float>(v) / 32.0f;
        biasFloat[i] = b;
        biasHalf[i] = floatToHalf(b);
    }
}

float applyActivation(float value, uint32_t activation) {
    if (activation == 1u) {
        return std::max(value, 0.0f);
    }
    if (activation == 2u) {
        return std::clamp(value, 0.0f, 6.0f);
    }
    return value;
}

void fillWeights(std::vector<int8_t>& wq, uint32_t N, uint32_t K) {
    wq.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (uint32_t n = 0; n < N; ++n) {
        size_t base = static_cast<size_t>(n) * static_cast<size_t>(K);
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t s = (n + 1u) * 1664525u + (k + 1u) * 1013904223u;
            int32_t v = static_cast<int32_t>((s >> 16) & 0xFFu) - 128;
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            wq[base + k] = static_cast<int8_t>(v);
        }
    }
}

int32_t packInt8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
    int32_t out = 0;
    std::memcpy(&out, &packed, sizeof(out));
    return out;
}

void packWeights4(std::vector<int32_t>& wp, const std::vector<int8_t>& wq, uint32_t N, uint32_t K) {
    if ((K % 4u) != 0u) {
        throw std::runtime_error("K must be divisible by 4 for int8x4 packing.");
    }
    uint32_t K4 = K / 4u;
    wp.resize(static_cast<size_t>(N) * static_cast<size_t>(K4));

    for (uint32_t n = 0; n < N; ++n) {
        size_t srcBase = static_cast<size_t>(n) * static_cast<size_t>(K);
        size_t dstBase = static_cast<size_t>(n) * static_cast<size_t>(K4);
        for (uint32_t k4 = 0; k4 < K4; ++k4) {
            uint32_t k = k4 * 4u;
            int8_t v0 = wq[srcBase + k + 0];
            int8_t v1 = wq[srcBase + k + 1];
            int8_t v2 = wq[srcBase + k + 2];
            int8_t v3 = wq[srcBase + k + 3];
            wp[dstBase + k4] = packInt8x4(v0, v1, v2, v3);
        }
    }
}

void fillMeta(std::vector<uint32_t>& metaPacked, uint32_t N, uint32_t Kblocks) {
    metaPacked.resize(static_cast<size_t>(N) * static_cast<size_t>(Kblocks));
    for (uint32_t n = 0; n < N; ++n) {
        size_t base = static_cast<size_t>(n) * static_cast<size_t>(Kblocks);
        for (uint32_t kb = 0; kb < Kblocks; ++kb) {
            uint32_t s = (n + 17u) * 2246822519u + (kb + 23u) * 3266489917u;
            float u0 = static_cast<float>((s >> 8) & 0xFFFFu) / 65535.0f;
            float u1 = static_cast<float>((s >> 24) & 0xFFu) / 255.0f;
            float scale = 0.015f + u0 * 0.035f;
            float offset = -0.12f + u1 * 0.24f;
            metaPacked[base + kb] = packScaleOffset(scale, offset);
        }
    }
}

void fillMetaFp32(std::vector<float>& metaFloat2, uint32_t N, uint32_t Kblocks) {
    metaFloat2.resize(static_cast<size_t>(N) * static_cast<size_t>(Kblocks) * 2u);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t kb = 0; kb < Kblocks; ++kb) {
            uint32_t s = (n + 17u) * 2246822519u + (kb + 23u) * 3266489917u;
            float u0 = static_cast<float>((s >> 8) & 0xFFFFu) / 65535.0f;
            float u1 = static_cast<float>((s >> 24) & 0xFFu) / 255.0f;
            float scale = 0.015f + u0 * 0.035f;
            float offset = -0.12f + u1 * 0.24f;
            size_t idx = (static_cast<size_t>(n) * static_cast<size_t>(Kblocks) + kb) * 2u;
            metaFloat2[idx + 0u] = scale;
            metaFloat2[idx + 1u] = offset;
        }
    }
}

struct PushConstants {
    uint32_t K;
    uint32_t blockSize;
    uint32_t Kblocks;
};

} // namespace

int main(int argc, char** argv) {
    try {
        Options options = parseOptions(argc, argv);
        if (!(options.blockSize == 32 || options.blockSize == 64 || options.blockSize == 128)) {
            throw std::runtime_error("blockSize must be one of 32/64/128.");
        }
        if (options.K % options.blockSize != 0) {
            throw std::runtime_error("K must be divisible by blockSize.");
        }
        if (options.K % 4u != 0u) {
            throw std::runtime_error("K must be divisible by 4.");
        }

        VkContext ctx(false);
        std::cout << "FP16 support: " << (ctx.supportsFP16() ? "Yes" : "No") << std::endl;
        std::cout << "INT8 support: " << (ctx.supportsInt8() ? "Yes" : "No") << std::endl;
        std::cout << "Subgroup Size: " << ctx.getSubgroupSize() << std::endl;

        Runtime runtime(ctx);
        runtime.setPrecision(options.precision);
        runtime.enableTimeProfile(true);

        uint32_t subgroupSize = ctx.getSubgroupSize();
        if (subgroupSize == 0) subgroupSize = 64;

        uint32_t N = options.N;
        uint32_t K = options.K;
        uint32_t blockSize = options.blockSize;
        uint32_t Kblocks = K / blockSize;
        uint32_t K4 = K / 4u;

        std::cout << "W8A16 GEMV: Y[N] = dequant(Wq[N,K]) * X[K] + Bias[N] (" << precisionName(options.precision)
                  << ")" << std::endl;
        std::cout << "N=" << N << " K=" << K << " blockSize=" << blockSize
                  << " Kblocks=" << Kblocks << " (Wq packed int8x4)" << std::endl;
        std::cout << "Warmup=" << options.warmup << " Iterations=" << options.iterations
                  << " Verify=" << (options.verify ? "1" : "0")
                  << " Activation=" << activationName(options.activation)
                  << "(" << options.activation << ")"
                  << " Precision=" << precisionName(options.precision) << std::endl;

        TensorSpec xSpec{"X", TensorScalarType::Float32, {K}, TensorUsage::Input};
        TensorSpec wqSpec{"Wq", TensorScalarType::Int32, {N, K4}, TensorUsage::Input};
        TensorSpec metaSpec{"Meta", TensorScalarType::Int32, {N, Kblocks}, TensorUsage::Input};
        if (options.precision == Precision::FP32) {
            metaSpec = TensorSpec{"Meta", TensorScalarType::Float32, {N, Kblocks, 2}, TensorUsage::Input};
        }
        TensorSpec biasSpec{"Bias", TensorScalarType::Float32, {N}, TensorUsage::Input};
        TensorSpec ySpec{"Y", TensorScalarType::Float32, {N}, TensorUsage::Output};

        Tensor* X = runtime.createTensor(xSpec);
        Tensor* Wq = runtime.createTensor(wqSpec);
        Tensor* Meta = runtime.createTensor(metaSpec);
        Tensor* Bias = runtime.createTensor(biasSpec);
        Tensor* Y = runtime.createTensor(ySpec);

        std::vector<float> hostX;
        std::vector<uint16_t> hostXHalf;
        fillActivation(hostX, hostXHalf, K);
        if (options.precision == Precision::FP16) {
            runtime.loadInput(*X, hostXHalf.data(), hostXHalf.size() * sizeof(uint16_t));
        } else {
            runtime.loadInput(*X, hostX.data(), hostX.size() * sizeof(float));
        }

        std::vector<int8_t> hostWq;
        fillWeights(hostWq, N, K);
        std::vector<int32_t> hostWp;
        packWeights4(hostWp, hostWq, N, K);
        runtime.loadInput(*Wq, hostWp.data(), hostWp.size() * sizeof(int32_t));

        std::vector<uint32_t> hostMetaPacked;
        std::vector<float> hostMetaFp32;
        if (options.precision == Precision::FP16) {
            fillMeta(hostMetaPacked, N, Kblocks);
            runtime.loadInput(*Meta, hostMetaPacked.data(), hostMetaPacked.size() * sizeof(uint32_t));
        } else {
            fillMetaFp32(hostMetaFp32, N, Kblocks);
            runtime.loadInput(*Meta, hostMetaFp32.data(), hostMetaFp32.size() * sizeof(float));
        }

        std::vector<float> hostBiasFloat;
        std::vector<uint16_t> hostBiasHalf;
        fillBias(hostBiasFloat, hostBiasHalf, N);
        if (options.precision == Precision::FP16) {
            runtime.loadInput(*Bias, hostBiasHalf.data(), hostBiasHalf.size() * sizeof(uint16_t));
        } else {
            runtime.loadInput(*Bias, hostBiasFloat.data(), hostBiasFloat.size() * sizeof(float));
        }

        PushConstants pc{K, blockSize, Kblocks};
        std::vector<uint8_t> pcData(sizeof(PushConstants));
        std::memcpy(pcData.data(), &pc, sizeof(PushConstants));

        ComputeOpSpec gemvSpec{
            "Decode_GEMV_W8A16",
            "shaders/spv",
            "decode_gemv_w8a16",
            {X, Wq, Meta, Bias},
            {Y},
            {N, 1, 1},
            pcData,
            {subgroupSize, 1, 1},
            {{3u, options.activation}}};
        ComputeOp* gemv = runtime.createOp(gemvSpec);

        runtime.beginRecord();
        runtime.enqueue(gemv);
        runtime.endRecord();

        for (uint32_t i = 0; i < options.warmup; ++i) {
            runtime.inference();
        }

        double totalMs = 0.0;
        for (uint32_t i = 0; i < options.iterations; ++i) {
            runtime.inference();
            totalMs += fetchLastOpMs(runtime, gemv->spec().name);
        }

        double avgMs = totalMs / static_cast<double>(options.iterations);
        uint64_t weightBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K) * 1ull;
        uint64_t metaBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(Kblocks) *
            (options.precision == Precision::FP16 ? 4ull : 8ull);
        uint64_t scalarBytes = options.precision == Precision::FP16 ? 2ull : 4ull;
        uint64_t activationBytes = static_cast<uint64_t>(K) * scalarBytes;
        uint64_t biasBytes = static_cast<uint64_t>(N) * scalarBytes;
        uint64_t outputBytes = static_cast<uint64_t>(N) * scalarBytes;
        uint64_t idealTotalBytes = weightBytes + metaBytes + activationBytes + biasBytes + outputBytes;

        double bwWeightOnly = toBandwidthGBs(weightBytes, avgMs);
        double bwWeightMeta = toBandwidthGBs(weightBytes + metaBytes, avgMs);
        double bwIdealTotal = toBandwidthGBs(idealTotalBytes, avgMs);
        double gflops = (2.0 * static_cast<double>(N) * static_cast<double>(K)) / (avgMs * 1e6);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Avg GPU time: " << avgMs << " ms" << std::endl;
        std::cout << std::setprecision(2);
        std::cout << "BW (weight-only): " << bwWeightOnly << " GB/s" << std::endl;
        std::cout << "BW (W+meta):      " << bwWeightMeta << " GB/s" << std::endl;
        std::cout << "BW (ideal-total): " << bwIdealTotal << " GB/s" << std::endl;
        std::cout << "Compute: " << gflops << " GFLOPS" << std::endl;

        std::vector<float> out(N);
        runtime.loadOutput(*Y, out.data(), out.size() * sizeof(float));
        std::cout << "First 8 outputs: ";
        for (uint32_t i = 0; i < std::min<uint32_t>(8u, N); ++i) {
            std::cout << out[i] << " ";
        }
        std::cout << std::endl;

        if (options.verify) {
            std::cout << "Running full CPU verify (this may take a while)..." << std::endl;
            std::vector<float> ref(N, 0.0f);

            for (uint32_t n = 0; n < N; ++n) {
                float sum = 0.0f;
                size_t wBase = static_cast<size_t>(n) * static_cast<size_t>(K);
                size_t mBase = static_cast<size_t>(n) * static_cast<size_t>(Kblocks);

                for (uint32_t kb = 0; kb < Kblocks; ++kb) {
                    float scale = 0.0f;
                    float offset = 0.0f;
                    if (options.precision == Precision::FP16) {
                        unpackScaleOffset(hostMetaPacked[mBase + kb], scale, offset);
                    } else {
                        size_t metaIdx = (mBase + kb) * 2u;
                        scale = hostMetaFp32[metaIdx + 0u];
                        offset = hostMetaFp32[metaIdx + 1u];
                    }
                    uint32_t kBase = kb * blockSize;

                    for (uint32_t i = 0; i < blockSize; ++i) {
                        uint32_t kIdx = kBase + i;
                        float w = static_cast<float>(hostWq[wBase + kIdx]) * scale + offset;
                        sum += w * hostX[kIdx];
                    }
                }

                ref[n] = applyActivation(sum + hostBiasFloat[n], options.activation);
            }

            verifyFloatResult(out.data(), ref.data(), ref.size(), 0.15f, true);
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}
