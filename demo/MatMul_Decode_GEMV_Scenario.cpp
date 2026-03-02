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

constexpr uint32_t kDefaultBlockSize = 128;
constexpr uint32_t kDefaultIterations = 50;
constexpr uint32_t kDefaultWarmup = 5;

struct Options {
    uint32_t blockSize{kDefaultBlockSize};
    uint32_t iterations{kDefaultIterations};
    uint32_t warmup{kDefaultWarmup};
    uint32_t activation{0};
    Precision precision{Precision::FP16};
};

enum class QuantType { Int4, Int8 };

struct GemvCase {
    uint32_t K;
    uint32_t N;
    QuantType quant;
    uint32_t count;
};

struct CaseResult {
    GemvCase c;
    double avgMs{0.0};
    uint64_t weightBytes{0};
    uint64_t metaBytes{0};
    uint64_t activationBytes{0};
    uint64_t biasBytes{0};
    uint64_t outputBytes{0};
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
    if (argc < 2 || argc > 6) {
        throw std::runtime_error("Usage: ./MatMul_Decode_GEMV_Scenario [blockSize [iters] [warmup] [activation] [precision]]");
    }
    options.blockSize = parseU32NonZero(argv[1], "blockSize");
    if (!(options.blockSize == 32 || options.blockSize == 64 || options.blockSize == 128)) {
        throw std::runtime_error("blockSize must be one of 32/64/128.");
    }
    if (argc >= 3) {
        options.iterations = parseU32NonZero(argv[2], "iters");
    }
    if (argc >= 4) {
        options.warmup = parseU32NonZero(argv[3], "warmup");
    }
    if (argc >= 5) {
        options.activation = parseActivationMode(argv[4], "activation");
    }
    if (argc >= 6) {
        options.precision = parsePrecisionMode(argv[5], "precision");
    }
    return options;
}

double toBandwidthGBs(uint64_t bytes, double avgTimeMs) {
    const double seconds = avgTimeMs / 1000.0;
    return seconds > 0.0 ? (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0) / seconds) : 0.0;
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

uint32_t packScaleOffset(float scale, float offset) {
    uint32_t lo = static_cast<uint32_t>(floatToHalf(scale));
    uint32_t hi = static_cast<uint32_t>(floatToHalf(offset));
    return (hi << 16) | lo;
}

void fillActivationHalf(std::vector<uint16_t>& xHalf, uint32_t K) {
    xHalf.assign(K, 0);
    for (uint32_t i = 0; i < K; ++i) {
        int v = static_cast<int>(i % 13) - 6;
        float f = static_cast<float>(v) / 7.0f;
        xHalf[i] = floatToHalf(f);
    }
}

void fillActivationFloat(std::vector<float>& xFloat, uint32_t K) {
    xFloat.assign(K, 0.0f);
    for (uint32_t i = 0; i < K; ++i) {
        int v = static_cast<int>(i % 13) - 6;
        xFloat[i] = static_cast<float>(v) / 7.0f;
    }
}

void fillBiasHalf(std::vector<uint16_t>& biasHalf, uint32_t N) {
    biasHalf.assign(N, 0);
    for (uint32_t i = 0; i < N; ++i) {
        int v = static_cast<int>(i % 17) - 8;
        float b = static_cast<float>(v) / 32.0f;
        biasHalf[i] = floatToHalf(b);
    }
}

void fillBiasFloat(std::vector<float>& biasFloat, uint32_t N) {
    biasFloat.assign(N, 0.0f);
    for (uint32_t i = 0; i < N; ++i) {
        int v = static_cast<int>(i % 17) - 8;
        biasFloat[i] = static_cast<float>(v) / 32.0f;
    }
}

int8_t clampInt4(int v) {
    if (v < -8) v = -8;
    if (v > 7) v = 7;
    return static_cast<int8_t>(v);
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

void fillMetaPacked(std::vector<uint32_t>& metaPacked, uint32_t N, uint32_t Kblocks) {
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

// Device expects int32 words: each word packs 8x int4 values (K stride).
void fillInt4PackedInt32(std::vector<int32_t>& wp, uint32_t N, uint32_t K) {
    if ((K % 8u) != 0u) {
        throw std::runtime_error("K must be divisible by 8 (for int4 packing).");
    }
    uint32_t K8 = K / 8u;
    wp.resize(static_cast<size_t>(N) * static_cast<size_t>(K8));

    for (uint32_t n = 0; n < N; ++n) {
        size_t dstRowBase = static_cast<size_t>(n) * static_cast<size_t>(K8);
        for (uint32_t idx = 0; idx < K8; ++idx) {
            uint32_t kBase = idx * 8u;
            uint8_t bytes[4];
            for (uint32_t b = 0; b < 4; ++b) {
                uint32_t k0 = kBase + b * 2u;
                uint32_t k1 = k0 + 1u;
                uint32_t s0 = (n + 1u) * 1664525u + (k0 + 1u) * 1013904223u;
                uint32_t s1 = (n + 1u) * 1664525u + (k1 + 1u) * 1013904223u;
                int v0 = static_cast<int>((s0 >> 28) & 0xFu) - 8;
                int v1 = static_cast<int>((s1 >> 28) & 0xFu) - 8;
                uint8_t nib0 = static_cast<uint8_t>(clampInt4(v0)) & 0xFu;
                uint8_t nib1 = static_cast<uint8_t>(clampInt4(v1)) & 0xFu;
                bytes[b] = static_cast<uint8_t>(nib0 | (nib1 << 4));
            }
            uint32_t packed = static_cast<uint32_t>(bytes[0]) |
                (static_cast<uint32_t>(bytes[1]) << 8) |
                (static_cast<uint32_t>(bytes[2]) << 16) |
                (static_cast<uint32_t>(bytes[3]) << 24);
            int32_t out = 0;
            std::memcpy(&out, &packed, sizeof(out));
            wp[dstRowBase + idx] = out;
        }
    }
}

// Device expects int32 words: each word packs 4x int8 values (K stride).
void fillInt8PackedInt32(std::vector<int32_t>& wp, uint32_t N, uint32_t K) {
    if ((K % 4u) != 0u) {
        throw std::runtime_error("K must be divisible by 4 (for int8x4 packing).");
    }
    uint32_t K4 = K / 4u;
    wp.resize(static_cast<size_t>(N) * static_cast<size_t>(K4));

    for (uint32_t n = 0; n < N; ++n) {
        size_t dstRowBase = static_cast<size_t>(n) * static_cast<size_t>(K4);
        for (uint32_t k4 = 0; k4 < K4; ++k4) {
            uint32_t kBase = k4 * 4u;
            int8_t v[4];
            for (uint32_t i = 0; i < 4; ++i) {
                uint32_t k = kBase + i;
                uint32_t s = (n + 1u) * 1664525u + (k + 1u) * 1013904223u;
                int32_t q = static_cast<int32_t>((s >> 16) & 0xFFu) - 128;
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                v[i] = static_cast<int8_t>(q);
            }
            wp[dstRowBase + k4] = packInt8x4(v[0], v[1], v[2], v[3]);
        }
    }
}

struct PushConstants {
    uint32_t K;
    uint32_t blockSize;
    uint32_t Kblocks;
};

CaseResult runOneCase(const VkContext& ctx, const Options& options, const GemvCase& c) {
    if (c.K % options.blockSize != 0u) {
        throw std::runtime_error("K must be divisible by blockSize.");
    }
    if (c.quant == QuantType::Int4 && (c.K % 8u) != 0u) {
        throw std::runtime_error("INT4 requires K divisible by 8.");
    }
    if (c.quant == QuantType::Int8 && (c.K % 4u) != 0u) {
        throw std::runtime_error("INT8 requires K divisible by 4.");
    }

    Runtime runtime(ctx);
    runtime.setPrecision(options.precision);
    runtime.enableTimeProfile(true);

    uint32_t subgroupSize = ctx.getSubgroupSize();
    if (subgroupSize == 0) subgroupSize = 64;

    const uint32_t K = c.K;
    const uint32_t N = c.N;
    const uint32_t blockSize = options.blockSize;
    const uint32_t Kblocks = K / blockSize;

    TensorSpec xSpec{"X", TensorScalarType::Float32, {K}, TensorUsage::Input};
    TensorSpec metaSpec{"Meta", TensorScalarType::Int32, {N, Kblocks}, TensorUsage::Input};
    if (options.precision == Precision::FP32) {
        metaSpec = TensorSpec{"Meta", TensorScalarType::Float32, {N, Kblocks, 2}, TensorUsage::Input};
    }
    TensorSpec biasSpec{"Bias", TensorScalarType::Float32, {N}, TensorUsage::Input};
    TensorSpec ySpec{"Y", TensorScalarType::Float32, {N}, TensorUsage::Output};

    Tensor* X = runtime.createTensor(xSpec);
    Tensor* Meta = runtime.createTensor(metaSpec);
    Tensor* Bias = runtime.createTensor(biasSpec);
    Tensor* Y = runtime.createTensor(ySpec);

    std::vector<uint16_t> hostXHalf;
    std::vector<float> hostXFloat;
    if (options.precision == Precision::FP16) {
        fillActivationHalf(hostXHalf, K);
        runtime.loadInput(*X, hostXHalf.data(), hostXHalf.size() * sizeof(uint16_t));
    } else {
        fillActivationFloat(hostXFloat, K);
        runtime.loadInput(*X, hostXFloat.data(), hostXFloat.size() * sizeof(float));
    }

    std::vector<uint32_t> hostMetaPacked;
    std::vector<float> hostMetaFp32;
    if (options.precision == Precision::FP16) {
        fillMetaPacked(hostMetaPacked, N, Kblocks);
        runtime.loadInput(*Meta, hostMetaPacked.data(), hostMetaPacked.size() * sizeof(uint32_t));
    } else {
        fillMetaFp32(hostMetaFp32, N, Kblocks);
        runtime.loadInput(*Meta, hostMetaFp32.data(), hostMetaFp32.size() * sizeof(float));
    }

    std::vector<uint16_t> hostBiasHalf;
    std::vector<float> hostBiasFloat;
    if (options.precision == Precision::FP16) {
        fillBiasHalf(hostBiasHalf, N);
        runtime.loadInput(*Bias, hostBiasHalf.data(), hostBiasHalf.size() * sizeof(uint16_t));
    } else {
        fillBiasFloat(hostBiasFloat, N);
        runtime.loadInput(*Bias, hostBiasFloat.data(), hostBiasFloat.size() * sizeof(float));
    }

    ComputeOp* gemv = nullptr;
    std::string shaderBase;
    uint32_t packedK = 0;

    if (c.quant == QuantType::Int4) {
        uint32_t K8 = K / 8u;
        TensorSpec wpSpec{"Wp", TensorScalarType::Int32, {N, K8}, TensorUsage::Input};
        Tensor* Wp = runtime.createTensor(wpSpec);
        std::vector<int32_t> hostWp;
        fillInt4PackedInt32(hostWp, N, K);
        runtime.loadInput(*Wp, hostWp.data(), hostWp.size() * sizeof(int32_t));

        shaderBase = "decode_gemv_w4a16";
        packedK = K;
        PushConstants pc{packedK, blockSize, Kblocks};
        std::vector<uint8_t> pcData(sizeof(PushConstants));
        std::memcpy(pcData.data(), &pc, sizeof(PushConstants));

        ComputeOpSpec gemvSpec{
            "Decode_GEMV_W4A16",
            "shaders/spv",
            shaderBase,
            {X, Wp, Meta, Bias},
            {Y},
            {N, 1, 1},
            pcData,
            {subgroupSize, 1, 1},
            {{3u, options.activation}}};
        gemv = runtime.createOp(gemvSpec);
    } else {
        uint32_t K4 = K / 4u;
        TensorSpec wqSpec{"Wq", TensorScalarType::Int32, {N, K4}, TensorUsage::Input};
        Tensor* Wq = runtime.createTensor(wqSpec);
        std::vector<int32_t> hostWp;
        fillInt8PackedInt32(hostWp, N, K);
        runtime.loadInput(*Wq, hostWp.data(), hostWp.size() * sizeof(int32_t));

        shaderBase = "decode_gemv_w8a16";
        packedK = K;
        PushConstants pc{packedK, blockSize, Kblocks};
        std::vector<uint8_t> pcData(sizeof(PushConstants));
        std::memcpy(pcData.data(), &pc, sizeof(PushConstants));

        ComputeOpSpec gemvSpec{
            "Decode_GEMV_W8A16",
            "shaders/spv",
            shaderBase,
            {X, Wq, Meta, Bias},
            {Y},
            {N, 1, 1},
            pcData,
            {subgroupSize, 1, 1},
            {{3u, options.activation}}};
        gemv = runtime.createOp(gemvSpec);
    }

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

    CaseResult r;
    r.c = c;
    r.avgMs = avgMs;
    r.metaBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(Kblocks) *
        (options.precision == Precision::FP16 ? 4ull : 8ull);
    uint64_t scalarBytes = options.precision == Precision::FP16 ? 2ull : 4ull;
    r.activationBytes = static_cast<uint64_t>(K) * scalarBytes;
    r.biasBytes = static_cast<uint64_t>(N) * scalarBytes;
    r.outputBytes = static_cast<uint64_t>(N) * scalarBytes;
    if (c.quant == QuantType::Int4) {
        r.weightBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K) / 2ull;
    } else {
        r.weightBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K) * 1ull;
    }
    return r;
}

const char* quantName(QuantType q) {
    return q == QuantType::Int4 ? "INT4" : "INT8";
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options = parseOptions(argc, argv);

        // Decode GEMV (M=1) shapes observed in a real LLM inference decode step.
        // "count" is the number of times that (K,N,quant) GEMV appears per decode step.
        const std::vector<GemvCase> cases = {
            {2560, 1024, QuantType::Int4, 72},
            {2560, 9728, QuantType::Int4, 72},
            {2560, 4096, QuantType::Int4, 36},
            {4096, 2560, QuantType::Int4, 36},
            {9728, 2560, QuantType::Int4, 36},
            {2560, 151936, QuantType::Int8, 1},
        };

        VkContext ctx(false);
        std::cout << "FP16 support: " << (ctx.supportsFP16() ? "Yes" : "No") << std::endl;
        std::cout << "INT8 support: " << (ctx.supportsInt8() ? "Yes" : "No") << std::endl;
        std::cout << "Subgroup Size: " << ctx.getSubgroupSize() << std::endl;
        std::cout << "BlockSize=" << options.blockSize
                  << " Warmup=" << options.warmup
                  << " Iterations=" << options.iterations
                  << " Activation=" << activationName(options.activation)
                  << "(" << options.activation << ")"
                  << " Precision=" << precisionName(options.precision) << std::endl;

        std::vector<CaseResult> results;
        results.reserve(cases.size());

        uint64_t totalCount = 0;
        double totalMs = 0.0;
        uint64_t totalWeightBytes = 0;
        uint64_t totalWeightMetaBytes = 0;
        uint64_t totalIdealBytes = 0;

        std::cout << std::fixed << std::setprecision(3);
        for (const auto& c : cases) {
            std::cout << "\n--- Case: K=" << c.K << " N=" << c.N << " " << quantName(c.quant)
                      << " x" << c.count << " ---" << std::endl;

            CaseResult r = runOneCase(ctx, options, c);
            results.push_back(r);

            const uint64_t count = static_cast<uint64_t>(c.count);
            const double weightedMs = r.avgMs * static_cast<double>(count);
            const uint64_t weightMetaBytes = r.weightBytes + r.metaBytes;
            const uint64_t idealBytes = r.weightBytes + r.metaBytes + r.activationBytes + r.biasBytes + r.outputBytes;

            std::cout << "Avg GPU time: " << r.avgMs << " ms"
                      << "  (weighted: " << weightedMs << " ms)" << std::endl;

            std::cout << std::setprecision(2);
            std::cout << "BW (weight-only): " << toBandwidthGBs(r.weightBytes, r.avgMs) << " GB/s" << std::endl;
            std::cout << "BW (W+meta):      " << toBandwidthGBs(weightMetaBytes, r.avgMs) << " GB/s" << std::endl;
            std::cout << "BW (ideal-total): " << toBandwidthGBs(idealBytes, r.avgMs) << " GB/s" << std::endl;
            std::cout << std::setprecision(3);

            totalCount += count;
            totalMs += weightedMs;
            totalWeightBytes += r.weightBytes * count;
            totalWeightMetaBytes += weightMetaBytes * count;
            totalIdealBytes += idealBytes * count;
        }

        std::cout << "\n=== Weighted Total (sum(avgMs * count)) ===" << std::endl;
        std::cout << "Total GEMV calls: " << totalCount << std::endl;
        std::cout << "Estimated GEMV time: " << totalMs << " ms" << std::endl;
        std::cout << std::setprecision(2);
        std::cout << "Effective BW (weight-only): " << toBandwidthGBs(totalWeightBytes, totalMs) << " GB/s" << std::endl;
        std::cout << "Effective BW (W+meta):      " << toBandwidthGBs(totalWeightMetaBytes, totalMs) << " GB/s"
                  << std::endl;
        std::cout << "Effective BW (ideal-total): " << toBandwidthGBs(totalIdealBytes, totalMs) << " GB/s" << std::endl;
        std::cout << std::setprecision(3);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
}
