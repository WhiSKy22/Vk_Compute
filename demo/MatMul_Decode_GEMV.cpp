#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/Util.hpp"
#include "Vk_Compute/VkContext.hpp"

#include <algorithm>
#include <cctype>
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
constexpr uint32_t kFallbackN = 4096;
constexpr uint32_t kFallbackK = 4096;
constexpr uint32_t kDefaultIterations = 50;
constexpr uint32_t kDefaultWarmup = 5;

struct Options {
    uint32_t N{kDefaultN};
    uint32_t K{kDefaultK};
    uint32_t iterations{kDefaultIterations};
    uint32_t warmup{kDefaultWarmup};
    bool verify{false};
    bool usedImplicitDefaultSize{true};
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

Options parseOptions(int argc, char** argv) {
    Options options;
    if (argc == 1) {
        return options;
    }

    if (argc < 3 || argc > 6) {
        throw std::runtime_error("Usage: ./MatMul_Decode_GEMV [N K [iters] [warmup] [verify]]");
    }

    options.N = parseU32NonZero(argv[1], "N");
    options.K = parseU32NonZero(argv[2], "K");
    options.usedImplicitDefaultSize = false;

    if (argc >= 4) {
        options.iterations = parseU32NonZero(argv[3], "iters");
    }
    if (argc >= 5) {
        options.warmup = parseU32NonZero(argv[4], "warmup");
    }
    if (argc >= 6) {
        options.verify = parseBool01(argv[5], "verify");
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

bool isLikelyAllocationFailure(const std::string& message) {
    std::string lower = message;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.find("alloc") != std::string::npos ||
           lower.find("memory") != std::string::npos ||
           lower.find("out_of_device_memory") != std::string::npos ||
           lower.find("vk_error_out_of_device_memory") != std::string::npos;
}

struct PushConstants {
    uint32_t K_packed;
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

void fillActivation(std::vector<float>& xFloat, std::vector<uint16_t>& xHalf, uint32_t K, uint32_t K_padded) {
    xFloat.assign(K_padded, 0.0f);
    xHalf.assign(K_padded, 0);
    for (uint32_t i = 0; i < K; ++i) {
        int v = static_cast<int>(i % 13) - 6;
        float f = static_cast<float>(v) / 7.0f;
        xFloat[i] = f;
        xHalf[i] = floatToHalf(f);
    }
}

void fillWeightsHalf(std::vector<uint16_t>& wHalf, uint32_t N, uint32_t K, uint32_t K_padded) {
    wHalf.assign(static_cast<size_t>(N) * static_cast<size_t>(K_padded), 0);
    for (uint32_t n = 0; n < N; ++n) {
        size_t base = static_cast<size_t>(n) * static_cast<size_t>(K_padded);
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t s = (n + 1) * 1664525u + (k + 1) * 1013904223u;
            float r = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
            wHalf[base + k] = floatToHalf(r);
        }
    }
}

void runCase(const Options& options) {
    VkContext ctx(false);
    std::cout << "FP16 support: " << (ctx.supportsFP16() ? "Yes" : "No") << std::endl;

    uint32_t subgroupSize = ctx.getSubgroupSize();
    if (subgroupSize == 0) {
        throw std::runtime_error("Subgroup size query failed; GEMV shader requires 1 subgroup per workgroup.");
    }
    std::cout << "Subgroup Size: " << subgroupSize << std::endl;

    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16);
    runtime.enableTimeProfile(true);

    uint32_t N = options.N;
    uint32_t K = options.K;
    uint32_t K_padded = (K + 1u) & ~1u;
    uint32_t K_packed = K_padded / 2u;

    std::cout << "GEMV: Y[N] = W[N,K] * X[K] (FP16)" << std::endl;
    std::cout << "N=" << N << " K=" << K << " (K_padded=" << K_padded << ", K_packed=" << K_packed << ")"
              << std::endl;
    std::cout << "Warmup=" << options.warmup << " Iterations=" << options.iterations
              << " Verify=" << (options.verify ? "1" : "0") << std::endl;

    TensorSpec xSpec{"X", TensorScalarType::Float32, {K_padded}, TensorUsage::Input};
    TensorSpec wSpec{"W", TensorScalarType::Float32, {N, K_padded}, TensorUsage::Input};
    TensorSpec ySpec{"Y", TensorScalarType::Float32, {N}, TensorUsage::Output};

    Tensor* X = runtime.createTensor(xSpec);
    Tensor* W = runtime.createTensor(wSpec);
    Tensor* Y = runtime.createTensor(ySpec);

    std::vector<float> hostX;
    std::vector<uint16_t> hostXHalf;
    fillActivation(hostX, hostXHalf, K, K_padded);
    runtime.loadInput(*X, hostXHalf.data(), hostXHalf.size() * sizeof(uint16_t));

    // Always initialize weights so the compute result is meaningful (matches real decode scenario).
    std::vector<uint16_t> hostWHalf;
    fillWeightsHalf(hostWHalf, N, K, K_padded);
    runtime.loadInput(*W, hostWHalf.data(), hostWHalf.size() * sizeof(uint16_t));

    bool doVerify = options.verify;

    PushConstants pc{K_packed};
    std::vector<uint8_t> pcData(sizeof(PushConstants));
    std::memcpy(pcData.data(), &pc, sizeof(PushConstants));

    ComputeOpSpec gemvSpec{
        "Decode_GEMV",
        "shaders/spv",
        "decode_gemv",
        {X, W},
        {Y},
        {N, 1, 1},
        pcData,
        {subgroupSize, 1, 1}};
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
    uint64_t weightBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K_padded) * 2ull;
    uint64_t activationBytes = static_cast<uint64_t>(K_padded) * 2ull;
    uint64_t outputBytes = static_cast<uint64_t>(N) * 2ull;
    uint64_t idealTotalBytes = weightBytes + activationBytes + outputBytes;

    double bwWeight = toBandwidthGBs(weightBytes, avgMs);
    double bwIdealTotal = toBandwidthGBs(idealTotalBytes, avgMs);
    double gflops = (2.0 * static_cast<double>(N) * static_cast<double>(K)) / (avgMs * 1e6);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Avg GPU time: " << avgMs << " ms" << std::endl;
    std::cout << std::setprecision(2);
    std::cout << "BW (weight-only): " << bwWeight << " GB/s" << std::endl;
    std::cout << "BW (ideal-total): " << bwIdealTotal << " GB/s" << std::endl;
    std::cout << "Compute: " << gflops << " GFLOPS" << std::endl;

    std::vector<float> out(N);
    runtime.loadOutput(*Y, out.data(), out.size() * sizeof(float));
    std::cout << "First 8 outputs: ";
    for (uint32_t i = 0; i < std::min<uint32_t>(8u, N); ++i) {
        std::cout << out[i] << " ";
    }
    std::cout << std::endl;

    if (doVerify) {
        std::vector<float> ref(N, 0.0f);
        for (uint32_t n = 0; n < N; ++n) {
            float sum = 0.0f;
            size_t base = static_cast<size_t>(n) * static_cast<size_t>(K_padded);
            for (uint32_t k = 0; k < K; ++k) {
                sum += halfToFloat(hostWHalf[base + k]) * hostX[k];
            }
            ref[n] = sum;
        }
        verifyFloatResult(out.data(), ref.data(), ref.size(), 0.10f, true);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options = parseOptions(argc, argv);
        try {
            runCase(options);
        } catch (const std::exception& e) {
            if (options.usedImplicitDefaultSize && isLikelyAllocationFailure(e.what())) {
                std::cout << "Default allocation failed, falling back to N=" << kFallbackN
                          << " K=" << kFallbackK << std::endl;
                Options fallback = options;
                fallback.N = kFallbackN;
                fallback.K = kFallbackK;
                fallback.usedImplicitDefaultSize = false;
                runCase(fallback);
                return 0;
            }
            throw;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}
