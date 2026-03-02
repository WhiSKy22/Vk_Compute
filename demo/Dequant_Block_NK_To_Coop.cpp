#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vkcompute;

static uint32_t alignTo(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

static uint16_t floatToHalf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 31) & 0x1u;
    uint32_t exponent = (bits >> 23) & 0xFFu;
    uint32_t mantissa = bits & 0x7FFFFFu;

    uint16_t sign16 = static_cast<uint16_t>(sign << 15);
    if (exponent == 255u) {
        uint16_t exp16 = 0x1Fu;
        uint16_t mant16 = mantissa ? static_cast<uint16_t>((mantissa >> 13) | 0x200) : 0;
        return static_cast<uint16_t>(sign16 | static_cast<uint16_t>(exp16 << 10) | mant16);
    }

    int32_t newExp = static_cast<int32_t>(exponent) - 127 + 15;
    if (newExp >= 31) {
        return static_cast<uint16_t>(sign16 | 0x7C00u);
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
        return static_cast<uint16_t>(sign16 | mant16);
    }
    uint16_t exp16 = static_cast<uint16_t>(newExp);
    uint16_t mant16 = static_cast<uint16_t>(mantissa >> 13);
    if (mantissa & 0x00001000u) {
        mant16 = static_cast<uint16_t>(mant16 + 1);
        if (mant16 == 0x400u) {
            mant16 = 0;
            exp16 = static_cast<uint16_t>(exp16 + 1);
            if (exp16 == 31u) {
                return static_cast<uint16_t>(sign16 | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign16 | static_cast<uint16_t>(exp16 << 10) | mant16);
}

static float halfToFloat(uint16_t value) {
    uint32_t sign = (value >> 15) & 0x1u;
    uint32_t exponent = (value >> 10) & 0x1Fu;
    uint32_t mantissa = value & 0x3FFu;
    uint32_t bits;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            bits = sign << 31;
        } else {
            while ((mantissa & 0x400u) == 0u) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            uint32_t exp32 = 127 - 15 - exponent;
            bits = (sign << 31) | (exp32 << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1Fu) {
        bits = (sign << 31) | 0x7F800000u | (mantissa << 13);
    } else {
        uint32_t exp32 = exponent - 15 + 127;
        bits = (sign << 31) | (exp32 << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static float roundToFp16(float v) {
    return halfToFloat(floatToHalf(v));
}

static Precision parsePrecisionMode(const char* arg) {
    int bits = std::atoi(arg);
    if (bits == 16) return Precision::FP16;
    if (bits == 32) return Precision::FP32;
    throw std::runtime_error("precision must be 16 or 32.");
}

static const char* precisionName(Precision precision) {
    return precision == Precision::FP16 ? "FP16" : "FP32";
}

static int32_t packInt8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
    uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
    int32_t out = 0;
    std::memcpy(&out, &packed, sizeof(out));
    return out;
}

static void buildWeightsW8Packed(std::vector<int32_t>& wp, uint32_t N, uint32_t K) {
    if ((K % 4u) != 0u) {
        throw std::runtime_error("W8 requires K divisible by 4 (int8x4 packing).");
    }
    uint32_t K4 = K / 4u;
    wp.resize(static_cast<size_t>(N) * static_cast<size_t>(K4));

    for (uint32_t n = 0; n < N; ++n) {
        size_t rowBase = static_cast<size_t>(n) * static_cast<size_t>(K4);
        for (uint32_t k4 = 0; k4 < K4; ++k4) {
            uint32_t k = k4 * 4u;
            auto genQ = [&](uint32_t kk) -> int8_t {
                uint32_t s = (n + 1u) * 1664525u + (kk + 1u) * 1013904223u;
                int32_t v = static_cast<int32_t>((s >> 16) & 0xFFu) - 128;
                if (v < -127) v = -127;
                if (v > 127) v = 127;
                return static_cast<int8_t>(v);
            };
            int8_t v0 = genQ(k + 0u);
            int8_t v1 = genQ(k + 1u);
            int8_t v2 = genQ(k + 2u);
            int8_t v3 = genQ(k + 3u);
            wp[rowBase + k4] = packInt8x4(v0, v1, v2, v3);
        }
    }
}

static void buildWeightsW4Packed(std::vector<uint32_t>& wp, uint32_t N, uint32_t K) {
    if ((K % 8u) != 0u) {
        throw std::runtime_error("W4 requires K divisible by 8 (8x int4 packing).");
    }
    uint32_t K8 = K / 8u;
    wp.resize(static_cast<size_t>(N) * static_cast<size_t>(K8));

    for (uint32_t n = 0; n < N; ++n) {
        size_t rowBase = static_cast<size_t>(n) * static_cast<size_t>(K8);
        for (uint32_t k8 = 0; k8 < K8; ++k8) {
            uint32_t k = k8 * 8u;
            uint32_t packed = 0u;
            for (uint32_t i = 0; i < 8u; ++i) {
                uint32_t kk = k + i;
                uint32_t s = (n + 1u) * 2246822519u + (kk + 1u) * 3266489917u;
                int32_t q = static_cast<int32_t>((s >> 28) & 0xFu) - 8;
                q = std::max(-8, std::min(7, q));
                uint32_t raw = static_cast<uint32_t>(q + 8) & 0xFu;
                packed |= (raw << (i * 4u));
            }
            wp[rowBase + k8] = packed;
        }
    }
}

static void buildMeta(std::vector<float>& metaFloat2, uint32_t N, uint32_t Kblocks) {
    metaFloat2.resize(static_cast<size_t>(N) * static_cast<size_t>(Kblocks) * 2u);
    for (uint32_t n = 0; n < N; ++n) {
        size_t base = static_cast<size_t>(n) * static_cast<size_t>(Kblocks);
        for (uint32_t kb = 0; kb < Kblocks; ++kb) {
            uint32_t s = (n + 17u) * 2246822519u + (kb + 23u) * 3266489917u;
            float u0 = static_cast<float>((s >> 8) & 0xFFFFu) / 65535.0f;
            float u1 = static_cast<float>((s >> 24) & 0xFFu) / 255.0f;
            float scale = 0.015f + u0 * 0.035f;
            float offset = -0.12f + u1 * 0.24f;
            size_t idx = (base + kb) * 2u;
            metaFloat2[idx + 0u] = scale;
            metaFloat2[idx + 1u] = offset;
        }
    }
}

static double fetchOpMs(Runtime& runtime, const std::string& opName) {
    auto stats = runtime.getPerfStats();
    for (const auto& s : stats) {
        if (s.name == opName) {
            return s.durationMs;
        }
    }
    return stats.empty() ? 0.0 : stats.front().durationMs;
}

int main(int argc, char** argv) {
    try {
        uint32_t N = 4096;
        uint32_t K = 4096;
        uint32_t blockSize = 128;
        bool useInt4 = false;
        int iters = 20;
        int warmup = 5;
        int verify = 1;
        uint32_t localSizeX = 64;
        Precision precision = Precision::FP16;

        if (argc > 1) N = static_cast<uint32_t>(std::atoi(argv[1]));
        if (argc > 2) K = static_cast<uint32_t>(std::atoi(argv[2]));
        if (argc > 3) blockSize = static_cast<uint32_t>(std::atoi(argv[3]));
        if (argc > 4) useInt4 = std::atoi(argv[4]) != 0;
        if (argc > 5) iters = std::max(1, std::atoi(argv[5]));
        if (argc > 6) warmup = std::max(0, std::atoi(argv[6]));
        if (argc > 7) verify = std::atoi(argv[7]);
        if (argc > 8) localSizeX = static_cast<uint32_t>(std::max(1, std::atoi(argv[8])));
        if (argc > 9) precision = parsePrecisionMode(argv[9]);

        const uint32_t COOP_K = 16;
        const uint32_t COOP_N = 64;

        if (localSizeX < COOP_N) {
            throw std::runtime_error("localSizeX must be >= 64 (COOP_N).");
        }

        uint32_t padK = alignTo(K, COOP_K);
        uint32_t padN = alignTo(N, COOP_N);

        uint32_t safeBlockSize = std::max(blockSize, 1u);
        uint32_t Kblocks = (K + safeBlockSize - 1u) / safeBlockSize;

        std::cout << "Dequant Block NK->Coop: N=" << N
                  << " K=" << K
                  << " blockSize=" << blockSize
                  << " mode=" << (useInt4 ? "W4" : "W8")
                  << " iters=" << iters
                  << " warmup=" << warmup
                  << " localSizeX=" << localSizeX
                  << " precision=" << precisionName(precision)
                  << std::endl;

        VkContext ctx(false);
        if (precision == Precision::FP16 && !ctx.supportsFP16()) {
            std::cerr << "Device lacks FP16 support." << std::endl;
            return -1;
        }

        std::vector<float> hostMeta;
        buildMeta(hostMeta, N, Kblocks);

        std::string shaderName;
        std::string opName;

        std::vector<int32_t> hostWpI32;
        std::vector<uint32_t> hostWpU32;
        if (useInt4) {
            buildWeightsW4Packed(hostWpU32, N, K);
            shaderName = "int4_block_nk_to_coop";
            opName = "int4_block_nk_to_coop";
        } else {
            buildWeightsW8Packed(hostWpI32, N, K);
            shaderName = "int8_block_nk_to_coop";
            opName = "int8_block_nk_to_coop";
        }

        Runtime runtime(ctx);
        runtime.setPrecision(precision);
        runtime.enableTimeProfile(true);

        TensorSpec specWp{"Wp", TensorScalarType::Int32, {useInt4 ? static_cast<uint32_t>(hostWpU32.size())
                                                                : static_cast<uint32_t>(hostWpI32.size())},
                          TensorUsage::Input};
        TensorSpec specMeta{"Meta", TensorScalarType::Float32, {N, Kblocks, 2}, TensorUsage::Input};
        TensorSpec specDst{"Dst", TensorScalarType::Float32, {padK, padN}, TensorUsage::Output};

        Tensor* tWp = runtime.createTensor(specWp);
        Tensor* tMeta = runtime.createTensor(specMeta);
        Tensor* tDst = runtime.createTensor(specDst);

        if (useInt4) {
            runtime.loadInput(*tWp, hostWpU32.data(), hostWpU32.size() * sizeof(uint32_t));
        } else {
            runtime.loadInput(*tWp, hostWpI32.data(), hostWpI32.size() * sizeof(int32_t));
        }
        runtime.loadInput(*tMeta, hostMeta.data(), hostMeta.size() * sizeof(float));

        struct {
            uint32_t K;
            uint32_t N;
            uint32_t padK;
            uint32_t padN;
            uint32_t blockSize;
        } pc{K, N, padK, padN, blockSize};
        std::vector<uint8_t> pcData(sizeof(pc));
        std::memcpy(pcData.data(), &pc, sizeof(pc));

        ComputeOpSpec op{
            opName,
            "shaders/spv",
            shaderName,
            {tWp, tMeta},
            {tDst},
            {padN / COOP_N, padK / COOP_K, 1},
            pcData,
            {localSizeX, 1, 1},
            {{3, COOP_K}, {4, COOP_N}}
        };

        ComputeOp* deqOp = runtime.createOp(op);

        runtime.beginRecord();
        runtime.enqueue(deqOp);
        runtime.endRecord();

        for (int i = 0; i < warmup; ++i) {
            runtime.inference();
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) {
            runtime.inference();
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        double opMs = fetchOpMs(runtime, opName);
        size_t weightBytes = useInt4 ? (hostWpU32.size() * sizeof(uint32_t)) : (hostWpI32.size() * sizeof(int32_t));
        size_t scalarBytes = precision == Precision::FP16 ? sizeof(uint16_t) : sizeof(float);
        size_t metaBytes = hostMeta.size() * scalarBytes;
        size_t outBytes = static_cast<size_t>(padK) * static_cast<size_t>(padN) * scalarBytes;
        double bwGBs = (weightBytes + metaBytes + outBytes) / (opMs * 1e6);

        std::cout << "Avg ms (end2end): " << avgMs << std::endl;
        runtime.showPerf();
        if (opMs > 0.0) {
            std::cout << "BW (W+meta+out): " << bwGBs << " GB/s (" << opMs << " ms)" << std::endl;
        }

        if (!verify) {
            std::cout << "Verify disabled." << std::endl;
            return 0;
        }

        std::vector<float> outCoop(static_cast<size_t>(padK) * static_cast<size_t>(padN), 0.0f);
        runtime.loadOutput(*tDst, outCoop.data(), outCoop.size() * sizeof(float));

        auto getQ8 = [&](uint32_t n, uint32_t k) -> int {
            uint32_t K4 = K / 4u;
            uint32_t k4 = k / 4u;
            uint32_t lane = k & 3u;
            int32_t packed = hostWpI32[static_cast<size_t>(n) * K4 + k4];
            int q = 0;
            if (lane == 0u) q = (packed << 24) >> 24;
            if (lane == 1u) q = (packed << 16) >> 24;
            if (lane == 2u) q = (packed << 8) >> 24;
            if (lane == 3u) q = packed >> 24;
            return q;
        };

        auto getQ4 = [&](uint32_t n, uint32_t k) -> int {
            uint32_t K8 = K / 8u;
            uint32_t k8 = k / 8u;
            uint32_t lane = k & 7u;
            uint32_t packed = hostWpU32[static_cast<size_t>(n) * K8 + k8];
            uint32_t raw = (packed >> (lane * 4u)) & 0xFu;
            return static_cast<int>(raw) - 8;
        };

        double maxAbs = 0.0;
        uint32_t badK = 0, badN = 0;
        float badOut = 0.0f, badRef = 0.0f;
        bool foundBad = false;

        uint32_t tilesK = padK / COOP_K;
        uint32_t tilesN = padN / COOP_N;
        size_t tileScalars = static_cast<size_t>(COOP_K) * static_cast<size_t>(COOP_N);

        for (uint32_t tk = 0; tk < tilesK; ++tk) {
            for (uint32_t tn = 0; tn < tilesN; ++tn) {
                size_t base = (static_cast<size_t>(tk) * tilesN + tn) * tileScalars;
                for (uint32_t kIn = 0; kIn < COOP_K; ++kIn) {
                    uint32_t gk = tk * COOP_K + kIn;
                    if (gk >= K) continue;
                    for (uint32_t nIn = 0; nIn < COOP_N; ++nIn) {
                        uint32_t gn = tn * COOP_N + nIn;
                        if (gn >= N) continue;

                        uint32_t kb = gk / safeBlockSize;
                        size_t metaIdx = (static_cast<size_t>(gn) * Kblocks + kb) * 2u;
                        float scale = hostMeta[metaIdx + 0u];
                        float offset = hostMeta[metaIdx + 1u];
                        int q = useInt4 ? getQ4(gn, gk) : getQ8(gn, gk);
                        float ref = static_cast<float>(q) * scale + offset;
                        if (precision == Precision::FP16) {
                            ref = roundToFp16(ref);
                        }

                        float out = outCoop[base + static_cast<size_t>(kIn) * COOP_N + nIn];
                        double absErr = std::abs(static_cast<double>(out) - static_cast<double>(ref));
                        if (absErr > maxAbs) maxAbs = absErr;
                        if (!foundBad && absErr > 1e-2) {
                            foundBad = true;
                            badK = gk;
                            badN = gn;
                            badOut = out;
                            badRef = ref;
                        }
                    }
                }
            }
        }

        std::cout << "Verify: maxAbs=" << maxAbs << std::endl;
        if (foundBad) {
            std::cout << "First mismatch at (k=" << badK << ", n=" << badN << "): out=" << badOut << " ref=" << badRef
                      << " (tol=1e-2)" << std::endl;
            return -2;
        }

        std::cout << "Verify OK." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
}
