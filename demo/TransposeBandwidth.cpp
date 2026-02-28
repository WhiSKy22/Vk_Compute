#include "Vk_Compute/Runtime.hpp"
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

constexpr uint32_t kDefaultRows = 16384;
constexpr uint32_t kDefaultCols = 16384;
constexpr uint32_t kFallbackRows = 8192;
constexpr uint32_t kFallbackCols = 8192;
constexpr uint32_t kDefaultIterations = 50;
constexpr uint32_t kDefaultWarmup = 5;
constexpr uint32_t kDefaultTile = 64;
constexpr uint32_t kBlockRows = 4;
constexpr uint32_t kVec4PerThread = 4;

struct Options {
    uint32_t rows{kDefaultRows};
    uint32_t cols{kDefaultCols};
    uint32_t iterations{kDefaultIterations};
    uint32_t warmup{kDefaultWarmup};
    uint32_t tile{kDefaultTile};
    bool usedImplicitDefaultSize{true};
};

struct BenchmarkResult {
    double avgTimeMs{0.0};
    double bandwidthGBs{0.0};
};

struct BenchSummary {
    BenchmarkResult copy;
    BenchmarkResult transpose;
    uint32_t rows{0};
    uint32_t cols{0};
    uint64_t matrixElements{0};
    uint64_t paddedElements{0};
};

uint32_t parseU32(const char* arg, const char* name) {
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

Options parseOptions(int argc, char** argv) {
    Options options;
    if (argc == 1) {
        return options;
    }

    if (argc < 3 || argc > 6) {
        throw std::runtime_error(
            "Usage: ./TransposeBandwidth [M N [iters] [warmup] [tile]]");
    }

    options.rows = parseU32(argv[1], "M");
    options.cols = parseU32(argv[2], "N");
    options.usedImplicitDefaultSize = false;

    if (argc >= 4) {
        options.iterations = parseU32(argv[3], "iters");
    }
    if (argc >= 5) {
        options.warmup = parseU32(argv[4], "warmup");
    }
    if (argc >= 6) {
        options.tile = parseU32(argv[5], "tile");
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

BenchmarkResult runBenchmark(Runtime& runtime,
                             ComputeOp* op,
                             const std::string& displayName,
                             uint64_t trafficBytes,
                             uint32_t warmup,
                             uint32_t iterations) {
    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();

    for (uint32_t i = 0; i < warmup; ++i) {
        runtime.inference();
    }

    double totalMs = 0.0;
    for (uint32_t i = 0; i < iterations; ++i) {
        runtime.inference();
        totalMs += fetchLastOpMs(runtime, op->spec().name);
    }

    BenchmarkResult result;
    result.avgTimeMs = totalMs / static_cast<double>(iterations);
    result.bandwidthGBs = toBandwidthGBs(trafficBytes, result.avgTimeMs);

    std::cout << std::left << std::setw(18) << displayName << ": "
              << std::fixed << std::setprecision(2) << result.bandwidthGBs
              << " GB/s (" << result.avgTimeMs << " ms)" << std::endl;

    return result;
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

BenchSummary runTransposeBandwidthCase(const Options& options) {
    const uint64_t matrixElements =
        static_cast<uint64_t>(options.rows) * static_cast<uint64_t>(options.cols);
    if (matrixElements == 0) {
        throw std::runtime_error("Matrix size must be greater than 0.");
    }

    const uint64_t paddedElements = ((matrixElements + 3ull) / 4ull) * 4ull;
    if (paddedElements > UINT32_MAX) {
        throw std::runtime_error("Matrix too large for current Tensor shape representation.");
    }

    const uint64_t matrixBytes = matrixElements * sizeof(float);
    const uint64_t transposeBytes = matrixBytes * 2ull;
    const uint64_t copyBytes = paddedElements * sizeof(float) * 2ull;

    VkContext ctx(false);
    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP32);
    runtime.enableTimeProfile(true);

    std::cout << "GPU: " << ctx.physicalDevice() << std::endl;
    std::cout << "Subgroup Size: " << ctx.getSubgroupSize() << std::endl;
    std::cout << "Matrix: " << options.rows << " x " << options.cols
              << " (" << (matrixBytes / (1024.0 * 1024.0)) << " MB)" << std::endl;
    std::cout << "Warmup: " << options.warmup
              << ", Iterations: " << options.iterations << std::endl;

    if (options.tile != kDefaultTile) {
        std::cout << "Tile " << options.tile
                  << " requested, current shader is fixed to tile 64. Using 64." << std::endl;
    }

    if (paddedElements != matrixElements) {
        std::cout << "Copy baseline uses padded size: " << paddedElements
                  << " elements (for vec4 alignment)." << std::endl;
    }

    TensorSpec srcSpec{
        "Src", TensorScalarType::Float32, {static_cast<uint32_t>(paddedElements)}, TensorUsage::Input};
    TensorSpec dstSpec{
        "Dst", TensorScalarType::Float32, {static_cast<uint32_t>(paddedElements)}, TensorUsage::Output};
    Tensor* src = runtime.createTensor(srcSpec);
    Tensor* dst = runtime.createTensor(dstSpec);

    const uint32_t totalVec4 = static_cast<uint32_t>(paddedElements / 4ull);
    std::vector<uint8_t> copyPC(sizeof(uint32_t));
    std::memcpy(copyPC.data(), &totalVec4, sizeof(uint32_t));

    uint32_t copyLocalSizeX = ctx.getSubgroupSize();
    if (copyLocalSizeX == 0) {
        copyLocalSizeX = 64;
    }
    const uint32_t copyThreads =
        (totalVec4 + kVec4PerThread - 1) / kVec4PerThread;
    const uint32_t copyGroupCountX =
        (copyThreads + copyLocalSizeX - 1) / copyLocalSizeX;

    ComputeOpSpec copySpec{
        "Copy_BW",
        "shaders/spv",
        "bw_copy",
        {src},
        {dst},
        {std::max(copyGroupCountX, 1u), 1, 1},
        copyPC,
        {copyLocalSizeX, 1, 1}
    };
    ComputeOp* copyOp = runtime.createOp(copySpec);

    struct TransposePC {
        uint32_t rows;
        uint32_t cols;
    } transposePC{options.rows, options.cols};
    std::vector<uint8_t> transposePCData(sizeof(TransposePC));
    std::memcpy(transposePCData.data(), &transposePC, sizeof(TransposePC));

    const uint32_t tile = kDefaultTile;
    const uint32_t transposeGroupX = (options.cols + tile - 1) / tile;
    const uint32_t transposeGroupY = (options.rows + tile - 1) / tile;

    ComputeOpSpec transposeSpec{
        "Transpose_BW",
        "shaders/spv",
        "bw_transpose_tiled",
        {src},
        {dst},
        {transposeGroupX, transposeGroupY, 1},
        transposePCData,
        {tile, kBlockRows, 1}
    };
    ComputeOp* transposeOp = runtime.createOp(transposeSpec);

    std::cout << "\nStarting Transpose Bandwidth Benchmark...\n" << std::endl;
    BenchmarkResult copy = runBenchmark(
        runtime, copyOp, "Copy (Read+Write)", copyBytes, options.warmup, options.iterations);
    BenchmarkResult transpose = runBenchmark(
        runtime, transposeOp, "Transpose", transposeBytes, options.warmup, options.iterations);

    BenchSummary summary;
    summary.copy = copy;
    summary.transpose = transpose;
    summary.rows = options.rows;
    summary.cols = options.cols;
    summary.matrixElements = matrixElements;
    summary.paddedElements = paddedElements;
    return summary;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options = parseOptions(argc, argv);
        BenchSummary summary;

        try {
            summary = runTransposeBandwidthCase(options);
        } catch (const std::exception& e) {
            const bool shouldFallback =
                options.usedImplicitDefaultSize &&
                options.rows == kDefaultRows &&
                options.cols == kDefaultCols &&
                isLikelyAllocationFailure(e.what());

            if (!shouldFallback) {
                throw;
            }

            std::cout << "16384x16384 allocation failed (" << e.what() << ")." << std::endl;
            std::cout << "Falling back to 8192x8192." << std::endl;

            options.rows = kFallbackRows;
            options.cols = kFallbackCols;
            summary = runTransposeBandwidthCase(options);
        }

        const double ratio =
            summary.copy.bandwidthGBs > 0.0
                ? (summary.transpose.bandwidthGBs / summary.copy.bandwidthGBs)
                : 0.0;

        std::cout << "\nSummary:" << std::endl;
        std::cout << "  Effective Matrix: " << summary.rows << " x " << summary.cols << std::endl;
        std::cout << "  Copy BW: " << std::fixed << std::setprecision(2)
                  << summary.copy.bandwidthGBs << " GB/s" << std::endl;
        std::cout << "  Transpose BW: " << std::fixed << std::setprecision(2)
                  << summary.transpose.bandwidthGBs << " GB/s" << std::endl;
        std::cout << "  Transpose/Copy Ratio: " << std::fixed << std::setprecision(3)
                  << ratio << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
