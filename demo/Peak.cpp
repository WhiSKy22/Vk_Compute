#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <chrono>
#include <iomanip>
#include <cstring>

using namespace vkcompute;

const uint64_t FMAS_PER_ITER = 64;
const uint64_t FLOPS_PER_FMA = 2;

void runPeakFlopsTest(const VkContext& ctx, Precision precision, bool useVector) {
    Runtime runtime(ctx);
    runtime.setPrecision(precision);

    std::string precisionStr = (precision == Precision::FP32) ? "FP32" : "FP16";
    std::string typeStr = useVector ? (precision == Precision::FP32 ? "vec4" : "f16vec4") : "scalar";
    
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "Running Peak FLOPS Benchmark (" << precisionStr << " - " << typeStr << ")" << std::endl;

    uint32_t localSize = 128;
    uint32_t groupCount = 4096;
    uint32_t totalThreads = groupCount * localSize;
    uint32_t iterations = 50000;

    TensorSpec specOut{"Out", TensorScalarType::Float32, {localSize}, TensorUsage::Output};
    Tensor* outTensor = runtime.createTensor(specOut);

    std::vector<uint8_t> pushConstants(sizeof(uint32_t));
    std::memcpy(pushConstants.data(), &iterations, sizeof(uint32_t));

    std::string shaderBase = useVector ? "peak_flops_vec4" : "peak_flops";

    ComputeOpSpec opSpec{
        "peak_flops",
        "shaders/spv",
        shaderBase,
        {},           
        {outTensor},  
        {groupCount, 1, 1},
        {},
        {localSize, 1, 1},
        {{3, iterations}}
    };

    ComputeOp* op = runtime.createOp(opSpec);

    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();

    std::cout << "  Warming up..." << std::endl;
    runtime.inference();

    std::cout << "  Benchmarking..." << std::endl;
    int benchLoops = 10;
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < benchLoops; ++i) {
        runtime.inference();
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsedSeconds = std::chrono::duration<double>(end - start).count() / benchLoops;

    double vectorFactor = useVector ? 4.0 : 1.0;
    double totalFlops = (double)totalThreads * (double)iterations * (double)FMAS_PER_ITER * (double)FLOPS_PER_FMA * vectorFactor;
    double tflops = (totalFlops / elapsedSeconds) / 1e12;

    std::cout << "Avg Time: " << (elapsedSeconds * 1000.0) << " ms" << std::endl;
    std::cout << "Performance: " << std::fixed << std::setprecision(2) << tflops << " TFLOPS" << std::endl;
}

int main() {
    try {
        VkContext ctx(false);
        std::cout << "GPU: " << ctx.physicalDevice() << std::endl;
        std::cout << "Subgroup Size: " << ctx.getSubgroupSize() << std::endl;

        // 1. Scalar FP32
        runPeakFlopsTest(ctx, Precision::FP32, false);
        // 2. Vector FP32
        // runPeakFlopsTest(ctx, Precision::FP32, true);

        if (ctx.supportsFP16()) {
            // 3. Scalar FP16
            runPeakFlopsTest(ctx, Precision::FP16, false);
            // 4. Vector FP16
            // runPeakFlopsTest(ctx, Precision::FP16, true);
        } else {
            std::cout << "FP16 not supported on this device." << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
