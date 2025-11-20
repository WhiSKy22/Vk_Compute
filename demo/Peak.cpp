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

// CoopMat 循环展开次数 (与 Shader 保持一致)
const uint64_t COOP_OPS_PER_ITER = 1;

void runPeakFlopsTest(const VkContext& ctx, Precision precision, bool useVector) {
    Runtime runtime(ctx);
    runtime.setPrecision(precision);

    std::string precisionStr = (precision == Precision::FP32) ? "FP32" : "FP16";
    std::string typeStr = useVector ? (precision == Precision::FP32 ? "vec4" : "f16vec4") : "scalar";
    
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "Running Peak FLOPS Benchmark (" << precisionStr << " - " << typeStr << ")" << std::endl;

    uint32_t localSize = 64;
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
        pushConstants,
        {localSize, 1, 1}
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

    std::cout << "  Threads: " << totalThreads << std::endl;
    std::cout << "  Iterations: " << iterations << std::endl;
    std::cout << "  Avg Time: " << (elapsedSeconds * 1000.0) << " ms" << std::endl;
    std::cout << "  Performance: " << std::fixed << std::setprecision(2) << tflops << " TFLOPS" << std::endl;
}

void runPeakFlopsCoopTest(const VkContext& ctx, Precision precision) {
    Runtime runtime(ctx);
    runtime.setPrecision(precision);

    std::string precisionStr = (precision == Precision::FP32) ? "FP32" : "FP16";
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "Running Peak FLOPS Benchmark (" << precisionStr << " - Cooperative Matrix)" << std::endl;

    // CoopMat 必须使用 subgroup size 作为 local_size_x
    uint32_t subgroupSize = ctx.getSubgroupSize();
    uint32_t localSize = subgroupSize;
    
    // 调整 Group Count 以保证足够的负载
    uint32_t groupCount = 4096;
    uint32_t totalSubgroups = groupCount; 
    uint32_t iterations = 64;

    // CoopMat 形状 (必须与 Shader 一致)
    uint32_t M = 64;
    uint32_t N = 64;
    uint32_t K = (precision == Precision::FP32) ? 8 : 16;

    // 1. 创建输入 Tensor (Workaround for driver crash on constant init)
    uint32_t sizeA = M * K;
    uint32_t sizeB = K * N;
    TensorSpec specA{"A", TensorScalarType::Float32, {sizeA}, TensorUsage::Input};
    TensorSpec specB{"B", TensorScalarType::Float32, {sizeB}, TensorUsage::Input};
    
    Tensor* tensorA = runtime.createTensor(specA);
    Tensor* tensorB = runtime.createTensor(specB);

    // 填充数据为 1.0，避免 0 乘 0 被优化
    std::vector<float> hostA(sizeA, 1.0f);
    std::vector<float> hostB(sizeB, 1.0f);
    runtime.loadInput(*tensorA, hostA.data(), sizeA * sizeof(float));
    runtime.loadInput(*tensorB, hostB.data(), sizeB * sizeof(float));

    // 输出 Buffer
    uint32_t outSize = M * N;
    TensorSpec specOut{"Out", TensorScalarType::Float32, {outSize}, TensorUsage::Output};
    Tensor* outTensor = runtime.createTensor(specOut);

    std::vector<uint8_t> pushConstants(sizeof(uint32_t));
    std::memcpy(pushConstants.data(), &iterations, sizeof(uint32_t));

    ComputeOpSpec opSpec{
        "peak_flops_coop",
        "shaders/spv",
        "peak_flops_coop", 
        {tensorA, tensorB}, // 添加输入
        {outTensor},  
        {groupCount, 1, 1},
        pushConstants,
        {localSize, 1, 1} 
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

    // 计算 FLOPs
    double flopsPerOp = 1.0 * (double)M * (double)N * (double)K;
    double totalFlops = (double)totalSubgroups * (double)iterations * (double)COOP_OPS_PER_ITER * flopsPerOp;
    double tflops = (totalFlops / elapsedSeconds) / 1e12;

    std::cout << "  Subgroups: " << totalSubgroups << " (Size: " << subgroupSize << ")" << std::endl;
    std::cout << "  Shape (MxNxK): " << M << "x" << N << "x" << K << std::endl;
    std::cout << "  Iterations: " << iterations << std::endl;
    std::cout << "  Avg Time: " << (elapsedSeconds * 1000.0) << " ms" << std::endl;
    std::cout << "  Performance: " << std::fixed << std::setprecision(2) << tflops << " TFLOPS" << std::endl;
}

int main() {
    try {
        VkContext ctx(false);
        std::cout << "GPU: " << ctx.physicalDevice() << std::endl;
        std::cout << "Subgroup Size: " << ctx.getSubgroupSize() << std::endl;

        // 1. Scalar FP32
        // runPeakFlopsTest(ctx, Precision::FP32, false);
        // 2. Vector FP32
        // runPeakFlopsTest(ctx, Precision::FP32, true);
        // 3. CoopMat FP32
        runPeakFlopsCoopTest(ctx, Precision::FP32);

        if (ctx.supportsFP16()) {
            // 4. Scalar FP16
            // runPeakFlopsTest(ctx, Precision::FP16, false);
            // 5. Vector FP16
            // runPeakFlopsTest(ctx, Precision::FP16, true);
            // 6. CoopMat FP16
            runPeakFlopsCoopTest(ctx, Precision::FP16);
        } else {
            std::cout << "FP16 not supported on this device." << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}