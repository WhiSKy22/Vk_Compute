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

    // 我按照你的方式修改后，我发现，runPeakFlopsTest这个函数中计算出的flops相对于localSize线性增长，但这完全不合理
    // 而对于runPeakFlopsCoopTest来说，测算出来的性能则是正常的
    // 请你帮助我分析一下原因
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

void runPeakFlopsCoopTest(const VkContext& ctx, Precision precision) {
    Runtime runtime(ctx);
    runtime.setPrecision(precision);

    std::string precisionStr = (precision == Precision::FP32) ? "FP32" : "FP16";
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "Running Peak FLOPS Benchmark (" << precisionStr << " - Cooperative Matrix)" << std::endl;

    // CoopMat 必须使用 subgroup size 作为 local_size_x 的基准
    uint32_t subgroupSize = ctx.getSubgroupSize();
    
    // [修改] 设置每个 Workgroup 包含的 Subgroup 数量 (例如 4)
    uint32_t subgroupsPerWorkgroup = 4;
    uint32_t localSize = subgroupSize * subgroupsPerWorkgroup;
    
    // 调整 Group Count
    // 保持总的 Subgroup 数量足够多以填满 GPU
    uint32_t totalSubgroupsTarget = 4096;
    uint32_t groupCount = totalSubgroupsTarget / subgroupsPerWorkgroup;
    uint32_t totalSubgroups = groupCount * subgroupsPerWorkgroup;
    uint32_t iterations = 1000;

    // CoopMat 形状 (必须与 Shader 一致)
    uint32_t M = 64;
    uint32_t N = 64;
    uint32_t K = (precision == Precision::FP32) ? 8 : 16;

    // 1. 创建输入 Tensor
    uint32_t sizeA = M * K;
    uint32_t sizeB = K * N;
    TensorSpec specA{"A", TensorScalarType::Float32, {sizeA}, TensorUsage::Input};
    TensorSpec specB{"B", TensorScalarType::Float32, {sizeB}, TensorUsage::Input};
    
    Tensor* tensorA = runtime.createTensor(specA);
    Tensor* tensorB = runtime.createTensor(specB);

    // 填充数据
    std::vector<float> hostA(sizeA, 1.0f);
    std::vector<float> hostB(sizeB, 1.0f);
    runtime.loadInput(*tensorA, hostA.data(), sizeA * sizeof(float));
    runtime.loadInput(*tensorB, hostB.data(), sizeB * sizeof(float));

    // [修改] 输出 Buffer 大小调整
    // 为了防止编译器优化掉非 0 号 Subgroup 的计算，让每个 Subgroup 都有地方写数据
    // 大小 = 一个矩阵大小 * 每个 Workgroup 的 Subgroup 数
    // 不同的 Workgroup 会复用这块内存（会发生竞争，但对于 Peak 测试不影响，只要写操作发生即可）
    uint32_t outSize = M * N * subgroupsPerWorkgroup;
    TensorSpec specOut{"Out", TensorScalarType::Float32, {outSize}, TensorUsage::Output};
    Tensor* outTensor = runtime.createTensor(specOut);

    std::vector<uint8_t> pushConstants(sizeof(uint32_t));
    std::memcpy(pushConstants.data(), &iterations, sizeof(uint32_t));

    ComputeOpSpec opSpec{
        "peak_flops_coop",
        "shaders/spv",
        "peak_flops_coop", 
        {tensorA, tensorB}, 
        {outTensor},  
        {groupCount, 1, 1},
        {}, // pushConstants
        {localSize, 1, 1},
        {{3, iterations}} // specializationConstants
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
    double flopsPerOp = 2.0 * (double)M * (double)N * (double)K;
    double totalFlops = (double)totalSubgroups * (double)iterations  * flopsPerOp;
    double tflops = (totalFlops / elapsedSeconds) / 1e12;

    std::cout << "  Subgroups: " << totalSubgroups << " (Size: " << subgroupSize << ")" << std::endl;
    std::cout << "  Workgroup Config: " << localSize << " threads (" << subgroupsPerWorkgroup << " subgroups/WG)" << std::endl;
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
        runPeakFlopsTest(ctx, Precision::FP32, false);
        // 2. Vector FP32
        // runPeakFlopsTest(ctx, Precision::FP32, true);
        // 3. CoopMat FP32
        runPeakFlopsCoopTest(ctx, Precision::FP32);

        if (ctx.supportsFP16()) {
            // 4. Scalar FP16
            runPeakFlopsTest(ctx, Precision::FP16, false);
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