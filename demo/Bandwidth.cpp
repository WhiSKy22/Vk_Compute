#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <numeric>

using namespace vkcompute;

void runBenchmark(Runtime& runtime, ComputeOp* op, const std::string& displayName, size_t totalBytes, int iterations = 50) {
    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();

    for (int i = 0; i < 5; ++i) {
        runtime.inference();
    }

    // Benchmark
    double totalDurationMs = 0.0;
    std::string opName = op->spec().name;

    for (int i = 0; i < iterations; ++i) {
        runtime.inference();

        auto stats = runtime.getPerfStats();
        
        bool found = false;
        for (const auto& stat : stats) {
            if (stat.name == opName) {
                totalDurationMs += stat.durationMs;
                found = true;
                break;
            }
        }

        if (!found && !stats.empty()) {
            totalDurationMs += stats[0].durationMs;
        }
    }
    
    double avgTimeMs = totalDurationMs / iterations;
    double avgTimeSec = avgTimeMs / 1000.0;
    double bandwidthGBs = (double)totalBytes / (1024.0 * 1024.0 * 1024.0) / avgTimeSec;

    std::cout << std::left << std::setw(20) << displayName 
              << ": " << std::fixed << std::setprecision(2) << bandwidthGBs << " GB/s "
              << "(" << avgTimeMs << " ms)" << std::endl;
}

int main() {
    try {
        VkContext ctx(false);
        std::cout << "GPU: " << ctx.physicalDevice() << std::endl;
        
        uint32_t subgroupSize = ctx.getSubgroupSize();
        if (subgroupSize == 0) subgroupSize = 64; // Fallback
        std::cout << "Subgroup Size: " << subgroupSize << std::endl;

        Runtime runtime(ctx);
        runtime.enableTimeProfile(true);

        // 1. 配置测试参数
        // 使用 256MB 的数据量 (64M floats) 确保击穿 Cache
        const uint32_t NUM_ELEMENTS = 64 * 1024 * 1024; 
        const size_t BUFFER_SIZE = NUM_ELEMENTS * sizeof(float);
        
        std::cout << "Buffer Size: " << (BUFFER_SIZE / (1024 * 1024)) << " MB" << std::endl;

        // 2. 创建 Tensor
        TensorSpec srcSpec{"Src", TensorScalarType::Float32, {NUM_ELEMENTS}, TensorUsage::Input};
        TensorSpec dstSpec{"Dst", TensorScalarType::Float32, {NUM_ELEMENTS}, TensorUsage::Output};
        
        Tensor* tSrc = runtime.createTensor(srcSpec);
        Tensor* tDst = runtime.createTensor(dstSpec);

        // 3. 准备数据 (填充 Src)
        // 虽然 Read Test 不关心具体值，但 Copy Test 需要验证
        // 这里为了速度，我们不进行 CPU 端的填充，因为 Buffer 很大
        // Vulkan 分配的内存通常包含垃圾数据或零，这对带宽测试没影响

        // 4. 计算 Dispatch 参数
        // Shader 中每个线程处理 4 个 vec4 (16 floats)
        const uint32_t FLOATS_PER_THREAD = 16;
        uint32_t totalThreads = NUM_ELEMENTS / FLOATS_PER_THREAD;
        
        // Local Size = Subgroup Size (动态优化)
        uint32_t localSizeX = subgroupSize;
        uint32_t groupCountX = (totalThreads + localSizeX - 1) / localSizeX;

        std::cout << "Dispatch: [" << groupCountX << ", 1, 1], Local: [" << localSizeX << ", 1, 1]" << std::endl;

        // Push Constants: totalVec4
        uint32_t totalVec4 = NUM_ELEMENTS / 4;
        std::vector<uint8_t> pcData(sizeof(uint32_t));
        memcpy(pcData.data(), &totalVec4, sizeof(uint32_t));

        // 5. 创建 Ops
        
        // --- Read Bandwidth Op ---
        ComputeOpSpec readSpec{
            "Read_BW",
            "shaders/spv", // 假设编译后的 spv 在这里
            "bw_read",
            {tSrc}, {tDst}, // tDst 仅作为 dummy 输出
            {groupCountX, 1, 1},
            pcData,
            {localSizeX, 1, 1}
        };
        ComputeOp* opRead = runtime.createOp(readSpec);

        // --- Write Bandwidth Op ---
        ComputeOpSpec writeSpec{
            "Write_BW",
            "shaders/spv",
            "bw_write",
            {}, {tDst}, // 无输入，纯写
            {groupCountX, 1, 1},
            pcData,
            {localSizeX, 1, 1}
        };
        ComputeOp* opWrite = runtime.createOp(writeSpec);

        // --- Copy Bandwidth Op ---
        ComputeOpSpec copySpec{
            "Copy_BW",
            "shaders/spv",
            "bw_copy",
            {tSrc}, {tDst},
            {groupCountX, 1, 1},
            pcData,
            {localSizeX, 1, 1}
        };
        ComputeOp* opCopy = runtime.createOp(copySpec);

        // 6. 运行测试
        std::cout << "\nStarting Bandwidth Benchmark...\n" << std::endl;

        // Read: 传输量 = BUFFER_SIZE
        runBenchmark(runtime, opRead, "Read (DRAM->Reg)", BUFFER_SIZE);

        // Write: 传输量 = BUFFER_SIZE
        runBenchmark(runtime, opWrite, "Write (Reg->DRAM)", BUFFER_SIZE);

        // Copy: 传输量 = 2 * BUFFER_SIZE (读 + 写)
        runBenchmark(runtime, opCopy, "Copy (Read+Write)", BUFFER_SIZE * 2);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}