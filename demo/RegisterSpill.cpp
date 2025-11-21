#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <chrono>
#include <iomanip>
#include <string>

using namespace vkcompute;

// 与生成脚本中的列表保持一致
const std::vector<int> VAR_COUNTS = {16, 32, 48, 64, 80, 96, 128, 160, 192, 256};

int main() {
    try {
        VkContext ctx(true); // 启用验证层以捕获潜在错误
        Runtime runtime(ctx);
        runtime.setPrecision(Precision::FP32);

        // 数据规模：1024 * 1024 个浮点数
        uint32_t elementCount = 1024 * 1024;
        uint32_t localSize = 64;
        uint32_t groupCount = (elementCount + localSize - 1) / localSize;

        // 创建 Tensor
        TensorSpec specIn{"Input", TensorScalarType::Float32, {elementCount}, TensorUsage::Input};
        TensorSpec specOut{"Output", TensorScalarType::Float32, {elementCount}, TensorUsage::Output};

        Tensor* inputTensor = runtime.createTensor(specIn);
        Tensor* outputTensor = runtime.createTensor(specOut);

        // 初始化输入数据
        std::vector<float> inputData(elementCount, 1.0f);
        runtime.loadInput(*inputTensor, inputData.data(), sizeof(float) * elementCount);

        std::cout << "=== Register Pressure Test ===" << std::endl;
        std::cout << "Elements: " << elementCount << std::endl;
        std::cout << "Workgroups: " << groupCount << std::endl;
        std::cout << "-------------------------------------------------------------" << std::endl;
        std::cout << std::setw(10) << "Vars" 
                  << std::setw(15) << "Time(ms)" 
                  << std::setw(15) << "Time/Var(ns)" 
                  << std::setw(15) << "Status" << std::endl;
        std::cout << "-------------------------------------------------------------" << std::endl;

        for (int count : VAR_COUNTS) {
            std::string shaderName = "pressure_" + std::to_string(count);
            
            try {
                ComputeOpSpec opSpec{
                    "pressure_test",
                    "shaders/spv",
                    shaderName,
                    {inputTensor},
                    {outputTensor},
                    {groupCount, 1, 1},
                    {},
                    {localSize, 1, 1}
                };

                ComputeOp* op = runtime.createOp(opSpec);

                runtime.beginRecord();
                runtime.enqueue(op);
                runtime.endRecord();

                // Warmup
                runtime.inference();

                // Benchmark
                int iterations = 20;
                auto start = std::chrono::high_resolution_clock::now();
                for (int i = 0; i < iterations; ++i) {
                    runtime.inference();
                }
                auto end = std::chrono::high_resolution_clock::now();

                double totalMs = std::chrono::duration<double, std::milli>(end - start).count();
                double avgMs = totalMs / iterations;
                
                // 归一化时间：每个变量的平均耗时。
                // 理论上如果全是寄存器操作，时间应该随变量数线性增长，Time/Var 应该是常数。
                // 如果发生溢出，Time/Var 会突然增加。
                double nsPerVar = (avgMs * 1e6) / count; 

                std::cout << std::setw(10) << count 
                          << std::setw(15) << avgMs 
                          << std::setw(15) << nsPerVar 
                          << std::setw(15) << "Done" << std::endl;

            } catch (const std::exception& e) {
                std::cout << std::setw(10) << count 
                          << std::setw(15) << "-" 
                          << std::setw(15) << "-" 
                          << std::setw(15) << "Failed" << std::endl;
                // std::cerr << "  Error: " << e.what() << std::endl;
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}