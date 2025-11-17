#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>

using namespace vkcompute;

int main() {
    VkContext ctx(true);
    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP32);

    uint32_t arrayLen = 128;
    uint32_t localSize = 64; // 动态设定 local_size

    TensorSpec specA{"A", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specB{"B", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specC{"C", TensorScalarType::Float32, {arrayLen}, TensorUsage::Output};

    Tensor* A = runtime.createTensor(specA);
    Tensor* B = runtime.createTensor(specB);
    Tensor* C = runtime.createTensor(specC);

    // 设置动态 local_size
    ComputeOpSpec addSpec{
        "add",
        "shaders/spv",
        "add",
        {A, B},
        {C},
        {arrayLen / localSize, 1, 1},  // groupCount 需要根据 local_size 调整
        {},                              // pushConstants
        {localSize, 1, 1}               // 新增：动态 localSize
    };

    ComputeOp* add = runtime.createOp(addSpec);

    runtime.beginRecord();
    runtime.enqueue(add);
    runtime.endRecord();

    std::vector<float> dataA(arrayLen, 1.f);
    std::vector<float> dataB(arrayLen, 2.f);
    runtime.loadInput(*A, dataA.data(), sizeof(float) * arrayLen);
    runtime.loadInput(*B, dataB.data(), sizeof(float) * arrayLen);

    runtime.inference();

    std::vector<float> out(arrayLen);
    runtime.loadOutput(*C, out.data(), sizeof(float) * arrayLen);
    
    std::cout << "Result: ";
    for (size_t i = 0; i < std::min(size_t(10), out.size()); ++i) {
        std::cout << out[i] << " ";
    }
    std::cout << "...\n";
    
    return 0;
}