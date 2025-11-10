#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>

using namespace vkcompute;

int main() {
    VkContext ctx(true);

    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP16); // switch to Precision::FP16 to enable fp16 path

    uint32_t arrayLen = 64;

    TensorSpec specA{"A", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specB{"B", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specC{"C", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specD{"D", TensorScalarType::Float32, {arrayLen}, TensorUsage::Inter};
    TensorSpec specE{"E", TensorScalarType::Float32, {arrayLen}, TensorUsage::Output};

    Tensor* A = runtime.createTensor(specA);
    Tensor* B = runtime.createTensor(specB);
    Tensor* C = runtime.createTensor(specC);
    Tensor* D = runtime.createTensor(specD);
    Tensor* E = runtime.createTensor(specE);

    ComputeOpSpec addSpec{
        "add",
        "shaders/spv",
        "add",
        {A, B},
        {D},
        {1, 1, 1}
    };
    ComputeOpSpec mulSpec{
        "mul",
        "shaders/spv",
        "mul",
        {C, D},
        {E},
        {1, 1, 1}
    };

    ComputeOp* add = runtime.createOp(addSpec);
    ComputeOp* mul = runtime.createOp(mulSpec);

    runtime.beginRecord();
    runtime.enqueue(add);
    runtime.enqueue(mul);
    runtime.endRecord();

    // TODO: 写一个能体现循环推理的例子
    std::vector<float> dataA(arrayLen, 1.f);
    std::vector<float> dataB(arrayLen, 2.f);
    std::vector<float> dataC(arrayLen, 3.f);
    runtime.loadInput(*A, dataA.data(), sizeof(float) * arrayLen);
    runtime.loadInput(*B, dataB.data(), sizeof(float) * arrayLen);
    runtime.loadInput(*C, dataC.data(), sizeof(float) * arrayLen);

    runtime.inference();

    std::vector<float> out(arrayLen);
    runtime.loadOutput(*E, out.data(), sizeof(float) * arrayLen);
    for (auto v : out) std::cout << v << " ";
    std::cout << "\n";
    return 0;
}