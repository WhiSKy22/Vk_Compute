#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Tensor.hpp"
#include "Vk_Compute/ComputeOp.hpp"
#include "Vk_Compute/Executor.hpp"
#include <vector>
#include <iostream>

using namespace vkcompute;

int main() {
    VkContext ctx(true);

    uint32_t arrayLen = 64;

    TensorSpec specA{"A", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specB{"B", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specC{"C", TensorScalarType::Float32, {arrayLen}, TensorUsage::Input};
    TensorSpec specD{"D", TensorScalarType::Float32, {arrayLen}, TensorUsage::Inter};
    TensorSpec specE{"E", TensorScalarType::Float32, {arrayLen}, TensorUsage::Output};

    Tensor A(ctx, specA);
    Tensor B(ctx, specB);
    Tensor C(ctx, specC);
    Tensor D(ctx, specD);
    Tensor E(ctx, specE);

    std::vector<float> dataA(arrayLen, 1);
    std::vector<float> dataB(arrayLen, 2);
    std::vector<float> dataC(arrayLen, 3);
    A.upload(dataA.data(), sizeof(float)*arrayLen);
    B.upload(dataB.data(), sizeof(float)*arrayLen);
    C.upload(dataC.data(), sizeof(float)*arrayLen);

    ComputeOpSpec addSpec{
        "add",
        "shaders/spv/add.spv",
        {&A, &B},
        {&D},
        {1, 1, 1}
    };
    ComputeOpSpec mulSpec{
        "mul",
        "shaders/spv/mul.spv",
        {&C, &D},
        {&E},
        {1, 1, 1}
    };

    ComputeOp add(ctx, addSpec);
    ComputeOp mul(ctx, mulSpec);

    Executor executor(ctx);
    executor.enqueue(&add);
    executor.enqueue(&mul);
    executor.submit();

    std::vector<float> out(arrayLen);
    E.download(out.data(), sizeof(float)*arrayLen);
    for (auto v : out) std::cout << v << " ";
    std::cout << "\n";
    return 0;
}