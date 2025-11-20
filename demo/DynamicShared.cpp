#include "Vk_Compute/VkContext.hpp"
#include "Vk_Compute/Runtime.hpp"
#include <vector>
#include <iostream>
#include <map>

using namespace vkcompute;

void runTest(Runtime& runtime, Tensor* inTensor, Tensor* outTensor, uint32_t sharedMemSize) {
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << "Testing with Shared Memory Size = " << sharedMemSize << std::endl;

    ComputeOpSpec opSpec;
    opSpec.name = "shared_mem_test_" + std::to_string(sharedMemSize);
    opSpec.shaderDir = "shaders/spv";
    opSpec.shaderName = "shared";
    opSpec.inputs = {inTensor};
    opSpec.outputs = {outTensor};
    opSpec.groupCount = {1, 1, 1};
    
    // 修改点 1: 动态设置 localSize 与 sharedMemSize 一致
    // 这样 Shader 中的 gl_LocalInvocationID.x 范围就是 [0, sharedMemSize-1]
    opSpec.localSize = {sharedMemSize, 1, 1};
    
    opSpec.specializationConstants = {
        {3, sharedMemSize}
    };

    ComputeOp* op = runtime.createOp(opSpec);

    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();

    runtime.inference();

    std::vector<float> result(2);
    runtime.loadOutput(*outTensor, result.data(), sizeof(float) * 2);

    float shaderSeenSize = result[0];
    float calculatedSum = result[1];
    
    float expectedSum = (float)(sharedMemSize) * (sharedMemSize - 1) / 2.0f;

    std::cout << "  Shader reported size constant: " << shaderSeenSize << std::endl;
    std::cout << "  Calculated Sum: " << calculatedSum << std::endl;
    std::cout << "  Expected Sum:   " << expectedSum << std::endl;

    if (shaderSeenSize == sharedMemSize && calculatedSum == expectedSum) {
        std::cout << "  [PASSED] Parallel Reduction worked!" << std::endl;
    } else {
        std::cout << "  [FAILED] Results do not match." << std::endl;
    }
}

int main() {
    VkContext ctx(true);
    Runtime runtime(ctx);
    runtime.setPrecision(Precision::FP32);

    TensorSpec specIn{"Dummy", TensorScalarType::Float32, {1}, TensorUsage::Input};
    Tensor* inTensor = runtime.createTensor(specIn);

    TensorSpec specOut{"Result", TensorScalarType::Float32, {2}, TensorUsage::Output};
    Tensor* outTensor = runtime.createTensor(specOut);

    // 修改点 2: 使用 32 (2的幂次) 代替 10，以配合简单的 Shader 规约算法
    runTest(runtime, inTensor, outTensor, 32);

    // 1024 也是 2 的幂次，应该能通过
    runTest(runtime, inTensor, outTensor, 1024);

    return 0;
}