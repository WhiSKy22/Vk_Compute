#pragma once
#include "Tensor.hpp"
#include <vulkan/vulkan.h>
#include <vector>
#include <string>

namespace vkcompute {

struct LocalSize {
    uint32_t x;
    uint32_t y;
    uint32_t z;
};

struct ComputeOpSpec {
    std::string name;
    std::string shaderPath;    // SPIR-V file
    std::vector<Tensor*> inputs;
    std::vector<Tensor*> outputs;
    LocalSize ls;
};


class ComputeOp {
public:
    ComputeOp(const VkContext& ctx, const ComputeOpSpec& spec);
    ~ComputeOp();
    const ComputeOpSpec& spec() const { return spec_; }
    void record(VkCommandBuffer cmd) const;
private:
    void createShaderModule();
    void createPipelineLayout();
    void createPipeline();
    void allocateDescriptorSet();
    void updateDescriptorSet();

    const VkContext& ctx_;
    ComputeOpSpec spec_;
    VkShaderModule shaderModule_{VK_NULL_HANDLE};
    VkDescriptorSetLayout descriptorSetLayout_{VK_NULL_HANDLE};
    VkPipelineLayout pipelineLayout_{VK_NULL_HANDLE};
    VkPipeline pipeline_{VK_NULL_HANDLE};
    VkDescriptorSet descriptorSet_{VK_NULL_HANDLE};
};
} // namespace vkcompute