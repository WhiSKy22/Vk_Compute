#pragma once
#include "Tensor.hpp"
#include <vulkan/vulkan.h>
#include <vector>
#include <string>
#include "Util.hpp"
#include <map>

namespace vkcompute {

struct Shape3D {
    uint32_t x;
    uint32_t y;
    uint32_t z;
};

struct ComputeOpSpec {
    std::string name;
    std::string shaderDir;
    std::string shaderName;
    std::vector<Tensor*> inputs;
    std::vector<Tensor*> outputs;
    Shape3D groupCount;
    std::vector<uint8_t> pushConstants;
    Shape3D localSize{0, 0, 0};
    std::map<uint32_t, uint32_t> specializationConstants;
};

class ComputeOp {
public:
    ComputeOp(const VkContext& ctx, const ComputeOpSpec& spec, Precision precision);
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
    Precision precision_{Precision::FP32};
    VkShaderModule shaderModule_{VK_NULL_HANDLE};
    VkDescriptorSetLayout descriptorSetLayout_{VK_NULL_HANDLE};
    VkPipelineLayout pipelineLayout_{VK_NULL_HANDLE};
    VkPipeline pipeline_{VK_NULL_HANDLE};
    VkDescriptorSet descriptorSet_{VK_NULL_HANDLE};
    VkSpecializationInfo createSpecializationInfo();
    std::vector<uint32_t> specializationData_;
    std::vector<VkSpecializationMapEntry> specializationEntries_;
};
} // namespace vkcompute