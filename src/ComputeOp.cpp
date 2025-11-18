#include "Vk_Compute/ComputeOp.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace vkcompute;

namespace {

std::vector<char> loadFile(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file) throw std::runtime_error("Shader not found: " + path);
    size_t size = static_cast<size_t>(file.tellg());
    std::vector<char> buffer(size);
    file.seekg(0);
    file.read(buffer.data(), size);
    return buffer;
}

VkDescriptorType tensorDescriptorType(const Tensor& tensor) {
    return tensor.spec().usage == TensorUsage::Static
        ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
        : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}

std::string resolveShaderPath(const ComputeOpSpec& spec, Precision precision) {
    std::string suffix = precision == Precision::FP16 ? "_fp16.spv" : "_fp32.spv";
    return spec.shaderDir + "/" + spec.shaderName + suffix;
}

}

ComputeOp::ComputeOp(const VkContext& ctx, const ComputeOpSpec& spec, Precision precision)
    : ctx_(ctx), spec_(spec), precision_(precision) {
    createShaderModule();
    createPipelineLayout();
    createPipeline();
    allocateDescriptorSet();
    updateDescriptorSet();
}

ComputeOp::~ComputeOp() {
    if (pipeline_) vkDestroyPipeline(ctx_.device(), pipeline_, nullptr);
    if (pipelineLayout_) vkDestroyPipelineLayout(ctx_.device(), pipelineLayout_, nullptr);
    if (descriptorSetLayout_) vkDestroyDescriptorSetLayout(ctx_.device(), descriptorSetLayout_, nullptr);
    if (shaderModule_) vkDestroyShaderModule(ctx_.device(), shaderModule_, nullptr);
}

void ComputeOp::createShaderModule() {
    auto code = loadFile(resolveShaderPath(spec_, precision_));
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    if (vkCreateShaderModule(ctx_.device(), &info, nullptr, &shaderModule_) != VK_SUCCESS) {
        throw std::runtime_error("Failed shader module");
    }
}

void ComputeOp::createPipelineLayout() {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    uint32_t bindingIndex = 0;
    for (size_t i = 0; i < spec_.inputs.size(); ++i) {
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = bindingIndex++;
        binding.descriptorCount = 1;
        binding.descriptorType = tensorDescriptorType(*(spec_.inputs[i]));
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings.push_back(binding);
    }
    for (size_t i = 0; i < spec_.outputs.size(); ++i) {
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = bindingIndex++;
        binding.descriptorCount = 1;
        binding.descriptorType = tensorDescriptorType(*(spec_.outputs[i]));
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings.push_back(binding);
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(ctx_.device(), &layoutInfo, nullptr, &descriptorSetLayout_) != VK_SUCCESS) {
        throw std::runtime_error("Failed descriptor layout");
    }
    
    VkPushConstantRange pushConstantRange{};
    VkPipelineLayoutCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineInfo.setLayoutCount = 1;
    pipelineInfo.pSetLayouts = &descriptorSetLayout_;
    
    if (!spec_.pushConstants.empty()) {
        pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushConstantRange.offset = 0;
        pushConstantRange.size = static_cast<uint32_t>(spec_.pushConstants.size());
        pipelineInfo.pushConstantRangeCount = 1;
        pipelineInfo.pPushConstantRanges = &pushConstantRange;
    }
    
    if (vkCreatePipelineLayout(ctx_.device(), &pipelineInfo, nullptr, &pipelineLayout_) != VK_SUCCESS) {
        throw std::runtime_error("Failed pipeline layout");
    }
}

VkSpecializationInfo ComputeOp::createSpecializationInfo() {
    VkSpecializationInfo specInfo{};
    
    // 检查是否需要设置 local_size
    if (spec_.localSize.x == 0 && spec_.localSize.y == 0 && spec_.localSize.z == 0) {
        return specInfo; // 返回空的 specialization info，使用 shader 默认值
    }
    
    // 准备 specialization 数据
    // 约定：constant_id 0 = local_size_x, 1 = local_size_y, 2 = local_size_z
    specializationData_.clear();
    specializationEntries_.clear();
    
    if (spec_.localSize.x > 0) {
        specializationData_.push_back(spec_.localSize.x);
        specializationEntries_.push_back({
            0,  // constantID
            static_cast<uint32_t>((specializationData_.size() - 1) * sizeof(uint32_t)),  // offset
            sizeof(uint32_t)  // size
        });
    }
    
    if (spec_.localSize.y > 0) {
        specializationData_.push_back(spec_.localSize.y);
        specializationEntries_.push_back({
            1,
            static_cast<uint32_t>((specializationData_.size() - 1) * sizeof(uint32_t)),
            sizeof(uint32_t)
        });
    }
    
    if (spec_.localSize.z > 0) {
        specializationData_.push_back(spec_.localSize.z);
        specializationEntries_.push_back({
            2,
            static_cast<uint32_t>((specializationData_.size() - 1) * sizeof(uint32_t)),
            sizeof(uint32_t)
        });
    }
    
    specInfo.mapEntryCount = static_cast<uint32_t>(specializationEntries_.size());
    specInfo.pMapEntries = specializationEntries_.data();
    specInfo.dataSize = specializationData_.size() * sizeof(uint32_t);
    specInfo.pData = specializationData_.data();
    
    return specInfo;
}

void ComputeOp::createPipeline() {
    VkSpecializationInfo specInfo = createSpecializationInfo();
    
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = shaderModule_;
    stage.pName = "main";
    
    // 如果有 specialization data，则设置
    if (specInfo.mapEntryCount > 0) {
        stage.pSpecializationInfo = &specInfo;
    }

    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = stage;
    info.layout = pipelineLayout_;
    VkResult result = vkCreateComputePipelines(ctx_.device(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline_);
    if (result != VK_SUCCESS) {
        std::cerr << "vkCreateComputePipelines failed with error: " << result << std::endl;
        throw std::runtime_error("Failed compute pipeline");
    }
}

void ComputeOp::allocateDescriptorSet() {
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = ctx_.descriptorPool();
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &descriptorSetLayout_;
    if (vkAllocateDescriptorSets(ctx_.device(), &alloc, &descriptorSet_) != VK_SUCCESS) {
        throw std::runtime_error("Failed descriptor set");
    }
}

void ComputeOp::updateDescriptorSet() {
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bufferInfos;
    bufferInfos.reserve(spec_.inputs.size() + spec_.outputs.size());
    writes.reserve(spec_.inputs.size() + spec_.outputs.size());
    uint32_t binding = 0;

    auto addBuffer = [&](Tensor* tensor) {
        bufferInfos.push_back(VkDescriptorBufferInfo{tensor->buffer(), 0, tensor->size()});
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = descriptorSet_;
        write.dstBinding = binding++;
        write.descriptorCount = 1;
        write.descriptorType = tensorDescriptorType(*tensor);
        write.pBufferInfo = &bufferInfos.back();
        writes.push_back(write);
    };

    for (auto* tensor : spec_.inputs) addBuffer(tensor);
    for (auto* tensor : spec_.outputs) addBuffer(tensor);

    vkUpdateDescriptorSets(ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void ComputeOp::record(VkCommandBuffer cmd) const {
    auto groupCount = spec_.groupCount;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &descriptorSet_, 0, nullptr);
    
    if (!spec_.pushConstants.empty()) {
        vkCmdPushConstants(cmd, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 
                          0, static_cast<uint32_t>(spec_.pushConstants.size()), 
                          spec_.pushConstants.data());
    }
    
    vkCmdDispatch(cmd, groupCount.x, groupCount.y, groupCount.z);
}