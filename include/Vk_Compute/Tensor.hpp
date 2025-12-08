#pragma once
#include "VkContext.hpp"
#include <vulkan/vulkan.h>
#include <string>
#include <vector>
#include <variant>
#include "Util.hpp"

namespace vkcompute {
enum class TensorUsage { Input, Output, Inter, Static };
enum class TensorScalarType { Int8, Int32, Float32 };

struct TensorSpec {
    std::string name;
    TensorScalarType dtype;
    std::vector<uint32_t> shape;
    TensorUsage usage;
};

class Tensor {
public:
    Tensor(const VkContext& ctx, TensorSpec spec, Precision precision = Precision::FP32);
    ~Tensor();
    const TensorSpec& spec() const { return spec_; }
    const VkBuffer buffer() { return buffer_; }
    size_t size() const { return size_; }
    size_t elementCount() const { return elementCount_; }
    Precision precision() const { return precision_; }
    void upload(const void* src, size_t bytes);
    void download(void* dst, size_t bytes) const;
private:
    size_t computeElementCount(const TensorSpec& spec) const;
    size_t hostScalarSize() const;
    size_t storageScalarSize() const;
    VkBufferUsageFlags resolveUsageFlags() const;
    void createDeviceBuffer();
    void createBuffer(VkDeviceSize size,
                      VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags properties,
                      VkBuffer& buffer,
                      VkDeviceMemory& memory) const;
    void destroyBuffer(VkBuffer buffer, VkDeviceMemory memory) const;
    VkCommandBuffer beginSingleTimeCommands() const;
    void endSingleTimeCommands(VkCommandBuffer cmd) const;
    void copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize bytes) const;

    const VkContext& ctx_;
    TensorSpec spec_;
    Precision precision_{Precision::FP32};
    size_t elementCount_{0};
    size_t size_{0};
    VkBuffer buffer_{VK_NULL_HANDLE};
    VkDeviceMemory memory_{VK_NULL_HANDLE};
};
} // namespace vkcompute