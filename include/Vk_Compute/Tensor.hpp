#pragma once
#include "VkContext.hpp"
#include <vulkan/vulkan.h>
#include <string>
#include <vector>
#include <variant>

namespace vkcompute {
enum class TensorUsage { Input, Output, Inter, Static };
enum class TensorScalarType { Int32, Float32 };

struct TensorSpec {
    std::string name;
    TensorScalarType dtype;
    std::vector<uint32_t> shape;
    TensorUsage usage;
};

class Tensor {
public:
    // 构造Tensor
    // Set ctx_,spec_
    // 计算size_(该tensor需要占用的字节数)
    // 根据size_,spec_.usage分配buffer(统一对host不可见；如果usage是static，则分配uniform的buffer，其他情况下分配storage类型的buffer;如果Tensor的usage是Input,则其也需要成为transfer的dst；如果Tensor的usage是Output,则其也需要成为transfer的src；)
    Tensor(const VkContext& ctx, TensorSpec spec);
    ~Tensor();
    const TensorSpec& spec() const { return spec_; }
    const VkBuffer buffer() {return buffer_;}
    size_t size() const { return size_; }
    // 从cpu的src拷贝数据到buffer，注意需要创建对host可见的stage tensor
    void upload(const void* src, size_t bytes);
    // 将数据从buffer拷贝到cpu上的dst，注意需要创建对host可见的
    void download(void* dst, size_t bytes) const;
private:
    size_t computeSize(const TensorSpec& spec) const;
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
    size_t size_{0};
    VkBuffer buffer_{VK_NULL_HANDLE};
    VkDeviceMemory memory_{VK_NULL_HANDLE};
};
} // namespace vkcompute