#include "Vk_Compute/Tensor.hpp"
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace vkcompute {
namespace {
uint32_t findMemoryType(VkPhysicalDevice physicalDevice,
                        uint32_t typeFilter,
                        VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    throw std::runtime_error("No suitable memory type found.");
}

size_t scalarSize(TensorScalarType type) {
    switch (type) {
    case TensorScalarType::Int32:
    case TensorScalarType::Float32:
        return 4;
    default:
        throw std::runtime_error("Unsupported tensor scalar type.");
    }
}
} // namespace

Tensor::Tensor(const VkContext& ctx, TensorSpec spec)
    : ctx_(ctx), spec_(std::move(spec)), size_(computeSize(spec_)) {
    createDeviceBuffer();
}

Tensor::~Tensor() {
    destroyBuffer(buffer_, memory_);
}

size_t Tensor::computeSize(const TensorSpec& spec) const {
    if (spec.shape.empty()) {
        return 0;
    }
    uint64_t elements = std::accumulate(spec.shape.begin(),
                                        spec.shape.end(),
                                        uint64_t{1},
                                        std::multiplies<uint64_t>());
    return static_cast<size_t>(elements * scalarSize(spec.dtype));
}

VkBufferUsageFlags Tensor::resolveUsageFlags() const {
    VkBufferUsageFlags usage = 0;
    if (spec_.usage == TensorUsage::Static) {
        usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    } else {
        usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    }
    if (spec_.usage == TensorUsage::Input) {
        usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    if (spec_.usage == TensorUsage::Output) {
        usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    }

    return usage;
}

// set buffer_
// set memory_
// bind buffer and memory
void Tensor::createDeviceBuffer() {
    VkBufferUsageFlags usage = resolveUsageFlags();
    createBuffer(size_,
                 usage,
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                 buffer_,
                 memory_);
}

void Tensor::upload(const void* src, size_t bytes) {
    if (bytes > size_) {
        throw std::runtime_error("Upload size exceeds tensor capacity.");
    }
    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    createBuffer(bytes,
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                 stagingBuffer,
                 stagingMemory);

    void* mapped = nullptr;
    vkMapMemory(ctx_.device(), stagingMemory, 0, bytes, 0, &mapped);
    std::memcpy(mapped, src, bytes);
    vkUnmapMemory(ctx_.device(), stagingMemory);

    copyBuffer(stagingBuffer, buffer_, bytes);
    destroyBuffer(stagingBuffer, stagingMemory);
}

void Tensor::download(void* dst, size_t bytes) const {
    if (bytes > size_) {
        throw std::runtime_error("Download size exceeds tensor capacity.");
    }
    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    createBuffer(bytes,
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                 stagingBuffer,
                 stagingMemory);

    copyBuffer(buffer_, stagingBuffer, bytes);

    void* mapped = nullptr;
    vkMapMemory(ctx_.device(), stagingMemory, 0, bytes, 0, &mapped);
    std::memcpy(dst, mapped, bytes);
    vkUnmapMemory(ctx_.device(), stagingMemory);

    destroyBuffer(stagingBuffer, stagingMemory);
}

void Tensor::createBuffer(VkDeviceSize size,
                          VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags properties,
                          VkBuffer& buffer,
                          VkDeviceMemory& memory) const {
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx_.device(), &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create buffer.");
    }

    VkMemoryRequirements memReq{};
    vkGetBufferMemoryRequirements(ctx_.device(), buffer, &memReq);

    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = findMemoryType(ctx_.physicalDevice(),
                                               memReq.memoryTypeBits,
                                               properties);
    if (vkAllocateMemory(ctx_.device(), &allocInfo, nullptr, &memory) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate buffer memory.");
    }
    vkBindBufferMemory(ctx_.device(), buffer, memory, 0);
}

void Tensor::destroyBuffer(VkBuffer buffer, VkDeviceMemory memory) const {
    if (buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(ctx_.device(), buffer, nullptr);
    }
    if (memory != VK_NULL_HANDLE) {
        vkFreeMemory(ctx_.device(), memory, nullptr);
    }
}

VkCommandBuffer Tensor::beginSingleTimeCommands() const {
    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = ctx_.commandPool();
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd{};
    if (vkAllocateCommandBuffers(ctx_.device(), &allocInfo, &cmd) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate command buffer.");
    }

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);
    return cmd;
}

void Tensor::endSingleTimeCommands(VkCommandBuffer cmd) const {
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;

    vkQueueSubmit(ctx_.computeQueue(), 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx_.computeQueue());

    vkFreeCommandBuffers(ctx_.device(), ctx_.commandPool(), 1, &cmd);
}

void Tensor::copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize bytes) const {
    VkCommandBuffer cmd = beginSingleTimeCommands();

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = bytes;
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);

    endSingleTimeCommands(cmd);
}
} // namespace vkcompute