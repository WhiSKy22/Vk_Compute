#include "compute/VulkanWrapper/BufferManager.h"

#include <stdexcept>
#include <cstring>

namespace compute::core {

BufferManager::~BufferManager() {
    Shutdown();
}

void BufferManager::Initialize(VkPhysicalDevice physicalDevice, VkDevice device, uint32_t queueFamilyIndex) {
    if (device_ != VK_NULL_HANDLE) {
        throw std::runtime_error("BufferManager already initialized.");
    }
    physicalDevice_ = physicalDevice;
    device_ = device;
}

void BufferManager::Shutdown() {
    device_ = VK_NULL_HANDLE;
    physicalDevice_ = VK_NULL_HANDLE;
}

// usage：用来存什么数据（uniform、storage等），是否用于传输
// properties：是否对cpu可见
BufferHandle BufferManager::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties) {
    BufferHandle handle{};
    handle.size = size;

    VkBufferCreateInfo bufferInfo{
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        nullptr,
        0,
        size,
        usage,
        VK_SHARING_MODE_EXCLUSIVE, // 使资源只能被一个队列访问，冗余信息
        0,
        nullptr};

    if (vkCreateBuffer(device_, &bufferInfo, nullptr, &handle.buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create buffer.");
    }

    VkMemoryRequirements memRequirements;
    vkGetBufferMemoryRequirements(device_, handle.buffer, &memRequirements);

    // usage和sharing mode会限定这个buffer能使用的内存类型，即memRequirements.memoryTypeBits
    // properties是我们要使用的内存类型
    // properties需要被memRequirements.memoryTypeBits包含
    VkMemoryAllocateInfo allocInfo{
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        nullptr,
        memRequirements.size,
        FindMemoryType(memRequirements.memoryTypeBits, properties)};

    if (vkAllocateMemory(device_, &allocInfo, nullptr, &handle.memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, handle.buffer, nullptr);
        throw std::runtime_error("Failed to allocate buffer memory.");
    }

    if (vkBindBufferMemory(device_, handle.buffer, handle.memory, 0) != VK_SUCCESS) {
        vkFreeMemory(device_, handle.memory, nullptr);
        vkDestroyBuffer(device_, handle.buffer, nullptr);
        throw std::runtime_error("Failed to bind buffer memory.");
    }

    return handle;
}

void BufferManager::DestroyBuffer(BufferHandle& handle) {
    if (handle.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, handle.buffer, nullptr);
        handle.buffer = VK_NULL_HANDLE;
    }
    if (handle.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, handle.memory, nullptr);
        handle.memory = VK_NULL_HANDLE;
    }
    handle.size = 0;
}

void BufferManager::UploadBuffer(const BufferHandle& handle, const void* data, size_t size) {
    if (size > handle.size) {
        throw std::runtime_error("Upload size exceeds buffer capacity.");
    }
    void* mapped = nullptr;
    if (vkMapMemory(device_, handle.memory, 0, size, 0, &mapped) != VK_SUCCESS) {
        throw std::runtime_error("Failed to map buffer memory for upload.");
    }
    std::memcpy(mapped, data, size);
    vkUnmapMemory(device_, handle.memory);
}

void BufferManager::DownloadBuffer(const BufferHandle& handle, void* dst, size_t size) {
    if (size > handle.size) {
        throw std::runtime_error("Download size exceeds buffer capacity.");
    }
    void* mapped = nullptr;
    if (vkMapMemory(device_, handle.memory, 0, size, 0, &mapped) != VK_SUCCESS) {
        throw std::runtime_error("Failed to map buffer memory for download.");
    }
    std::memcpy(dst, mapped, size);
    vkUnmapMemory(device_, handle.memory);
}

uint32_t BufferManager::FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProperties);

    for (uint32_t i = 0; i < memProperties.memoryTypeCount; ++i) {
        if ((typeFilter & (1 << i)) &&
            (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    throw std::runtime_error("Failed to find suitable memory type.");
}

} // namespace compute::core