#pragma once
#include <vulkan/vulkan.h>
#include <cstddef>

namespace compute::core {

struct BufferHandle {
    VkBuffer buffer{VK_NULL_HANDLE};
    VkDeviceMemory memory{VK_NULL_HANDLE};
    VkDeviceSize size{0};
};

class BufferManager {
public:
    BufferManager() = default;
    ~BufferManager();

    void Initialize(VkPhysicalDevice physicalDevice, VkDevice device, uint32_t queueFamilyIndex);
    void Shutdown();

    BufferHandle CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties);
    void DestroyBuffer(BufferHandle& handle);

    void UploadBuffer(const BufferHandle& handle, const void* data, size_t size);
    void DownloadBuffer(const BufferHandle& handle, void* dst, size_t size);

private:
    uint32_t FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const;

    VkPhysicalDevice physicalDevice_{VK_NULL_HANDLE};
    VkDevice device_{VK_NULL_HANDLE};
};

} // namespace compute::core