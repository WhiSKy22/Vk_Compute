#pragma once
#include <vulkan/vulkan.h>
#include <optional>
#include <vector>

namespace compute::core {

class DeviceManager {
public:
    DeviceManager() = default;
    ~DeviceManager();

    void Initialize(VkInstance instance);
    void Shutdown();

    VkPhysicalDevice GetPhysicalDevice() const;
    VkDevice GetDevice() const;
    uint32_t GetComputeQueueFamily() const;
    VkQueue GetComputeQueue() const;

private:
    struct QueueFamilyIndices {
        std::optional<uint32_t> computeFamily;
        bool IsComplete() const { return computeFamily.has_value(); }
    };

    QueueFamilyIndices FindQueueFamilies(VkPhysicalDevice device) const;
    bool IsDeviceSuitable(VkPhysicalDevice device) const;
    void PickPhysicalDevice(VkInstance instance);
    void CreateLogicalDevice();

    VkPhysicalDevice physicalDevice_{VK_NULL_HANDLE};
    VkDevice device_{VK_NULL_HANDLE};
    VkQueue computeQueue_{VK_NULL_HANDLE};
    uint32_t computeQueueFamilyIndex_{0};
};

} // namespace compute::core