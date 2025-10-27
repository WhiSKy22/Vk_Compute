#pragma once

#include <optional>
#include <vector>

// 在 macOS 上需要包含此头文件以使用 MoltenVK
#define VK_USE_PLATFORM_MACOS_MVK
#include <vulkan/vulkan.h>

class VulkanComputeSetup {
public:
    void init();
    void cleanup();

    // 为后续步骤提供访问Vulkan句柄的Getters
    VkDevice getDevice() const { return device; }
    VkPhysicalDevice getPhysicalDevice() const { return physicalDevice; }
    VkQueue getComputeQueue() const { return computeQueue; }
    uint32_t getComputeQueueFamilyIndex() const { return computeQueueFamilyIndex; }

private:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    uint32_t computeQueueFamilyIndex;

    void createInstance();
    void pickPhysicalDevice();
    std::optional<uint32_t> findComputeQueueFamily(VkPhysicalDevice pDevice);
    void createLogicalDevice();
};