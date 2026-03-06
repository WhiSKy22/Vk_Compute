#pragma once
#include <vulkan/vulkan.h>
#include <vector>
#include <string>
#include "Util.hpp"

namespace vkcompute {

struct QueueFamilyIndex {
    uint32_t computeFamily = UINT32_MAX;
    bool isComplete() const { return computeFamily != UINT32_MAX; }
};

class VkContext {
public:
    VkContext(bool enableValidation = false);
    ~VkContext();
    VkDevice device() const { return device_; }
    VkPhysicalDevice physicalDevice() const { return physicalDevice_; }
    VkQueue computeQueue() const { return computeQueue_; }
    VkCommandPool commandPool() const { return commandPool_; }
    VkDescriptorPool descriptorPool() const { return descriptorPool_; }
    bool supportsFP16() const { return supportsFP16_; }
    bool supportsInt8() const { return supportsInt8_; }
    bool supportsCoopMat() const { return supportsCoopMat_; }
    uint32_t getSubgroupSize() const;
    float getTimestampPeriod() const { return timestampPeriod_; }

// Instance related
private:
    void createInstance();
    void setupDebugMessenger();
    void destroyDebugMessenger();
    bool checkValidationLayerSupport() const;
    VkInstance instance_{VK_NULL_HANDLE};
    VkDebugUtilsMessengerEXT debugMessenger_{VK_NULL_HANDLE};
    bool validationEnabled_{false};
    std::vector<const char*> enabledLayers_;
    std::vector<const char*> requiredExtensions_;

// Device related
private:
    void findQueueFamily(VkPhysicalDevice dev);
    void pickPhysicalDevice();
    void createDevice();
    void checkFP16Support(VkPhysicalDevice device);
    void checkInt8Support(VkPhysicalDevice device);
    void checkCoopMatSupport(VkPhysicalDevice device);
    void checkSubgroupExtendedTypesSupport(VkPhysicalDevice device);
    VkPhysicalDevice physicalDevice_{VK_NULL_HANDLE};
    VkDevice device_{VK_NULL_HANDLE};
    QueueFamilyIndex queueFamilyIndex_{};
    VkQueue computeQueue_{VK_NULL_HANDLE};
    float timestampPeriod_{1.0f};

// FP16 & Features
private:
    bool supportsFP16_{false};
    bool fp16ViaKHR_{false};
    bool supportsInt8_{false};
    bool int8ViaKHR_{false};
    bool supportsSubgroupExtendedTypes_{false};
    // Store feature structs as members to ensure lifetime during device creation
    VkPhysicalDeviceVulkan11Features enabledVulkan11Features_{};
    VkPhysicalDeviceVulkan12Features enabledVulkan12Features_{};
    // KHR fallback features
    VkPhysicalDeviceShaderFloat16Int8Features enabledShaderFloat16Int8Features_{};
    VkPhysicalDevice16BitStorageFeatures enabled16BitStorageFeatures_{};
    VkPhysicalDevice8BitStorageFeatures enabled8BitStorageFeatures_{};

// CoopMat
private:
    bool supportsCoopMat_{false};
    std::vector<std::vector<uint32_t>> fp32CoopMatShape_;
    std::vector<std::vector<uint32_t>> fp16CoopMatShape_;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enabledCoopMatFeatures_{};

// Subgroup
private:
    bool subgroupPropsQueried_{false};
    void querySubgroupProperties(VkPhysicalDevice device);
    VkPhysicalDeviceSubgroupProperties subgroupProperties_{};

// Command pool
private:
    void createCommandPool();
    VkCommandPool commandPool_{VK_NULL_HANDLE};

// Descriptor pool
private:
    void createDescriptorPool();
    VkDescriptorPool descriptorPool_{VK_NULL_HANDLE};
};
} // namespace vkcompute
