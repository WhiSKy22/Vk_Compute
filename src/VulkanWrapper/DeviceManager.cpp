#include "compute/VulkanWrapper/DeviceManager.h"

#include <stdexcept>
#include <vector>

namespace compute::core {

DeviceManager::~DeviceManager() {
    Shutdown();
}

void DeviceManager::Initialize(VkInstance instance) {
    if (physicalDevice_ != VK_NULL_HANDLE || device_ != VK_NULL_HANDLE) {
        throw std::runtime_error("DeviceManager already initialized.");
    }

    PickPhysicalDevice(instance);
    CreateLogicalDevice();
}

void DeviceManager::Shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    physicalDevice_ = VK_NULL_HANDLE;
    computeQueue_ = VK_NULL_HANDLE;
    computeQueueFamilyIndex_ = 0;
}

VkPhysicalDevice DeviceManager::GetPhysicalDevice() const {
    return physicalDevice_;
}

VkDevice DeviceManager::GetDevice() const {
    return device_;
}

uint32_t DeviceManager::GetComputeQueueFamily() const {
    return computeQueueFamilyIndex_;
}

VkQueue DeviceManager::GetComputeQueue() const {
    return computeQueue_;
}

// Find and set a physical device
void DeviceManager::PickPhysicalDevice(VkInstance instance) {
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    if (deviceCount == 0) {
        throw std::runtime_error("Failed to find GPUs with Vulkan support.");
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());

    for (const auto& device : devices) {
        if (IsDeviceSuitable(device)) {
            physicalDevice_ = device;
            break;
        }
    }

    if (physicalDevice_ == VK_NULL_HANDLE) {
        throw std::runtime_error("Failed to find a suitable compute device.");
    }
}

bool DeviceManager::IsDeviceSuitable(VkPhysicalDevice device) const {
    QueueFamilyIndices indices = FindQueueFamilies(device);
    return indices.IsComplete();
}

DeviceManager::QueueFamilyIndices DeviceManager::FindQueueFamilies(VkPhysicalDevice device) const {
    QueueFamilyIndices indices;

    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());

    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            indices.computeFamily = i;
            break;
        }
    }

    return indices;
}

// Create device
// Create device queue
void DeviceManager::CreateLogicalDevice() {
    QueueFamilyIndices indices = FindQueueFamilies(physicalDevice_);
    if (!indices.IsComplete()) {
        throw std::runtime_error("Compute queue family not found.");
    }
    computeQueueFamilyIndex_ = indices.computeFamily.value();

    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueCreateInfo{
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        nullptr,
        0,
        computeQueueFamilyIndex_,
        1,
        &queuePriority};

    VkPhysicalDeviceFeatures deviceFeatures{};
    VkDeviceCreateInfo createInfo{
        VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        nullptr,
        0,
        1,
        &queueCreateInfo,
        0,
        nullptr,
        0,
        nullptr,
        &deviceFeatures};

    if (vkCreateDevice(physicalDevice_, &createInfo, nullptr, &device_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create logical device.");
    }

    vkGetDeviceQueue(device_, computeQueueFamilyIndex_, 0, &computeQueue_);
}

} // namespace compute::core