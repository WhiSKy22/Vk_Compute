#pragma once
#include <vulkan/vulkan.h>
#include <vector>
#include <string>

namespace compute::core {

// Hold and manage <instance_> and <debugMessenger_>.
class InstanceManager {
public:
    InstanceManager();
    ~InstanceManager();

    VkInstance GetInstance() const;
    VkDebugUtilsMessengerEXT GetDebugMessenger() const;

    void Initialize(bool enableValidationLayers);
    void Shutdown();

private:
    void CreateInstance();
    void SetupDebugMessenger();
    void DestroyDebugMessenger();
    bool CheckValidationLayerSupport() const;

    VkInstance instance_{VK_NULL_HANDLE};
    VkDebugUtilsMessengerEXT debugMessenger_{VK_NULL_HANDLE};
    bool validationEnabled_{false};
    std::vector<const char*> enabledLayers_;
    std::vector<const char*> requiredExtensions_;
};

} // namespace compute::core