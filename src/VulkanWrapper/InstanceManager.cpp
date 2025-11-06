#include "compute/VulkanWrapper/InstanceManager.h"
#include <stdexcept>
#include <cstring>

namespace compute::core {

namespace {
VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void* userData) {
    (void)severity;
    (void)type;
    (void)userData;
    // TODO: route to logging system
    return VK_FALSE;
}
} // namespace

InstanceManager::InstanceManager() = default;

InstanceManager::~InstanceManager() {
    Shutdown();
}

VkInstance InstanceManager::GetInstance() const {
    return instance_;
}

VkDebugUtilsMessengerEXT InstanceManager::GetDebugMessenger() const {
    return debugMessenger_;
}

void InstanceManager::Initialize(bool enableValidationLayers) {
    validationEnabled_ = enableValidationLayers && CheckValidationLayerSupport();
    CreateInstance();
    if (validationEnabled_) {
        SetupDebugMessenger();
    }
}

void InstanceManager::Shutdown() {
    if (validationEnabled_) {
        DestroyDebugMessenger();
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

void InstanceManager::CreateInstance() {
    enabledLayers_.clear();
    requiredExtensions_.clear();

    uint32_t globalExtCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &globalExtCount, nullptr);
    // Get all extensions.
    std::vector<VkExtensionProperties> globalExtensions(globalExtCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &globalExtCount, globalExtensions.data());

    auto hasGlobalExt = [&](const char* name) {
        return std::any_of(globalExtensions.begin(), globalExtensions.end(),
                           [&](const VkExtensionProperties& ext) {
                               return std::strcmp(ext.extensionName, name) == 0;
                           });
    };

    // check and add extension VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
    bool portabilityEnabled = false;
    if (hasGlobalExt(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        requiredExtensions_.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        portabilityEnabled = true;
    }

    // check and add extension VK_EXT_DEBUG_UTILS_EXTENSION_NAME
    bool debugUtilsEnabled = false;
    if (hasGlobalExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        requiredExtensions_.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        debugUtilsEnabled = true;
    }

    // check and add extension VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME
    // check and add layer VK_LAYER_KHRONOS_validation
    bool validationFeaturesAvailable = false;
    if (validationEnabled_) {
        requiredExtensions_.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        enabledLayers_.push_back("VK_LAYER_KHRONOS_validation");
    }

    VkApplicationInfo appInfo{
        VK_STRUCTURE_TYPE_APPLICATION_INFO,
        nullptr,
        "VK_Compute",
        VK_MAKE_VERSION(1, 0, 0),
        "No Engine",
        VK_MAKE_VERSION(1, 0, 0),
        VK_API_VERSION_1_2};

    VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    createInfo.pApplicationInfo = &appInfo;
    if (portabilityEnabled) {
        createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    createInfo.enabledExtensionCount = static_cast<uint32_t>(requiredExtensions_.size());
    createInfo.ppEnabledExtensionNames = requiredExtensions_.empty() ? nullptr : requiredExtensions_.data();
    createInfo.enabledLayerCount = static_cast<uint32_t>(enabledLayers_.size());
    createInfo.ppEnabledLayerNames = enabledLayers_.empty() ? nullptr : enabledLayers_.data();

    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        nullptr,
        0,
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        DebugCallback,
        nullptr};

    VkValidationFeaturesEXT validationFeatures{};
    std::array<VkValidationFeatureEnableEXT, 1> enabledValidationFeatures{
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};

    // check and add debugger and validationFeatures
    if (validationEnabled_ && validationFeaturesAvailable) {
        validationFeatures = {
            VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
            &debugCreateInfo,
            static_cast<uint32_t>(enabledValidationFeatures.size()),
            enabledValidationFeatures.data(),
            0,
            nullptr};
        createInfo.pNext = &validationFeatures;
    } else if (debugUtilsEnabled) {
        createInfo.pNext = &debugCreateInfo;
    }

    if (vkCreateInstance(&createInfo, nullptr, &instance_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create Vulkan instance.");
    }
}

bool InstanceManager::CheckValidationLayerSupport() const {
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

    const std::vector<const char*> layers = {"VK_LAYER_KHRONOS_validation"};
    for (const char* layerName : layers) {
        bool layerFound = false;
        for (const auto& layerProperties : availableLayers) {
            if (std::strcmp(layerName, layerProperties.layerName) == 0) {
                layerFound = true;
                break;
            }
        }
        if (!layerFound) {
            return false;
        }
    }
    return true;
}

void InstanceManager::SetupDebugMessenger() {
    auto createFunc = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
    if (!createFunc) {
        throw std::runtime_error("Failed to load vkCreateDebugUtilsMessengerEXT.");
    }

    VkDebugUtilsMessengerCreateInfoEXT createInfo{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        nullptr,
        0,
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        DebugCallback,
        nullptr};

    if (createFunc(instance_, &createInfo, nullptr, &debugMessenger_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create debug messenger.");
    }
}

void InstanceManager::DestroyDebugMessenger() {
    if (debugMessenger_ == VK_NULL_HANDLE) {
        return;
    }
    auto destroyFunc = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
    if (destroyFunc) {
        destroyFunc(instance_, debugMessenger_, nullptr);
    }
    debugMessenger_ = VK_NULL_HANDLE;
}

} // namespace compute::core