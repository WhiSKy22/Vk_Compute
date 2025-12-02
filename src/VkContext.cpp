#include "Vk_Compute/VkContext.hpp"
#include <stdexcept>
#include <vector>
#include <array>
#include <cstring>
#include <algorithm>

using namespace vkcompute;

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

VkContext::VkContext(bool enabelValidation) {
    enabledVulkan12Features_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enabledCoopMatFeatures_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    validationEnabled_ = enabelValidation && checkValidationLayerSupport();
    createInstance();

    if (validationEnabled_) {
        setupDebugMessenger();
    }

    pickPhysicalDevice();
    createDevice();
    createCommandPool();
    createDescriptorPool();
}

VkContext::~VkContext() {
    if (descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    if (commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
    if (device_) vkDestroyDevice(device_, nullptr);
    if (validationEnabled_) destroyDebugMessenger();
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

void VkContext::createInstance() {
    enabledLayers_.clear();
    requiredExtensions_.clear();

    uint32_t globalExtCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &globalExtCount, nullptr);
    std::vector<VkExtensionProperties> globalExtensions(globalExtCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &globalExtCount, globalExtensions.data());

    auto hasGlobalExt = [&](const char* name) {
        return std::any_of(globalExtensions.begin(), globalExtensions.end(),
                           [&](const VkExtensionProperties& ext) {
                               return std::strcmp(ext.extensionName, name) == 0;
                           });
    };

    bool portabilityEnabled = false;
#ifdef __APPLE__
    if (hasGlobalExt(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        requiredExtensions_.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        portabilityEnabled = true;
    }
#endif

    bool debugUtilsEnabled = false;
    if (hasGlobalExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        requiredExtensions_.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        debugUtilsEnabled = true;
    }

    bool validationFeaturesAvailable = false;
    if (validationEnabled_) {
        if (hasGlobalExt(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
            requiredExtensions_.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            validationFeaturesAvailable = true;
        }
        enabledLayers_.push_back("VK_LAYER_KHRONOS_validation");
    }

    // Query maxApiVersion
    uint32_t maxApiVersion = VK_API_VERSION_1_0;
    {
        PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion = 
            reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
                vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
        
        if (vkEnumerateInstanceVersion) {
            vkEnumerateInstanceVersion(&maxApiVersion);
        }
        // printApiVersion(maxApiVersion);
    }

    VkApplicationInfo appInfo{
        VK_STRUCTURE_TYPE_APPLICATION_INFO,
        nullptr,
        "VK_Compute",
        VK_MAKE_VERSION(1, 0, 0),
        "No Engine",
        VK_MAKE_VERSION(1, 0, 0),
        maxApiVersion};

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

void VkContext::findQueueFamily(VkPhysicalDevice device) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    for (uint32_t i = 0; i < count; ++i) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            queueFamilyIndex_.computeFamily = i;
            break;
        }
    }
    return;
}

void VkContext::setupDebugMessenger() {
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
    return;
}

void VkContext::destroyDebugMessenger() {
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

bool VkContext::checkValidationLayerSupport() const {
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

bool VkContext::checkFP16Support(VkPhysicalDevice device) {
    fp16ViaKHR_ = false;
    enabledVulkan11Features_ = {};
    enabledVulkan12Features_ = {};
    enabledVulkan11Features_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    enabledVulkan12Features_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    PFN_vkGetPhysicalDeviceFeatures2 getFeatures2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceFeatures2"));
    if (!getFeatures2) {
        getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceFeatures2KHR"));
    }
    if (!getFeatures2) {
        printf("Failed to get PFN for vkGetPhysicalDeviceFeatures2.\n");
        return false;
    }


    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    enabledVulkan12Features_.pNext = &enabledVulkan11Features_;
    features2.pNext = &enabledVulkan12Features_;
    getFeatures2(device, &features2);

    if (enabledVulkan12Features_.shaderFloat16 == VK_TRUE &&
        enabledVulkan11Features_.storageBuffer16BitAccess == VK_TRUE) {
        enabledVulkan12Features_.pNext = &enabledVulkan11Features_;
        return true;
    }

    // Check for required extensions
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> availableExts(extCount);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, availableExts.data());

    auto hasExt = [&](const char* name) {
        return std::any_of(availableExts.begin(), availableExts.end(),
                           [&](const VkExtensionProperties& ext) {
                               return std::strcmp(ext.extensionName, name) == 0;
                           });
    };

    bool hasShaderFloat16 = hasExt(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    bool has16BitStorage = hasExt(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);

    if (!hasShaderFloat16 || !has16BitStorage) {
        return false;
    }

    VkPhysicalDeviceShaderFloat16Int8Features float16Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures storage16Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};

    float16Features.pNext = &storage16Features;
    features2.pNext = &float16Features;
    getFeatures2(device, &features2);

    fp16ViaKHR_ = true;
    return float16Features.shaderFloat16 == VK_TRUE &&
           storage16Features.storageBuffer16BitAccess == VK_TRUE;
}

bool VkContext::checkCoopMatSupport(VkPhysicalDevice device) {
    supportsCoopMat_ = false;
    enabledCoopMatFeatures_ = {};
    enabledCoopMatFeatures_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    // Check for required extension
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> availableExts(extCount);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extCount, availableExts.data());

    auto hasExt = [&](const char* name) {
        return std::any_of(availableExts.begin(), availableExts.end(),
                           [&](const VkExtensionProperties& ext) {
                               return std::strcmp(ext.extensionName, name) == 0;
                           });
    };

    if (!hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        return false;
    }

    // Check feature support
    PFN_vkGetPhysicalDeviceFeatures2 getFeatures2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceFeatures2"));
    if (!getFeatures2) {
        getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceFeatures2KHR"));
    }
    if (!getFeatures2) {
        return false;
    }

    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    features2.pNext = &coopMatFeatures;
    
    getFeatures2(device, &features2);

    supportsCoopMat_ = (coopMatFeatures.cooperativeMatrix == VK_TRUE);
    if (supportsCoopMat_) {
        enabledCoopMatFeatures_.cooperativeMatrix = VK_TRUE;
    } else {
        return false;
    }

    auto fpGetCoopMat = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));

    uint32_t propCount = 0;
    if (fpGetCoopMat(device, &propCount, nullptr) != VK_SUCCESS || propCount == 0) {
        return false;
    }

    std::vector<VkCooperativeMatrixPropertiesKHR> props(propCount);
    for (auto& p : props) {
        p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        p.pNext = nullptr;
    }

    if (fpGetCoopMat(device, &propCount, props.data()) != VK_SUCCESS) {
        return false;
    }

    for (const auto & p : props) {
        if (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            p.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            p.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            p.saturatingAccumulation == VK_FALSE &&
            p.scope == VK_SCOPE_SUBGROUP_KHR) {
            fp16CoopMatShape_.push_back({p.MSize, p.NSize, p.KSize});
        }
        if (p.AType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            p.BType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            p.saturatingAccumulation == VK_FALSE &&
            p.scope == VK_SCOPE_SUBGROUP_KHR) {
            fp32CoopMatShape_.push_back({p.MSize, p.NSize, p.KSize});
        }
    }

    // if (!fp16CoopMatShape_.empty()) {
    //     printf("FP16 cooperative matrix shapes found (%zu):\n", fp16CoopMatShape_.size());
    //     for (const auto &s : fp16CoopMatShape_) {
    //         printf("  M=%u N=%u K=%u\n", s[0], s[1], s[2]);
    //     }
    // } else {
    //     printf("No FP16 cooperative matrix shapes found.\n");
    // }

    // if (!fp32CoopMatShape_.empty()) {
    //     printf("FP32 cooperative matrix shapes found (%zu):\n", fp32CoopMatShape_.size());
    //     for (const auto &s : fp32CoopMatShape_) {
    //         printf("  M=%u N=%u K=%u\n", s[0], s[1], s[2]);
    //     }
    // } else {
    //     printf("No FP32 cooperative matrix shapes found.\n");
    // }

    return true;
}

void VkContext::pickPhysicalDevice() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    if (count == 0) throw std::runtime_error("No Vulkan device");
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());
    for (auto dev : devices) {
        findQueueFamily(dev);
        if (queueFamilyIndex_.isComplete()) {
            physicalDevice_ = dev;
            
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(dev, &props);
            timestampPeriod_ = props.limits.timestampPeriod;

            querySubgroupProperties(dev);
            supportsFP16_ = checkFP16Support(dev);
            supportsCoopMat_ = checkCoopMatSupport(dev);
            return;
        }
    }
    throw std::runtime_error("No suitable device");
}

void VkContext::createDevice() {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamilyIndex_.computeFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;

    std::vector<const char*> deviceExtensions;
    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    void* nextChain = nullptr;

    VkPhysicalDeviceShaderFloat16Int8Features float16Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures storage16Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};

    void* lastInChain = nullptr;

    if (supportsFP16_) {
        if (fp16ViaKHR_) {
            deviceExtensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            deviceExtensions.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);

            float16Features.shaderFloat16 = VK_TRUE;
            float16Features.pNext = &storage16Features;

            storage16Features.storageBuffer16BitAccess = VK_TRUE;
            storage16Features.pNext = nullptr;

            lastInChain = &float16Features;
        } else {
            enabledVulkan12Features_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            enabledVulkan12Features_.pNext = &enabledVulkan11Features_;
            enabledVulkan12Features_.shaderFloat16 = VK_TRUE;

            enabledVulkan11Features_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            enabledVulkan11Features_.pNext = nullptr;
            enabledVulkan11Features_.storageBuffer16BitAccess = VK_TRUE;

            lastInChain = &enabledVulkan12Features_;
        }
    }

    if (supportsCoopMat_) {
        deviceExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        
        if (lastInChain) {
            if (fp16ViaKHR_) {
                storage16Features.pNext = &enabledCoopMatFeatures_;
            } else {
                enabledVulkan11Features_.pNext = &enabledCoopMatFeatures_;
            }
            enabledCoopMatFeatures_.pNext = nullptr;
        } else {
            lastInChain = &enabledCoopMatFeatures_;
            enabledCoopMatFeatures_.pNext = nullptr;
        }
    }

    if (lastInChain) {
        features2.pNext = lastInChain;
        nextChain = &features2;
    }

    VkDeviceCreateInfo createInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    createInfo.queueCreateInfoCount = 1;
    createInfo.pQueueCreateInfos = &queueInfo;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
    createInfo.ppEnabledExtensionNames = deviceExtensions.empty() ? nullptr : deviceExtensions.data();
    createInfo.pEnabledFeatures = nullptr;
    createInfo.pNext = nextChain;

    if (vkCreateDevice(physicalDevice_, &createInfo, nullptr, &device_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create device");
    }
    vkGetDeviceQueue(device_, queueFamilyIndex_.computeFamily, 0, &computeQueue_);

    // printf("Device supporting fp16 %d %d.\n", supportsFP16_, fp16ViaKHR_);
}

void VkContext::createCommandPool() {
    VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    info.queueFamilyIndex = queueFamilyIndex_.computeFamily;
    if (vkCreateCommandPool(device_, &info, nullptr, &commandPool_) != VK_SUCCESS) {
        throw std::runtime_error("Failed command pool");
    }
}

void VkContext::createDescriptorPool() {
    std::vector<VkDescriptorPoolSize> poolSizes = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 100}
    };

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = 2000; 
    
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;

    if (vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_) != VK_SUCCESS) {
        throw std::runtime_error("Failed descriptor pool");
    }
}

void VkContext::querySubgroupProperties(VkPhysicalDevice device) {
    subgroupPropsQueried_ = false;
    PFN_vkGetPhysicalDeviceProperties2 getProps2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceProperties2"));
    if (!getProps2) {
        getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceProperties2KHR"));
    }
    if (!getProps2) {
        // unable to query extended properties; leave defaults
        return;
    }

    // initialize subgroupProperties_ sType
    subgroupProperties_ = {};
    subgroupProperties_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &subgroupProperties_;

    getProps2(device, &props2);
    subgroupPropsQueried_ = true;

    // printf("Subgroup size is %d.\n", subgroupProperties_.subgroupSize);
}

uint32_t VkContext::getSubgroupSize() const {
    if (!subgroupPropsQueried_) return 0;
    if ((subgroupProperties_.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) return 0;
    return subgroupProperties_.subgroupSize;
}
