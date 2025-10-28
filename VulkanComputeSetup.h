#pragma once

#include <optional>
#include <vector>

// #define NDEBUG

// 在 macOS 上需要包含此头文件以使用 MoltenVK
#define VK_USE_PLATFORM_MACOS_MVK
#include <vulkan/vulkan.h>

class VulkanComputeSetup {
public:
    VulkanComputeSetup(int m, int k, int n);
    void init();
    void prepareForCompute(const std::vector<float>& matrixA, const std::vector<float>& matrixB);
    void run();
    bool verifyResults(const std::vector<float>& expectedC);
    void cleanup();

    void demoNoBarrier(const std::vector<float>& expectedC);
    void demoWithBarrier(const std::vector<float>& expectedC);
    void demoTransferNoBarrier();

private:
    int M, N, K;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    uint32_t computeQueueFamilyIndex;

    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    const std::vector<const char*> validationLayers = {
        "VK_LAYER_KHRONOS_validation"
    };
    
#ifdef NDEBUG
    const bool enableValidationLayers = false;
#else
    const bool enableValidationLayers = true;
#endif

    VkBuffer bufferA = VK_NULL_HANDLE;
    VkDeviceMemory bufferMemoryA = VK_NULL_HANDLE;
    VkBuffer bufferB = VK_NULL_HANDLE;
    VkDeviceMemory bufferMemoryB = VK_NULL_HANDLE;
    VkBuffer bufferC = VK_NULL_HANDLE;
    VkDeviceMemory bufferMemoryC = VK_NULL_HANDLE;

    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipeline computePipeline = VK_NULL_HANDLE;

    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;

    void createInstance();
    void pickPhysicalDevice();
    std::optional<uint32_t> findComputeQueueFamily(VkPhysicalDevice pDevice);
    void createLogicalDevice();

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties);

    bool checkValidationLayerSupport();
    void setupDebugMessenger();
    void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo);
    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
        VkDebugUtilsMessageTypeFlagsEXT messageType,
        const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
        void* pUserData);

    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer& buffer, VkDeviceMemory& bufferMemory);
    void createBuffers(const std::vector<float>& matrixA, const std::vector<float>& matrixB);
    static std::vector<char> readFile(const std::string& filename);

    void copyBuffer(VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size);
    void createDescriptorSetLayout();
    void createComputePipeline();
    void createDescriptorPool();
    void createDescriptorSet();
    void createCommandPool();
    void createCommandBuffer();

};