#include "VulkanComputeSetup.h"
#include <iostream>
#include <stdexcept>
#include <vector>
#include <fstream>

// 用于检查 Vulkan API 调用返回值的辅助宏
#define VK_CHECK(result)                                                 \
    if (result != VK_SUCCESS) {                                          \
        throw std::runtime_error("Vulkan error: " + std::to_string(result)); \
    }


VulkanComputeSetup::VulkanComputeSetup(int m, int k, int n) : M(m), K(k), N(n) {}

VKAPI_ATTR VkBool32 VKAPI_CALL VulkanComputeSetup::debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* pUserData) {
    
    const char* severityStr = "";
    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        severityStr = "[ERROR]";
    } else if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        severityStr = "[WARNING]";
    } else if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
        severityStr = "[INFO]";
    } else {
        severityStr = "[VERBOSE]";
    }
    
    std::cerr << severityStr << " Validation layer: " << pCallbackData->pMessage << std::endl;
    return VK_FALSE;
}

bool VulkanComputeSetup::checkValidationLayerSupport() {
    uint32_t layerCount;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    
    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());
    
    for (const char* layerName : validationLayers) {
        bool layerFound = false;
        for (const auto& layerProperties : availableLayers) {
            if (strcmp(layerName, layerProperties.layerName) == 0) {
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

void VulkanComputeSetup::populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo) {
    createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    createInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = debugCallback;
}

void VulkanComputeSetup::setupDebugMessenger() {
    if (!enableValidationLayers) return;

    VkDebugUtilsMessengerCreateInfoEXT createInfo;
    populateDebugMessengerCreateInfo(createInfo);

    auto func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
        instance, "vkCreateDebugUtilsMessengerEXT");

    if (func != nullptr) {
        VK_CHECK(func(instance, &createInfo, nullptr, &debugMessenger));
        std::cout << "Debug messenger created successfully." << std::endl;
    } else {
        throw std::runtime_error("Failed to set up debug messenger!");
    }
}

void VulkanComputeSetup::init() {
    createInstance();
    setupDebugMessenger();
    pickPhysicalDevice();
    createLogicalDevice();
    std::cout << "Vulkan environment initialized successfully for compute." << std::endl;
}

void VulkanComputeSetup::prepareForCompute(const std::vector<float>& matrixA, const std::vector<float>& matrixB) {
    createCommandPool();
    createBuffers(matrixA, matrixB);
    createDescriptorSetLayout();
    createComputePipeline();
    createDescriptorPool();
    createDescriptorSet();
    createCommandBuffer();
}

// submit command and execute
void VulkanComputeSetup::run() {
    std::cout << "Running compute..." << std::endl;

    // 记录开始时间
    auto startTime = std::chrono::high_resolution_clock::now();

    // 提交指令缓冲到队列
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    // 使用 Fence 来等待指令执行完毕
    VkFence fence;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &fence));

    VK_CHECK(vkQueueSubmit(computeQueue, 1, &submitInfo, fence));

    // 等待 Fence
    VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));

    // 记录结束时间
    auto endTime = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> duration = endTime - startTime;
    std::cout << "GPU computation finished in " << duration.count() << " ms." << std::endl;

    vkDestroyFence(device, fence, nullptr);
}

bool VulkanComputeSetup::verifyResults(const std::vector<float>& expectedC) {
    std::cout << "Verifying results..." << std::endl;
    VkDeviceSize bufferSize = sizeof(float) * M * N;
    VkBuffer stagingBuffer;
    VkDeviceMemory stagingBufferMemory;
    createBuffer(bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stagingBuffer, stagingBufferMemory);

    // 将结果从设备缓冲区拷贝到暂存缓冲区
    copyBuffer(bufferC, stagingBuffer, bufferSize);

    // 映射内存并读取结果
    void* data;
    VK_CHECK(vkMapMemory(device, stagingBufferMemory, 0, bufferSize, 0, &data));
    std::vector<float> resultC(M * N);
    memcpy(resultC.data(), data, bufferSize);
    vkUnmapMemory(device, stagingBufferMemory);

    // 清理暂存缓冲区
    vkDestroyBuffer(device, stagingBuffer, nullptr);
    vkFreeMemory(device, stagingBufferMemory, nullptr);

    // 逐元素比较结果
    bool correct = true;
    int errorCount = 0;
    const float epsilon = 1e-4; // 浮点数比较的容差

    for (int i = 0; i < M * N; ++i) {
        if (std::fabs(resultC[i] - expectedC[i]) > epsilon) {
            if (errorCount < 10) { // 只打印前10个错误
                std::cerr << "Verification failed at index " << i << "! GPU: " << resultC[i] << ", CPU: " << expectedC[i] << std::endl;
            }
            correct = false;
            errorCount++;
        }
    }

    if (correct) {
        std::cout << "Verification successful!" << std::endl;
    } else {
        std::cerr << "Verification failed with " << errorCount << " errors." << std::endl;
    }
    return correct;
}

void VulkanComputeSetup::cleanup() {
    if (device != VK_NULL_HANDLE) {
        VK_CHECK(vkDeviceWaitIdle(device)); // 等待设备空闲，确保所有操作已完成
        vkDestroyCommandPool(device, commandPool, nullptr);
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        vkDestroyPipeline(device, computePipeline, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        vkDestroyBuffer(device, bufferA, nullptr);
        vkDestroyBuffer(device, bufferB, nullptr); // 新增：销毁 bufferB
        vkDestroyBuffer(device, bufferC, nullptr); // 新增：销毁 bufferC
        vkFreeMemory(device, bufferMemoryA, nullptr); // 新增：释放 bufferMemoryA
        vkFreeMemory(device, bufferMemoryB, nullptr); // 新增：释放 bufferMemoryB
        vkFreeMemory(device, bufferMemoryC, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (enableValidationLayers && debugMessenger != VK_NULL_HANDLE) {
        auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
            instance, "vkDestroyDebugUtilsMessengerEXT");
        if (func != nullptr) {
            func(instance, debugMessenger, nullptr);
        }
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, nullptr);
    }
    std::cout << "Vulkan resources cleaned up." << std::endl;
}

// create and set this->instance
void VulkanComputeSetup::createInstance() {
    if (enableValidationLayers && !checkValidationLayerSupport()) {
        throw std::runtime_error("Validation layers requested, but not available!");
    }
    
    VkApplicationInfo appInfo{};
    {
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Vulkan Matrix Multiplication";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "No Engine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_2;
    }

    std::vector<const char*> requiredExtensions = {
        VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME
    };

    // 添加调试扩展
    if (enableValidationLayers) {
        requiredExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;
    createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(requiredExtensions.size());
    createInfo.ppEnabledExtensionNames = requiredExtensions.data();

    // 启用验证层
    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
    if (enableValidationLayers) {
        createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
        createInfo.ppEnabledLayerNames = validationLayers.data();
        populateDebugMessengerCreateInfo(debugCreateInfo);
        createInfo.pNext = (VkDebugUtilsMessengerCreateInfoEXT*)&debugCreateInfo;
    } else {
        createInfo.enabledLayerCount = 0;
        createInfo.pNext = nullptr;
    }

    VK_CHECK(vkCreateInstance(&createInfo, nullptr, &instance));
}

// get and set this->physicalDevice, this->computeQueueFamilyIndex
void VulkanComputeSetup::pickPhysicalDevice() {
    uint32_t deviceCount = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr));
    if (deviceCount == 0) {
        throw std::runtime_error("Failed to find GPUs with Vulkan support!");
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()));

    std::cout << "Found " << deviceCount << " physical device(s)." << std::endl;

    for (const auto& dev : devices) {
        std::optional<uint32_t> queueFamily = findComputeQueueFamily(dev);
        if (queueFamily.has_value()) {
            physicalDevice = dev;
            computeQueueFamilyIndex = queueFamily.value();
            VkPhysicalDeviceProperties properties;
            vkGetPhysicalDeviceProperties(dev, &properties);
            std::cout << "Selected device: " << properties.deviceName << std::endl;
            std::cout << "Device: " << properties.deviceName << std::endl;
            std::cout << "API Version: " << VK_VERSION_MAJOR(properties.apiVersion) 
                    << "." << VK_VERSION_MINOR(properties.apiVersion) 
                    << "." << VK_VERSION_PATCH(properties.apiVersion) << std::endl;
            break;
        }
    }

    if (physicalDevice == VK_NULL_HANDLE) {
        throw std::runtime_error("Failed to find a suitable GPU with a compute queue!");
    }
}

std::optional<uint32_t> VulkanComputeSetup::findComputeQueueFamily(VkPhysicalDevice pDevice) {
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pDevice, &queueFamilyCount, nullptr);

    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(pDevice, &queueFamilyCount, queueFamilies.data());

    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            return i;
        }
    }
    return std::nullopt;
}

// create and set this->device, get and set this->computeQueue
void VulkanComputeSetup::createLogicalDevice() {
    VkDeviceQueueCreateInfo queueCreateInfo{};
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = computeQueueFamilyIndex;
    queueCreateInfo.queueCount = 1;
    float queuePriority = 1.0f;
    queueCreateInfo.pQueuePriorities = &queuePriority;

    VkPhysicalDeviceFeatures deviceFeatures{};

    const std::vector<const char*> deviceExtensions = {
        "VK_KHR_portability_subset"
    };

    VkDeviceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    createInfo.pQueueCreateInfos = &queueCreateInfo;
    createInfo.queueCreateInfoCount = 1;
    createInfo.pEnabledFeatures = &deviceFeatures;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
    createInfo.ppEnabledExtensionNames = deviceExtensions.data();

    std::cout << "Creating logical device and compute queue..." << std::endl;
    VK_CHECK(vkCreateDevice(physicalDevice, &createInfo, nullptr, &device));

    vkGetDeviceQueue(device, computeQueueFamilyIndex, 0, &computeQueue);
}


// create buffer (from device)
// allocate device memory (from device)
// bind memory to buffer
void VulkanComputeSetup::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer& buffer, VkDeviceMemory& bufferMemory) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VK_CHECK(vkCreateBuffer(device, &bufferInfo, nullptr, &buffer));

    // 由于硬件需要对齐等需求，memRequirements.size是实际分配的内存量，是一个大于等于size等值
    // memRequirements.memoryTypeBits限定了允许使用的内存类型，换句话说，usage和sharing mode限定了允许使用的内存类型
    // properties是检查设备的提供的内存类型是否满足我们的需求
    VkMemoryRequirements memRequirements;
    vkGetBufferMemoryRequirements(device, buffer, &memRequirements);

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);

    VK_CHECK(vkAllocateMemory(device, &allocInfo, nullptr, &bufferMemory));
    VK_CHECK(vkBindBufferMemory(device, buffer, bufferMemory, 0));
}

void VulkanComputeSetup::createBuffers(const std::vector<float>& matrixA, const std::vector<float>& matrixB) {
    VkDeviceSize bufferSizeA = sizeof(float) * M * K;
    VkDeviceSize bufferSizeB = sizeof(float) * K * N;
    VkDeviceSize bufferSizeC = sizeof(float) * M * N;

    // 创建暂存缓冲区 (CPU可见)
    VkBuffer stagingBufferA, stagingBufferB;
    VkDeviceMemory stagingBufferMemoryA, stagingBufferMemoryB;

    createBuffer(bufferSizeA, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stagingBufferA, stagingBufferMemoryA);
    createBuffer(bufferSizeB, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stagingBufferB, stagingBufferMemoryB);

    // 创建设备本地缓冲区 (GPU最高效访问)
    createBuffer(bufferSizeA, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bufferA, bufferMemoryA);
    createBuffer(bufferSizeB, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bufferB, bufferMemoryB);
    createBuffer(bufferSizeC, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bufferC, bufferMemoryC);

    // 映射内存并拷贝
    void* data;
    VK_CHECK(vkMapMemory(device, stagingBufferMemoryA, 0, bufferSizeA, 0, &data));
    memcpy(data, matrixA.data(), (size_t)bufferSizeA);
    vkUnmapMemory(device, stagingBufferMemoryA);

    VK_CHECK(vkMapMemory(device, stagingBufferMemoryB, 0, bufferSizeB, 0, &data));
    memcpy(data, matrixB.data(), (size_t)bufferSizeB);
    vkUnmapMemory(device, stagingBufferMemoryB);

    copyBuffer(stagingBufferA, bufferA, bufferSizeA);
    copyBuffer(stagingBufferB, bufferB, bufferSizeB);

    // 销毁暂存缓冲区
    vkDestroyBuffer(device, stagingBufferA, nullptr);
    vkFreeMemory(device, stagingBufferMemoryA, nullptr);
    vkDestroyBuffer(device, stagingBufferB, nullptr);
    vkFreeMemory(device, stagingBufferMemoryB, nullptr);

    std::cout << "Buffers created and input data prepared." << std::endl;
}

void VulkanComputeSetup::createDescriptorSetLayout() {
    VkDescriptorSetLayoutBinding bindings[3] = {};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; // 在哪个阶段被使用，给驱动的提示，便于驱动做优化
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = bindings;

    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout));
}

// 根据descriptorSetLayout，shaderModule创建this->computePipeline
void VulkanComputeSetup::createComputePipeline() {
    auto shaderCode = readFile("/Users/whisky/Development/Vulkan_from_scratch/VK_Demo/Shader_Col/matmul.spv");

    VkShaderModuleCreateInfo shaderModuleInfo{};
    shaderModuleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderModuleInfo.codeSize = shaderCode.size();
    shaderModuleInfo.pCode = reinterpret_cast<const uint32_t*>(shaderCode.data());

    VkShaderModule computeShaderModule;
    VK_CHECK(vkCreateShaderModule(device, &shaderModuleInfo, nullptr, &computeShaderModule));

    // 定义了一块小的、高速的内存，你可以直接在录制指令时更新它的值
    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(int) * 3; // M, N, K

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    VK_CHECK(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout));

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = computeShaderModule;
    pipelineInfo.stage.pName = "main";

    VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &computePipeline));

    vkDestroyShaderModule(device, computeShaderModule, nullptr);
}

void VulkanComputeSetup::createDescriptorPool() {
    // 指定待分配的descriptorSet中每种类型的descriptor各需要几个
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 3; // A, B, C 三个缓冲区

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    poolInfo.maxSets = 1;

    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool));
}

void VulkanComputeSetup::createDescriptorSet() {
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &descriptorSetLayout;

    VK_CHECK(vkAllocateDescriptorSets(device, &allocInfo, &descriptorSet));

    VkDescriptorBufferInfo bufferInfos[3] = {};
    bufferInfos[0].buffer = bufferA;
    bufferInfos[0].offset = 0;
    bufferInfos[0].range = sizeof(float) * M * K;

    bufferInfos[1].buffer = bufferB;
    bufferInfos[1].offset = 0;
    bufferInfos[1].range = sizeof(float) * K * N;

    bufferInfos[2].buffer = bufferC;
    bufferInfos[2].offset = 0;
    bufferInfos[2].range = sizeof(float) * M * N;

    VkWriteDescriptorSet descriptorWrites[3] = {};
    for (uint32_t i = 0; i < 3; ++i) {
        descriptorWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrites[i].dstSet = descriptorSet;
        descriptorWrites[i].dstBinding = i;
        descriptorWrites[i].dstArrayElement = 0;
        descriptorWrites[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptorWrites[i].descriptorCount = 1;
        descriptorWrites[i].pBufferInfo = &bufferInfos[i];
    }

    vkUpdateDescriptorSets(device, 3, descriptorWrites, 0, nullptr);
}

void VulkanComputeSetup::createCommandPool() {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = computeQueueFamilyIndex;

    VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool));
}

void VulkanComputeSetup::createCommandBuffer() {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer));

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    VK_CHECK(vkBeginCommandBuffer(commandBuffer, &beginInfo));

    // Ensure A/B written by TRANSFER are visible to COMPUTE reads
    VkBufferMemoryBarrier preBarriers[2]{};
    for (int i = 0; i < 2; ++i) {
        preBarriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        preBarriers[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        preBarriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        preBarriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[i].offset = 0;
        preBarriers[i].size = VK_WHOLE_SIZE;
    }
    preBarriers[0].buffer = bufferA;
    preBarriers[1].buffer = bufferB;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        0, nullptr,
        2, preBarriers,
        0, nullptr
    );

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);

    // 推送常量
    int dimensions[3] = {M, N, K};
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int) * 3, dimensions);

    // 分发计算任务 (local_size 16x16)
    vkCmdDispatch(commandBuffer, (uint32_t)std::ceil(N / 8.0), (uint32_t)std::ceil(M / 8.0), 1);

    // Ensure C written by COMPUTE is visible to TRANSFER reads
    VkBufferMemoryBarrier postBarrier{};
    postBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    postBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    postBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    postBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    postBarrier.buffer = bufferC;
    postBarrier.offset = 0;
    postBarrier.size = VK_WHOLE_SIZE;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        1, &postBarrier,
        0, nullptr
    );

    VK_CHECK(vkEndCommandBuffer(commandBuffer));
}

void VulkanComputeSetup::copyBuffer(VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size) {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = commandPool;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer tempCommandBuffer;
    VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &tempCommandBuffer));

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    VK_CHECK(vkBeginCommandBuffer(tempCommandBuffer, &beginInfo));

    VkBufferCopy copyRegion{};
    copyRegion.size = size;
    vkCmdCopyBuffer(tempCommandBuffer, srcBuffer, dstBuffer, 1, &copyRegion);

    VK_CHECK(vkEndCommandBuffer(tempCommandBuffer));

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &tempCommandBuffer;

    VK_CHECK(vkQueueSubmit(computeQueue, 1, &submitInfo, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(computeQueue));

    vkFreeCommandBuffers(device, commandPool, 1, &tempCommandBuffer);
}

std::vector<char> VulkanComputeSetup::readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error("failed to open file: " + filename);
    }

    size_t fileSize = (size_t) file.tellg();
    std::vector<char> buffer(fileSize);

    file.seekg(0);
    file.read(buffer.data(), fileSize);

    file.close();

    return buffer;
}


uint32_t VulkanComputeSetup::findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);

    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }

    throw std::runtime_error("failed to find suitable memory type!");
}
