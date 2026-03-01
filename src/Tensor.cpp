#include "Vk_Compute/Tensor.hpp"
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace vkcompute {
namespace {
uint32_t findMemoryType(VkPhysicalDevice physicalDevice,
                        uint32_t typeFilter,
                        VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    throw std::runtime_error("No suitable memory type found.");
}

size_t scalarSizeForHost(TensorScalarType type) {
    switch (type) {
    case TensorScalarType::Int8:
        return 1;
    case TensorScalarType::Int32:
    case TensorScalarType::Float32:
        return 4;
    default:
        throw std::runtime_error("Unsupported tensor scalar type.");
    }
}

size_t scalarSizeForStorage(TensorScalarType type, Precision precision) {
    if (type == TensorScalarType::Int8) {
        return 1;
    }
    if (type == TensorScalarType::Float32 && precision == Precision::FP16) {
        return 2;
    }
    return scalarSizeForHost(type);
}

uint16_t floatToHalf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 31) & 0x1u;
    uint32_t exponent = (bits >> 23) & 0xFFu;
    uint32_t mantissa = bits & 0x7FFFFFu;

    uint16_t sign16 = static_cast<uint16_t>(sign << 15);
    if (exponent == 255) {
        uint16_t exp16 = 0x1Fu;
        uint16_t mant16 = mantissa ? static_cast<uint16_t>((mantissa >> 13) | 0x200) : 0;
        return sign16 | static_cast<uint16_t>(exp16 << 10) | mant16;
    }

    int32_t newExp = static_cast<int32_t>(exponent) - 127 + 15;
    if (newExp >= 31) {
        return sign16 | 0x7C00u;
    }
    if (newExp <= 0) {
        if (newExp < -10) {
            return sign16;
        }
        mantissa |= 0x800000u;
        int32_t shift = 14 - newExp;
        uint16_t mant16 = static_cast<uint16_t>(mantissa >> shift);
        if ((mantissa >> (shift - 1)) & 0x1u) {
            mant16 = static_cast<uint16_t>(mant16 + 1);
        }
        return sign16 | mant16;
    }
    uint16_t exp16 = static_cast<uint16_t>(newExp);
    uint16_t mant16 = static_cast<uint16_t>(mantissa >> 13);
    if (mantissa & 0x00001000u) {
        mant16 = static_cast<uint16_t>(mant16 + 1);
        if (mant16 == 0x400) {
            mant16 = 0;
            exp16 = static_cast<uint16_t>(exp16 + 1);
            if (exp16 == 31) {
                return sign16 | 0x7C00u;
            }
        }
    }
    return sign16 | static_cast<uint16_t>(exp16 << 10) | mant16;
}

float halfToFloat(uint16_t value) {
    uint32_t sign = (value >> 15) & 0x1u;
    uint32_t exponent = (value >> 10) & 0x1Fu;
    uint32_t mantissa = value & 0x3FFu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign << 31;
        } else {
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            uint32_t exp32 = 127 - 15 - exponent;
            bits = (sign << 31) | (exp32 << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1F) {
        bits = (sign << 31) | 0x7F800000u | (mantissa << 13);
    } else {
        uint32_t exp32 = exponent - 15 + 127;
        bits = (sign << 31) | (exp32 << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
} // namespace

Tensor::Tensor(const VkContext& ctx, TensorSpec spec, Precision precision)
    : ctx_(ctx), spec_(std::move(spec)), precision_(precision) {
    elementCount_ = computeElementCount(spec_);
    size_ = elementCount_ * storageScalarSize();
    createDeviceBuffer();
}

Tensor::~Tensor() {
    destroyBuffer(buffer_, memory_);
}

size_t Tensor::computeElementCount(const TensorSpec& spec) const {
    if (spec.shape.empty()) {
        return 0;
    }
    return static_cast<size_t>(std::accumulate(spec.shape.begin(),
                                               spec.shape.end(),
                                               uint64_t{1},
                                               std::multiplies<uint64_t>()));
}

size_t Tensor::hostScalarSize() const {
    return scalarSizeForHost(spec_.dtype);
}

size_t Tensor::storageScalarSize() const {
    return scalarSizeForStorage(spec_.dtype, precision_);
}

VkBufferUsageFlags Tensor::resolveUsageFlags() const {
    VkBufferUsageFlags usage = 0;
    if (spec_.usage == TensorUsage::Static) {
        usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    } else {
        usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    }
    if (spec_.usage == TensorUsage::Input) {
        usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    if (spec_.usage == TensorUsage::Output) {
        usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    }

    return usage;
}

void Tensor::createDeviceBuffer() {
    if (size_ == 0) {
        return;
    }
    VkBufferUsageFlags usage = resolveUsageFlags();
    createBuffer(size_,
                 usage,
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                 buffer_,
                 memory_);
}

void Tensor::upload(const void* src, size_t bytes) {
    if (elementCount_ == 0) {
        return;
    }
    size_t storageBytes = elementCount_ * storageScalarSize();

    const void* uploadData = src;
    std::vector<uint16_t> fp16Buffer;
    if (spec_.dtype == TensorScalarType::Float32 && precision_ == Precision::FP16) {
        size_t expectedFloatBytes = elementCount_ * sizeof(float);
        size_t expectedHalfBytes = elementCount_ * sizeof(uint16_t);

        if (bytes == expectedFloatBytes) {
            fp16Buffer.resize(elementCount_);
            const float* floats = static_cast<const float*>(src);
            for (size_t i = 0; i < elementCount_; ++i) {
                fp16Buffer[i] = floatToHalf(floats[i]);
            }
            uploadData = fp16Buffer.data();
        } else if (bytes == expectedHalfBytes) {
            // Accept pre-packed FP16 host data when storage is FP16.
            uploadData = src;
        } else {
            throw std::runtime_error("Upload size mismatch.");
        }
    } else {
        size_t expectedHostBytes = elementCount_ * hostScalarSize();
        if (bytes != expectedHostBytes) {
            throw std::runtime_error("Upload size mismatch.");
        }
    }

    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    createBuffer(storageBytes,
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                 stagingBuffer,
                 stagingMemory);

    void* mapped = nullptr;
    vkMapMemory(ctx_.device(), stagingMemory, 0, storageBytes, 0, &mapped);
    std::memcpy(mapped, uploadData, storageBytes);
    vkUnmapMemory(ctx_.device(), stagingMemory);

    copyBuffer(stagingBuffer, buffer_, storageBytes);
    destroyBuffer(stagingBuffer, stagingMemory);
}

void Tensor::download(void* dst, size_t bytes) const {
    if (elementCount_ == 0) {
        return;
    }
    size_t expectedHostBytes = elementCount_ * hostScalarSize();
    if (bytes != expectedHostBytes) {
        throw std::runtime_error("Download size mismatch.");
    }
    size_t storageBytes = elementCount_ * storageScalarSize();

    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    createBuffer(storageBytes,
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                 stagingBuffer,
                 stagingMemory);

    copyBuffer(buffer_, stagingBuffer, storageBytes);

    const void* mapped = nullptr;
    vkMapMemory(ctx_.device(), stagingMemory, 0, storageBytes, 0, const_cast<void**>(&mapped));
    // [TODO] 这里可以直接赋值，不用临时的buffer
    if (spec_.dtype == TensorScalarType::Float32 && precision_ == Precision::FP16) {
        const uint16_t* halves = static_cast<const uint16_t*>(mapped);
        std::vector<float> floats(elementCount_);
        for (size_t i = 0; i < elementCount_; ++i) {
            floats[i] = halfToFloat(halves[i]);
        }
        std::memcpy(dst, floats.data(), expectedHostBytes);
    } else {
        std::memcpy(dst, mapped, expectedHostBytes);
    }
    vkUnmapMemory(ctx_.device(), stagingMemory);

    destroyBuffer(stagingBuffer, stagingMemory);
}

void Tensor::createBuffer(VkDeviceSize size,
                          VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags properties,
                          VkBuffer& buffer,
                          VkDeviceMemory& memory) const {
    if (size == 0) {
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        return;
    }

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx_.device(), &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create buffer.");
    }

    VkMemoryRequirements memReq{};
    vkGetBufferMemoryRequirements(ctx_.device(), buffer, &memReq);

    VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = findMemoryType(ctx_.physicalDevice(),
                                               memReq.memoryTypeBits,
                                               properties);
    if (vkAllocateMemory(ctx_.device(), &allocInfo, nullptr, &memory) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate buffer memory.");
    }
    vkBindBufferMemory(ctx_.device(), buffer, memory, 0);
}

void Tensor::destroyBuffer(VkBuffer buffer, VkDeviceMemory memory) const {
    if (buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(ctx_.device(), buffer, nullptr);
    }
    if (memory != VK_NULL_HANDLE) {
        vkFreeMemory(ctx_.device(), memory, nullptr);
    }
}

VkCommandBuffer Tensor::beginSingleTimeCommands() const {
    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = ctx_.commandPool();
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd{};
    if (vkAllocateCommandBuffers(ctx_.device(), &allocInfo, &cmd) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate command buffer.");
    }

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);
    return cmd;
}

void Tensor::endSingleTimeCommands(VkCommandBuffer cmd) const {
    if (cmd == VK_NULL_HANDLE) {
        return;
    }
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;

    vkQueueSubmit(ctx_.computeQueue(), 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx_.computeQueue());

    vkFreeCommandBuffers(ctx_.device(), ctx_.commandPool(), 1, &cmd);
}

void Tensor::copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize bytes) const {
    if (bytes == 0 || src == VK_NULL_HANDLE || dst == VK_NULL_HANDLE) {
        return;
    }
    VkCommandBuffer cmd = beginSingleTimeCommands();

    VkBufferCopy region{};
    region.size = bytes;
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);

    endSingleTimeCommands(cmd);
}
} // namespace vkcompute
