#include "Vk_Compute/Runtime.hpp"
#include <stdexcept>
#include <iostream>

namespace vkcompute {

Runtime::Runtime(const VkContext& ctx) : ctx_(ctx) {
    createQueryPool(maxQueries_);
}

Runtime::~Runtime() {
    resetCommandBuffer();
    if (queryPool_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(ctx_.device(), queryPool_, nullptr);
    }
}

void Runtime::createQueryPool(uint32_t count) {
    VkQueryPoolCreateInfo createInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    createInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    createInfo.queryCount = count;
    if (vkCreateQueryPool(ctx_.device(), &createInfo, nullptr, &queryPool_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create query pool.");
    }
}

void Runtime::resetCommandBuffer() {
    if (commandBuffer_ != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(ctx_.device(), ctx_.commandPool(), 1, &commandBuffer_);
        commandBuffer_ = VK_NULL_HANDLE;
    }
}

void Runtime::setPrecision(Precision precision) {
    if (!tensors_.empty() || !ops_.empty()) {
        throw std::runtime_error("Precision must be set before creating tensors or ops.");
    }
    if (precision == Precision::FP16 && !ctx_.supportsFP16()) {
        throw std::runtime_error("Device does not support FP16 computation.");
    }
    precision_ = precision;
}

Tensor* Runtime::createTensor(TensorSpec spec) {
    tensors_.push_back(std::make_unique<Tensor>(ctx_, std::move(spec), precision_));
    return tensors_.back().get();
}

ComputeOp* Runtime::createOp(ComputeOpSpec spec) {
    ops_.push_back(std::make_unique<ComputeOp>(ctx_, spec, precision_));
    return ops_.back().get();
}

void Runtime::beginRecord() {
    if (recording_) {
        throw std::runtime_error("Command buffer already recording.");
    }
    resetCommandBuffer();

    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = ctx_.commandPool();
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;

    if (vkAllocateCommandBuffers(ctx_.device(), &alloc, &commandBuffer_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate command buffer.");
    }

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (vkBeginCommandBuffer(commandBuffer_, &begin) != VK_SUCCESS) {
        throw std::runtime_error("Failed to begin command buffer.");
    }

    if (timeProfileEnabled_) {
        vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, maxQueries_);
    }
    currentQueryIdx_ = 0;
    perfNames_.clear();

    recording_ = true;
    recordedOps_.clear();
}

void Runtime::enqueue(const ComputeOp* op) {
    if (!recording_ || commandBuffer_ == VK_NULL_HANDLE) {
        throw std::runtime_error("Command buffer not recording.");
    }
    if (!recordedOps_.empty()) {
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(commandBuffer_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,
                             1, &barrier,
                             0, nullptr,
                             0, nullptr);
    }

    if (timeProfileEnabled_ && currentQueryIdx_ * 2 + 1 < maxQueries_) {
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool_, currentQueryIdx_ * 2);
    }

    op->record(commandBuffer_);

    if (timeProfileEnabled_ && currentQueryIdx_ * 2 + 1 < maxQueries_) {
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool_, currentQueryIdx_ * 2 + 1);
        perfNames_.push_back(op->spec().name);
        currentQueryIdx_++;
    }

    recordedOps_.push_back(op);
}

void Runtime::endRecord() {
    if (!recording_ || commandBuffer_ == VK_NULL_HANDLE) {
        throw std::runtime_error("Command buffer not recording.");
    }
    if (vkEndCommandBuffer(commandBuffer_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to end command buffer.");
    }
    recording_ = false;
}

void Runtime::loadInput(Tensor& tensor, const void* src, size_t bytes) {
    tensor.upload(src, bytes);
}

void Runtime::loadOutput(const Tensor& tensor, void* dst, size_t bytes) const {
    tensor.download(dst, bytes);
}

void Runtime::inference() {
    if (recording_ || commandBuffer_ == VK_NULL_HANDLE) {
        throw std::runtime_error("Command buffer not ready for submission.");
    }
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commandBuffer_;
    VkResult result = vkQueueSubmit(ctx_.computeQueue(), 1, &submit, VK_NULL_HANDLE);
    if (result != VK_SUCCESS) {
        std::cerr << "vkQueueSubmit failed with error: " << result << std::endl;
        throw std::runtime_error("Failed to submit inference.");
    }
    result = vkQueueWaitIdle(ctx_.computeQueue());
    if (result != VK_SUCCESS) {
        std::cerr << "vkQueueWaitIdle failed with error: " << result << std::endl;
        throw std::runtime_error("Failed to wait for queue idle.");
    }
}

void Runtime::showPerf() {
    if (!timeProfileEnabled_) {
        std::cout << "Time profiling is disabled. Call enableTimeProfile() before recording." << std::endl;
        return;
    }

    if (currentQueryIdx_ == 0) {
        std::cout << "No performance data available." << std::endl;
        return;
    }

    std::vector<uint64_t> results(currentQueryIdx_ * 2);
    VkResult res = vkGetQueryPoolResults(ctx_.device(), queryPool_, 0, currentQueryIdx_ * 2,
                                         results.size() * sizeof(uint64_t), results.data(),
                                         sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    
    if (res != VK_SUCCESS) {
        std::cerr << "Failed to get query pool results." << std::endl;
        return;
    }

    float period = ctx_.getTimestampPeriod();
    std::cout << "Performance Profile:" << std::endl;
    double totalMs = 0.0;
    for (uint32_t i = 0; i < currentQueryIdx_; ++i) {
        uint64_t start = results[i * 2];
        uint64_t end = results[i * 2 + 1];
        double ms = (end - start) * period / 1000000.0;
        totalMs += ms;
        std::cout << "  Op: " << perfNames_[i] << " -> " << ms << " ms" << std::endl;
    }
    std::cout << "  Total GPU Time: " << totalMs << " ms" << std::endl;
}

std::vector<PerfStats> Runtime::getPerfStats() {
    std::vector<PerfStats> stats;
    if (!timeProfileEnabled_ || currentQueryIdx_ == 0) {
        return stats;
    }

    std::vector<uint64_t> results(currentQueryIdx_ * 2);
    VkResult res = vkGetQueryPoolResults(ctx_.device(), queryPool_, 0, currentQueryIdx_ * 2,
                                         results.size() * sizeof(uint64_t), results.data(),
                                         sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    
    if (res != VK_SUCCESS) {
        return stats;
    }

    float period = ctx_.getTimestampPeriod();
    for (uint32_t i = 0; i < currentQueryIdx_; ++i) {
        uint64_t start = results[i * 2];
        uint64_t end = results[i * 2 + 1];
        double ms = (end - start) * period / 1000000.0;
        stats.push_back({perfNames_[i], ms});
    }
    return stats;
}

} // namespace vkcompute