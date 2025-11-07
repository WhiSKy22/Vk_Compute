#include "Vk_Compute/Executor.hpp"
#include <stdexcept>

using namespace vkcompute;

Executor::Executor(const VkContext& ctx) : ctx_(ctx) {}

void Executor::enqueue(ComputeOp* op) {
    ops_.push_back(op);
}

void Executor::submit() {
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = ctx_.commandPool();
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;

    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(ctx_.device(), &alloc, &cmd) != VK_SUCCESS) {
        throw std::runtime_error("Failed command buffer");
    }

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd, &begin);

    for (size_t i = 0; i < ops_.size(); ++i) {
        ops_[i]->record(cmd);
        if (i + 1 < ops_.size()) {
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,
                                 1, &barrier,
                                 0, nullptr,
                                 0, nullptr);
        }
    }

    vkEndCommandBuffer(cmd);

    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;

    vkQueueSubmit(ctx_.computeQueue(), 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx_.computeQueue());

    vkFreeCommandBuffers(ctx_.device(), ctx_.commandPool(), 1, &cmd);
    ops_.clear();
}