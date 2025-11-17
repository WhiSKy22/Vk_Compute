#pragma once
#include "VkContext.hpp"
#include "Tensor.hpp"
#include "ComputeOp.hpp"
#include <memory>
#include <vector>

namespace vkcompute {
class Runtime {
public:
    explicit Runtime(const VkContext& ctx);
    ~Runtime();
    void setPrecision(Precision precision);
    Precision precision() const { return precision_; }
    Tensor* createTensor(TensorSpec spec);
    ComputeOp* createOp(ComputeOpSpec spec);
    void beginRecord();
    void enqueue(const ComputeOp* op);
    void endRecord();
    void loadInput(Tensor& tensor, const void* src, size_t bytes);
    void loadOutput(const Tensor& tensor, void* dst, size_t bytes) const;
    void inference();
    const VkContext& getVkCtx() {return ctx_;}
private:
    void resetCommandBuffer();

    const VkContext& ctx_;
    Precision precision_{Precision::FP32};
    std::vector<std::unique_ptr<Tensor>> tensors_;
    std::vector<std::unique_ptr<ComputeOp>> ops_;
    std::vector<const ComputeOp*> recordedOps_;
    VkCommandBuffer commandBuffer_{VK_NULL_HANDLE};
    bool recording_{false};
};
} // namespace vkcompute