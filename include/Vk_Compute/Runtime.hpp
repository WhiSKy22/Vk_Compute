#pragma once
#include "VkContext.hpp"
#include "Tensor.hpp"
#include "ComputeOp.hpp"
#include <memory>
#include <vector>

namespace vkcompute {

struct PerfStats {
    std::string name;
    double durationMs;
};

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
    void showPerf();
    std::vector<PerfStats> getPerfStats();

    void enableTimeProfile(bool enable = true) {
        timeProfileEnabled_ = enable;
    }
    const VkContext& getVkCtx() {return ctx_;}
private:
    void resetCommandBuffer();
    void createQueryPool(uint32_t count);

    const VkContext& ctx_;
    Precision precision_{Precision::FP32};
    std::vector<std::unique_ptr<Tensor>> tensors_;
    std::vector<std::unique_ptr<ComputeOp>> ops_;
    std::vector<const ComputeOp*> recordedOps_;
    VkCommandBuffer commandBuffer_{VK_NULL_HANDLE};
    bool recording_{false};

    VkQueryPool queryPool_{VK_NULL_HANDLE};
    uint32_t maxQueries_{128};
    uint32_t currentQueryIdx_{0};
    std::vector<std::string> perfNames_;
    bool timeProfileEnabled_{false};
};
} // namespace vkcompute