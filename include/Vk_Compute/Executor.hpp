#pragma once
#include "ComputeOp.hpp"
#include <vector>

namespace vkcompute {
class Executor {
public:
    Executor(const VkContext& ctx);
    void enqueue(ComputeOp* op);
    void submit();
private:
    const VkContext& ctx_;
    std::vector<ComputeOp*> ops_;
};
} // namespace vkcompute