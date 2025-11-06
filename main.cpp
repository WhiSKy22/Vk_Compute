#include "compute/VulkanWrapper/InstanceManager.h"

using namespace compute::core;

int main() {
    bool enableValidationLayer = true;
    InstanceManager instanceManager;
    instanceManager.Initialize(enableValidationLayer);

    return 0;
}
