#include "VulkanComputeSetup.h"
#include <iostream>
#include <stdexcept>

int main() {
    VulkanComputeSetup app;
    try {
        app.init();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        app.cleanup();
        return EXIT_FAILURE;
    }

    app.cleanup();
    return EXIT_SUCCESS;
}
