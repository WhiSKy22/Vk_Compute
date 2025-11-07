cmake_minimum_required(VERSION 3.20)

project(vk_compute_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

find_package(Vulkan REQUIRED)

add_library(Vk_Compute STATIC
    src/VkContext.cpp
    src/Tensor.cpp
    src/ComputeOp.cpp
    src/Executor.cpp
)

target_include_directories(Vk_Compute PUBLIC include)

target_link_libraries(Vk_Compute PUBLIC Vulkan::Vulkan)

add_executable(demo main.cpp)

target_link_libraries(demo PRIVATE Vk_Compute)