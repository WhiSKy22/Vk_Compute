cmake_minimum_required(VERSION 3.10)
project(VulkanCompute)

set(CMAKE_CXX_STANDARD 17)

# 查找 Vulkan
find_package(Vulkan REQUIRED)

add_executable(vulkan_compute main.cpp VulkanComputeSetup.cpp)

# 链接 Vulkan 库
target_include_directories(vulkan_compute PRIVATE ${Vulkan_INCLUDE_DIRS})
target_link_libraries(vulkan_compute PRIVATE ${Vulkan_LIBRARIES})
