cmake_minimum_required(VERSION 3.10)
project(VulkanCompute)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

set(COMPUTE_LIB_SOURCES
    src/VulkanWrapper/InstanceManager.cpp
    src/VulkanWrapper/DeviceManager.cpp
    src/VulkanWrapper/BufferManager.cpp
)

add_library(vulkan_compute_lib ${COMPUTE_LIB_SOURCES})
target_include_directories(vulkan_compute_lib
    PUBLIC
        include
        ${Vulkan_INCLUDE_DIRS}
)
target_link_libraries(vulkan_compute_lib
    PUBLIC
        ${Vulkan_LIBRARIES}
)

add_executable(vulkan_compute
    main.cpp
)

target_link_libraries(vulkan_compute PRIVATE vulkan_compute_lib)
