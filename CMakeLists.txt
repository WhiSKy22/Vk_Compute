cmake_minimum_required(VERSION 3.20)

project(vk_compute_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

if(ANDROID)
    find_library(VULKAN_LIB vulkan REQUIRED)
else()
    find_package(Vulkan REQUIRED)
endif()

add_library(Vk_Compute STATIC
    src/VkContext.cpp
    src/Tensor.cpp
    src/ComputeOp.cpp
    src/Runtime.cpp
)

target_include_directories(Vk_Compute PUBLIC include)

if(ANDROID)
    target_link_libraries(Vk_Compute PUBLIC ${VULKAN_LIB})
else()
    target_link_libraries(Vk_Compute PUBLIC Vulkan::Vulkan)
endif()

add_executable(demo main.cpp)

target_link_libraries(demo PRIVATE Vk_Compute)