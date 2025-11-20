cmake_minimum_required(VERSION 3.20)

project(vk_compute_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

if(ANDROID)
    find_library(VULKAN_LIB vulkan REQUIRED)
else()
    find_package(Vulkan REQUIRED)
endif()

file(GLOB SRC_FILES src/*.cpp)

add_library(Vk_Compute STATIC ${SRC_FILES})

target_include_directories(Vk_Compute PUBLIC include)

if(DEFINED ENV{VULKAN_SDK})
    message(STATUS "Using VULKAN_SDK include: $ENV{VULKAN_SDK}/include")
    target_include_directories(Vk_Compute PUBLIC $ENV{VULKAN_SDK}/include)
endif()

if(ANDROID)
    target_link_libraries(Vk_Compute PUBLIC ${VULKAN_LIB})
else()
    target_link_libraries(Vk_Compute PUBLIC Vulkan::Vulkan)
endif()

add_executable(Simple demo/Simple.cpp)
target_link_libraries(Simple PRIVATE Vk_Compute)

add_executable(MatMul demo/MatMul.cpp)
target_link_libraries(MatMul PRIVATE Vk_Compute)

add_executable(CoopTest demo/CoopTest.cpp)
target_link_libraries(CoopTest PRIVATE Vk_Compute)

add_executable(Peak demo/Peak.cpp)
target_link_libraries(Peak PRIVATE Vk_Compute)

