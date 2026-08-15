cmake_minimum_required(VERSION 3.14)
project(NeuralNetworkCpp LANGUAGES CXX)

# Require C++17 standard for cross-platform compliance
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable compiler warnings cross-platform
if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Include project headers from the include directory
include_directories(include)

# Define the neural network executable
add_executable(neural_net src/neural_net.cpp src/data_prep.cpp)
add_executable(omnibus_lrt src/omnibus_lrt.cpp src/data_prep.cpp)

# Print configuration summary
message(STATUS "Configured ${PROJECT_NAME} (C++17) on ${CMAKE_SYSTEM_NAME} (${CMAKE_SYSTEM_PROCESSOR})")
