cmake_minimum_required(VERSION 3.20)
project(hydraulic_master_itm VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ITM_ENABLE_CUDA "Enable NVIDIA CUDA GPU kernels" OFF)
option(ITM_ENABLE_OPENMP "Enable OpenMP multi-threading for CPU backend" ON)
option(ITM_BUILD_TESTS "Build C++ unit and verification tests" ON)

set(ITM_GPU_SOURCES gpu/cuda/fvm_kernels.cu)
if(ITM_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set_source_files_properties(gpu/cuda/fvm_kernels.cu PROPERTIES LANGUAGE CUDA)
else()
    # Compile the fallback host path as standard C++ when CUDA is disabled
    set_source_files_properties(gpu/cuda/fvm_kernels.cu PROPERTIES LANGUAGE CXX)
endif()

add_library(itm_core SHARED
    core/src/solver.cpp
    core/src/c_api.cpp
    ${ITM_GPU_SOURCES}
)

target_include_directories(itm_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/core/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/include
)

if(ITM_ENABLE_CUDA)
    target_compile_definitions(itm_core PRIVATE ITM_HAS_CUDA)
endif()

if(ITM_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(itm_core PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(itm_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ITM_BUILD_TESTS)
    enable_testing()
    add_executable(test_itm_core core/tests/test_itm_core.cpp)
    target_link_libraries(test_itm_core PRIVATE itm_core)
    add_test(NAME test_itm_core COMMAND test_itm_core)
endif()
