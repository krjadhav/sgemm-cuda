cmake_minimum_required(VERSION 3.18)
project(sgemm_cuda LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(USE_CUBLAS "Validate against cuBLAS when available" ON)
option(ENABLE_LINEINFO "Emit line info for profiling" OFF)

file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS src/*.cu)

add_executable(sgemm_bench benchmark/bench.cu src/cpu_ref.cpp ${KERNEL_SOURCES})

target_include_directories(sgemm_bench PRIVATE include)

target_compile_options(sgemm_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

if(ENABLE_LINEINFO)
    target_compile_options(sgemm_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(sgemm_bench PRIVATE OpenMP::OpenMP_CXX)
endif()

if(USE_CUBLAS)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND AND TARGET CUDA::cublas)
        target_link_libraries(sgemm_bench PRIVATE CUDA::cublas)
        target_compile_definitions(sgemm_bench PRIVATE SGEMM_USE_CUBLAS=1)
        message(STATUS "cuBLAS validation enabled")
    else()
        message(STATUS "cuBLAS not found; falling back to CPU reference validation")
    endif()
endif()
