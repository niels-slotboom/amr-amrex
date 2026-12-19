cmake_minimum_required(VERSION 3.28)

project(AmrAMReX VERSION 0.1.0 LANGUAGES CXX CUDA)



# Output directories
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

set(CMAKE_BUILD_TYPE Release)

# Global C++ Standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA Architecture Configuration
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "" FORCE)
set(AMReX_CUDA_ARCH 8.9 CACHE STRING "" FORCE)

# AMReX Configuration Options
set(AMReX_SPACEDIM 3 CACHE STRING "AMReX Space Dimension" FORCE)
set(AMReX_CUDA ON CACHE BOOL "Enable CUDA in AMReX" FORCE)
set(AMReX_GPU_BACKEND CUDA CACHE STRING "AMReX GPU Backend" FORCE)
set(AMReX_ENABLE_TESTS OFF CACHE BOOL "Disable AMReX Tests" FORCE)
set(AMReX_SETUP_COMPILER_FLAGS OFF CACHE BOOL "Disable internal AMReX compiler flag setup" FORCE)

# -!!!- CRITICAL: Prevent CMake from injecting fatbinary rules globally
# This is necessary because CMake is too stupid to use fatbin correctly 
# if not using an nvcc + xcomp split compilation setup
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)
set(CMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
set(AMReX_CUDA_RDC OFF CACHE BOOL "Disable RDC for pure Clang toolchain" FORCE)

# Fetch AMReX
include(FetchContent)
FetchContent_Declare(
    amrex
    GIT_REPOSITORY https://github.com/AMReX-Codes/amrex.git
    GIT_TAG        development
)
FetchContent_MakeAvailable(amrex)

FetchContent_Declare(
    treesap
    GIT_REPOSITORY https://github.com/niels-slotboom/treesap.git
    GIT_TAG        main
)
FetchContent_MakeAvailable(treesap)

find_package(Boxer REQUIRED)

add_subdirectory(src/boxer-test)
# add_subdirectory(src/wave-eqn)
# add_subdirectory(src/non-linear)
# add_subdirectory(src/grad-div)
add_subdirectory(src/amr-learning)