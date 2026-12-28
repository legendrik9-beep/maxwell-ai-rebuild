cmake_minimum_required(VERSION 3.18)
project(maxwell_llm LANGUAGES C CXX)

include(CheckLanguage)
check_language(CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Hard constraint (AGENTS.md): Host CPU is Intel i5-2500K (Sandy Bridge: SSE4.2 + AVX1 + POPCNT + AES).
# NEVER pass -mavx2, -mfma, or -mbmi2.
set(MXW_HOST_ARCH "sandybridge" CACHE STRING "Host CPU -march target (default: sandybridge; no AVX2/FMA)")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-O3> $<$<COMPILE_LANGUAGE:C,CXX>:-Wall> $<$<COMPILE_LANGUAGE:C,CXX>:-Wextra> $<$<COMPILE_LANGUAGE:C,CXX>:-Wpedantic>)
    if(MXW_HOST_ARCH)
        add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-march=${MXW_HOST_ARCH}>)
    endif()
endif()

find_package(Threads REQUIRED)

add_library(mxw_common STATIC
    src/common/mxw_loader.cpp
    src/common/tokenizer.cpp
)
target_include_directories(mxw_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(mxw_cpu STATIC
    src/cpu/cpu_engine.cpp
)
target_link_libraries(mxw_cpu PUBLIC mxw_common Threads::Threads)
target_include_directories(mxw_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_cpu_ref
    tests/test_cpu_ref.cpp
)
target_link_libraries(test_cpu_ref PRIVATE mxw_cpu mxw_common)

add_executable(test_lfm3_cpu
    tests/test_lfm3_cpu.cpp
)
target_link_libraries(test_lfm3_cpu PRIVATE mxw_cpu mxw_common)

add_executable(test_qwen35_cpu
    tests/test_qwen35_cpu.cpp
)
target_link_libraries(test_qwen35_cpu PRIVATE mxw_cpu mxw_common)

# ---- CUDA targets (Agent-CUDA). sm_50 only; host flags stay free of -mavx2/-mfma/-mbmi2.
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_ARCHITECTURES 50)
    add_library(mxw_cuda_kernels STATIC src/cuda/kernels.cu src/cuda/kernels_v3.cu src/cuda/kernels_qwen35.cu)
    target_include_directories(mxw_cuda_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda)
    target_compile_options(mxw_cuda_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_50 -lineinfo>)
    add_executable(test_cuda_kernels tests/test_cuda_kernels.cu)
    target_link_libraries(test_cuda_kernels PRIVATE mxw_cuda_kernels)
    target_compile_options(test_cuda_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_50>)
    add_executable(test_cuda_kernels_v3 tests/test_cuda_kernels_v3.cu)
    target_link_libraries(test_cuda_kernels_v3 PRIVATE mxw_cuda_kernels mxw_common)
    target_compile_options(test_cuda_kernels_v3 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_50>)
    add_executable(test_cuda_qwen35_ops tests/test_cuda_qwen35_ops.cu)
    target_link_libraries(test_cuda_qwen35_ops PRIVATE mxw_cuda_kernels mxw_common)
    target_compile_options(test_cuda_qwen35_ops PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_50>)

    # Stage B2: full CUDA engine + verification against the CPU reference
    find_package(CUDAToolkit REQUIRED)
    add_library(mxw_cuda_engine STATIC src/cuda/engine_cuda.cu src/cuda/engine_qwen35.cu)
    target_include_directories(mxw_cuda_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda)
    target_compile_definitions(mxw_cuda_engine PUBLIC MXW_ENABLE_CUDA=1)
    target_compile_options(mxw_cuda_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_50 -lineinfo>)
    target_link_libraries(mxw_cuda_engine PUBLIC mxw_cuda_kernels CUDA::cudart)
    add_executable(test_cuda_engine tests/test_cuda_engine.cpp)
    target_link_libraries(test_cuda_engine PRIVATE mxw_cuda_engine mxw_cpu mxw_common CUDA::cudart)
    add_executable(test_lfm3_cuda tests/test_lfm3_cuda.cpp)
    target_link_libraries(test_lfm3_cuda PRIVATE mxw_cuda_engine mxw_cpu mxw_common CUDA::cudart)
    add_executable(test_qwen35_cuda tests/test_qwen35_cuda.cpp)
    target_link_libraries(test_qwen35_cuda PRIVATE mxw_cuda_engine mxw_cpu mxw_common CUDA::cudart)
endif()

# ---- Phase 5B: lightweight Chat & Inference CLI
add_executable(mxw_chat src/cli/main.cpp)
target_link_libraries(mxw_chat PRIVATE mxw_cpu mxw_common)
if(CMAKE_CUDA_COMPILER)
    target_link_libraries(mxw_chat PRIVATE mxw_cuda_engine CUDA::cudart)
endif()

# ---- v1.1: reproducible Perplexity Harness
add_executable(eval_ppl tests/eval_ppl.cpp)
target_link_libraries(eval_ppl PRIVATE mxw_cpu mxw_common)
if(CMAKE_CUDA_COMPILER)
    target_link_libraries(eval_ppl PRIVATE mxw_cuda_engine CUDA::cudart)
endif()
