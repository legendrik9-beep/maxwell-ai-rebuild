cmake_minimum_required(VERSION 3.18)
project(maxwell_llm LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Hard constraint (AGENTS.md): Host CPU is Intel i5-2500K (Sandy Bridge: SSE4.2 + AVX).
# NEVER pass -mavx2, -mfma, or -mbmi2.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -Wall -Wextra -Wpedantic)
endif()

add_library(mxw_common STATIC
    src/common/mxw_loader.cpp
    src/common/tokenizer.cpp
)
target_include_directories(mxw_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(mxw_cpu STATIC
    src/cpu/cpu_engine.cpp
)
target_link_libraries(mxw_cpu PUBLIC mxw_common)
target_include_directories(mxw_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_cpu_ref
    tests/test_cpu_ref.cpp
)
target_link_libraries(test_cpu_ref PRIVATE mxw_cpu mxw_common)
