cmake_minimum_required(VERSION 3.20)
project(tilelang_parallel_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Apple Silicon optimization
if(APPLE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -mcpu=apple-m1")
endif()

add_executable(bench_pass_pipeline bench_pass_pipeline.cpp)
target_link_libraries(bench_pass_pipeline PRIVATE pthread)
