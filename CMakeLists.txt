cmake_minimum_required(VERSION 3.20)
project(byte_wm VERSION 0.1.0 LANGUAGES CXX)

add_library(byte_wm INTERFACE)
add_library(byte_wm::byte_wm ALIAS byte_wm)
target_compile_features(byte_wm INTERFACE cxx_std_17)
target_include_directories(byte_wm INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

option(BYTE_WM_BUILD_TESTS "Build the byte_wm test suite" ${PROJECT_IS_TOP_LEVEL})
option(BYTE_WM_RUN_AVX512_TEST "Register AVX-512 test with CTest (requires AVX-512 CPU)" OFF)
option(BYTE_WM_BUILD_GBENCH "Build the Google Benchmark suite" OFF)
option(BYTE_WM_BUILD_SDSL "Build the sdsl-lite baseline benchmark (requires BYTE_WM_BUILD_GBENCH)" OFF)

if(BYTE_WM_BUILD_TESTS)
    include(CTest)
    if(BUILD_TESTING)
        foreach(variant IN ITEMS default sse4 avx512)
            if(variant STREQUAL "default")
                set(target test_byte_wm)
                set(def "")
            else()
                string(TOUPPER "${variant}" upper)
                set(target "test_byte_wm_${variant}")
                set(def "BYTE_WM_SIMD_${upper}")
            endif()

            add_executable(${target} tests/test_byte_wm.cpp)
            target_link_libraries(${target} PRIVATE byte_wm::byte_wm)
            if(def)
                target_compile_definitions(${target} PRIVATE ${def})
            endif()
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
            endif()
            if(NOT variant STREQUAL "avx512" OR BYTE_WM_RUN_AVX512_TEST)
                add_test(NAME ${target} COMMAND ${target})
            endif()
        endforeach()
    endif()
endif()

if(BYTE_WM_BUILD_GBENCH)
    find_package(benchmark QUIET)
    if(NOT benchmark_FOUND)
        include(FetchContent)
        set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
        set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
        set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googlebenchmark
            GIT_REPOSITORY https://github.com/google/benchmark.git
            GIT_TAG v1.9.1
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googlebenchmark)
    endif()

    foreach(backend IN ITEMS avx2 avx512 sse4)
        string(TOUPPER "${backend}" upper)
        set(target "gbench_byte_wm_${backend}")
        add_executable(${target} bench/gbench_byte_wm.cpp)
        target_link_libraries(${target} PRIVATE byte_wm::byte_wm benchmark::benchmark)
        target_compile_definitions(${target} PRIVATE "BYTE_WM_SIMD_${upper}")
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -falign-functions=64)
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_compile_options(${target} PRIVATE -falign-loops=32 -falign-jumps=32)
        endif()
    endforeach()

    if(BYTE_WM_BUILD_SDSL)
        include(FetchContent)
        set(SDSL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(SDSL_BUILD_TUTORIAL OFF CACHE BOOL "" FORCE)
        set(SDSL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            sdsl-lite
            GIT_REPOSITORY https://github.com/xxsds/sdsl-lite.git
            GIT_TAG 7696536affb18144db909e8cf8f7eafef1431b6c
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(sdsl-lite)

        add_executable(gbench_sdsl bench/gbench_sdsl.cpp)
        target_link_libraries(gbench_sdsl PRIVATE sdsl-lite::sdsl-lite benchmark::benchmark)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(gbench_sdsl PRIVATE -O3 -march=native -Wall -Wextra)
        endif()
    endif()
endif()
