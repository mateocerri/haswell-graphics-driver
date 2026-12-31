cmake_minimum_required(VERSION 3.20)
project(hsw-umd LANGUAGES C CXX)

if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "hsw-umd builds with MSVC for 64-bit Windows only.")
endif()

add_compile_options(/W3)
add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
# Programs go straight into the build directory with every generator.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")

# Kernel interface and Gen7.5 hardware code.
add_library(hsw STATIC
    src/kmt/hsw_kmt.c
    src/hw/gen75/codegen.c
    src/hw/gen75/compute.c
    src/hw/gen75/render.c)
target_link_libraries(hsw PUBLIC gdi32)

add_executable(probe src/kmt/probe.c)
target_link_libraries(probe PRIVATE gdi32)

add_executable(draw src/kmt/draw.c)
target_link_libraries(draw PRIVATE hsw)

add_executable(compute src/kmt/compute_test.c)
target_link_libraries(compute PRIVATE hsw)

# Research tools that observe and replay Intel's driver.
add_executable(capture tools/capture.cpp)
target_link_libraries(capture PRIVATE d3d12 d3dcompiler)

add_executable(replay src/kmt/replay.c src/kmt/snapshot.c)
target_link_libraries(replay PRIVATE hsw)

add_executable(eu_test tests/eu_test.c)
add_executable(compiler_test tests/compiler_test.c)
target_link_libraries(compiler_test PRIVATE hsw)
add_executable(math_test tests/math_test.c)
target_link_libraries(math_test PRIVATE hsw)

# SPIR-V front end. Its headers and glslang come from tools\fetch-deps.ps1.
set(DEPS ${CMAKE_SOURCE_DIR}/third_party)
if(EXISTS ${DEPS}/SPIRV-Headers/include AND EXISTS ${DEPS}/glslang/bin/glslang.exe)
    set(HAVE_SPIRV TRUE)
    set(SHADER_DIR ${CMAKE_BINARY_DIR}/shaders)
    file(MAKE_DIRECTORY ${SHADER_DIR})
    set(SPIRV_FILES)
    foreach(name arithmetic collatz primes grid full math buffers divide shared atomics vectors calls matrices switch)
        set(src ${CMAKE_SOURCE_DIR}/tests/shaders/${name}.comp)
        add_custom_command(OUTPUT ${SHADER_DIR}/${name}.spv
            COMMAND ${DEPS}/glslang/bin/glslang.exe -V --quiet ${src} -o ${SHADER_DIR}/${name}.spv
            DEPENDS ${src} VERBATIM)
        list(APPEND SPIRV_FILES ${SHADER_DIR}/${name}.spv)
    endforeach()
    # the same shaders with workgroups large enough to need SIMD16
    foreach(variant "switch|-DSIZE=1024" "matrices|-DSIZE=1024" "calls|-DSIZE=1024" "vectors|-DSIZE=1024" "shared_one|-DSIZE=8" "shared|-DSIZE=1024" "atomics|-DSIZE=1024" "divide|-DSIZE=1024" "math|-DSIZE=1024" "collatz|-DSIZE=1024" "grid|-DLX=13u -DLY=9u -DLZ=7u")
        string(REGEX REPLACE "\\|.*" "" name "${variant}")
        string(REGEX REPLACE "^[^|]*\\|" "" defines "${variant}")
        separate_arguments(defines)
        if(name STREQUAL "shared_one")
            set(src ${CMAKE_SOURCE_DIR}/tests/shaders/shared.comp)
            set(out ${SHADER_DIR}/shared_one.spv)
        else()
            set(src ${CMAKE_SOURCE_DIR}/tests/shaders/${name}.comp)
            set(out ${SHADER_DIR}/${name}_wide.spv)
        endif()
        add_custom_command(OUTPUT ${out}
            COMMAND ${DEPS}/glslang/bin/glslang.exe -V --quiet ${defines} ${src} -o ${out}
            DEPENDS ${src} VERBATIM)
        list(APPEND SPIRV_FILES ${out})
    endforeach()
    add_custom_target(shaders DEPENDS ${SPIRV_FILES})

    add_executable(spirv_test tests/spirv_test.c src/compiler/spirv_ir.c)
    target_include_directories(spirv_test PRIVATE ${DEPS}/SPIRV-Headers/include)
    target_compile_definitions(spirv_test PRIVATE SHADER_DIR="${SHADER_DIR}")
    target_link_libraries(spirv_test PRIVATE hsw)
    add_dependencies(spirv_test shaders)

    # The Vulkan driver, and a test program that loads it directly.
    if(EXISTS ${DEPS}/Vulkan-Headers/include)
        add_library(hsw_vulkan SHARED src/vulkan/hsw_vulkan.c src/compiler/spirv_ir.c)
        target_include_directories(hsw_vulkan PRIVATE ${DEPS}/SPIRV-Headers/include ${DEPS}/Vulkan-Headers/include)
        target_link_libraries(hsw_vulkan PRIVATE hsw)
        set_target_properties(hsw_vulkan PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${CMAKE_BINARY_DIR}>)
        file(WRITE ${CMAKE_BINARY_DIR}/hsw_vulkan.json
            "{ \"file_format_version\": \"1.0.0\",\n  \"ICD\": { \"library_path\": \".\\\\hsw_vulkan.dll\", \"api_version\": \"1.0.0\" } }\n")

        add_executable(vulkan_test tests/vulkan_test.c)
        target_include_directories(vulkan_test PRIVATE ${DEPS}/Vulkan-Headers/include)
        target_compile_definitions(vulkan_test PRIVATE SHADER_DIR="${SHADER_DIR}")
        add_dependencies(vulkan_test hsw_vulkan shaders)
    endif()
else()
    message(STATUS "SPIR-V front end skipped: run tools/fetch-deps.ps1 to enable it")
endif()

# ctest runs only what needs no GPU. The GPU tests are run by hand through
# tools/run-safe.ps1.
enable_testing()
add_test(NAME eu_encoding COMMAND eu_test)
add_test(NAME compiler_offline COMMAND compiler_test 2000)
if(HAVE_SPIRV)
    add_test(NAME spirv_shaders COMMAND spirv_test)
endif()
