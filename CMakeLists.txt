cmake_minimum_required(VERSION 3.24)
project(plume VERSION 0.1.0 LANGUAGES CXX C)

# ---------------------------------------------------------
# Compiler validation
# ---------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    message(FATAL_ERROR "MSVC cannot be used because it doesn't support #embed yet. Please use Clang 19+ or GCC 15+.")

elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15.0)
        message(FATAL_ERROR 
            "GCC ${CMAKE_CXX_COMPILER_VERSION} is not supported. "
            "GCC 15.0+ is strictly required for #embed support."
        )
    endif()

elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17.0)
        message(FATAL_ERROR 
            "AppleClang ${CMAKE_CXX_COMPILER_VERSION} is not supported. "
            "Xcode 17+ (or Clang 19+) is required for #embed support."
        )
    endif()

elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.0)
        message(FATAL_ERROR 
            "Clang ${CMAKE_CXX_COMPILER_VERSION} is not supported. "
            "Clang 19.0+ is strictly required for #embed support."
        )
    endif()

else()
    message(FATAL_ERROR
        "Unsupported compiler: ${CMAKE_CXX_COMPILER_ID}. "
        "Only GCC 15.0+ and Clang 19.0+ are supported.")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Release if unconfigured
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Default build type" FORCE)
endif()

# Use ccache if available (automatically bypassed during PGO profiling)
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM AND (NOT DEFINED PGO OR PGO STREQUAL "OFF"))
    set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
endif()

# ---------------------------------------------------------
# Executable & sources
# ---------------------------------------------------------
add_executable(plume)

target_sources(plume PRIVATE
    src/main.cpp
)

# Allow #embed and #include to resolve relative to project root and src/
target_include_directories(plume PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR} 
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    target_link_libraries(plume PRIVATE stdc++exp)
endif()

# ---------------------------------------------------------
# Architecture target
# ---------------------------------------------------------
set(ARCH "native" CACHE STRING "Target architecture: native, avx2, avx512, vnni, apple-silicon")

if(ARCH STREQUAL "native")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
        set(ARCH_FLAGS -mcpu=native)
    else()
        set(ARCH_FLAGS -march=native)
    endif()
elseif(ARCH STREQUAL "avx2")
    set(ARCH_FLAGS -march=x86-64-v3)
elseif(ARCH STREQUAL "avx512")
    set(ARCH_FLAGS -march=x86-64-v4)
elseif(ARCH STREQUAL "vnni")
    set(ARCH_FLAGS -march=x86-64-v3 -mavxvnni)
elseif(ARCH STREQUAL "apple-silicon")
    set(ARCH_FLAGS -mcpu=apple-m1)
else()
    message(FATAL_ERROR "Unsupported ARCH: ${ARCH}")
endif()

target_compile_options(plume PRIVATE ${ARCH_FLAGS})
target_link_options(plume PRIVATE ${ARCH_FLAGS})

# ---------------------------------------------------------
# Compiler flags & options
# ---------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Silence C23 #embed extension warning in C++23 mode
    target_compile_options(plume PRIVATE -Wno-c23-extensions)
    if(NOT APPLE AND NOT WIN32)
        target_link_options(plume PRIVATE "-fuse-ld=lld")
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Silence C++26 #embed extension warning in C++23 mode and class-memaccess warning
    target_compile_options(plume PRIVATE -Wno-c++26-extensions -Wno-class-memaccess)
    target_compile_options(plume PRIVATE
        $<$<CONFIG:Release>:--param=inline-unit-growth=100>
        $<$<CONFIG:Release>:--param=max-inline-insns-auto=100>
        $<$<CONFIG:Release>:--param=early-inlining-insns=100>
    )
endif()

# Strip RTTI and exceptions
target_compile_options(plume PRIVATE -fno-exceptions -fno-rtti)

# Strict warnings
target_compile_options(plume PRIVATE
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
    -Wnon-virtual-dtor -Wno-missing-field-initializers -Wno-missing-braces
    -Wold-style-cast -Wdouble-promotion -Wcast-align -Wimplicit-fallthrough
    -Wunreachable-code -Wnull-dereference -Wundef -Wunused-macros
    -Wextra-semi -Wzero-as-null-pointer-constant -Wsuggest-override
)

# Optimization levels
target_compile_options(plume PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-DNDEBUG>
    $<$<CONFIG:Release>:-fomit-frame-pointer>
    $<$<CONFIG:Debug>:-O0>
    $<$<CONFIG:Debug>:-g3>
)

# Link-time optimization (LTO)
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_ok)
if(ipo_ok)
    set_target_properties(plume PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# ---------------------------------------------------------
# Profile-guided optimization (PGO)
# ---------------------------------------------------------
set(PGO "OFF" CACHE STRING "PGO state: OFF, GEN, USE")

if(PGO STREQUAL "GEN")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(plume PRIVATE -fprofile-instr-generate)
        target_link_options(plume PRIVATE -fprofile-instr-generate)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        target_compile_options(plume PRIVATE -fprofile-generate)
        target_link_options(plume PRIVATE -fprofile-generate)
    endif()
elseif(PGO STREQUAL "USE")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(plume PRIVATE -fprofile-instr-use=${CMAKE_BINARY_DIR}/plume.profdata)
        target_link_options(plume PRIVATE -fprofile-instr-use=${CMAKE_BINARY_DIR}/plume.profdata)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        target_compile_options(plume PRIVATE -fprofile-use -fprofile-correction)
        target_link_options(plume PRIVATE -fprofile-use -fprofile-correction)
    endif()
endif()