cmake_minimum_required(VERSION 3.24)

# Parameter defaults
if(NOT DEFINED ARCH)
    set(ARCH "universal")
endif()
if(NOT DEFINED COMP)
    set(COMP "clang")
endif()
if(NOT DEFINED PGO)
    set(PGO OFF)
endif()
if(NOT DEFINED BUILD)
    set(BUILD "release")
endif()
if(NOT DEFINED TUNE)
    set(TUNE OFF)
endif()

string(TOLOWER "${BUILD}" BUILD_LOWER)
if(BUILD_LOWER STREQUAL "debug")
    set(CONFIG_TYPE "Debug")
elseif(BUILD_LOWER STREQUAL "release")
    set(CONFIG_TYPE "Release")
else()
    message(FATAL_ERROR "BUILD must be 'release' or 'debug', got '${BUILD}'")
endif()

if(PGO AND CONFIG_TYPE STREQUAL "Debug")
    message(FATAL_ERROR "PGO cannot be used with BUILD=debug")
endif()

# Set compilers
if(COMP STREQUAL "clang")
    set(CXX_BIN "clang++")
elseif(COMP STREQUAL "gcc")
    set(CXX_BIN "g++")
else()
    message(FATAL_ERROR "COMP must be 'clang' or 'gcc'")
endif()

# Directory naming and binary identification
set(DIR_PREFIX "")
if(PGO)
    set(DIR_PREFIX "pgo-")
endif()
if(TUNE)
    set(DIR_PREFIX "tune-${DIR_PREFIX}")
endif()

set(BUILD_SUFFIX "")
if(CONFIG_TYPE STREQUAL "Debug")
    set(BUILD_SUFFIX "-debug")
endif()

set(BUILD_DIR "${CMAKE_CURRENT_LIST_DIR}/build/${DIR_PREFIX}${COMP}-${ARCH}${BUILD_SUFFIX}")

set(TARGET_NAME "plume")
set(EXE_SUFFIX "")
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
    set(EXE_SUFFIX ".exe")
endif()
set(EXE "${BUILD_DIR}/${TARGET_NAME}${EXE_SUFFIX}")

# Automatically use Ninja if installed
find_program(NINJA_BIN ninja)
set(GEN_ARGS "")
if(NINJA_BIN)
    set(GEN_ARGS "-G" "Ninja")
endif()

# ---------------------------------------------------------
# Build logic
# ---------------------------------------------------------
if(NOT PGO)
    set(CONFIG_STAMP "${BUILD_DIR}/.configured_stamp")
    set(NEED_CONFIG FALSE)
    if(NOT EXISTS "${BUILD_DIR}/CMakeCache.txt" OR NOT EXISTS "${CONFIG_STAMP}")
        set(NEED_CONFIG TRUE)
    elseif("${CMAKE_CURRENT_LIST_DIR}/CMakeLists.txt" IS_NEWER_THAN "${CONFIG_STAMP}")
        set(NEED_CONFIG TRUE)
    endif()

    set(TUNE_STR "")
    if(TUNE)
        set(TUNE_STR " | tune")
    endif()
    
    if(NEED_CONFIG)
        message(STATUS "==> Configuring [${COMP} | ${ARCH}${TUNE_STR} | ${CONFIG_TYPE}]...")
        execute_process(
            COMMAND ${CMAKE_COMMAND} -B ${BUILD_DIR} ${GEN_ARGS}
                -DCMAKE_BUILD_TYPE=${CONFIG_TYPE}
                -DCMAKE_CXX_COMPILER=${CXX_BIN}
                -DARCH=${ARCH}
                -DPGO=OFF
                -DTUNE=${TUNE}
            COMMAND_ERROR_IS_FATAL ANY
        )
        file(TOUCH "${CONFIG_STAMP}")
    endif()

    message(STATUS "==> Compiling binary [${COMP} | ${ARCH}${TUNE_STR} | ${CONFIG_TYPE}]...")
    execute_process(
        COMMAND ${CMAKE_COMMAND} --build ${BUILD_DIR} -j
        COMMAND_ERROR_IS_FATAL ANY
    )

    execute_process(
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BUILD_DIR}/compile_commands.json"
            "${CMAKE_CURRENT_LIST_DIR}/compile_commands.json"
    )
    message(STATUS "==> Built: ${EXE}")
else()
    # PGO build pipeline
    message(STATUS "\n==> [1/3] Compiling instrumented build...")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -B ${BUILD_DIR} ${GEN_ARGS}
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_CXX_COMPILER=${CXX_BIN}
            -DARCH=${ARCH}
            -DPGO=GEN
        COMMAND_ERROR_IS_FATAL ANY
    )

    execute_process(
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BUILD_DIR}/compile_commands.json"
            "${CMAKE_CURRENT_LIST_DIR}/compile_commands.json"
    )

    execute_process(
        COMMAND ${CMAKE_COMMAND} --build ${BUILD_DIR} -j
        COMMAND_ERROR_IS_FATAL ANY
    )

    message(STATUS "\n==> [2/3] Profiling via internal engine benchmark...")
    if(COMP STREQUAL "clang")
        file(GLOB OLD_PROFILES "${BUILD_DIR}/*.profraw" "${BUILD_DIR}/${TARGET_NAME}.profdata")
        if(OLD_PROFILES)
            file(REMOVE ${OLD_PROFILES})
        endif()

        set(ENV{LLVM_PROFILE_FILE} "profile-%m.profraw")

        execute_process(
            COMMAND ${EXE} bench
            WORKING_DIRECTORY "${BUILD_DIR}"
            COMMAND_ERROR_IS_FATAL ANY
        )

        file(GLOB PROFRAWS "${BUILD_DIR}/*.profraw")
        
        if(NOT PROFRAWS)
            message(FATAL_ERROR "No .profraw files were generated in ${BUILD_DIR}.")
        endif()

        execute_process(
            COMMAND llvm-profdata merge -o "${BUILD_DIR}/${TARGET_NAME}.profdata" ${PROFRAWS}
            COMMAND_ERROR_IS_FATAL ANY
        )
        file(REMOVE ${PROFRAWS})
    else()
        file(GLOB_RECURSE OLD_GCDAS "${BUILD_DIR}/*.gcda")
        if(OLD_GCDAS)
            file(REMOVE ${OLD_GCDAS})
        endif()

        execute_process(
            COMMAND ${EXE} bench
            WORKING_DIRECTORY "${BUILD_DIR}"
            COMMAND_ERROR_IS_FATAL ANY
        )
    endif()

    message(STATUS "\n==> [3/3] Compiling final optimized PGO binary...")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -B ${BUILD_DIR} -DPGO=USE
        COMMAND_ERROR_IS_FATAL ANY
    )

    execute_process(
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BUILD_DIR}/compile_commands.json"
            "${CMAKE_CURRENT_LIST_DIR}/compile_commands.json"
    )

    execute_process(
        COMMAND ${CMAKE_COMMAND} --build ${BUILD_DIR} -j
        COMMAND_ERROR_IS_FATAL ANY
    )
    message(STATUS "\n==> Optimized PGO binary ready: ${EXE}")
endif()