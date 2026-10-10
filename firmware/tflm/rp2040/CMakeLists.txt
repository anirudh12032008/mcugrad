cmake_minimum_required(VERSION 3.13)

# TFLite Micro baseline (M8) on RP2040. Mirrors firmware/rp2040/CMakeLists.txt exactly --
# same board hooks (../../rp2040/main.c), same flags, same UART contract -- so the only
# difference measured against the mcugrad build is the runtime.
#
#   cmake -B build -DPICO_SDK_PATH=$HOME/pico-sdk \
#         -DMCUGRAD_TFLM_MODEL=mnist_cnn
#   cmake --build build -j
#
# TFLM comes from raspberrypi/pico-tflmicro (a vendored TFLM tree with a pico-sdk CMake
# wrapper). Set -DPICO_TFLMICRO_PATH=/path/to/pico-tflmicro to use a local checkout instead
# of fetching it.

set(MCUGRAD_TFLM_MODEL "mnist_cnn" CACHE STRING "model name under ../models")
set(MCUGRAD_TFLM_MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../models" CACHE PATH "dir with <model>_model.[ch]")
set(MCUGRAD_GEN_DIR "${CMAKE_CURRENT_LIST_DIR}/../../generated/${MCUGRAD_TFLM_MODEL}" CACHE PATH "mcugrad codegen dir: testset.[ch] shared with the mcugrad build")
set(PICO_TFLMICRO_PATH "" CACHE PATH "local raspberrypi/pico-tflmicro checkout (empty = FetchContent)")
set(PICO_BOARD pico CACHE STRING "pico board")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)   # -O3
endif()

include(${CMAKE_CURRENT_LIST_DIR}/../../rp2040/pico_sdk_import.cmake)
project(mcugrad_tflm_bench C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)   # current TFLM needs C++17
pico_sdk_init()

# EXCLUDE_FROM_ALL: pico-tflmicro's CMakeLists also defines ~200 of its own kernel test
# executables. Without this a plain `cmake --build` builds all of them.
if(PICO_TFLMICRO_PATH)
  add_subdirectory(${PICO_TFLMICRO_PATH} pico-tflmicro-build EXCLUDE_FROM_ALL)
else()
  include(FetchContent)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
    set(_ptm_exclude EXCLUDE_FROM_ALL)
  endif()
  FetchContent_Declare(pico_tflmicro
    GIT_REPOSITORY https://github.com/raspberrypi/pico-tflmicro.git
    GIT_TAG dfea53b977f131dc50d7060568ad4fd355d4d71e   # main as of 2026-10-10 (SPEC: dfea53b)
    ${_ptm_exclude})   # no GIT_SHALLOW: a shallow clone cannot check out a commit sha
  FetchContent_MakeAvailable(pico_tflmicro)
endif()

# pico-tflmicro compiles every kernel, and detection_postprocess.cpp instantiates the
# flatbuffer *writer* templates, which its vendored flatbuffers cannot compile with
# arm-none-eabi-g++ 15 (pico-tflmicro pins 13.3). We never register that kernel -- see
# TFLM_OPS in models/<model>_model.h -- so drop the one source instead of pinning a compiler.
get_target_property(_tflm_srcs pico-tflmicro SOURCES)
list(FILTER _tflm_srcs EXCLUDE REGEX "detection_postprocess")
set_target_properties(pico-tflmicro PROPERTIES SOURCES "${_tflm_srcs}")

# TFLM_KERNELS=reference: TFLM's portable reference int8 kernels instead of CMSIS-NN, so the
# on-device latency can separate interpreter overhead from kernel quality. pico-tflmicro ships
# only the cmsis_nn/ variants of these ops, so the reference .cc files are fetched from
# upstream tflite-micro at 87d5152 (2024-12-23), the head pico-tflmicro dfea53b synced from:
# its conv/depthwise_conv/fully_connected/pooling _common.cpp and .h are byte-identical to
# that commit's modulo the sync's CMSIS_NN->ARDUINO / .cc->.cpp rewrites. Every cmsis_nn/
# source is dropped, so any arm_* call left would fail to link. Our models register nothing
# else that cmsis_nn/ provided (add, mul, softmax, svdf, ... are unused; see TFLM_OPS).
set(TFLM_KERNELS "optimized" CACHE STRING "optimized (CMSIS-NN) | reference (portable TFLM C)")
if(TFLM_KERNELS STREQUAL "reference")
  list(FILTER _tflm_srcs EXCLUDE REGEX "/kernels/cmsis_nn/")
  set_target_properties(pico-tflmicro PROPERTIES SOURCES "${_tflm_srcs}")
  set(_ref_commit 87d5152c92a6677d93c53877dcdea51614d3019a)
  foreach(_k
      conv:a7e43fd79f9f6628c58eb3f4d44b3e051b2b0a482b6362bcd09c8761deeec4bd
      depthwise_conv:b809cf4816b1d9deed9b856c14e5080fbbfbd3935ca37721d2d1cc4d7597dc0d
      fully_connected:d3aecaca3a30e76c0fd3aa9319b32f6896d20468d74260093d7ed73429a3d0bb
      pooling:327f4f757c7c8862c75c8fdf9ee8113251304e45f7ecd2227e2348d857885cce)
    string(REPLACE ":" ";" _k "${_k}")
    list(GET _k 0 _name)
    list(GET _k 1 _sha)
    set(_dst ${CMAKE_BINARY_DIR}/tflm_reference_kernels/${_name}.cc)
    file(DOWNLOAD
      https://raw.githubusercontent.com/tensorflow/tflite-micro/${_ref_commit}/tensorflow/lite/micro/kernels/${_name}.cc
      ${_dst} EXPECTED_HASH SHA256=${_sha} TLS_VERIFY ON)
    target_sources(pico-tflmicro PRIVATE ${_dst})
  endforeach()
elseif(NOT TFLM_KERNELS STREQUAL "optimized")
  message(FATAL_ERROR "TFLM_KERNELS must be optimized or reference, got '${TFLM_KERNELS}'")
endif()

add_executable(mcugrad_tflm_bench
  ../../rp2040/main.c                       # unmodified mcugrad board hooks
  ../common/tflm_main.cc
  ${MCUGRAD_TFLM_MODEL_DIR}/${MCUGRAD_TFLM_MODEL}_model.c
  ${MCUGRAD_GEN_DIR}/testset.c)

target_include_directories(mcugrad_tflm_bench PRIVATE
  ../../common ${MCUGRAD_TFLM_MODEL_DIR} ${MCUGRAD_GEN_DIR})
set(BENCH_RUNS 5 CACHE STRING "timed passes over the test set")   # never via CMAKE_C_FLAGS
target_compile_definitions(mcugrad_tflm_bench PRIVATE
  BENCH_BOARD="rp2040"
  BENCH_RUNS=${BENCH_RUNS}
  TFLM_KERNELS_NAME="${TFLM_KERNELS}"   # printed as MCUGRAD_RESULT tflm_kernels=...
  TFLM_MODEL_H="${MCUGRAD_TFLM_MODEL}_model.h"
  PICO_STACK_SIZE=0x1000
  PICO_STDIO_USB_CONNECT_WAIT_TIMEOUT_MS=3000)
# Tighten the arena once the board (or the host build) has reported arena_used_bytes.
set(MCUGRAD_TFLM_ARENA_BYTES "" CACHE STRING "override TFLM_ARENA_BYTES (default: from <model>_model.h)")
if(MCUGRAD_TFLM_ARENA_BYTES)
  target_compile_definitions(mcugrad_tflm_bench PRIVATE TFLM_ARENA_BYTES=${MCUGRAD_TFLM_ARENA_BYTES})
endif()
target_compile_options(mcugrad_tflm_bench PRIVATE -Wall -Wextra)
target_link_libraries(mcugrad_tflm_bench pico_stdlib hardware_clocks pico-tflmicro)

pico_enable_stdio_usb(mcugrad_tflm_bench 1)
pico_enable_stdio_uart(mcugrad_tflm_bench 1)
pico_add_extra_outputs(mcugrad_tflm_bench)   # .uf2, .map, .bin
