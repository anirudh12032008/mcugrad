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
    GIT_TAG main
    GIT_SHALLOW TRUE
    ${_ptm_exclude})
  FetchContent_MakeAvailable(pico_tflmicro)
endif()

# pico-tflmicro compiles every kernel, and detection_postprocess.cpp instantiates the
# flatbuffer *writer* templates, which its vendored flatbuffers cannot compile with
# arm-none-eabi-g++ 15 (pico-tflmicro pins 13.3). We never register that kernel -- see
# TFLM_OPS in models/<model>_model.h -- so drop the one source instead of pinning a compiler.
get_target_property(_tflm_srcs pico-tflmicro SOURCES)
list(FILTER _tflm_srcs EXCLUDE REGEX "detection_postprocess")
set_target_properties(pico-tflmicro PROPERTIES SOURCES "${_tflm_srcs}")

add_executable(mcugrad_tflm_bench
  ../../rp2040/main.c                       # unmodified mcugrad board hooks
  ../common/tflm_main.cc
  ${MCUGRAD_TFLM_MODEL_DIR}/${MCUGRAD_TFLM_MODEL}_model.c
  ${MCUGRAD_GEN_DIR}/testset.c)

target_include_directories(mcugrad_tflm_bench PRIVATE
  ../../common ${MCUGRAD_TFLM_MODEL_DIR} ${MCUGRAD_GEN_DIR})
target_compile_definitions(mcugrad_tflm_bench PRIVATE
  BENCH_BOARD="rp2040"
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
