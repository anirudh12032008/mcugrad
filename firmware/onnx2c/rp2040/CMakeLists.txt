cmake_minimum_required(VERSION 3.13)

# onnx2c baseline on RP2040. Mirrors firmware/rp2040/CMakeLists.txt exactly -- same board hooks
# (../../rp2040/main.c), same bench loop (../../common/bench_main.c), same flags, same test set
# (../../generated/<model>/testset.c) -- so the only difference measured against the mcugrad
# build is model.c: onnx2c's C (models/<model>/onnx2c.c, #included by models/<model>/model.c).
#
#   cmake -B build-mnist_cnn -DPICO_SDK_PATH=$HOME/pico-sdk -DMCUGRAD_ONNX2C_MODEL=mnist_cnn
#   cmake --build build-mnist_cnn -j
#
# models/<model>/ comes first on the include path so bench_main.c sees onnx2c's model.h.
# testset.c includes "model.h" from its own directory (the mcugrad one); it only uses
# MODEL_INPUT_BYTES, which is identical in both headers.

set(MCUGRAD_ONNX2C_MODEL "mnist_cnn" CACHE STRING "model name under ../models")
set(MCUGRAD_ONNX2C_MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../models/${MCUGRAD_ONNX2C_MODEL}" CACHE PATH "bench/export_onnx.py output dir")
set(MCUGRAD_GEN_DIR "${CMAKE_CURRENT_LIST_DIR}/../../generated/${MCUGRAD_ONNX2C_MODEL}" CACHE PATH "mcugrad codegen dir: testset.[ch] shared with the mcugrad build")
set(PICO_BOARD pico CACHE STRING "pico board")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)   # -O3
endif()

include(${CMAKE_CURRENT_LIST_DIR}/../../rp2040/pico_sdk_import.cmake)
project(mcugrad_onnx2c_bench C CXX ASM)
set(CMAKE_C_STANDARD 11)
pico_sdk_init()

add_executable(mcugrad_onnx2c_bench
  ../../rp2040/main.c
  ../../common/bench_main.c
  ${MCUGRAD_ONNX2C_MODEL_DIR}/model.c
  ${MCUGRAD_GEN_DIR}/testset.c)

target_include_directories(mcugrad_onnx2c_bench PRIVATE
  ${MCUGRAD_ONNX2C_MODEL_DIR} ../../common ${MCUGRAD_GEN_DIR})
set(BENCH_RUNS 5 CACHE STRING "timed passes over the test set")   # never via CMAKE_C_FLAGS
target_compile_definitions(mcugrad_onnx2c_bench PRIVATE
  BENCH_BOARD="rp2040"
  BENCH_RUNS=${BENCH_RUNS}
  PICO_STACK_SIZE=0x1000
  PICO_STDIO_USB_CONNECT_WAIT_TIMEOUT_MS=3000)
target_compile_options(mcugrad_onnx2c_bench PRIVATE -Wall -Wextra)
target_link_libraries(mcugrad_onnx2c_bench pico_stdlib hardware_clocks m)   # onnx2c needs roundf

pico_enable_stdio_usb(mcugrad_onnx2c_bench 1)
pico_enable_stdio_uart(mcugrad_onnx2c_bench 1)
pico_add_extra_outputs(mcugrad_onnx2c_bench)   # .uf2, .map, .bin
