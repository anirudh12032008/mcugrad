cmake_minimum_required(VERSION 3.13)

# Where model.h/model.c/testset.h/testset.c live. Default = stub; point at the compiler output dir.
set(MCUGRAD_MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../common/stub" CACHE PATH "dir with generated model.[ch] + testset.[ch]")
set(PICO_BOARD pico CACHE STRING "pico board")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)   # -O3
endif()

include(pico_sdk_import.cmake)
project(mcugrad_bench C CXX ASM)
set(CMAKE_C_STANDARD 11)   # pico-sdk headers need C11; our own files stay C99-clean
pico_sdk_init()

add_executable(mcugrad_bench
  main.c
  ../common/bench_main.c
  ${MCUGRAD_MODEL_DIR}/model.c
  ${MCUGRAD_MODEL_DIR}/testset.c)

target_include_directories(mcugrad_bench PRIVATE ../common ${MCUGRAD_MODEL_DIR})
set(BENCH_RUNS 5 CACHE STRING "timed passes over the test set")   # never via CMAKE_C_FLAGS
target_compile_definitions(mcugrad_bench PRIVATE
  BENCH_BOARD="rp2040"
  BENCH_RUNS=${BENCH_RUNS}
  PICO_STACK_SIZE=0x1000          # whole SCRATCH_Y; painted at boot for the high-water mark
  PICO_STDIO_USB_CONNECT_WAIT_TIMEOUT_MS=3000)
target_compile_options(mcugrad_bench PRIVATE -Wall -Wextra)
target_link_libraries(mcugrad_bench pico_stdlib hardware_clocks)

pico_enable_stdio_usb(mcugrad_bench 1)
pico_enable_stdio_uart(mcugrad_bench 1)
pico_add_extra_outputs(mcugrad_bench)   # .uf2, .map, .bin
