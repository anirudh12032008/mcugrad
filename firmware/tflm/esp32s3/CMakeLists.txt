cmake_minimum_required(VERSION 3.16)
# TFLite Micro baseline (M8) on ESP32-S3. Mirrors firmware/esp32s3/CMakeLists.txt; TFLM comes
# from the esp-tflite-micro managed component (see main/idf_component.yml).
#
#   . ~/esp/esp-idf/export.sh
#   idf.py set-target esp32s3
#   idf.py -DMCUGRAD_TFLM_MODEL=mnist_cnn build
set(MCUGRAD_TFLM_MODEL "mnist_cnn" CACHE STRING "model name under ../models")
set(MCUGRAD_TFLM_MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../models" CACHE PATH "dir with <model>_model.[ch]")
set(MCUGRAD_GEN_DIR "${CMAKE_CURRENT_LIST_DIR}/../../generated/${MCUGRAD_TFLM_MODEL}" CACHE PATH "mcugrad codegen dir: testset.[ch] shared with the mcugrad build")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(mcugrad_tflm_bench)
