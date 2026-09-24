cmake_minimum_required(VERSION 3.16)
# onnx2c baseline on ESP32-S3. Mirrors firmware/esp32s3/CMakeLists.txt; sdkconfig.defaults and
# partitions.csv are copies of firmware/esp32s3/'s, so the only difference from the mcugrad build
# is model.c (models/<model>/model.c #includes onnx2c's C).
#
#   . ~/esp/esp-idf/export.sh
#   idf.py -B build-mnist_cnn -DSDKCONFIG=build-mnist_cnn/sdkconfig \
#          -DMCUGRAD_ONNX2C_MODEL=mnist_cnn set-target esp32s3
#   idf.py -B build-mnist_cnn -DSDKCONFIG=build-mnist_cnn/sdkconfig \
#          -DMCUGRAD_ONNX2C_MODEL=mnist_cnn build
set(MCUGRAD_ONNX2C_MODEL "mnist_cnn" CACHE STRING "model name under ../models")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(mcugrad_onnx2c_bench)
