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

# TFLM_KERNELS=reference: TFLM's portable reference kernels instead of ESP-NN, so the on-device
# latency can separate interpreter overhead from kernel quality. esp-nn's own Kconfig switch
# (CONFIG_NN_ANSI_C) is NOT used: it only swaps esp-nn's assembly for esp-nn's C versions
# (esp_nn_*_ansi), still behind the esp_nn/*.cc TFLM glue. Instead, undo what the component's
# CMakeLists does: drop its kernels/esp_nn/*.cc and restore the upstream kernels/*.cc it removed
# (add conv depthwise_conv fully_connected mul pooling softmax; the files ship in the component).
# -UESP_NN follows its hard-coded -DESP_NN so nothing left can take an esp-nn path.
set(TFLM_KERNELS "optimized" CACHE STRING "optimized (ESP-NN) | reference (portable TFLM C)")
if(TFLM_KERNELS STREQUAL "reference")
  idf_component_get_property(_tflm_lib espressif__esp-tflite-micro COMPONENT_LIB)
  idf_component_get_property(_tflm_dir espressif__esp-tflite-micro COMPONENT_DIR)
  get_target_property(_srcs ${_tflm_lib} SOURCES)
  list(FILTER _srcs EXCLUDE REGEX "/kernels/esp_nn/")
  foreach(_k add conv depthwise_conv fully_connected mul pooling softmax)
    list(APPEND _srcs "${_tflm_dir}/tensorflow/lite/micro/kernels/${_k}.cc")
  endforeach()
  set_target_properties(${_tflm_lib} PROPERTIES SOURCES "${_srcs}")
  target_compile_options(${_tflm_lib} PRIVATE -UESP_NN)
elseif(NOT TFLM_KERNELS STREQUAL "optimized")
  message(FATAL_ERROR "TFLM_KERNELS must be optimized or reference, got '${TFLM_KERNELS}'")
endif()
# printed as MCUGRAD_RESULT tflm_kernels=..., so a tflm and a tflm_ref log can be told apart
idf_component_get_property(_main_lib main COMPONENT_LIB)
target_compile_definitions(${_main_lib} PRIVATE TFLM_KERNELS_NAME="${TFLM_KERNELS}")
