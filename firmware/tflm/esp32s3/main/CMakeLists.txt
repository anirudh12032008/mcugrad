set(COMMON   "${CMAKE_CURRENT_LIST_DIR}/../../../common")   # firmware/common (platform.h, hooks)
set(TFLM     "${CMAKE_CURRENT_LIST_DIR}/../../common")      # firmware/tflm/common (tflm_main.cc)
set(BOARD    "${CMAKE_CURRENT_LIST_DIR}/../../../esp32s3/main")  # unmodified mcugrad board hooks
idf_component_register(
  SRCS "${BOARD}/main.c"
       "${TFLM}/tflm_main.cc"
       "${MCUGRAD_TFLM_MODEL_DIR}/${MCUGRAD_TFLM_MODEL}_model.c"
       "${MCUGRAD_GEN_DIR}/testset.c"
  INCLUDE_DIRS . "${COMMON}" "${MCUGRAD_TFLM_MODEL_DIR}" "${MCUGRAD_GEN_DIR}"
  REQUIRES esp-tflite-micro
  PRIV_REQUIRES esp_timer esp_hw_support app_update bootloader_support heap)
target_compile_definitions(${COMPONENT_LIB} PRIVATE
  BENCH_BOARD="esp32s3"
  TFLM_MODEL_H="${MCUGRAD_TFLM_MODEL}_model.h")
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra)
