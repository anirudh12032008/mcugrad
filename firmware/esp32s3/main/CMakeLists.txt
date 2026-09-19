set(COMMON "${CMAKE_CURRENT_LIST_DIR}/../../common")
idf_component_register(
  SRCS main.c
       "${COMMON}/bench_main.c"
       "${MCUGRAD_MODEL_DIR}/model.c"
       "${MCUGRAD_MODEL_DIR}/testset.c"
  INCLUDE_DIRS . "${COMMON}" "${MCUGRAD_MODEL_DIR}"
  PRIV_REQUIRES esp_timer esp_hw_support app_update bootloader_support heap)
target_compile_definitions(${COMPONENT_LIB} PRIVATE BENCH_BOARD="esp32s3")
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra)
