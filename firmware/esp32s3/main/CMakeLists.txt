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
# -O3 follows IDF's -O2 on the command line and wins, for every TU here including model.c:
# the same level the esp-tflite-micro component forces on itself (SPEC section 3.4).
target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
# Extra compile definitions, empty by default. bench/run_emulated.py passes
#   -DMCUGRAD_EXTRA_DEFS="BENCH_RUNS=1;BENCH_DUMP_ARGMAX;..."   (its ESP_DEFS)
# for the QEMU runs (results/notes/emulation.md); a plain `idf.py build` is unchanged.
if(MCUGRAD_EXTRA_DEFS)
  target_compile_definitions(${COMPONENT_LIB} PRIVATE ${MCUGRAD_EXTRA_DEFS})
endif()
