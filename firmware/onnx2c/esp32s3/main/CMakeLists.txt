set(MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../../models/${MCUGRAD_ONNX2C_MODEL}")  # onnx2c model.[ch]
set(GEN_DIR   "${CMAKE_CURRENT_LIST_DIR}/../../../generated/${MCUGRAD_ONNX2C_MODEL}")  # testset.c
set(COMMON    "${CMAKE_CURRENT_LIST_DIR}/../../../common")
set(BOARD     "${CMAKE_CURRENT_LIST_DIR}/../../../esp32s3/main")   # unmodified mcugrad board hooks
# MODEL_DIR first: bench_main.c must see onnx2c's model.h (testset.c picks up its sibling
# mcugrad model.h, which only matters for MODEL_INPUT_BYTES -- identical in both).
idf_component_register(
  SRCS "${BOARD}/main.c"
       "${COMMON}/bench_main.c"
       "${MODEL_DIR}/model.c"
       "${GEN_DIR}/testset.c"
  INCLUDE_DIRS "${MODEL_DIR}" "${BOARD}" "${COMMON}" "${GEN_DIR}"
  PRIV_REQUIRES esp_timer esp_hw_support app_update bootloader_support heap)
target_compile_definitions(${COMPONENT_LIB} PRIVATE BENCH_BOARD="esp32s3")
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra)
# -O3 follows IDF's -O2 on the command line and wins, for every TU here including model.c:
# the same level the esp-tflite-micro component forces on itself (SPEC section 3.4).
target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
# Extra compile definitions, empty by default (same hook as firmware/esp32s3/main/CMakeLists.txt):
#   -DMCUGRAD_EXTRA_DEFS="BENCH_RUNS=1;BENCH_DUMP_ARGMAX;..."
if(MCUGRAD_EXTRA_DEFS)
  target_compile_definitions(${COMPONENT_LIB} PRIVATE ${MCUGRAD_EXTRA_DEFS})
endif()
