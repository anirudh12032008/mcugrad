cmake_minimum_required(VERSION 3.16)
set(MCUGRAD_MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../common/stub" CACHE PATH "dir with generated model.[ch] + testset.[ch]")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(mcugrad_bench)
