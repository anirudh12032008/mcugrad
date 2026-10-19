/* Shared benchmark loop (firmware/common/bench_main.c, on the -I path) built for the ESP8266:
 * the board copies each image from flash into RAM before the timer (see testset_esp8266.c). */
#define BENCH_BOARD "esp8266"
#define BENCH_FETCH_IMAGE
#include "bench_main.c"
