idf_component_register(
  SRCS main.c fd_core.c "${FD_MODEL_DIR}/model.c"
  INCLUDE_DIRS . "${FD_MODEL_DIR}"
  PRIV_REQUIRES esp_driver_gpio esp_driver_i2c esp_wifi esp_netif esp_event esp_http_client
                esp-tls esp_timer nvs_flash mbedtls)
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra)
