# Passive monitor component
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
set(source "monitor.c")
if(B601_BRIDGE)
    set(source "bridge.c")
elseif(B601_MIRROR OR B601_VERIFY)
    set(source "mirror.c")
endif()
idf_component_register(SRCS "${source}" PRIV_REQUIRES esp_driver_twai esp_driver_spi esp_driver_gpio esp_timer esp_hal_usb esp_hw_support)


if(B601_VERIFY)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE B601_VERIFY=1)
endif()

if(B601_PC_FEEDBACK)
    if(NOT B601_VERIFY)
        message(FATAL_ERROR "PC feedback requires locked VERIFY")
    endif()
    target_compile_definitions(${COMPONENT_LIB} PRIVATE B601_PC_FEEDBACK=1)
endif()

if(B601_TIMEOUT_REPAIR AND B601_VERIFY)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE B601_TIMEOUT_REPAIR=1)
endif()
