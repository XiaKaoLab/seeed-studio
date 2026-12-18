# T-2CAN passive USB diagnostic firmware
# Created on 2026-12-18
# @author: https://github.com/Linmoqian
cmake_minimum_required(VERSION 3.22)
set(EXTRA_COMPONENT_DIRS src)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
set(COMPONENTS src)
project(b601_t2can)
