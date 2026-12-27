// Fixed J6 firmware-version query and strict RESET reply validation for PCFB8.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum { J6_INFO_COMMAND = 14 };

// MCP2518FD classic extended TX object. The host supplies neither ID nor data.
static inline void j6_version_object(uint8_t out[16]) {
    const uint32_t id = (26u << 24) | (0xffu << 8) | 6u;
    const uint32_t packed = (id >> 18) | ((id & 0x3ffffu) << 11);
    memset(out, 0, 16);
    memcpy(out, &packed, 4);
    out[4] = 0x18;
    out[9] = 0xc4;
}

static inline bool j6_version_reply(uint32_t id, const uint8_t data[8]) {
    // Do not interpret ordinary position feedback as a version or infer
    // command scaling from a version. Reject unknown reply layouts.
    return id == 0x020006ffu && data[0] == 0 && data[1] == 0xc4 && data[2] == 0x56 &&
           (data[3] | data[4] | data[5] | data[6]) != 0;
}
