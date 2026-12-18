// USB-only HELLO parser. No CAN dispatch.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

enum { HELLO_SIZE = 20 };
typedef struct {
    uint8_t data[HELLO_SIZE];
    unsigned used;
} hello_parser_t;

static inline uint16_t hello_crc(const uint8_t *p,unsigned len) {
    uint16_t crc=0xffff;
    for (unsigned i=0;i<len;i++) {
        uint16_t x=(crc>>8)^p[i];
        x^=x>>4;
        crc=(uint16_t)((crc<<8)^(x<<12)^(x<<5)^x);
    }
    return crc;
}

static inline bool hello_push(hello_parser_t *p,uint8_t byte) {
    static const uint8_t prefix[]={'B','C',1,1};
    uint8_t *d=p->data;
    d[p->used++]=byte;
    if (p->used>4 && p->used<HELLO_SIZE) return false;
    while (p->used) {
        if (!memcmp(d,prefix,p->used<4?p->used:4)) {
            if (p->used<HELLO_SIZE) return false;
            if (!memcmp(d+6,(uint8_t[12]){0},12) && hello_crc(d,18)==(d[18]|d[19]<<8)) {
                d[3]=0x81;
                uint16_t crc=hello_crc(d,18);
                d[18]=crc;
                d[19]=crc>>8;
                p->used=0;
                return true;
            }
        }
        --p->used;
        memmove(d,d+1,p->used);
    }
    return false;
}

// Atomic USB datagrams: BC v2 (8 bytes) or compact opcode (5 bytes).
// Both carry a little-endian 16-bit sequence followed by CRC16-CCITT.
static inline bool short_reply(uint8_t *d,unsigned n) {
    if (n==5) {
        if (d[0]!=0x31) return false;
    } else if (n!=8 || memcmp(d,"BC\x02\x01",4)) return false;
    unsigned end=n-2;
    if (hello_crc(d,end)!=(d[end]|d[end+1]<<8)) return false;
    d[n-5]|=0x80;
    uint16_t crc=hello_crc(d,end);
    d[end]=crc;
    d[end+1]=crc>>8;
    return true;
}
