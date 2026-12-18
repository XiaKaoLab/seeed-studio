// Parse fragmented CDC messages and allow only RobStride Type 0 discovery.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#include "bridge.h"
#include <string.h>

enum { HELLO = 1, QUERY = 2, SCAN = 4, HOST_ID = 0xfd, REPLY_MS = 40 };
// Fold eight CCITT polynomial steps (0x1021) without data-dependent branches.
static inline uint16_t crc(const uint8_t *p, unsigned len) {
    uint16_t v = 0xffff;
    for (unsigned i = 0; i < len; ++i) {
        uint32_t x = (v >> 8) ^ p[i];
        x ^= x >> 4;
        v = (uint16_t)((v << 8) ^ (x << 12) ^ (x << 5) ^ x);
    }
    return v;
}

// Only the 16 sequence bits vary in a validated HELLO. Row zero includes the
// fixed header and initial remainder. Other rows are CRC deltas for each nibble.
// Exhaustively checked against the host codec for every sequence in the test suite.
static const uint16_t hello_crc[4][16] = {
    {0x018d, 0x7aec, 0xf74f, 0x8c2e, 0xfc28, 0x8749, 0x0aea, 0x718b,
     0xeae6, 0x9187, 0x1c24, 0x6745, 0x1743, 0x6c22, 0xe181, 0x9ae0},
    {0x0000, 0xc6f7, 0x9dcf, 0x5b38, 0x2bbf, 0xed48, 0xb670, 0x7087,
     0x577e, 0x9189, 0xcab1, 0x0c46, 0x7cc1, 0xba36, 0xe10e, 0x27f9},
    {0x0000, 0x4563, 0x8ac6, 0xcfa5, 0x05ad, 0x40ce, 0x8f6b, 0xca08,
     0x0b5a, 0x4e39, 0x819c, 0xc4ff, 0x0ef7, 0x4b94, 0x8431, 0xc152},
    {0x0000, 0x16b4, 0x2d68, 0x3bdc, 0x5ad0, 0x4c64, 0x77b8, 0x610c,
     0xb5a0, 0xa314, 0x98c8, 0x8e7c, 0xef70, 0xf9c4, 0xc218, 0xd4ac},
};

int bridge_hello(const uint8_t *p, unsigned count, uint8_t out[BRIDGE_SIZE]) {
    if (count != BRIDGE_SIZE || p[0] != 'B' || p[1] != 'C' || p[2] != 1 || p[3] != HELLO)
        return 0;
    static const uint8_t zero[12] = {0};
    if (memcmp(p + 6, zero, sizeof zero)) return 0;
    uint16_t sum = hello_crc[0][p[4] & 15] ^ hello_crc[1][p[4] >> 4] ^
                   hello_crc[2][p[5] & 15] ^ hello_crc[3][p[5] >> 4];
    if (sum != (p[18] | p[19] << 8)) return 0;
    memcpy(out, p, BRIDGE_SIZE);
    out[3] |= 0x80;
    // CRC is affine for equal lengths. Only bit 7 of byte 3 changes.
    // crc_hqx(bytes(3) + b"\x80" + bytes(14), 0) == 0x5412.
    sum ^= 0x5412;
    out[18] = sum;
    out[19] = sum >> 8;
    return 1;
}

void bridge_reset(Bridge *b) { memset(b, 0, sizeof *b); }

static BridgeAction emit(Bridge *b, uint8_t kind, const uint8_t *data, uint8_t *out) {
    memset(out, 0, BRIDGE_SIZE);
    out[0] = 'B'; out[1] = 'C'; out[2] = 1; out[3] = kind | 0x80;
    out[4] = b->seq; out[5] = b->seq >> 8;
    out[6] = b->pending;
    if (data) memcpy(out + 10, data, 8);
    uint16_t sum = crc(out, BRIDGE_SIZE - 2);
    out[18] = sum; out[19] = sum >> 8;
    b->pending = 0;
    return TO_USB;
}

BridgeAction bridge_byte(Bridge *b, uint8_t byte, uint32_t now_ms,
                         uint32_t *ext_id, uint8_t out[BRIDGE_SIZE]) {
    uint8_t *p = b->packet;
    p[b->used++] = byte;
    if (b->used < BRIDGE_SIZE) return NONE;
    if (p[0] != 'B' || p[1] != 'C' || p[2] != 1 || crc(p, BRIDGE_SIZE - 2) != (p[18] | p[19] << 8)) {
        memmove(p, p + 1, --b->used);
        return NONE;
    }
    b->used = 0;
    for (unsigned i = 7; i < 18; ++i) if (p[i]) return NONE;
    uint16_t seq = p[4] | p[5] << 8;
    if (p[3] == HELLO && !p[6]) {
        b->seq = seq;
        b->ready = 1;
        b->next_axis = 0;
        b->pending = 0;
        return emit(b, HELLO, NULL, out);
    }
    if (!b->ready || b->next_axis || seq != (uint16_t)(b->seq + 1)) return NONE;
    if (b->pending && now_ms - b->started_ms < REPLY_MS) return NONE;
    if (p[3] == SCAN && p[6] == 0) {
        b->pending = 0;
        b->seq = seq;
        b->started_ms = now_ms;
        b->next_axis = 1;
        memset(b->scan, 0, SCAN_SIZE);
        b->scan[0] = 'B';
        b->scan[1] = 0x80 | SCAN;
        b->scan[2] = seq;
        b->scan[3] = seq >> 8;
        return FILL_CAN;
    }
    if (p[3] != QUERY || p[6] < 1 || p[6] > 7) return NONE;
    b->seq = seq;
    b->pending = p[6];
    b->started_ms = now_ms;
    *ext_id = (HOST_ID << 8) | b->pending;
    return TO_CAN;
}

BridgeAction bridge_reply(Bridge *b, uint32_t now_ms, uint32_t ext_id,
                          const uint8_t data[8], uint8_t out[BRIDGE_SIZE]) {
    if (b->next_axis) {
        if (now_ms - b->started_ms >= REPLY_MS) return bridge_poll(b, now_ms);
        uint32_t id = ext_id >> 8;
        if ((ext_id & 255) != 0xfe || !id || id >= b->next_axis) return NONE;
        uint8_t mask = 1u << (id - 1);
        if (b->scan[4] & mask) return NONE;
        memcpy(b->scan + 5 + 8 * (id - 1), data, 8);
        b->scan[4] |= mask;
        return bridge_poll(b, now_ms);
    }
    if (!b->pending || now_ms - b->started_ms >= REPLY_MS ||
        ext_id != (((uint32_t)b->pending << 8) | 0xfeu)) return NONE;
    return emit(b, QUERY, data, out);
}

BridgeAction bridge_feed(Bridge *b, const uint8_t *p, unsigned count, uint32_t now_ms,
                         uint32_t *ext_id, uint8_t out[BRIDGE_SIZE]) {
    // Fast path for a complete request. Share validation and sliding resync with fragments.
    if (!b->used && count == BRIDGE_SIZE) {
        memcpy(b->packet, p, BRIDGE_SIZE - 1);
        b->used = BRIDGE_SIZE - 1;
        return bridge_byte(b, p[BRIDGE_SIZE - 1], now_ms, ext_id, out);
    }
    for (unsigned i = 0; i < count; ++i) {
        BridgeAction action = bridge_byte(b, p[i], now_ms, ext_id, out);
        if (action != NONE) return action;
    }
    return NONE;
}

// Called by the single owner on FILL_CAN and TX-complete notifications.
// Do not advance the axis on backpressure, or busy mailboxes lose queries.
void bridge_fill(Bridge *b, uint32_t now_ms, BridgeTrySend try_send) {
    if (!b->next_axis || now_ms - b->started_ms >= REPLY_MS) return;
    for (unsigned slot = 0; slot < 3 && b->next_axis <= 7; ++slot) {
        if (!try_send((HOST_ID << 8) | b->next_axis)) break;
        ++b->next_axis;
    }
}

BridgeAction bridge_poll(Bridge *b, uint32_t now_ms) {
    if (!b->next_axis || (b->scan[4] != 0x7f && now_ms - b->started_ms < REPLY_MS))
        return NONE;
    b->next_axis = 0;
    uint16_t sum = crc(b->scan, SCAN_SIZE - 2);
    b->scan[SCAN_SIZE - 2] = sum;
    b->scan[SCAN_SIZE - 1] = sum >> 8;
    return SCAN_USB;
}
