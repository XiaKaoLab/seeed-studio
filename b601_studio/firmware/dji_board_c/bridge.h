// Single-owner USB CDC to CAN1 discovery bridge.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
#include <stdint.h>
#define BRIDGE_SIZE 20
#define SCAN_SIZE 63
typedef struct {
    uint8_t packet[BRIDGE_SIZE], used, ready, pending;
    uint16_t seq;
    uint32_t started_ms;
    uint8_t scan[SCAN_SIZE], next_axis;
} Bridge;

typedef enum { NONE, TO_CAN, TO_USB, FILL_CAN, SCAN_USB } BridgeAction;
void bridge_reset(Bridge *b);
BridgeAction bridge_byte(Bridge *b, uint8_t byte, uint32_t now_ms,
                         uint32_t *ext_id, uint8_t out[BRIDGE_SIZE]);
// Stop-and-wait protocol: at most one request per USB transfer.
BridgeAction bridge_feed(Bridge *b, const uint8_t *p, unsigned count, uint32_t now_ms,
                         uint32_t *ext_id, uint8_t out[BRIDGE_SIZE]);
BridgeAction bridge_reply(Bridge *b, uint32_t now_ms, uint32_t ext_id,
                          const uint8_t data[8], uint8_t out[BRIDGE_SIZE]);

// Queue one extended Type 0 frame with DLC 8 and zero data. Return 0 if busy.
typedef int (*BridgeTrySend)(uint32_t ext_id);
void bridge_fill(Bridge *b, uint32_t now_ms, BridgeTrySend try_send);
BridgeAction bridge_poll(Bridge *b, uint32_t now_ms);


// Pure, bounded HELLO encoder. Never dispatch CAN or mutate session state in the ISR.
int bridge_hello(const uint8_t *p, unsigned count, uint8_t out[BRIDGE_SIZE]);
