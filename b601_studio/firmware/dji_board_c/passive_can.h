// CAN1 silent sweep, bounded SWD snapshot, no CAN transmit pin routing.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
typedef struct {
    uint32_t cycles, rir, dlc, low, high;
} Sample;
typedef struct {
    uint32_t bitrate, btr, elapsed_ms, edges, count, overflows, esr, errors;
    Sample frames[256];
} Window;
volatile struct { uint32_t done; Window windows[4]; } capture;

static __attribute__((noinline)) void passive_scan(void) {
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_CAN1_CLK_ENABLE();
    // Hold TXD recessive independently of SILM. Only RX uses AF9.
    GPIOD->BSRR = GPIO_PIN_1;
    GPIO_InitTypeDef pin = {.Pin = GPIO_PIN_1, .Mode = GPIO_MODE_OUTPUT_PP};
    HAL_GPIO_Init(GPIOD, &pin);
    pin.Pin = GPIO_PIN_0;
    pin.Mode = GPIO_MODE_AF_PP;
    pin.Alternate = GPIO_AF9_CAN1;
    HAL_GPIO_Init(GPIOD, &pin);
    for (unsigned i = 0; i < 4; ++i) {
        volatile Window *w = &capture.windows[i];
        __HAL_RCC_CAN1_FORCE_RESET();
        __HAL_RCC_CAN1_RELEASE_RESET();
        can.State = HAL_CAN_STATE_RESET;
        can.Init = (CAN_InitTypeDef){
            .Prescaler = 3u << i, .Mode = CAN_MODE_SILENT, .SyncJumpWidth = CAN_SJW_1TQ,
            .TimeSeg1 = CAN_BS1_11TQ, .TimeSeg2 = CAN_BS2_2TQ
        };
        CAN_FilterTypeDef f = {.FilterScale = CAN_FILTERSCALE_32BIT,
            .FilterMode = CAN_FILTERMODE_IDMASK, .FilterActivation = ENABLE,
            .FilterFIFOAssignment = CAN_FILTER_FIFO0, .SlaveStartFilterBank = 14};
        if (HAL_CAN_Init(&can) != HAL_OK || HAL_CAN_ConfigFilter(&can, &f) != HAL_OK ||
            !(CAN1->BTR & CAN_BTR_SILM) || HAL_CAN_Start(&can) != HAL_OK) Error_Handler();
        w->bitrate = 1000000u >> i;
        w->btr = CAN1->BTR;
        uint32_t start = HAL_GetTick(), base = DWT->CYCCNT, prev = GPIOD->IDR & 1;
        while (HAL_GetTick() - start < 5000u) {
            uint32_t level = GPIOD->IDR & 1;
            if (level != prev) { ++w->edges; prev = level; }
            w->errors |= CAN1->ESR & 0x77u;
            if (CAN1->RF0R & CAN_RF0R_FOVR0) {
                ++w->overflows;
                CAN1->RF0R = CAN_RF0R_FOVR0;
            }
            if (CAN1->RF0R & CAN_RF0R_FMP0) {
                CAN_FIFOMailBox_TypeDef *m = &CAN1->sFIFOMailBox[0];
                if (w->count < 256) w->frames[w->count] = (Sample){
                    DWT->CYCCNT - base, m->RIR, m->RDTR & 15, m->RDLR, m->RDHR};
                ++w->count;
                CAN1->RF0R = CAN_RF0R_RFOM0;
            }
        }
        w->elapsed_ms = HAL_GetTick() - start;
        w->esr = CAN1->ESR;
        capture.done = i + 1;
    }
}
