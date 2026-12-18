// Bare-metal RM C board USB FS to CAN1 Type 0 discovery or isolated passive diagnostics.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#include "bridge.h"
#include "usb_device.h"
#include "usbd_cdc_if.h"
#include <string.h>

extern USBD_HandleTypeDef hUsbDeviceFS;
extern PCD_HandleTypeDef hpcd_USB_OTG_FS;
extern uint32_t _stack, _load, _data, _edata, _bss, _ebss;
static CAN_HandleTypeDef can = {.Instance = CAN1};
static Bridge link;
static uint8_t rx[64] __attribute__((aligned(4)));
static uint8_t tx[64] __attribute__((aligned(4)));
static uint8_t line[7] = {0, 0xc2, 1, 0, 0, 0, 8};
static volatile uint8_t rx_count, restart, sending, active, rearm;
static uint8_t queued;
// Only arm between transactions. OUT remains NAKed until main commits the new sequence.
static volatile uint8_t fast_armed, fast_done;
volatile uint32_t fast_count;
static uint32_t first_cycle;
static uint8_t measuring;
volatile struct {
    uint32_t last_scan_cycles, max_scan_cycles, scans, partial, errors;
} timing;

// Read the last 1024 complete HELLO timings with SWD after the run, never over CDC.
static volatile uint32_t irq_entry, rx_irq, rx_callback;
static uint32_t hello_irq, hello_callback, hello_begin, hello_parsed;
static uint8_t trace_pending;
volatile struct {
    uint32_t count;
    struct { uint32_t callback, dispatch, parse, submit; } samples[1024];
} usb_cycles;

static void record_hello(uint32_t end) {
    unsigned i = usb_cycles.count & 1023u;
    usb_cycles.samples[i].callback = hello_callback - hello_irq;
    usb_cycles.samples[i].dispatch = hello_begin - hello_callback;
    usb_cycles.samples[i].parse = hello_parsed - hello_begin;
    usb_cycles.samples[i].submit = end - hello_parsed;
    ++usb_cycles.count;
    trace_pending = 0;
}

void Error_Handler(void) {
    __disable_irq();
    if (RCC->APB1ENR & RCC_APB1ENR_CAN1EN)
        __HAL_RCC_CAN1_FORCE_RESET();
    for (;;) __WFI();
}

static void clocks(void) {
    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);
    RCC_OscInitTypeDef osc = {
        .OscillatorType = RCC_OSCILLATORTYPE_HSE, .HSEState = RCC_HSE_ON,
        .PLL = {.PLLState = RCC_PLL_ON, .PLLSource = RCC_PLLSOURCE_HSE,
                .PLLM = 12, .PLLN = 336, .PLLP = RCC_PLLP_DIV2, .PLLQ = 7}
    };
    RCC_ClkInitTypeDef cfg = {
        .ClockType = RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_HCLK |
                     RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2,
        .SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK, .AHBCLKDivider = RCC_SYSCLK_DIV1,
        .APB1CLKDivider = RCC_HCLK_DIV4, .APB2CLKDivider = RCC_HCLK_DIV2
    };
    if (HAL_RCC_OscConfig(&osc) != HAL_OK ||
        HAL_RCC_ClockConfig(&cfg, FLASH_LATENCY_5) != HAL_OK ||
        HAL_RCC_GetPCLK1Freq() != 42000000U) Error_Handler();
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

#ifndef PASSIVE_CAN
static void init_can(void) {
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_CAN1_CLK_ENABLE();
    GPIO_InitTypeDef pins = {
        .Pin = GPIO_PIN_0 | GPIO_PIN_1, .Mode = GPIO_MODE_AF_PP,
        .Speed = GPIO_SPEED_FREQ_VERY_HIGH, .Alternate = GPIO_AF9_CAN1
    };
    HAL_GPIO_Init(GPIOD, &pins);
    can.Init = (CAN_InitTypeDef){
        .Prescaler = 3, .Mode = CAN_MODE_NORMAL, .SyncJumpWidth = CAN_SJW_1TQ,
        .TimeSeg1 = CAN_BS1_11TQ, .TimeSeg2 = CAN_BS2_2TQ,
        .AutoRetransmission = DISABLE, .TransmitFifoPriority = ENABLE
    };
    // Extended data frames only, Type 0, low byte FE, source ID 0..7.
    const uint32_t id = (0xfeu << 3) | CAN_ID_EXT;
    const uint32_t mask = 0xffffffffu & ~(7u << 11) & ~1u;
    CAN_FilterTypeDef f = {
        .FilterMode = CAN_FILTERMODE_IDMASK, .FilterScale = CAN_FILTERSCALE_32BIT,
        .FilterIdHigh = id >> 16, .FilterIdLow = id & 0xffff,
        .FilterMaskIdHigh = mask >> 16, .FilterMaskIdLow = mask & 0xffff,
        .FilterFIFOAssignment = CAN_FILTER_FIFO0, .FilterActivation = ENABLE,
        .SlaveStartFilterBank = 14
    };
    if (HAL_CAN_Init(&can) != HAL_OK || HAL_CAN_ConfigFilter(&can, &f) != HAL_OK ||
        HAL_CAN_Start(&can) != HAL_OK) Error_Handler();
}

static int submit(uint32_t id) {
    if (!active || restart) return 0;
    if ((id >> 8) != 0xfd || !(id & 255) || (id & 255) > 7) Error_Handler();
    if (!HAL_CAN_GetTxMailboxesFreeLevel(&can)) return 0;
    CAN_TxHeaderTypeDef h = {.ExtId = id, .IDE = CAN_ID_EXT, .RTR = CAN_RTR_DATA, .DLC = 8};
    uint8_t zero[8] = {0};
    uint32_t mailbox;
    __disable_irq();
    int ok = active && !restart && HAL_CAN_AddTxMessage(&can, &h, zero, &mailbox) == HAL_OK;
    __enable_irq();
    return ok;
}

#else
#include "passive_can.h"
#endif

static int8_t open_cdc(void) {
    restart = 1;
    sending = rx_count = rearm = fast_armed = fast_done = 0;
    USBD_CDC_SetRxBuffer(&hUsbDeviceFS, rx);
    USBD_CDC_SetTxBuffer(&hUsbDeviceFS, tx, 0);
    return USBD_OK;
}

static int8_t close_cdc(void) {
    restart = 1;
    return USBD_OK;
}

static int8_t control(uint8_t cmd, uint8_t *data, uint16_t n) {
    if (cmd == CDC_SET_LINE_CODING && n == sizeof line) memcpy(line, data, n);
    if (cmd == CDC_GET_LINE_CODING && n == sizeof line) memcpy(data, line, n);
    if (cmd == CDC_SET_CONTROL_LINE_STATE && !n && !(data[2] & 1)) {
        restart = 1;
        fast_armed = fast_done = 0;
        if (rx_count) {
            rx_count = 0;
            USBD_CDC_ReceivePacket(&hUsbDeviceFS);
        }
    }
    return USBD_OK;
}

static int8_t received(uint8_t *data, uint32_t *n) {
    (void)data;
    if (*n == 0) return USBD_CDC_ReceivePacket(&hUsbDeviceFS);
    rx_irq = irq_entry;
    rx_callback = DWT->CYCCNT;
    uint8_t armed = fast_armed;
    fast_armed = 0;
    if (armed && active && !restart && !sending && *n == BRIDGE_SIZE) {
        hello_irq = rx_irq;
        hello_callback = rx_callback;
        hello_begin = DWT->CYCCNT;
        if (bridge_hello(data, *n, tx)) {
            hello_parsed = DWT->CYCCNT;
            if (USBD_CDC_SetTxBuffer(&hUsbDeviceFS, tx, BRIDGE_SIZE) == USBD_OK &&
                USBD_CDC_TransmitPacket(&hUsbDeviceFS) == USBD_OK) {
                record_hello(DWT->CYCCNT);
                ++fast_count;
                sending = 1;
                fast_done = 1;
            }
        }
    }
    rx_count = *n; // NAK further OUTs until the main loop consumes this packet.
    return USBD_OK;
}

static int8_t sent(uint8_t *data, uint32_t *n, uint8_t ep) {
    (void)data; (void)n; (void)ep;
    sending = 0;
    return USBD_OK;
}

USBD_CDC_ItfTypeDef USBD_Interface_fops_FS = {open_cdc, close_cdc, control, received, sent};

#ifndef PASSIVE_CAN
static void abort_scan(void) {
    HAL_CAN_AbortTxRequest(&can, CAN_TX_MAILBOX0 | CAN_TX_MAILBOX1 | CAN_TX_MAILBOX2);
    for (unsigned i = 0; i < 3 && (CAN1->RF0R & CAN_RF0R_FMP0); ++i)
        CAN1->RF0R = CAN_RF0R_RFOM0;
    bridge_reset(&link);
    queued = measuring = trace_pending = 0;
}

static void respond(BridgeAction action, const uint8_t *out) {
    if (action == SCAN_USB) {
        if (measuring) {
            uint32_t cycles = DWT->CYCCNT - first_cycle;
            timing.last_scan_cycles = cycles;
            if (cycles > timing.max_scan_cycles) timing.max_scan_cycles = cycles;
            ++timing.scans;
            if (link.scan[4] != 127) ++timing.partial;
            measuring = 0;
        }
        memcpy(tx, link.scan, SCAN_SIZE);
        queued = SCAN_SIZE;
    } else if (action == TO_USB) {
        memcpy(tx, out, BRIDGE_SIZE);
        queued = BRIDGE_SIZE;
    }
}

static void service(void) {
    uint8_t out[BRIDGE_SIZE];
    uint32_t now = HAL_GetTick();
    if (restart || !active) {
        restart = 0;
        if (link.ready || link.used || queued) abort_scan();
        if (!active) return;
    }
    if (CAN1->ESR & CAN_ESR_BOFF) Error_Handler();
    if (CAN1->RF0R & CAN_RF0R_FOVR0) {
        CAN1->RF0R = CAN_RF0R_FOVR0;
        ++timing.errors;
        abort_scan();
    }
    if (fast_done) {
        __disable_irq();
        if (fast_done) {
            if (!restart && active) {
                link.seq = rx[4] | (rx[5] << 8);
                link.ready = 1;
            }
            fast_done = rx_count = 0;
            rearm = 1;
        }
        __enable_irq();
    }
    if (!sending && !queued && rx_count && !fast_done) {
        uint8_t packet[64];
        __disable_irq();
        uint8_t count = rx_count;
        if (count && active && !restart) {
            hello_irq = rx_irq;
            hello_callback = rx_callback;
            memcpy(packet, rx, count);
            rx_count = 0;
            rearm = 1;
        } else count = 0;
        __enable_irq();
        hello_begin = DWT->CYCCNT;
        uint32_t id;
        BridgeAction a = bridge_feed(&link, packet, count, now, &id, out);
        if (a == TO_CAN && !submit(id)) {
            ++timing.errors;
            abort_scan();
        } else if (a == FILL_CAN) {
            first_cycle = DWT->CYCCNT;
            measuring = 1;
        } else if (a == TO_USB) {
            if (out[3] == 0x81) {
                hello_parsed = DWT->CYCCNT;
                trace_pending = 1;
                HAL_CAN_AbortTxRequest(&can, CAN_TX_MAILBOX0 | CAN_TX_MAILBOX1 | CAN_TX_MAILBOX2);
                measuring = 0;
            }
            respond(a, out);
        }
    }
    if (link.next_axis) bridge_fill(&link, now, submit);
    for (unsigned i = 0; i < 3 && (CAN1->RF0R & CAN_RF0R_FMP0); ++i) {
        CAN_RxHeaderTypeDef h;
        uint8_t data[8];
        if (HAL_CAN_GetRxMessage(&can, CAN_RX_FIFO0, &h, data) != HAL_OK) break;
        if (h.IDE == CAN_ID_EXT && h.RTR == CAN_RTR_DATA && h.DLC == 8)
            respond(bridge_reply(&link, now, h.ExtId, data, out), out);
    }
    if (link.next_axis) respond(bridge_poll(&link, now), out);
    if (queued && !sending) {
        __disable_irq();
        if (active && !restart && USBD_CDC_SetTxBuffer(&hUsbDeviceFS, tx, queued) == USBD_OK &&
            USBD_CDC_TransmitPacket(&hUsbDeviceFS) == USBD_OK) {
            if (trace_pending) record_hello(DWT->CYCCNT);
            sending = 1;
            queued = 0;
        }
        __enable_irq();
    }
    // OUT stays NAKed while processing. Give IN FIFO service priority before rearming.
    if (rearm) {
        __disable_irq();
        if (rearm && active && !rx_count) {
            fast_armed = !restart && !link.used && !link.pending && !link.next_axis && !queued;
            if (USBD_CDC_ReceivePacket(&hUsbDeviceFS) == USBD_OK) rearm = 0;
        }
        __enable_irq();
    }
}

#endif
static void tick(void) { HAL_IncTick(); }
static void usb_irq(void) {
    irq_entry = DWT->CYCCNT;
    HAL_PCD_IRQHandler(&hpcd_USB_OTG_FS);
    active = hUsbDeviceFS.dev_state == USBD_STATE_CONFIGURED && hUsbDeviceFS.pClassData;
    if (!active) restart = 1;
}

void Reset_Handler(void) {
    uint32_t *src = &_load;
    for (uint32_t *dst = &_data; dst < &_edata;) *dst++ = *src++;
    for (uint32_t *dst = &_bss; dst < &_ebss;) *dst++ = 0;
    SystemInit();
    SCB->VTOR = FLASH_BASE;
    HAL_Init();
    clocks();
#ifdef PASSIVE_CAN
    passive_scan();
    for (;;) __WFI();
#else
    init_can();
    MX_USB_DEVICE_Init();
    for (;;) service();
#endif
}

__attribute__((section(".isr_vector"), used))
const uintptr_t vectors[16 + 82] = {
    [0] = (uintptr_t)&_stack, [1] = (uintptr_t)Reset_Handler,
    [2 ... 14] = (uintptr_t)Error_Handler, [15] = (uintptr_t)tick,
    [16 ... 16 + OTG_FS_IRQn - 1] = (uintptr_t)Error_Handler,
    [16 + OTG_FS_IRQn] = (uintptr_t)usb_irq,
    [17 + OTG_FS_IRQn ... 97] = (uintptr_t)Error_Handler
};
