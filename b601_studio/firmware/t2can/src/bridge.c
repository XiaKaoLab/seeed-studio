// T-2CAN-FD V1.0 bidirectional USB Serial/JTAG <-> CAN A bridge for the B601 arm.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "driver/spi_master.h"
#include "esp_intr_alloc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "hal/usb_serial_jtag_ll.h"
#include "soc/interrupts.h"

#define BR_PACKET 24
#define TX_QUEUE_LEN 64
#define RX_RING_LEN 64

typedef struct {
    uint32_t id;
    uint8_t flags;
    uint8_t dlc;
    uint8_t data[8];
    uint16_t seq;
} br_tx_t;

typedef struct {
    uint8_t bytes[BR_PACKET];
} br_packet_t;

static spi_device_handle_t mcp;
static QueueHandle_t tx_queue;
static br_packet_t rx_ring[RX_RING_LEN];
static volatile unsigned rx_head, rx_tail;
static volatile uint32_t tx_drops, rx_drops;
static volatile bool ping_pending;
static volatile uint16_t ping_seq;
static portMUX_TYPE tx_lock = portMUX_INITIALIZER_UNLOCKED;

static uint16_t crc16(const uint8_t *p, unsigned n) {
    uint16_t crc = 0xffff;
    while (n--) {
        crc ^= (uint16_t)*p++ << 8;
        for (int i = 0; i < 8; i++) crc = (crc << 1) ^ ((crc & 0x8000) ? 0x1021 : 0);
    }
    return crc;
}

static uint8_t io(uint16_t addr, bool write, uint8_t value) {
    spi_transaction_t t = {.length = 24, .flags = SPI_TRANS_USE_TXDATA | SPI_TRANS_USE_RXDATA,
        .tx_data = {(uint8_t)((write ? 0x20 : 0x30) | (addr >> 8)), (uint8_t)addr, value}};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp, &t));
    return t.rx_data[2];
}
static uint8_t rd(uint16_t addr) { return io(addr, false, 0); }
static void wr(uint16_t addr, uint8_t v) { io(addr, true, v); }
static void burst(uint16_t addr, uint8_t *out, size_t n) {
    uint8_t tx[18] = {(uint8_t)(0x30 | (addr >> 8)), (uint8_t)addr};
    uint8_t rx[18];
    spi_transaction_t t = {.length = (n + 2) * 8, .tx_buffer = tx, .rx_buffer = rx};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp, &t));
    memcpy(out, rx + 2, n);
}
static void burst_write(uint16_t addr, const uint8_t *in, size_t n) {
    uint8_t tx[18] = {(uint8_t)(0x20 | (addr >> 8)), (uint8_t)addr};
    memcpy(tx + 2, in, n);
    spi_transaction_t t = {.length = (n + 2) * 8, .tx_buffer = tx};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp, &t));
}
static uint32_t word(uint16_t addr) {
    uint32_t v;
    burst(addr, (uint8_t *)&v, sizeof(v));
    return v;
}

static bool init_can(void) {
    spi_bus_config_t bus = {.mosi_io_num = 11, .miso_io_num = 13, .sclk_io_num = 12,
                            .quadwp_io_num = -1, .quadhd_io_num = -1};
    spi_device_interface_config_t dev = {.clock_speed_hz = 16000000, .spics_io_num = 10, .queue_size = 1};
    ESP_ERROR_CHECK(spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_DISABLED));
    ESP_ERROR_CHECK(spi_bus_add_device(SPI2_HOST, &dev, &mcp));
    ESP_ERROR_CHECK(spi_device_acquire_bus(mcp, portMAX_DELAY));
    vTaskDelay(pdMS_TO_TICKS(100));
    if (!(rd(0xe01) & 4)) return false;
    wr(3, 4);
    vTaskDelay(pdMS_TO_TICKS(30));
    if (((rd(2) >> 5) & 7) != 4) return false;
    spi_transaction_t reset = {.length = 16, .flags = SPI_TRANS_USE_TXDATA, .tx_data = {0, 0}};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp, &reset));
    vTaskDelay(pdMS_TO_TICKS(50));
    if (((rd(2) >> 5) & 7) != 4) return false;
    wr(2, 0);
    wr(4, 3); wr(5, 7); wr(6, 30); wr(7, 0);
    if (word(4) != 0x001e0703) return false;
    wr(0x05c, 0); wr(0x05f, 15); // FIFO1: 16 classic receive objects
    wr(0x1d0, 0);
    for (int i = 0; i < 8; i++) wr(0x1f0 + i, 0);
    wr(0x1d0, 0x81); // accept all IDs into FIFO1
    wr(2, 1); // RTXAT: disable TXQ and TEF
    wr(0x68, 0x80); // FIFO2: one TX object, no retries
    wr(0x6a, 0);
    wr(0x6b, 0);
    wr(3, 0); // normal CAN mode, acknowledge enabled
    int64_t until = esp_timer_get_time() + 10000;
    do {
        if (((rd(2) >> 5) & 7) == 0) break;
    } while (esp_timer_get_time() < until);
    vTaskDelay(pdMS_TO_TICKS(5));
    return ((rd(2) >> 5) & 7) == 0 && word(0x70) == 256 && word(4) == 0x001e0703;
}

typedef struct {
    uint32_t id;
    uint8_t ext, rtr, dlc, data[8];
} frame_t;

static bool poll_rx(frame_t *f) {
    uint32_t offset;
    if (!(rd(0x060) & 1)) return false;
    offset = word(0x064);
    if (offset > 0x7f0) return false;
    uint8_t object[16];
    burst((uint16_t)(0x400 + offset), object, sizeof(object));
    uint32_t raw;
    memcpy(&raw, object, 4);
    uint8_t flags = object[4];
    f->ext = !!(flags & 16);
    f->rtr = !!(flags & 32);
    f->dlc = flags & 15;
    f->id = raw & 0x7ff;
    if (f->ext) f->id = (f->id << 18) | ((raw >> 11) & 0x3ffff);
    if (!f->rtr) memcpy(f->data, object + 8, sizeof(f->data));
    wr(0x05d, 1); // FIFO1 UINC
    return true;
}

static bool send_can(const br_tx_t *item) {
    if (!(item->flags & 1) || item->dlc > 8) return false;
    if ((rd(0x69) & 2) || word(0x70) != 256) return false;
    uint8_t object[16] = {0};
    uint32_t packed = (item->id >> 18) | ((item->id & 0x3ffffu) << 11);
    memcpy(object, &packed, 4);
    object[4] = (uint8_t)(0x10 | ((item->flags & 2) ? 0x20 : 0) | (item->dlc & 15));
    memcpy(object + 8, item->data, 8);
    burst_write(0x500, object, sizeof(object));
    wr(0x69, 3);
    int64_t limit = esp_timer_get_time() + 2000;
    while (rd(0x69) & 2) {
        if (esp_timer_get_time() > limit) {
            wr(0x69, 0);
            return false;
        }
    }
    return true;
}

static bool usb_write(const uint8_t *data, size_t len) {
    portENTER_CRITICAL(&tx_lock);
    bool ok = usb_serial_jtag_ll_txfifo_writable();
    if (ok) {
        usb_serial_jtag_ll_write_txfifo(data, (uint32_t)len);
        usb_serial_jtag_ll_txfifo_flush();
    }
    portEXIT_CRITICAL(&tx_lock);
    return ok;
}

static void push_ring(const uint8_t *packet) {
    unsigned next = (rx_head + 1) % RX_RING_LEN;
    if (next == rx_tail) {
        rx_drops++;
        return;
    }
    memcpy(rx_ring[rx_head].bytes, packet, BR_PACKET);
    rx_head = next;
}

static void queue_rx(const frame_t *f) {
    uint8_t p[BR_PACKET] = {0};
    p[0] = 0xa5; p[1] = 0x5b;
    static uint16_t seq;
    uint16_t s = ++seq;
    memcpy(p + 2, &s, 2);
    memcpy(p + 4, &f->id, 4);
    uint32_t ms = (uint32_t)(esp_timer_get_time() / 1000);
    memcpy(p + 8, &ms, 4);
    p[12] = (uint8_t)((f->ext ? 1 : 0) | (f->rtr ? 2 : 0));
    p[13] = f->dlc;
    memcpy(p + 14, f->data, 8);
    uint16_t crc = crc16(p, 22);
    p[22] = (uint8_t)crc; p[23] = (uint8_t)(crc >> 8);
    push_ring(p);
}

static void queue_pong(void) {
    uint8_t p[BR_PACKET] = {0};
    p[0] = 0xa5; p[1] = 0x5d;
    memcpy(p + 2, (uint16_t *)&ping_seq, 2);
    memcpy(p + 4, "BRIDGE1", 7);
    p[11] = 1;
    uint16_t crc = crc16(p, 22);
    p[22] = (uint8_t)crc; p[23] = (uint8_t)(crc >> 8);
    push_ring(p);
}

static uint8_t inbuf[BR_PACKET];
static unsigned inlen;

static void usb_irq(void *arg) {
    uint8_t input[64];
    usb_serial_jtag_ll_clr_intsts_mask(USB_SERIAL_JTAG_INTR_SERIAL_OUT_RECV_PKT);
    unsigned n = usb_serial_jtag_ll_read_rxfifo(input, sizeof(input));
    for (unsigned i = 0; i < n; i++) {
        uint8_t b = input[i];
        if (inlen == 0) {
            if (b == 0xa5) inbuf[inlen++] = b;
            continue;
        }
        if (inlen == 1) {
            if (b == 0x5a || b == 0x5c) inbuf[inlen++] = b;
            else if (b != 0xa5) inlen = 0;
            continue;
        }
        inbuf[inlen++] = b;
        if (inlen < BR_PACKET) continue;
        uint16_t crc = (uint16_t)(inbuf[22] | (inbuf[23] << 8));
        if (crc16(inbuf, 22) != crc) {
            unsigned j = 1;
            while (j < BR_PACKET && inbuf[j] != 0xa5) j++;
            memmove(inbuf, inbuf + j, BR_PACKET - j);
            inlen = BR_PACKET - j;
            continue;
        }
        if (inbuf[1] == 0x5a) {
            br_tx_t item = {0};
            memcpy(&item.seq, inbuf + 2, 2);
            memcpy(&item.id, inbuf + 4, 4);
            item.flags = inbuf[8];
            item.dlc = inbuf[9];
            memcpy(item.data, inbuf + 10, 8);
            if (xQueueSendFromISR(tx_queue, &item, NULL) != pdTRUE) tx_drops++;
        } else {
            memcpy((void *)&ping_seq, inbuf + 2, 2);
            ping_pending = true;
        }
        inlen = 0;
    }
}

static void wake_poll(void *arg) {
    xTaskNotifyGive((TaskHandle_t)arg);
}

static void usb_service(void *arg) {
    ESP_ERROR_CHECK(esp_intr_alloc(ETS_USB_SERIAL_JTAG_INTR_SOURCE, ESP_INTR_FLAG_LEVEL1,
                                   usb_irq, NULL, NULL));
    usb_serial_jtag_ll_ena_intr_mask(USB_SERIAL_JTAG_INTR_SERIAL_OUT_RECV_PKT);
    for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}

void app_main(void) {
    tx_queue = xQueueCreate(TX_QUEUE_LEN, sizeof(br_tx_t));
    if (!tx_queue) abort();
    if (xTaskCreatePinnedToCore(usb_service, "usb_service", 3072, NULL, 8, NULL, 1) != pdPASS) abort();
    vTaskPrioritySet(NULL, 5);
    bool ok = init_can();
    const esp_timer_create_args_t cfg = {.callback = wake_poll,
        .arg = xTaskGetCurrentTaskHandle(), .name = "rx_poll", .skip_unhandled_events = true};
    esp_timer_handle_t timer;
    ESP_ERROR_CHECK(esp_timer_create(&cfg, &timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(timer, 50));
    char line[96];
    int len = snprintf(line, sizeof(line), "T2CAN BRIDGE1 1000000 A=%s\r\n", ok ? "OK" : "FAIL");
    for (int i = 0; i < len; i++) {
        while (!usb_write((const uint8_t *)&line[i], 1)) vTaskDelay(1);
    }
    for (;;) {
        br_tx_t item;
        for (int i = 0; i < 2 && xQueueReceive(tx_queue, &item, 0) == pdTRUE; i++) {
            send_can(&item);
        }
        frame_t f;
        for (int i = 0; i < 8 && poll_rx(&f); i++) queue_rx(&f);
        if (ping_pending) {
            ping_pending = false;
            queue_pong();
        }
        while (rx_tail != rx_head && usb_write(rx_ring[rx_tail].bytes, BR_PACKET)) {
            rx_tail = (rx_tail + 1) % RX_RING_LEN;
        }
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(2));
    }
}
