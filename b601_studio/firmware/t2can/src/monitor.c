// LILYGO T-2CAN-FD V1.0 dual 1 Mbit/s passive monitor over USB Serial/JTAG.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#include <stdio.h>
#include "hal/usb_serial_jtag_ll.h"
#include "esp_intr_alloc.h"
#include "soc/interrupts.h"
#include "esp_private/esp_clk.h"
#include "hello.h"
#include <inttypes.h>
#include "driver/spi_master.h"
#include <string.h>

#include "esp_twai.h"
#include "esp_twai_onchip.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

static spi_device_handle_t mcp;
typedef struct {
    uint32_t id;
    uint8_t ext, rtr, dlc, data[8];
} frame_t;
static QueueHandle_t queue;
static volatile uint32_t dropped;

// MCP2518FD SPI register access, little-endian payload.
static uint8_t io(uint16_t addr, bool write, uint8_t value) {
    spi_transaction_t t={.length=24,.flags=SPI_TRANS_USE_TXDATA|SPI_TRANS_USE_RXDATA,
        .tx_data={(write?0x20:0x30)|(addr>>8),addr&255,value}};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp,&t));
    return t.rx_data[2];
}
static uint8_t rd(uint16_t addr) { return io(addr,false,0); }
static void wr(uint16_t addr,uint8_t v) { io(addr,true,v); }
// Read the two-byte command and up to one classic RX object in a single CS window.
static void burst(uint16_t addr,uint8_t *out,size_t n) {
    uint8_t tx[18]={0x30|(addr>>8),addr&255}, rx[18];
    configASSERT(n<=16);
    spi_transaction_t t={.length=(n+2)*8,.tx_buffer=tx,.rx_buffer=rx};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp,&t));
    memcpy(out,rx+2,n);
}
static uint32_t word(uint16_t addr) {
    uint32_t v;
    burst(addr,(uint8_t *)&v,sizeof(v));
    return v;
}
static uint32_t can_clock_khz;
static bool init_a(void) {
    spi_bus_config_t bus = {.mosi_io_num=11,.miso_io_num=13,.sclk_io_num=12,
                            .quadwp_io_num=-1,.quadhd_io_num=-1};
    spi_device_interface_config_t dev = {.clock_speed_hz=8000000,.spics_io_num=10,.queue_size=1};
    ESP_ERROR_CHECK(spi_bus_initialize(SPI2_HOST,&bus,SPI_DMA_DISABLED));
    ESP_ERROR_CHECK(spi_bus_add_device(SPI2_HOST,&dev,&mcp));
    // A owns the dedicated SPI2 bus for the lifetime of this task.
    ESP_ERROR_CHECK(spi_device_acquire_bus(mcp,portMAX_DELAY));
    // Require a live oscillator and configuration mode before touching timing.
    vTaskDelay(pdMS_TO_TICKS(100));
    if (!(rd(0xe01)&4)) return false;
    wr(3,4);
    vTaskDelay(pdMS_TO_TICKS(30));
    if (((rd(2)>>5)&7)!=4) return false;
    spi_transaction_t reset={.length=16,.flags=SPI_TRANS_USE_TXDATA,.tx_data={0,0}};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp,&reset));
    vTaskDelay(pdMS_TO_TICKS(50));
    if (((rd(2)>>5)&7)!=4) return false;
    // 40 MHz / (1 + 31 + 8) = 1 Mbps. No TX FIFO or TX events.
    wr(2,0);
    wr(4,3); wr(5,7); wr(6,30); wr(7,0);
    if (word(4)!=0x001e0703) return false;
    wr(0x05c,0); wr(0x05f,15); // FSIZE is bits 28:24, 16 classic receive objects
    if ((rd(0x05f)&0x1f)!=15) return false;
    // CiTBC counts controller clocks with TBCPRE=0. Compare against ESP time.
    wr(0x14,0); wr(0x15,0); wr(0x16,1);
    wr(0x1d0,0);
    for(int i=0;i<8;i++) wr(0x1f0+i,0);
    wr(0x1d0,0x81); // all IDs to FIFO1
    wr(3,3); // listen only
    vTaskDelay(pdMS_TO_TICKS(50));
    if (((rd(2)>>5)&7)!=3 || rd(0x1d0)!=0x81) return false;
    int64_t start=esp_timer_get_time();
    uint32_t first=word(0x10);
    vTaskDelay(pdMS_TO_TICKS(200));
    int64_t elapsed_us=esp_timer_get_time()-start;
    uint32_t ticks=word(0x10)-first;
    can_clock_khz=(uint64_t)ticks*1000/elapsed_us;
    return can_clock_khz>=39800 && can_clock_khz<=40200;
}

static bool poll_a(frame_t *f) {
    if (!(rd(0x060)&1)) return false;
    uint32_t offset=word(0x064);
    if(offset>0x7f0) return false;
    uint16_t base=0x400+offset;
    uint8_t object[16];
    burst(base,object,sizeof(object));
    uint32_t id;
    memcpy(&id,object,sizeof(id));
    uint8_t flags=object[4];
    f->ext=!!(flags&16);
    f->rtr=!!(flags&32);
    f->dlc=flags&15;
    f->id=id&0x7ff;
    if(f->ext) f->id=(f->id<<18)|((id>>11)&0x3ffff);
    if (!f->rtr) memcpy(f->data,object+8,sizeof(f->data));
    wr(0x05d,1); // FIFO1 UINC
    return true;
}

static bool rx_b(twai_node_handle_t node,const twai_rx_done_event_data_t *evt,void *ctx) {
    frame_t f={0};
    twai_frame_t msg={.buffer=f.data,.buffer_len=8};
    BaseType_t wake=pdFALSE;
    if (twai_node_receive_from_isr(node,&msg)==ESP_OK) {
        f.id=msg.header.id; f.ext=msg.header.ide; f.rtr=msg.header.rtr; f.dlc=msg.header.dlc;
        if (xQueueSendFromISR(queue,&f,&wake)!=pdTRUE) ++dropped;
    }
    return wake==pdTRUE;
}

static bool init_b(void) {
    queue=xQueueCreate(128,sizeof(frame_t));
    if (!queue) return false;
    twai_onchip_node_config_t cfg={
        .io_cfg={.tx=7,.rx=6,.quanta_clk_out=-1,.bus_off_indicator=-1},
        .bit_timing.bitrate=1000000,.tx_queue_depth=1,.flags.enable_listen_only=1};
    twai_event_callbacks_t callbacks={.on_rx_done=rx_b};
    twai_node_handle_t node;
    return twai_new_node_onchip(&cfg,&node)==ESP_OK &&
           twai_node_register_event_callbacks(node,&callbacks,NULL)==ESP_OK &&
           twai_node_enable(node)==ESP_OK;
}

typedef struct {
    char channel;
    frame_t frame;
    uint32_t clock_khz,na,nb,loss,con,nbt,devid,poll_hz,max_gap_us,log_drops;
    uint8_t status;
    bool a,b;
} log_item_t;
static QueueHandle_t logs;

// Core 1 owns USB. Only CRC-checked HELLO gets a reply. Never wait inside the ISR.
static volatile uint32_t reply_drops;
static uint32_t text_timeouts;
static volatile uint32_t last_ping_ms;
static volatile bool ping_seen;
static hello_parser_t parser;
static portMUX_TYPE tx_lock=portMUX_INITIALIZER_UNLOCKED;

static void usb_irq(void *arg) {
    uint8_t input[64];
    usb_serial_jtag_ll_clr_intsts_mask(USB_SERIAL_JTAG_INTR_SERIAL_OUT_RECV_PKT);
    unsigned n=usb_serial_jtag_ll_read_rxfifo(input,sizeof(input));
    uint8_t output[3*HELLO_SIZE];
    unsigned count=0;
    unsigned bytes=0;
    if (!parser.used && short_reply(input,n)) {
        memcpy(output,input,n);
        bytes=n;
        count=1;
        n=0;
    }
    for (unsigned i=0;i<n;i++) {
        if (!hello_push(&parser,input[i])) continue;
        if (count==3) {
            ++reply_drops;
            continue;
        }
        memcpy(output+count*HELLO_SIZE,parser.data,HELLO_SIZE);
        ++count;
        bytes+=HELLO_SIZE;
    }
    if (!count) return;
    last_ping_ms=esp_timer_get_time()/1000;
    ping_seen=true;
    if (!usb_serial_jtag_ll_txfifo_writable()) {
        reply_drops+=count;
        return;
    }
    usb_serial_jtag_ll_write_txfifo(output,bytes);
    usb_serial_jtag_ll_txfifo_flush();
}

static bool quiet(void) {
    return ping_seen && (uint32_t)(esp_timer_get_time()/1000)-last_ping_ms<2000;
}

static void send_text(const char *line, int len) {
    int64_t deadline=esp_timer_get_time()+3000;
    while (len>0) {
        int n=len>63?63:len;
        portENTER_CRITICAL(&tx_lock);
        if (quiet()) {
            portEXIT_CRITICAL(&tx_lock);
            return;
        }
        if (usb_serial_jtag_ll_txfifo_writable()) {
            usb_serial_jtag_ll_write_txfifo((const uint8_t *)line,n);
            usb_serial_jtag_ll_txfifo_flush();
            line+=n;
            len-=n;
        }
        portEXIT_CRITICAL(&tx_lock);
        if (esp_timer_get_time()>=deadline) {
            if (len>0) ++text_timeouts;
            return;
        }
    }
}

static void usb_service(void *arg) {
    // The configured ESP-IDF USB console has already enabled the peripheral and PHY.
    ESP_ERROR_CHECK(esp_intr_alloc(ETS_USB_SERIAL_JTAG_INTR_SOURCE,ESP_INTR_FLAG_LEVEL1,
                                   usb_irq,NULL,NULL));
    usb_serial_jtag_ll_ena_intr_mask(USB_SERIAL_JTAG_INTR_SERIAL_OUT_RECV_PKT);
    for (;;) {
        log_item_t item;
        if (!xQueueReceive(logs,&item,portMAX_DELAY)) continue;
        if (quiet()) continue;
        char line[320];
        int len;
        if (item.channel) {
            const frame_t *f=&item.frame;
            len=snprintf(line,sizeof(line),"%c %s %08" PRIx32 " %s dlc=%u ",
                         item.channel,f->ext?"EXT":"STD",f->id,f->rtr?"RTR":"DATA",f->dlc);
            for(int i=0; !f->rtr && i<f->dlc && i<8; ++i)
                len+=snprintf(line+len,sizeof(line)-len,"%02x",f->data[i]);
            line[len++]='\n';
        } else {
            len=snprintf(line,sizeof(line),"CPU=%dMHz A_kHz=%lu usb_drops=%lu reply_drops=%lu text_timeouts=%lu FD_ID=%08" PRIx32 " CON=%08" PRIx32 " NBT=%08" PRIx32 " "
               "B601 T2CAN-FD LISTEN 1000000 A=%s rxA=%" PRIu32
               " FIFO1STA=%02x B=%s rxB=%" PRIu32 " queue_drop=%" PRIu32
               " poll_hz=%lu max_gap_us=%lu log_drops=%lu\n",
               esp_clk_cpu_freq()/1000000,(unsigned long)item.clock_khz,(unsigned long)(reply_drops+text_timeouts),
               (unsigned long)reply_drops,(unsigned long)text_timeouts,
               item.devid,item.con,item.nbt,item.a?"OK":"FAIL",item.na,item.status,
               item.b?"OK":"FAIL",item.nb,item.loss,(unsigned long)item.poll_hz,
               (unsigned long)item.max_gap_us,(unsigned long)item.log_drops);
        }
        if (len>0 && len<(int)sizeof(line)) send_text(line,len);
    }
}

static void wake_receiver(void *task) {
    xTaskNotifyGive((TaskHandle_t)task);
}

void app_main(void) {
    logs=xQueueCreate(40,sizeof(log_item_t));
    if (!logs || xTaskCreatePinnedToCore(usb_service,"usb_service",4096,NULL,8,NULL,1)!=pdPASS) abort();
    vTaskPrioritySet(NULL,5);
    const esp_timer_create_args_t cfg={.callback=wake_receiver,
        .arg=xTaskGetCurrentTaskHandle(),.name="rx_poll",.skip_unhandled_events=true};
    esp_timer_handle_t timer;
    ESP_ERROR_CHECK(esp_timer_create(&cfg,&timer));
    bool a=init_a(), b=init_b();
    ESP_ERROR_CHECK(esp_timer_start_periodic(timer,50));
    uint32_t na=0,nb=0;
    int64_t start=esp_timer_get_time(),prev=start;
    uint32_t polls=0,max_gap=0,lost_logs=0;
    for (;;) {
        int64_t now=esp_timer_get_time();
        uint32_t gap=(uint32_t)(now-prev);
        prev=now;
        if (gap>max_gap) max_gap=gap;
        ++polls;
        frame_t f={0};
        for(int i=0;i<32;++i) {
            bool ra=a && poll_a(&f);
            if (ra && ++na<=16) {
                log_item_t sample={.channel='A',.frame=f};
                if (!xQueueSend(logs,&sample,0)) ++lost_logs;
            }
            bool rb=b && xQueueReceive(queue,&f,0)==pdTRUE;
            if (rb && ++nb<=16) {
                log_item_t sample={.channel='B',.frame=f};
                if (!xQueueSend(logs,&sample,0)) ++lost_logs;
            }
            if(!ra && !rb) break;
        }
        if (now-start>=1000000) {
            log_item_t item={.clock_khz=can_clock_khz,.na=na,.nb=nb,.loss=dropped,.a=a,.b=b};
            if (a) {
                item.devid=word(0xe14);
                item.con=word(0);
                item.nbt=word(4);
                item.status=rd(0x60);
                item.a=((item.con>>21)&7)==3 && item.nbt==0x001e0703;
            }
            item.poll_hz=(uint32_t)((uint64_t)polls*1000000/(now-start));
            item.max_gap_us=max_gap;
            item.log_drops=lost_logs;
            if (!xQueueSend(logs,&item,0)) ++lost_logs;
            start=now;
            polls=max_gap=0;
        }
        ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
    }
}

