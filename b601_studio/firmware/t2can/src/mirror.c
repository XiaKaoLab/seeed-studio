// Optional commissioning repair: fixed zero-to-6000 timeout transition only.
// B601_VERIFY: read-only commissioning and local J6 dry-run deadline.
// LILYGO T-2CAN-FD V1.0 leased Type 24 telemetry with per-axis cache and CRC over USB Serial/JTAG.
// Created on 2026-12-19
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
#include "freertos/semphr.h"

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
static bool init_a(void) {
    spi_bus_config_t bus = {.mosi_io_num=11,.miso_io_num=13,.sclk_io_num=12,
                            .quadwp_io_num=-1,.quadhd_io_num=-1};
    spi_device_interface_config_t dev = {.clock_speed_hz=16000000,.spics_io_num=10,.queue_size=1};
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
    wr(0x05c,0); wr(0x05f,15); // FIFO1: 16 classic receive objects
    wr(0x1d0,0);
    for(int i=0;i<8;i++) wr(0x1f0+i,0);
    wr(0x1d0,0x81); // all IDs to FIFO1
    wr(3,3); // listen only
    vTaskDelay(pdMS_TO_TICKS(50));
    return ((rd(2)>>5)&7)==3 && rd(0x1d0)==0x81;
}

static bool compact;
static int64_t ready_us;
static bool poll_a(frame_t *f) {
    uint32_t offset;
    if(compact){
        uint8_t regs[8];
        burst(0x60,regs,8);
        if(!(regs[0]&1)) return false;
        ready_us=esp_timer_get_time();
        memcpy(&offset,regs+4,4);
    } else {
        if (!(rd(0x060)&1)) return false;
        ready_us=esp_timer_get_time();
        offset=word(0x064);
    }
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
    int64_t completed_us;
    uint32_t request_id;
    uint32_t wait_us,rx_us,us[7],values[7]; char channel;
    frame_t frame;
    uint32_t na,nb,loss,con,nbt,devid,poll_hz,max_gap_us,log_drops;
    uint8_t status;
    bool a,b;
} log_item_t;
static QueueHandle_t logs,commands;
// T-2CAN-FD temporary Type 0 probe. Internal loopback must pass first.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
static bool mode_a(uint8_t mode) {
    wr(3,mode);
    int64_t until=esp_timer_get_time()+10000;
    do {
        if ((rd(2)>>5)==mode) return true;
    } while (esp_timer_get_time()<until);
    return false;
}

// Fixed, zero-gain position test vectors for internal loopback only.
static void probe_a(unsigned axis, bool internal, log_item_t *result, unsigned vector) {
    if(vector && (!internal || axis!=6 || vector>6)) return;
    result->channel='!';
    result->na=axis;
    result->nb=internal;
    if (axis<1 || axis>7 || !mode_a(4)) return;
    wr(2,1); // RTXAT; TXQ and TEF disabled
    wr(0x68,0x80); // TX FIFO2, no RTR, no retries, one object
    wr(0x6a,0);
    wr(0x6b,0);
    result->con=word(0);
    result->nbt=word(0x68);
    if (rd(2)!=0x81 || word(4)!=0x001e0703 || (word(0x68)&0xffff00ff)!=0x80) return;
    if (!mode_a(internal?2:6)) return;
    result->con=word(0);
    uint32_t off=word(0x70);
    result->loss=off;
    result->status=rd(0x6c); result->devid=word(0x68);
    if (off!=256 || !(rd(0x6c)&1) || !(rd(2)&1) || rd(0x6a)!=0) return;
    uint16_t addr=0x400+off;
    uint8_t tx[16]={0},check[16];
    uint32_t id=0xff00u | axis;
    if(vector){
        static const int degrees[]={0,1,-1,5,-5,10,-10};
        // 4 pi rad = 720 degrees. Neutral velocity and torque, Kp=Kd=0.
        uint16_t position=(degrees[vector]+720)*65535u/1440u;
        id=(1u<<24)|(32767u<<8)|6u;
        tx[8]=position>>8;
        tx[9]=position&255;
        tx[10]=0x7f;
        tx[11]=0xff;
    }
    uint32_t packed=(id>>18)|((id&0x3ffffu)<<11);
    memcpy(tx,&packed,4);
    tx[4]=0x18;
    uint8_t wire[18]={0x20|(addr>>8),addr&255};
    memcpy(wire+2,tx,16);
    spi_transaction_t t={.length=144,.tx_buffer=wire};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp,&t));
    burst(addr,check,sizeof(check));
    memcpy(&result->max_gap_us,check,4);
    if (memcmp(tx,check,sizeof(tx)) || (rd(0x60)&1)) return;
    if(vector && (rd(2)>>5)!=2) return;
    int64_t start=esp_timer_get_time();
    wr(0x69,3);
    result->a=true;
    bool done=false;
    while(esp_timer_get_time()-start<40000) {
        if (!(rd(0x69)&2)) {
            done=true;
            result->status=rd(0x6c);
            if (result->status&0xf0) break;
        }
        frame_t f={0};
        if (poll_a(&f)) {
            result->frame=f;
            if (f.ext && !f.rtr && f.dlc==8 &&
                (internal ? (f.id==id && !memcmp(f.data,tx+8,8)) :
                 (f.id==((axis<<8)|0xfe)))) {
                result->b=true;
                break;
            }
        }
    }
    result->poll_hz=esp_timer_get_time()-start;
    result->status=rd(0x6c);
    result->max_gap_us=word(0x34);
    result->devid=word(0x3c);
    if (!done && (rd(0x69)&2)) wr(0x69,0);
}



// Fixed UUID and position reads. Stop on first invalid reply.
static bool prepare(int i,bool fast,uint16_t key){
        uint8_t wire[18]={0x25,0},check[16];
        uint32_t packed=((0xff01u+i)<<11) | (key ? (17u<<6):0);
        memcpy(wire+10,&key,2);
        memcpy(wire+2,&packed,4);
        wire[6]=0x18;
        spi_transaction_t t={.length=(fast && i)?48:144,.tx_buffer=wire};
        ESP_ERROR_CHECK(spi_device_polling_transmit(mcp,&t));
        burst(0x500,check,16);
        if(memcmp(check,wire+2,16)) return false;
        return true;
}
static void batch(log_item_t *r,int round) {
    static const uint8_t ids[7][8]=
#include "mirror_ids.inc"
;
    r->channel='#';
    r->nb=round;
    if(!mode_a(4)) return;
    wr(2,1); wr(0x68,0x80); wr(0x6a,0); wr(0x6b,0);
    if(rd(2)!=0x81 || word(4)!=0x001e0703 || (word(0x68)&0xffff00ff)!=0x80 || !mode_a(6)) return;
    if(word(0x70)!=256 || !(rd(0x6c)&1) || !(rd(2)&1) || rd(0x6a) || word(0x34)) return;
    bool fast=true;
#if defined(B601_PC_FEEDBACK) && defined(B601_TIMEOUT_REPAIR)
    const bool pipeline = round == 1;
#else
    const bool pipeline = false;
#endif
    compact=false;
    // Only position reads may overlap. One outstanding successor at most.
    // UUID verification is strictly serial.
    
    static const uint16_t keys[]={0,0x7019,0x7005,0x7028,0x700b};
    if((unsigned)round>=5) return;
    uint16_t key=keys[round];
    int64_t start=esp_timer_get_time();
    for(int i=0;i<7;i++){
        int64_t begin=esp_timer_get_time();
        if((!fast || !i) && !prepare(i,fast,key)) return;
        if(!pipeline || !i){
            if(rd(0x60)&1) return;
            wr(0x69,3);
        }
        if(fast){
            while(rd(0x69)&2){
                if(esp_timer_get_time()-begin>1500){wr(0x69,0);return;}
            }
            r->status=rd(0x6c);
            r->loss=word(0x34);
            if(r->status!=7 || r->loss) return;
            if(i<6 && !prepare(i+1,true,key)) return;
            if(pipeline && i<6) wr(0x69,3);
        }
        frame_t f={0};
        int64_t wait_start=esp_timer_get_time();
        while(esp_timer_get_time()-begin<5000){
            if(!fast && !(rd(0x69)&2) && (rd(0x6c)&0xf0)) break;
            if(poll_a(&f)) break;
        }
        if(f.ext){
            r->wait_us+=ready_us-wait_start;
            r->rx_us+=esp_timer_get_time()-ready_us;
        }
        if(!pipeline || i==6) r->status=rd(0x6c);
        r->loss=word(0x34);
        r->frame=f;
        memcpy(&r->values[i],f.data+4,4);
        if(r->status!=7 || r->loss || !f.ext || f.rtr || f.dlc!=8 ||
           (key ? (f.id!=((17u<<24)|((i+1u)<<8)|255) || memcmp(f.data,&key,2) || f.data[2] || f.data[3] || (key==0x7019 && (r->values[i]&0x7f800000)==0x7f800000)) :
           (f.id!=(((i+1u)<<8)|0xfe) || memcmp(f.data,ids[i],8)))){
            wr(0x69,0);
            return;
        }
        r->na++;
        r->us[i]=esp_timer_get_time()-begin;
    }
    r->poll_hz=esp_timer_get_time()-start;
}

#ifdef B601_TIMEOUT_REPAIR
// CAN A is left in normal mode by a successful read. Verify identity and
// current register immediately before each write. No retry or flash-save.
static bool locked_timeout(unsigned id) {
    if(id<1 || id>7) return false;
    log_item_t scan={0};
    batch(&scan,0);
    if(scan.na!=7) return false;
    memset(&scan,0,sizeof(scan));
    if(!mode_a(4)) return false;
    batch(&scan,2);
    if(scan.na!=7) return false;
    for(unsigned i=0;i<7;i++) if(scan.values[i]&255u) return false;
    memset(&scan,0,sizeof(scan));
    batch(&scan,3);
    if(scan.na!=7) return false;
    for(unsigned i=0;i<7;i++) if(scan.values[i] && scan.values[i]!=6000) return false;
    if(scan.values[id-1]!=0 || (rd(0x60)&1) || word(0x70)!=256) return false;
    uint8_t wire[18]={0x25,0,0,0,0,0,0x18,0,0,0,0x28,0x70,0,0,0x70,0x17,0,0},check[16];
    uint32_t packed=((0xff00u|id)<<11)|(18u<<6);
    memcpy(wire+2,&packed,4);
    spi_transaction_t t={.length=144,.tx_buffer=wire};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp,&t));
    burst(0x500,check,16);
    if(memcmp(check,wire+2,16) || word(0x34) || (rd(0x60)&1)) return false;
    int64_t end=esp_timer_get_time()+5000;
    wr(0x69,3);
    while(rd(0x69)&2) if(esp_timer_get_time()>end){wr(0x69,0);return false;}
    if(rd(0x6c)!=7 || word(0x34)) return false;
    frame_t f={0};
    while(esp_timer_get_time()<end){
        if(poll_a(&f)){
            // Type 2, RESET, no fault bits, exact motor and host IDs.
            return f.ext && !f.rtr && f.dlc==8 && f.id==((2u<<24)|(id<<8)|255);
        }
    }
    return false;
}
#endif

#if !defined(B601_TIMEOUT_REPAIR) || defined(B601_PC_FEEDBACK)
static bool toggle_report(unsigned id,bool on){
    if(id<1 || id>7 || (rd(0x69)&2) || word(0x70)!=256) return false;
    uint8_t wire[18]={0x25,0,0,0,0,0,0x18,0,0,0,1,2,3,4,5,6,on,0},check[16];
    uint32_t packed=((0xff00u|id)<<11)|(24u<<6);
    memcpy(wire+2,&packed,4);
    spi_transaction_t t={.length=144,.tx_buffer=wire};
    ESP_ERROR_CHECK(spi_device_polling_transmit(mcp,&t));
    burst(0x500,check,16);
    if(memcmp(check,wire+2,16)) return false;
    wr(0x69,3);
    int64_t limit=esp_timer_get_time()+2000;
    while(rd(0x69)&2) if(esp_timer_get_time()>limit){wr(0x69,0);return false;}
    return rd(0x6c)==7;
}
#endif
#ifndef B601_VERIFY
// The USB task transmits immutable cache updates. The CAN task never waits for USB.
static log_item_t latest[7];
static uint32_t sequence;
#endif
static volatile bool streaming;
static uint16_t crc16(const uint8_t *p,unsigned n){
    uint16_t crc=0xffff;
    while(n--){
        crc^=(uint16_t)*p++<<8;
        for(int i=0;i<8;i++) crc=(crc<<1)^((crc&0x8000)?0x1021:0);
    }
    return crc;
}
#ifndef B601_VERIFY
static void active_window(log_item_t *r,unsigned id){
    r->channel='@';r->nb=id;
    if(!mode_a(4)) return;
    wr(2,1);wr(0x68,0x80);wr(0x6a,0);wr(0x6b,0);
    if(rd(2)!=0x81 || word(4)!=0x001e0703 || (word(0x68)&0xffff00ff)!=0x80 || !mode_a(6)) return;
    if(word(0x34) || (rd(0x60)&1)) return;
    unsigned last=0;
    memset(latest,0,sizeof(latest));
    streaming=true;
    for(unsigned k=1;k<=7;k++){
        last=k;
        if(!toggle_report(k,true)){r->loss++;break;}
    }
    r->a=!r->loss;
    int64_t start=esp_timer_get_time(),lease=start+450000;
    while(!r->loss && esp_timer_get_time()<lease){
        uint8_t cmd;
        if(xQueueReceive(commands,&cmd,0)){
            if(cmd!=3) break;
            lease=esp_timer_get_time()+450000;
        }
        frame_t f={0};
        if(!poll_a(&f)){
            ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(10));
        } else {
            unsigned ax=(f.id>>8)&255;
            if(!f.ext || f.rtr || f.dlc!=8 || ax<1 || ax>7 ||
                ((f.id&0xffff00ff)!=0x180000ff && (f.id&0xffff00ff)!=0x020000ff)){
                r->loss++;break;
            }
            if((f.id>>24)==24){
                log_item_t *slot=&latest[ax-1];
                slot->channel='~';
                slot->frame=f;
                slot->na=++sequence;
                slot->nb=(uint32_t)esp_timer_get_time();
                if(!xQueueSend(logs,slot,0)){r->loss++;break;}
                r->na++;
            }
        }
        uint32_t now=(uint32_t)esp_timer_get_time();
        if(esp_timer_get_time()-start>60000){
            for(unsigned k=0;k<7;k++){
                if(!latest[k].channel || now-latest[k].nb>50000) r->loss++;
            }
        }
    }
    int64_t end;
    r->b=true;
    for(unsigned k=1;k<=last;k++){
        bool stopped=false;
        for(int n=0;n<3 && !stopped;n++) stopped=toggle_report(k,false);
        if(!stopped) r->b=false;
    }
    end=esp_timer_get_time()+120000;
    while(esp_timer_get_time()<end){
        frame_t f={0};
        if(poll_a(&f) && esp_timer_get_time()>end-100000) r->us[2]++;
    }
    r->devid=word(0x34);
    streaming=false;
}
#else
typedef struct {
    int64_t received_us;
    uint32_t request_id;
    uint8_t code;
} verify_command_t;

static void queue_verify(uint8_t code) {
    verify_command_t item={.received_us=esp_timer_get_time(),.code=code};
    // A pending heartbeat must never crowd out STOP. Queue length is one.
    if(code==7) xQueueOverwriteFromISR(commands,&item,NULL);
    else xQueueSendFromISR(commands,&item,NULL);
}

// No CAN or SPI access. Check USB lease expiry and absolute dry-run deadline.
static void dry_run(log_item_t *r, int64_t start) {
    r->channel='D';
    int64_t last=start;
    for(;;){
        int64_t now=esp_timer_get_time();
        if(now-start>=500000){r->status=3;break;}
        if(now-last>=50000){r->status=2;break;}
        verify_command_t item;
        if(xQueueReceive(commands,&item,0)){
            if(item.code!=6 || item.received_us<last){r->status=1;break;}
            last=item.received_us;
            r->na++;
        }
        ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(1));
    }
    r->poll_hz=esp_timer_get_time()-start;
}
#endif

#if defined(B601_VERIFY) && (!defined(B601_TIMEOUT_REPAIR) || defined(B601_PC_FEEDBACK))
#include "shadow_window.h"
// Passive measurement only. No reference generation or actuator output.
static bool j6_register(uint16_t key,uint32_t *bits,uint32_t *stamp,int64_t start){
    if((key!=0x701b && key!=0x7019 && key!=0x700b) || (rd(0x60)&1) || (rd(0x69)&2) ||
       word(0x70)!=256 || !prepare(5,false,key)) return false;
    int64_t end=esp_timer_get_time()+2500;
    wr(0x69,3);
    while(rd(0x69)&2) if(esp_timer_get_time()>=end){wr(0x69,0);return false;}
    if(rd(0x6c)!=7) return false;
    frame_t f={0};
    while(esp_timer_get_time()<end){
        if(!poll_a(&f)) continue;
        if(!f.ext || f.rtr || f.dlc!=8 || f.id!=0x110006ff ||
           memcmp(f.data,&key,2) || f.data[2] || f.data[3] || word(0x34)) return false;
        *stamp=ready_us-start;
        memcpy(bits,f.data+4,4);
        return (*bits&0x7f800000)!=0x7f800000;
    }
    return false;
}

#include "j6_velocity.h"
#include "j6_imm.h"
#include "j6_projection.h"
#include "esp_cpu.h"
// Board-clock observation only. CAN task owns this buffer. No USB writes
// during capture. Fetch immutable pages only after verified report shutdown.
static uint8_t sync_rows[360][16];
static unsigned sync_count;
static uint32_t sync_token;

static void sync_window(log_item_t *r,verify_command_t start){
    r->channel='S';
    r->request_id=start.request_id;
    sync_token=0;
    sync_count=0;
    log_item_t scan={0};
    batch(&scan,0);
    if(scan.na!=7 || esp_timer_get_time()-start.received_us>=15000) return;
    unsigned last=0;
    int64_t beat=start.received_us,seen[7]={0};
    for(unsigned id=1;id<=7;id++){
        last=id;
        if(!toggle_report(id,true)) goto sync_cleanup;
    }
    int64_t begin=esp_timer_get_time();
    while(esp_timer_get_time()-begin<400000){
        int64_t now=esp_timer_get_time();
        if(now-beat>=50000 || now-start.received_us>=450000) goto sync_cleanup;
        verify_command_t cmd;
        if(xQueueReceive(commands,&cmd,0)){
            if(cmd.code!=6 || cmd.received_us<beat || cmd.received_us-beat>=50000) goto sync_cleanup;
            beat=cmd.received_us;
        }
        for(int i=0;i<7;i++)
            if(now-(seen[i]?seen[i]:begin)>=15000) goto sync_cleanup;
        frame_t f={0};
        if(!poll_a(&f)){
            ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(1));
            continue;
        }
        unsigned id=(f.id>>8)&255;
        if(!f.ext || f.rtr || f.dlc!=8 || id<1 || id>7) goto sync_cleanup;
        if((f.id&0xffff00ff)==0x020000ff) continue;
        if((f.id&0xffff00ff)!=0x180000ff || shadow_word(f.data+6)>=650 ||
           sync_count>=360 || (seen[id-1] && ready_us-seen[id-1]>=15000)) goto sync_cleanup;
        seen[id-1]=ready_us;
        uint32_t stamp=ready_us-start.received_us;
        uint8_t *row=sync_rows[sync_count++];
        memcpy(row,&stamp,4);
        memcpy(row+4,&f.id,4);
        memcpy(row+8,f.data,8);
    }
    r->a=true;
sync_cleanup:
    r->poll_hz=esp_timer_get_time()-start.received_us;
    r->na=sync_count;
    r->b=true;
    for(unsigned id=1;id<=last;id++){
        bool off=false;
        for(int n=0;n<3 && !off;n++) off=toggle_report(id,false);
        if(!off) r->b=false;
    }
    int64_t end=esp_timer_get_time()+120000;
    while(esp_timer_get_time()<end){
        frame_t f={0};
        if(poll_a(&f) && esp_timer_get_time()>end-100000) r->b=false;
    }
    if(word(0x34)) r->b=false;
}

static void speed_window(log_item_t *r,int64_t start){
    r->channel='V';

    adaptive_velocity_t adaptive={0};
    imm_t imm={0};
    j6_projection_t projection={0};
    log_item_t scan={0};
    batch(&scan,0);
    if(scan.na!=7 || esp_timer_get_time()-start>15000) return;
    int64_t last=start;
    // Warm instruction paths with separate state, before telemetry starts.
    imm_t warm={0};
    volatile float warm_input=0.0001f;
    if(!imm_update(&warm,1,0) || !imm_update(&warm,10001,warm_input)) return;

    adaptive_velocity_t warm_ad={0};
    for(unsigned i=1;i<=10001;i+=10000){
        if(!adaptive_update(&warm_ad,i,warm_input)) return;
    }
    warm_input=warm_ad.x.v+warm.rad_s;
    if(!toggle_report(6,true)) goto cleanup_speed;
    while(r->na<40 && esp_timer_get_time()-start<480000){
        verify_command_t cmd;
        if(xQueueReceive(commands,&cmd,0)) break;
        frame_t f={0};
        if(!poll_a(&f)){
            if(esp_timer_get_time()-last>=15000) break;
            ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(1));
            continue;
        }
        if(!f.ext || f.rtr || f.dlc!=8) break;
        if(f.id==0x020006ff) continue;
        if(f.id!=0x180006ff || shadow_word(f.data+6)>=650 || ready_us-last>=15000) break;
        last=ready_us;
        log_item_t row={.channel='v',.na=r->na,.frame=f,.poll_hz=last-start};
        if(!j6_register(0x701b,&row.values[0],&row.us[0],start) ||
           !j6_register(0x7019,&row.values[1],&row.us[1],start)) break;
        float q;
        memcpy(&q,&row.values[1],4);
        uint32_t begin=esp_cpu_get_cycle_count();
        memcpy(&row.values[3],f.data+4,4);
        if(!adaptive_update(&adaptive,row.us[1],q)) break;
        memcpy(&row.values[4],&adaptive.x.v,4);
        memcpy(&row.values[5],&adaptive.nis,4);
        row.values[6]=adaptive.isolated;
        uint32_t split=esp_cpu_get_cycle_count();
        row.us[2]=split-begin;
        if(!imm_update(&imm,row.us[1],q)) break;
        if(!j6_project(&projection,row.us[1],q,imm.rad_s)) break;
        memcpy(&row.values[2],&projection.v_rad_s,4);
        memcpy(&row.us[3],&imm.rad_s,4);
        memcpy(&row.us[4],imm.prob,12);
        row.rx_us=esp_cpu_get_cycle_count()-split;
        if(!xQueueSend(logs,&row,0)) break;
        r->na++;
    }
cleanup_speed:
    r->poll_hz=esp_timer_get_time()-start;
    for(unsigned i=0;i<3 && !r->b;i++) r->b=toggle_report(6,false);
    int64_t end=esp_timer_get_time()+120000;
    while(esp_timer_get_time()<end){
        frame_t f={0};
        if(poll_a(&f) && esp_timer_get_time()>end-100000) r->b=false;
    }
    if(word(0x34)) r->b=false;
}

// Dedicated RESET-to-RESET diagnostic only. No fault clear, no enable.
static bool disable_j6_reset(log_item_t *r,int64_t trigger){
    if((rd(0x69)&2) || word(0x70)!=256) return false;
    uint8_t wire[18]={0x25,0,0,0,0,0,0x18},check[16];
    uint32_t packed=(0xff06u<<11)|(4u<<6);
    memcpy(wire+2,&packed,4);
    spi_transaction_t tx={.length=144,.tx_buffer=wire};
    if(spi_device_polling_transmit(mcp,&tx)!=ESP_OK) return false;
    burst(0x500,check,16);
    if(memcmp(check,wire+2,16)) return false;
    // Bound the drain. Any stale ACK or unknown frame invalidates attribution,
    // but never prevents the disable transmission.
    bool clean=!word(0x34);
    int64_t drain_end=esp_timer_get_time()+400;
    for(unsigned i=0;i<7 && esp_timer_get_time()<drain_end;i++){
        frame_t queued={0};
        if(!poll_a(&queued)) break;
        unsigned id=(queued.id>>8)&255;
        if(!queued.ext || queued.rtr || queued.dlc!=8 || id<1 || id>7 ||
           queued.id!=(0x180000ffu|(id<<8))) clean=false;
    }
    if(rd(0x60)&1) clean=false;
    int64_t begin=esp_timer_get_time();
    r->values[2]=begin-trigger;
    wr(0x69,3);
    while(rd(0x69)&2) if(esp_timer_get_time()-begin>=2000){wr(0x69,0);return false;}
    if(rd(0x6c)!=7) return false;
    frame_t f={0};
    while(esp_timer_get_time()-begin<5000){
        if(!poll_a(&f)) continue;
        // Type 24 streaming reports can interleave with the Type 2 response.
        unsigned id=(f.id>>8)&255;
        if(f.ext && !f.rtr && f.dlc==8 && id>=1 && id<=7 &&
           f.id==(0x180000ffu|(id<<8))) continue;
        r->rx_us=esp_timer_get_time()-begin;
        return clean && f.ext && !f.rtr && f.dlc==8 && f.id==0x020006ffu &&
               !word(0x34) && r->rx_us<5000;
    }
    return false;
}
#if defined(B601_PC_FEEDBACK) && defined(B601_TIMEOUT_REPAIR)
#define J6_GUARD 1
#include "j6_info.h"

// One bounded read. Never switch protocols, set a limit or retry on another ID.
static void read_j6_info(log_item_t *r, int64_t requested_us) {
    r->channel='#';
    r->nb=J6_INFO_COMMAND-1;
    log_item_t ids={0};
    if(esp_timer_get_time()-requested_us>=15000) return;
    batch(&ids,0);
    if(ids.na!=7 || esp_timer_get_time()-requested_us>=15000) return;
    const uint16_t keys[]={0x700b,0x7019,0x701b};
    for(unsigned i=0;i<3;i++){
        if(!j6_register(keys[i],&r->values[i],&r->us[i],requested_us)) return;
    }
    if((rd(0x60)&1) || (rd(0x69)&2) || word(0x70)!=256 || word(0x34)) return;
    uint8_t wire[18]={0x25,0},check[16];
    j6_version_object(wire+2);
    spi_transaction_t tx={.length=144,.tx_buffer=wire};
    if(spi_device_polling_transmit(mcp,&tx)!=ESP_OK) return;
    burst(0x500,check,16);
    if(memcmp(wire+2,check,16) || (rd(0x60)&1) || (rd(2)>>5)!=6) return;
    int64_t begin=esp_timer_get_time();
    if(begin-requested_us>=15000) return;
    wr(0x69,3);
    while(rd(0x69)&2) if(esp_timer_get_time()-begin>=2500){wr(0x69,0);return;}
    r->status=rd(0x6c);
    if(r->status!=7) return;
    frame_t f={0};
    while(esp_timer_get_time()-begin<2500){
        if(!poll_a(&f)) continue;
        r->poll_hz=esp_timer_get_time()-requested_us;
        r->loss=word(0x34);
        r->values[3]=f.id;
        memcpy(r->values+4,f.data,8);
        r->values[6]=ready_us-begin;
        if(f.ext && !f.rtr && f.dlc==8 && !r->loss && !(rd(0x60)&1) &&
           r->poll_hz<15000 && r->values[6]<2500 && j6_version_reply(f.id,f.data)) r->na=1;
        return;
    }
}
// The supervisor can stop a stalled observer between SPI transactions.
// It never writes motion frames and does not claim coverage of a wedged SPI bus.
static SemaphoreHandle_t guard_lock;
static TaskHandle_t guard_task;
static esp_timer_handle_t guard_timer;
static struct {
    int64_t tick_us, beat_us, end_us;
    unsigned reason;
    bool active, ack, tracking, takeover;
    shadow_window_t rx;
    log_item_t reply;
} guard;

static void guard_wake(void *unused){
    (void)unused;
    xTaskNotifyGive(guard_task);
}
static void guard_watch(void *unused){
    (void)unused;
    for(;;){
        ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
        xSemaphoreTake(guard_lock,portMAX_DELAY);
        if(guard.active && !guard.reason){
            int64_t deadline=guard.tick_us+15000;
            unsigned reason=2; // stalled observer
            if(guard.beat_us+50000<deadline){deadline=guard.beat_us+50000;reason=1;}
            if(guard.end_us<deadline){deadline=guard.end_us;reason=3;}
            int64_t now=esp_timer_get_time();
            if(now>=deadline){
                guard.reason=reason;
                guard.ack=disable_j6_reset(&guard.reply,deadline);
            }else if(guard.tracking && now-guard.tick_us>=7500 && deadline-now>500){
                // A missed observer cycle can leave >7 reports queued before
                // the 15 ms trip. Take over RX without renewing either lease.
                frame_t f={0};
                if(poll_a(&f)){
                    guard.takeover=true;
                    if(!f.ext || f.rtr || f.dlc!=8 ||
                       !shadow_sample(&guard.rx,f.id,f.data,now) || word(0x34)){
                        guard.reason=4;
                        disable_j6_reset(&guard.reply,now);
                        guard.ack=false;
                    }
                }
            }
        }
        xSemaphoreGive(guard_lock);
    }
}
static void guard_init(void){
    guard_lock=xSemaphoreCreateMutex();
    if(!guard_lock || xTaskCreatePinnedToCore(guard_watch,"j6_guard",4096,NULL,10,&guard_task,0)!=pdPASS) abort();
    const esp_timer_create_args_t cfg={.callback=guard_wake,.name="j6_guard",.skip_unhandled_events=true};
    ESP_ERROR_CHECK(esp_timer_create(&cfg,&guard_timer));
}
static void guard_begin(int64_t start){
    xSemaphoreTake(guard_lock,portMAX_DELAY);
    memset(&guard,0,sizeof(guard));
    guard.tick_us=esp_timer_get_time();
    guard.beat_us=start;
    guard.end_us=start+500000;
    guard.active=true;
    xSemaphoreGive(guard_lock);
    ESP_ERROR_CHECK(esp_timer_start_periodic(guard_timer,500));
}
static bool guarded_poll(frame_t *f,bool *ready){
    xSemaphoreTake(guard_lock,portMAX_DELAY);
    bool ok=!guard.reason && !guard.takeover;
    *ready=ok && poll_a(f);
    xSemaphoreGive(guard_lock);
    return ok;
}
static bool guard_refresh(int64_t tick,int64_t beat){
    xSemaphoreTake(guard_lock,portMAX_DELAY);
    int64_t now=esp_timer_get_time();
    bool ok=!guard.reason && !guard.takeover && now-guard.tick_us<15000 && now-guard.beat_us<50000 &&
            now<guard.end_us && !word(0x34);
    if(ok){guard.tick_us=tick;guard.beat_us=beat;guard.tracking=true;}
    xSemaphoreGive(guard_lock);
    return ok;
}
static bool guard_finish(log_item_t *r){
    ESP_ERROR_CHECK(esp_timer_stop(guard_timer));
    xSemaphoreTake(guard_lock,portMAX_DELAY);
    guard.active=false;
    unsigned reason=guard.reason;
    if(reason){
        r->status=reason==3?J6_EXPIRED:J6_STALE;
        r->values[2]=guard.reply.values[2];
        r->values[3]=reason;
        r->values[4]=reason==2?15000:reason==1?50000:500000;
        r->rx_us=guard.reply.rx_us;
        r->a=guard.ack;
    }
    xSemaphoreGive(guard_lock);
    return reason!=0;
}
#endif
static void observe_j6(log_item_t *r,int64_t start,bool check_stop,bool stall){
    bool supervised=false;
    (void)stall;
    shadow_window_t w={0};
    r->channel=check_stop?'K':'J';
    r->status=J6_FAULT;
    log_item_t scan={0};
    batch(&scan,0);
    if(scan.na!=7 || esp_timer_get_time()-start>=15000) return;
    memset(&scan,0,sizeof(scan));
    batch(&scan,4);
    if(scan.na!=7 || esp_timer_get_time()-start>=20000) return;
    float cap_nm;
    memcpy(&cap_nm,&scan.values[5],4);
    if(!isfinite(cap_nm) || cap_nm<=0 || cap_nm>17) return;
    r->values[0]=(uint32_t)(cap_nm*1000.f);
    w.input.identity_ok=true;
    w.input.heartbeat_us=start;
    int64_t trigger=0;
    unsigned last=0;
    for(unsigned k=1;k<=7;k++){
        last=k;
        if(!toggle_report(k,true)) goto cleanup;
    }
#ifdef J6_GUARD
    if(check_stop){guard_begin(start);supervised=true;}
#endif
    int64_t next=esp_timer_get_time()+10000, prev=0;
    for(;;){
        int64_t now=esp_timer_get_time();
        if(now-start>=500000){trigger=start+500000;r->status=J6_EXPIRED;break;}
        if(now-w.input.heartbeat_us>=50000){trigger=w.input.heartbeat_us+50000;r->values[3]=1;r->status=J6_STALE;break;}
        verify_command_t cmd;
        if(xQueueReceive(commands,&cmd,0)){
            if(cmd.code!=6){trigger=cmd.received_us;r->status=cmd.code==7?J6_STOP:J6_FAULT;break;}
            if(cmd.received_us<w.input.heartbeat_us || cmd.received_us-w.input.heartbeat_us>=50000)
                {r->status=J6_STALE;break;}
            w.input.heartbeat_us=cmd.received_us;
        }
        frame_t f={0};
        bool ready=false;
#ifdef J6_GUARD
        if(supervised){
            if(!guarded_poll(&f,&ready)) break;
        }else
#endif
        ready=poll_a(&f);
        if(ready){
            if(!f.ext || f.rtr || f.dlc!=8){r->devid=1;break;}
            unsigned ax=(f.id>>8)&255;
            if((f.id&0xffff00ff)==0x020000ff && ax>=1 && ax<=7) continue;
            int64_t sampled=esp_timer_get_time();
            int64_t previous=(ax>=1 && ax<=7) ? w.seen_us[ax-1] : 0;
            if(!shadow_sample(&w,f.id,f.data,sampled)){
                r->devid=2;
                r->frame=f;
                r->wait_us=previous ? sampled-previous : 0;
                break;
            }
            r->nb++;
        } else ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(1));
        now=esp_timer_get_time();
        if(now>=next){
            if(now-next>=5000){r->devid=3;r->wait_us=now-next;break;}
            if(!supervised && word(0x34)){r->devid=4;break;}
            if(now-w.input.heartbeat_us>=50000){
                trigger=w.input.heartbeat_us+50000;
                r->values[3]=1;
                r->status=J6_STALE;
                break;
            }
            j6_state_t state=shadow_step(&w,now);
            if(state!=J6_TRACK){r->status=state;break;}
            float effort_nm;
            if(!shadow_effort(&w,cap_nm,&effort_nm)){r->devid=5;break;}
            uint32_t magnitude=(uint32_t)(fabsf(effort_nm)*1000000.f);
            if(magnitude>r->values[1]) r->values[1]=magnitude;
            if(prev && now-prev>r->max_gap_us) r->max_gap_us=now-prev;
            prev=now;
            next+=5000;
            r->na++;
#ifdef J6_GUARD
            if(supervised){
                if(!guard_refresh(now,w.input.heartbeat_us)) break;
                if(stall && r->na==4){
                    vTaskDelay(4);
                    r->values[5]=esp_timer_get_time()-now;
                    break;
                }
            }
#endif
        }
    }
cleanup:
    r->poll_hz=esp_timer_get_time()-start;
    bool already_sent=false;
#ifdef J6_GUARD
    if(supervised) already_sent=guard_finish(r);
#endif
    if(check_stop && last && !already_sent){
        if(!trigger) trigger=esp_timer_get_time();
        r->values[4]=trigger-w.input.heartbeat_us;
        r->a=disable_j6_reset(r,trigger);
    }
    r->b=true;
    for(unsigned k=1;k<=last;k++){
        bool off=false;
        for(unsigned attempt=0;attempt<3 && !off;attempt++) off=toggle_report(k,false);
        if(!off) r->b=false;
    }
    int64_t end=esp_timer_get_time()+120000;
    while(esp_timer_get_time()<end){
        frame_t f={0};
        if(poll_a(&f) && esp_timer_get_time()>end-100000) r->b=false;
    }
    if(word(0x34)) r->b=false;

}
#endif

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
#ifdef B601_VERIFY
#if !defined(B601_TIMEOUT_REPAIR) || defined(B601_PC_FEEDBACK)
    if(n==12 && !memcmp(input,"S7RQ",4) && (input[4]^input[5])==255 &&
       (input[4]==11 || (input[4]>=32 && input[4]<152)) &&
       crc16(input,10)==(input[10]|(input[11]<<8))){
        verify_command_t cmd={.received_us=esp_timer_get_time(),.code=input[4]};
        memcpy(&cmd.request_id,input+6,4);
        if(cmd.request_id) xQueueSendFromISR(commands,&cmd,NULL);
        return;
    }
#if !defined(B601_PC_FEEDBACK) || defined(B601_TIMEOUT_REPAIR)
#ifdef J6_GUARD
    if(n==8 && !memcmp(input,"J6LP",4) && input[4]>=1 && input[4]<=6 &&
       (input[4]^input[5])==255 && crc16(input,6)==(input[6]|(input[7]<<8))){
        verify_command_t cmd={.received_us=esp_timer_get_time(),.code=13,.request_id=input[4]};
        xQueueSendFromISR(commands,&cmd,NULL);
        return;
    }
    if(n==12 && !memcmp(input,"J6-STALL-CHK",12)){queue_verify(12);return;}
#endif
    if(n==12 && !memcmp(input,"J6-STOP-TEST",12)){queue_verify(9);return;}
#endif
#ifndef B601_PC_FEEDBACK
    if(n==12 && !memcmp(input,"J6-SPEED-001",12)){queue_verify(10);return;}
    if(n==12 && !memcmp(input,"J6-SHADOW-V1",12)){queue_verify(8);return;}
#endif
#endif
    // Read-only batch request: magic, opcode, complement, nonzero host sequence, CRC.
    if(n==12 && !memcmp(input,"BRQ2",4) && ((input[4]>=1 && input[4]<=4)
#ifdef J6_GUARD
       || input[4]==J6_INFO_COMMAND
#endif
       ) &&
       (input[4]^input[5])==255 && crc16(input,10)==(input[10]|(input[11]<<8))){
        verify_command_t cmd={.received_us=esp_timer_get_time(),.code=input[4]};
        memcpy(&cmd.request_id,input+6,4);
        if(cmd.request_id) xQueueSendFromISR(commands,&cmd,NULL);
        return;
    }
#ifdef B601_TIMEOUT_REPAIR
    if(n==16 && !memcmp(input,"TMO-7028-6000:",14) && input[14]>=1 && input[14]<=7 &&
       (input[14]^input[15])==255){
        uint8_t code=16+input[14];
        queue_verify(code);
        return;
    }
#endif
    if(n==8 && !memcmp(input,"B601V1",6) && input[6]<8 && (input[6]^input[7])==255) {
        queue_verify(input[6]);
        return;
    }
#else
    if (n==16 && !memcmp(input,"T2ID-a61bc410-A",15) && input[15]>='0' && input[15]<='4') {
        uint8_t axis=input[15]-'0';
        xQueueSendFromISR(commands,&axis,NULL);
        return;
    }
#endif
    if(streaming) return;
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
    // VERIFY1 batches span three USB packets. Bound each stalled packet
    // independently, with an absolute cap for the entire response.
    int64_t deadline=esp_timer_get_time()+3000;
#ifdef B601_VERIFY
    const int64_t hard_us=deadline+9000;
    // PHY6 is one complete short packet. Retry FIFO readiness on the USB
    // service core only, never retry after enqueue or alter CAN deadlines.
    const bool phy6 = len==63 && !memcmp(line,"P6B",3);
    if (phy6) deadline=hard_us;
#endif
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
#ifdef B601_VERIFY
            int64_t next_us=esp_timer_get_time()+3000;
            deadline=next_us<hard_us ? next_us : hard_us;
#endif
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
        if(item.channel=='~'){
            uint8_t packet[24]={0xb6,0x01};
            memcpy(packet+2,&item.na,4);
            memcpy(packet+6,&item.nb,4);
            memcpy(packet+10,&item.frame.id,4);
            memcpy(packet+14,item.frame.data,8);
            uint16_t crc=crc16(packet,22);
            memcpy(packet+22,&crc,2);
            send_text((const char*)packet,24);
            continue;
        }else if(item.channel=='@'){
            len=snprintf(line,sizeof(line),"STOP off=%d late=%u bad=%u errors=%u n=%u\n",
                item.b,(unsigned)item.us[2],(unsigned)item.loss,(unsigned)item.devid,(unsigned)item.na);
        }else if(item.channel=='#'){
#ifdef B601_VERIFY
            if(item.request_id){
                uint8_t out[54]={'B','R','S','2',item.nb,item.na,item.status,item.loss!=0};
                memcpy(out+8,&item.request_id,4);
                memcpy(out+12,&item.completed_us,8);
                memcpy(out+20,&item.poll_hz,4);
                memcpy(out+24,item.values,28);
                uint16_t sum=crc16(out,52);
                memcpy(out+52,&sum,2);
                send_text((const char*)out,sizeof(out));
                continue;
            }
#endif
            len=snprintf(line,sizeof(line),"BATCH %u %u %u %u %u",(unsigned)item.nb,(unsigned)item.na,item.status,(unsigned)item.loss,(unsigned)item.poll_hz);
            for(int i=0;i<7;i++) len+=snprintf(line+len,sizeof(line)-len," %u",(unsigned)item.us[i]);
            for(int i=0;i<7;i++) len+=snprintf(line+len,sizeof(line)-len," %08x",(unsigned)item.values[i]);
            len+=snprintf(line+len,sizeof(line)-len," %08x",(unsigned)item.frame.id);
            for(int i=0;i<8;i++) len+=snprintf(line+len,sizeof(line)-len,"%02x",item.frame.data[i]);
            len+=snprintf(line+len,sizeof(line)-len," %u %u",(unsigned)item.wait_us,(unsigned)item.rx_us);
            line[len++]='\n';
#ifdef B601_VERIFY
        }else if(item.channel=='S'){
            uint8_t out[63]={'S','7','R',item.status};
            memcpy(out+4,&item.request_id,4);
            memcpy(out+8,&item.na,4);
            out[12]=item.a+2*item.b;
            if(item.status) memcpy(out+13,item.values,28);
            if(item.status) memcpy(out+41,item.us,20);
            else memcpy(out+13,&item.poll_hz,4);
            uint16_t sum=crc16(out,61);
            memcpy(out+61,&sum,2);
            send_text((const char*)out,sizeof(out));
            continue;
        }else if(item.channel=='v'){
            // One short USB transfer per sample. p(CA) = 1 - p(rest) - p(CV).
            uint8_t out[63]={'P','6','B',item.na,item.values[6]};
            uint16_t dv=item.us[0]-item.poll_hz,dq=item.us[1]-item.poll_hz;
            memcpy(out+5,&item.poll_hz,4);
            memcpy(out+9,&dv,2);
            memcpy(out+11,&dq,2);
            memcpy(out+13,item.frame.data,4);
            memcpy(out+17,item.values,24);
            memcpy(out+41,&item.us[3],12);
            memcpy(out+53,&item.us[2],4);
            memcpy(out+57,&item.rx_us,4);
            uint16_t sum=crc16(out,61);
            memcpy(out+61,&sum,2);
            send_text((const char*)out,sizeof(out));
            continue;
        }else if(item.channel=='V'){
            len=snprintf(line,sizeof(line),"VEND %u %u %u\n",(unsigned)item.na,(unsigned)item.b,(unsigned)item.poll_hz);
        }else if(item.channel=='K'){
#ifdef B601_PC_FEEDBACK
            len=snprintf(line,sizeof(line),"J6ACK6 %u %u %u %u %u %u %u %u %u %u %u %u %u %u\n",
                item.status,(unsigned)item.na,(unsigned)item.nb,(unsigned)item.poll_hz,
                (unsigned)item.max_gap_us,(unsigned)item.b,(unsigned)item.a,
                (unsigned)item.rx_us,(unsigned)item.values[0],(unsigned)item.values[1],
                (unsigned)item.values[2],(unsigned)item.values[3],(unsigned)item.values[4],(unsigned)item.values[5]);
#else
            len=snprintf(line,sizeof(line),"J6ACK %u %u %u %u %u %u %u %u %u %u\n",
                item.status,(unsigned)item.na,(unsigned)item.nb,(unsigned)item.poll_hz,
                (unsigned)item.max_gap_us,(unsigned)item.b,(unsigned)item.a,
                (unsigned)item.rx_us,(unsigned)item.values[0],(unsigned)item.values[1]);
#endif
        }else if(item.channel=='J'){
            if(item.status==J6_FAULT){
                len=snprintf(line,sizeof(line),"J6OBS FAULT code=%u id=%08x gap_us=%u data=",
                    (unsigned)item.devid,(unsigned)item.frame.id,(unsigned)item.wait_us);
                for(unsigned i=0;i<8;i++) len+=snprintf(line+len,sizeof(line)-len,"%02x",item.frame.data[i]);
                len+=snprintf(line+len,sizeof(line)-len," off=%u elapsed_us=%u\n",(unsigned)item.b,(unsigned)item.poll_hz);
            }else len=snprintf(line,sizeof(line),"J6OBS %u %u %u %u %u %u 0\n",
                item.status,(unsigned)item.na,(unsigned)item.nb,(unsigned)item.poll_hz,
                (unsigned)item.max_gap_us,(unsigned)item.b);
        }else if(item.channel=='D'){
            len=snprintf(line,sizeof(line),"DRY J6 reason=%u elapsed_us=%lu beats=%lu motion_tx=0\n",
                item.status,(unsigned long)item.poll_hz,(unsigned long)item.na);
#endif
        } else if (item.channel=='!') {
            const frame_t *f=&item.frame;
            len=snprintf(line,sizeof(line),"PROBE axis=%lu internal=%lu issued=%d match=%d con=%08lx fifo=%08lx off=%lu sta=%02x trec=%08lx diag=%08lx elapsed_us=%lu rx=%08lx dlc=%u data=",
                (unsigned long)item.na,(unsigned long)item.nb,item.a,item.b,(unsigned long)item.con,(unsigned long)item.nbt,(unsigned long)item.loss,item.status,
                (unsigned long)item.max_gap_us,(unsigned long)item.devid,(unsigned long)item.poll_hz,(unsigned long)f->id,f->dlc);
            for(int i=0;i<8;i++) len+=snprintf(line+len,sizeof(line)-len,"%02x",f->data[i]);
            line[len++]='\n';
        } else if (item.channel) {
            const frame_t *f=&item.frame;
            len=snprintf(line,sizeof(line),"%c %s %08" PRIx32 " %s dlc=%u ",
                         item.channel,f->ext?"EXT":"STD",f->id,f->rtr?"RTR":"DATA",f->dlc);
            for(int i=0; !f->rtr && i<f->dlc && i<8; ++i)
                len+=snprintf(line+len,sizeof(line)-len,"%02x",f->data[i]);
            line[len++]='\n';
        } else {
            len=snprintf(line,sizeof(line),"CPU=%dMHz usb_drops=%lu reply_drops=%lu text_timeouts=%lu FD_ID=%08" PRIx32 " CON=%08" PRIx32 " NBT=%08" PRIx32 " "
#ifdef B601_VERIFY
#if defined(B601_TIMEOUT_REPAIR) && defined(B601_PC_FEEDBACK)
               "PCFB8 J6INFO J6LP ACK6 TMO6000 SYNC7 BIN2 B601 VERIFY1 LOCKED 1000000 A=%s rxA=%" PRIu32
#elif defined(B601_TIMEOUT_REPAIR)
               "TMO6000 B601 VERIFY1 LOCKED 1000000 A=%s rxA=%" PRIu32
#else
#ifdef B601_PC_FEEDBACK
               "PCFB1 SYNC7 BIN2 B601 VERIFY1 LOCKED 1000000 A=%s rxA=%" PRIu32
#else
               "SYNC7 PHY6 IMM2 IMB6 AKF6 FILT6 SPD6 ACK4 J6OBS BIN2 B601 VERIFY1 LOCKED 1000000 A=%s rxA=%" PRIu32
#endif
#endif
#else
               "B601 MIRROR1 LISTEN 1000000 A=%s rxA=%" PRIu32
#endif
               " FIFO1STA=%02x B=%s rxB=%" PRIu32 " queue_drop=%" PRIu32
               " poll_hz=%lu max_gap_us=%lu log_drops=%lu\n",
               esp_clk_cpu_freq()/1000000,(unsigned long)(reply_drops+text_timeouts),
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
#ifdef B601_VERIFY
    commands=xQueueCreate(1,sizeof(verify_command_t));
#else
    commands=xQueueCreate(1,1);
#endif
    if (!commands) abort();
#ifdef J6_GUARD
    guard_init();
#endif
    bool passed=false;
#ifndef B601_VERIFY
    uint32_t tried=0;
#else
    bool verified=false;
#endif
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
        uint8_t axis;
#ifdef B601_VERIFY
        verify_command_t item;
        if(xQueueReceive(commands,&item,0)){
            axis=item.code;
            log_item_t report={0};
#ifdef B601_TIMEOUT_REPAIR
            static bool blocked=false;
            static uint8_t attempted=0;
            if(axis>=17 && axis<=23 && a && passed && verified && !blocked &&
               esp_timer_get_time()-item.received_us<50000){
                unsigned id=axis-16;
                verified=false;
                bool ok=!(attempted&(1u<<id)) && locked_timeout(id);
                attempted|=1u<<id;
                if(ok) batch(&report,3);
                wr(3,3);
                a=mode_a(4);
                if(a){wr(2,0);wr(0x68,0);a=mode_a(3);}
                if(!a || !ok || report.na!=7 || report.values[id-1]!=6000){
                    blocked=true;
                    report.channel='#';
                    report.nb=3;
                    report.na=0;
                }
                xQueueSend(logs,&report,0);
            } else
#endif
#if !defined(B601_TIMEOUT_REPAIR) || defined(B601_PC_FEEDBACK)
            if(axis>=32 && axis<152 && sync_token && sync_token==item.request_id){
                unsigned offset=(axis-32)*3;
                if(offset<sync_count){
                    report.channel='S';
                    report.status=axis;
                    report.request_id=sync_token;
                    report.na=sync_count;
                    report.a=report.b=true;
                    uint8_t page[48]={0};
                    unsigned n=sync_count-offset;
                    memcpy(page,sync_rows[offset],16*(n<3?n:3));
                    memcpy(report.values,page,28);
                    memcpy(report.us,page+28,20);
                    xQueueSend(logs,&report,0);
                }
            } else if((axis==8 || axis==9 || axis==10 || axis==11 || axis==12) && a && verified && passed){
                verified=passed=false;
                if(axis==11) sync_window(&report,item);
                else if(axis==10) speed_window(&report,item.received_us);
                else observe_j6(&report,item.received_us,axis==9 || axis==12,axis==12);
                wr(3,3);
                a=mode_a(4);
                if(a){wr(2,0);wr(0x68,0);a=mode_a(3);}
                if(!a || !report.b){a=false;report.b=false;}
                if((axis==9 || axis==12) && !report.a) a=false;
                if(axis==11 && report.a && report.b) sync_token=item.request_id;
                xQueueSend(logs,&report,0);
            } else
#endif
            if(axis==5){
                dry_run(&report,item.received_us);
                xQueueSend(logs,&report,0);
            } else if(a && (axis==0 || (axis==13 && passed) || (axis==1 && passed) || (axis>=2 && axis<=4 && verified)
#ifdef J6_GUARD
                       || (axis==J6_INFO_COMMAND && passed && verified && item.request_id)
#endif
            )){
                if(axis==0) probe_a(1,true,&report,0);
                else if(axis==13) probe_a(6,true,&report,item.request_id);
#ifdef J6_GUARD
                else if(axis==J6_INFO_COMMAND) read_j6_info(&report,item.received_us);
#endif
                else batch(&report,axis-1);
                report.completed_us=esp_timer_get_time();
                report.request_id=item.request_id;
                wr(3,3);
                a=mode_a(4);
                if(a){wr(2,0);wr(0x68,0);a=mode_a(3);}
                if(!a) report.na=0;
                if(!axis || axis==13){passed=report.b && a;verified=false;}
#ifdef J6_GUARD
                else if(axis==J6_INFO_COMMAND) verified=passed=false;
#endif
                else verified=a && report.na==7;
                xQueueSend(logs,&report,0);
            }
        }
#else
        if (a && xQueueReceive(commands,&axis,0) && axis<=2 && !(tried&(1u<<axis)) && (!axis || passed)) {
            tried|=1u<<axis;
            log_item_t report={0};
            static bool verified=false;
            if(axis>=2 && !verified) continue;
            if(!axis) probe_a(1,true,&report,0);
            else if(axis==1) batch(&report,0);
            else active_window(&report,1);
            wr(3,3);
            a=mode_a(4);
            if (a) {
                wr(2,0);
                wr(0x68,0);
                a=mode_a(3);
            }
            if (!axis) passed=report.b && a;
            if(!a) report.na=0;
            if(axis==1) verified=a && report.na==7;
            if(axis==2){
                if(!report.b || report.us[2] || report.loss || report.devid) a=false;
                passed=verified=false;
                tried=0;
                start=prev=esp_timer_get_time();
                polls=max_gap=0;
            }
            xQueueSend(logs,&report,0);
        }
#endif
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
            log_item_t item={.na=na,.nb=nb,.loss=dropped,.a=a,.b=b};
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

