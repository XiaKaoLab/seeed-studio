// Fault injection for J6 shadow supervisor, with synthetic feedback only.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#include "shadow_window.h"
#include <assert.h>

int main(void) {
    j6_input_t f = {.id=6,.identity_ok=true,.all_clear=true,.temp_c=25,.q_rad=-0.12f};
    j6_shadow_t s = {0};
    assert(j6_tick(&s,&f,0,false)==J6_IDLE);
    assert(j6_tick(&s,&f,0,true)==J6_TRACK && s.target_rad==f.q_rad);
    for (int i=1; i<=100; ++i) {
        f.sample_us=f.heartbeat_us=i*5000;
        f.q_rad=s.target_rad;
        j6_state_t state=j6_tick(&s,&f,i*5000,false);
        assert(state==(i==100 ? J6_EXPIRED : J6_TRACK));
        assert(s.target_rad>=f.q_rad && s.target_rad-f.q_rad<=0.000126f);
    }
    assert(fabsf(s.target_rad-s.origin_rad-0.008726646f)<1e-6f);
    assert(j6_tick(&s,&f,500000,true)==J6_EXPIRED);
    for (int i=0;i<12;i++) {
        j6_shadow_t t={0};
        j6_input_t x=f;
        assert(j6_tick(&t,&x,500000,true)==J6_TRACK);
        j6_state_t expected=J6_LIMIT;
        switch(i) {
            case 0: x.stop=true; expected=J6_STOP; break;
            case 1: x.id=5; expected=J6_FAULT; break;
            case 2: x.temp_c=65; break;
            case 3: x.torque_nm=-0.5f; break;
            case 4: x.dq_rad_s=0.1f; break;
            case 5: x.q_rad+=0.02f; break;
            case 6: x.q_rad=NAN; expected=J6_FAULT; break;
            case 7: x.all_clear=false; expected=J6_FAULT; break;
            case 8: x.identity_ok=false; expected=J6_FAULT; break;
            case 9: x.sample_us--; expected=J6_STALE; break;
            case 10: x.sample_us=505001; expected=J6_STALE; break;
            case 11: x.heartbeat_us--; expected=J6_STALE; break;
        }
        assert(j6_tick(&t,&x,505000,false)==expected);
        assert(j6_tick(&t,&f,510000,true)==expected);
    }
    for(int lost=0;lost<2;lost++) {
        j6_shadow_t t={0};
        j6_input_t x=f;
        assert(j6_tick(&t,&x,500000,true)==J6_TRACK);
        int limit=lost ? 15000 : 50000;
        for(int dt=5000;dt<=limit;dt+=5000){
            if(lost) x.heartbeat_us+=5000; else x.sample_us+=5000;
            assert(j6_tick(&t,&x,500000+dt,false)==(dt==limit ? J6_STALE : J6_TRACK));
            if(lost) assert(t.target_rad==f.q_rad);
        }
    }
    shadow_window_t w={0};
    uint8_t data[]={128,0,128,0,128,0,1,44};
    w.input.identity_ok=true;
    w.input.heartbeat_us=1000;
    for(int i=1;i<=7;i++)
        assert(shadow_sample(&w,0x180000ffu+(i<<8),data,1000));
    assert(shadow_step(&w,2000)==J6_TRACK);
    assert(w.input.temp_c==30 && fabsf(w.input.torque_nm)<0.001f);
    assert(!shadow_sample(&w,0x180106ff,data,3000));
    assert(!shadow_sample(&w,0x180006fe,data,3000));
    assert(!shadow_sample(&w,0x150006ff,data,3000));
    assert(shadow_sample(&w,0x180006ff,data,15500));
    assert(shadow_step(&w,16000)==J6_STALE);
    data[6]=2; data[7]=138;
    assert(!shadow_sample(&w,0x180006ff,data,17000));
    float effort=0;
    assert(!shadow_effort(&w,0.5f,&effort));
    w.joint.state=J6_TRACK;
    w.joint.target_rad=1;
    assert(shadow_effort(&w,14,&effort) && effort==0.5f);
    w.joint.target_rad=-1;
    assert(shadow_effort(&w,0.2f,&effort) && effort==-0.2f);
    assert(!shadow_effort(&w,NAN,&effort));
    assert(!shadow_effort(&w,0,&effort));
    w.input.dq_rad_s=NAN;
    assert(!shadow_effort(&w,1,&effort));
    return 0;
}
