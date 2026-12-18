// Bounded seven-axis Type 24 observation and local J6 reference, no actuation.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
#include "j6_shadow.h"

typedef struct {
    int64_t seen_us[7];
    j6_input_t input;
    j6_shadow_t joint;
} shadow_window_t;

static inline unsigned shadow_word(const uint8_t *p) {
    return ((unsigned)p[0]<<8) | p[1];
}

static inline bool shadow_sample(shadow_window_t *w, uint32_t id, const uint8_t *p, int64_t now_us) {
    unsigned axis=(id>>8)&255;
    // Only fault-free RESET reports addressed to our host.
    if(axis<1 || axis>7 || (id&0xffff00ffu)!=0x180000ffu || shadow_word(p+6)>=650)
        return false;
    int64_t previous=w->seen_us[axis-1];
    if(previous && (now_us<previous || now_us-previous>=15000)) return false;
    w->seen_us[axis-1]=now_us;
    if(axis==6){
        w->input.id=axis;
        w->input.sample_us=now_us;
        w->input.q_rad=(2.f*shadow_word(p)/65535.f-1.f)*12.56637061f;
        w->input.dq_rad_s=(2.f*shadow_word(p+2)/65535.f-1.f)*33.f;
        w->input.torque_nm=(2.f*shadow_word(p+4)/65535.f-1.f)*14.f;
        w->input.temp_c=shadow_word(p+6)*0.1f;
        if(fabsf(w->input.dq_rad_s)>=0.1f || fabsf(w->input.torque_nm)>=0.5f ||
           fabsf(w->input.q_rad)>=3.14f-0.0524f) return false;
    }
    return true;
}

static inline j6_state_t shadow_step(shadow_window_t *w,int64_t now_us){
    for(int i=0;i<7;i++){
        if(!w->seen_us[i] || w->seen_us[i]>now_us || now_us-w->seen_us[i]>=15000)
            return w->joint.state=J6_STALE;
    }
    w->input.all_clear=true;
    return j6_tick(&w->joint,&w->input,now_us,w->joint.state==J6_IDLE);
}

// Shadow only: clamp the combined PD estimate, never encode an actuator frame.
static inline bool shadow_effort(const shadow_window_t *w, float limit_nm, float *out_nm) {
    if(w->joint.state!=J6_TRACK || !isfinite(limit_nm) || limit_nm<=0.f ||
       !isfinite(w->input.dq_rad_s) || !isfinite(w->input.q_rad) ||
       !isfinite(w->joint.target_rad)) return false;
    float cap_nm=fminf(limit_nm,0.5f);
    float estimate_nm=14.f*(w->joint.target_rad-w->input.q_rad)-0.7f*w->input.dq_rad_s;
    if(!isfinite(estimate_nm)) return false;
    *out_nm=fmaxf(-cap_nm,fminf(cap_nm,estimate_nm));
    return true;
}
