// J6 diagnostic velocity projection for nonuniform position samples.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <math.h>

typedef struct {
    uint32_t us, span_us;
    float q_rad, slope_rad_s, v_rad_s;
    bool projected;
} j6_projection_t;

// Local constant acceleration implies v(end)=slope + a*dt/2. Use the
// magnitude envelope, not the noisy slope sign. This is a model assumption,
// not a certified speed bound. Never use this estimate to clear an interlock.
static inline bool j6_project(j6_projection_t *s, uint32_t us, float q, float candidate) {
    if(!us || !isfinite(q) || !isfinite(candidate) || fabsf(q)>3.14f) return false;
    if(!s->us){
        *s=(j6_projection_t){.us=us,.q_rad=q};
        return true;
    }
    if(us<=s->us || us-s->us>=15000) return false;
    uint32_t span=us-s->us;
    float slope=(q-s->q_rad)*(1e6f/span);
    float limit=33.f; // RS-00 reporting range
    if(s->span_us){
        float correction=fabsf(slope-s->slope_rad_s)*span/(span+s->span_us);
        limit=fminf(limit, fmaxf(fabsf(slope),fabsf(s->slope_rad_s))+correction);
    }
    float v=copysignf(fminf(fabsf(candidate),limit),candidate);
    *s=(j6_projection_t){us,span,q,slope,v,v!=candidate};
    return true;
}
