// Causal SYNC7 diagnostic observer bank. One independent state per motor.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#include <stddef.h>
#include "j6_imm.h"
#include "j6_velocity.h"
#include "j6_projection.h"

typedef struct {
    imm_t imm;
    adaptive_velocity_t akf;
    j6_projection_t projection;
} axis_t;

typedef struct {
    uint32_t axis, us;
    float q_rad, v_rad_s, a_rad_s2, adaptive_rad_s, p_static;
} sample_t;

size_t bank_bytes(void) { return 7*sizeof(axis_t); }

// On error discard the window. Inputs may be interleaved in RX order.
int observe(axis_t *bank, sample_t *rows, unsigned count) {
    for(unsigned i=0;i<count;i++){
        sample_t *r=rows+i;
        if(r->axis<1 || r->axis>7) return 0;
        axis_t *x=bank+r->axis-1;
        if(!imm_update(&x->imm,r->us,r->q_rad) ||
           !adaptive_update(&x->akf,r->us,r->q_rad) ||
           !axis_project(&x->projection,r->us,r->q_rad,x->imm.rad_s,
                         12.567f,r->axis<=3 ? 50.f : 33.f)) return 0;
        float q=0;
        for(int k=0;k<3;k++) q+=x->imm.prob[k]*x->imm.m[k].q;
        r->q_rad=x->imm.origin+.00007f*q;
        r->v_rad_s=x->projection.v_rad_s;
        r->a_rad_s2=.7f*x->imm.prob[2]*x->imm.m[2].a;
        r->adaptive_rad_s=x->akf.x.v;
        r->p_static=x->imm.prob[0];
        if(!isfinite(r->q_rad) || !isfinite(r->a_rad_s2) ||
           !isfinite(r->adaptive_rad_s)) return 0;
    }
    return 1;
}

 // Predict into a separate buffer. Keep us as the source timestamp.
int predict7(const sample_t latest[7], uint32_t target_us, sample_t out[7]) {
    if (latest == out) return 0;
    sample_t next[7];
    for (unsigned i=0;i<7;i++) {
        sample_t x=latest[i];
        if (x.axis!=i+1 || !x.us || target_us<x.us || target_us-x.us>=15000) return 0;
        float dt=(target_us-x.us)*1e-6f;
        x.q_rad+=dt*(x.v_rad_s+.5f*dt*x.a_rad_s2);
        x.v_rad_s+=dt*x.a_rad_s2;
        if (!isfinite(x.q_rad) || !isfinite(x.v_rad_s) || !isfinite(x.a_rad_s2)) return 0;
        next[i]=x;
    }
    for (unsigned i=0;i<7;i++) out[i]=next[i];
    return 1;
}
