// Position-only J6 velocity observers for diagnostics. Never replace raw interlocks.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdbool.h>

typedef struct {
    uint32_t us;
    float q, v, p00, p01, p11;
} velocity_filter_t;

// Zero-initialize for each independent window. Reject stale or invalid measurements.
static inline bool velocity_update(velocity_filter_t *s, uint32_t us, float q, bool kalman) {
    if (!us || !isfinite(q) || fabsf(q)>12.567f) return false;
    const float r=7e-5f*7e-5f; // nominal position variance, rad^2
    if (!s->us) {
        *s=(velocity_filter_t){.us=us,.q=q,.p00=r,.p11=0.0001f};
        return true;
    }
    if (us<=s->us || us-s->us>=15000) return false;
    float dt=(us-s->us)*1e-6f;
    float predicted=s->q+dt*s->v;
    float residual=q-predicted;
    float kq=0.80f, kv=0.56f/dt;
    if (kalman) {
        // Constant velocity with independent per-interval acceleration, sigma=0.35 rad/s^2.
        float a2=0.35f*0.35f, h=0.5f*dt*dt;
        float x=s->p00+dt*(2*s->p01+dt*s->p11)+a2*h*h;
        float y=s->p01+dt*s->p11+a2*h*dt;
        float z=s->p11+a2*dt*dt;
        float inv=1.f/(x+r);
        kq=x*inv;
        kv=y*inv;
        s->p00=r*kq;
        s->p01=r*kv;
        s->p11=z-y*kv;
    }
    s->q=predicted+kq*residual;
    s->v+=kv*residual;
    s->us=us;
    return true;
}

// Adaptive position observer. A large innovation is provisional until the next
// sample. Neither the estimate nor the diagnostic flag gates raw motor feedback.
typedef struct {
    velocity_filter_t x;
    float nis, pending_error;
    uint32_t pending_dt_us;
    uint8_t fast_ticks;
    bool isolated;
} adaptive_velocity_t;

static inline bool adaptive_update(adaptive_velocity_t *s, uint32_t us, float q) {
    velocity_filter_t *x=&s->x;
    if(!us || !isfinite(q) || fabsf(q)>12.567f) return false;
    const float r=7e-5f*7e-5f;
    if(!x->us){
        *s=(adaptive_velocity_t){.x={.us=us,.q=q,.p00=r,.p11=1e-6f}};
        return true;
    }
    if(us<=x->us || us-x->us>=15000) return false;
    uint32_t delta=us-x->us;
    float dt=delta*1e-6f, h=0.5f*dt*dt;
    float a=s->fast_ticks ? 1.25f : 0.055f;
    float p=x->p00+dt*(2*x->p01+dt*x->p11)+a*a*h*h;
    float c=x->p01+dt*x->p11+a*a*h*dt;
    float v=x->p11+a*a*dt*dt;
    float pred=x->q+dt*x->v, e=q-pred, inv=1.f/(p+r);
    s->nis=e*e*inv;
    s->isolated=false;
    if(s->nis>16.f && !s->pending_dt_us){
        s->pending_dt_us=delta;
        s->pending_error=e;
        *x=(velocity_filter_t){us,pred,x->v,p,c,v};
        return true;
    }
    if(s->pending_dt_us){
        uint32_t span=s->pending_dt_us+delta;
        s->pending_dt_us=0;
        if(s->nis>9.f && e*s->pending_error>0){
            // Persistent displacement: reinitialize from the two-interval slope.
            *x=(velocity_filter_t){us,q,x->v+e*(1e6f/span),r,0,2.5e-5f};
            s->fast_ticks=12;
            return true;
        }
        s->isolated=true;
        if(s->nis>16.f){
            s->pending_dt_us=delta;
            s->pending_error=e;
            *x=(velocity_filter_t){us,pred,x->v,p,c,v};
            return true;
        }
    }
    float gain=c*inv;
    *x=(velocity_filter_t){us,pred+p*inv*e,x->v+gain*e,r*p*inv,r*gain,v-c*gain};
    if(fabsf(x->v)>0.012f || s->nis>9.f) s->fast_ticks=12;
    else if(s->fast_ticks) --s->fast_ticks;
    return true;
}
