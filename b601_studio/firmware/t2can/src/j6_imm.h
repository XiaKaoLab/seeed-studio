// J6 diagnostic IMM: stationary, constant velocity and constant acceleration.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdbool.h>

// Units: 70 microradians and 10 ms. Keep position relative to first sample.
typedef struct {
    float q,v,a,qq,qv,qa,vv,va,aa;
} imm_model_t;

typedef struct {
    imm_model_t m[3];
    float prob[3], origin, rad_s;
    uint32_t us;
} imm_t;

static inline bool imm_update(imm_t *s,uint32_t us,float q_rad){
    if(!us || !isfinite(q_rad) || fabsf(q_rad)>12.567f) return false;
    if(!s->us){
        *s=(imm_t){.origin=q_rad,.us=us,.prob={.96f,.03f,.01f}};
        for(int i=0;i<3;i++) s->m[i].qq=1;
        return true;
    }
    if(us<=s->us || us-s->us>=15000) return false;
    const float trans[3][3]={{.982f,.016f,.002f},{.025f,.945f,.03f},{.01f,.16f,.83f}};
    float t=(us-s->us)*.0001f, h=.5f*t*t;
    float z=(q_rad-s->origin)/.00007f;
    imm_t next={.us=us,.origin=s->origin};
    float total=0;
    for(int j=0;j<3;j++){
        float w[3], prior=0;
        imm_model_t b={0};
        for(int i=0;i<3;i++){
            w[i]=s->prob[i]*trans[i][j];
            prior+=w[i];
        }
        float inv_prior=1.f/prior;
        for(int i=0;i<3;i++){
            w[i]*=inv_prior;
            b.q+=w[i]*s->m[i].q;
            b.v+=w[i]*s->m[i].v;
            b.a+=w[i]*s->m[i].a;
        }
        // Include cross-model spread as well as within-model covariance.
        for(int i=0;i<3;i++){
            const imm_model_t *m=&s->m[i];
            float x=m->q-b.q,y=m->v-b.v,u=m->a-b.a;
            b.qq+=w[i]*(m->qq+x*x);
            b.qv+=w[i]*(m->qv+x*y);
            b.qa+=w[i]*(m->qa+x*u);
            b.vv+=w[i]*(m->vv+y*y);
            b.va+=w[i]*(m->va+y*u);
            b.aa+=w[i]*(m->aa+u*u);
        }
        imm_model_t p={.q=b.q,.qq=b.qq+.001f*t};
        if(j==1){
            // Velocity random walk, including uncertainty when leaving rest.
            float dv=.025f*t+9.f*w[0];
            p.v=b.v;
            p.vv=b.vv+dv;
            p.q+=t*b.v;
            p.qv=b.qv+t*p.vv;
            p.qq+=t*(b.qv+p.qv);
        } else if(j==2){
            p.aa=b.aa+.16f*t+.3f*w[0];
            p.a=b.a;
            p.v=b.v+t*b.a;
            p.q+=t*b.v+h*b.a;
            p.qa=b.qa+t*b.va+h*p.aa;
            p.va=b.va+t*p.aa;
            p.vv=b.vv+t*(b.va+p.va);
            p.qv=b.qv+t*b.vv+h*b.va+t*p.qa;
            p.qq+=t*(2*b.qv+t*b.vv)+h*(b.qa+t*b.va+p.qa);
        }
        float inv=1.f/(1.f+p.qq),e=z-p.q;
        float k=p.qq*inv,l=p.qv*inv,n=p.qa*inv;
        next.m[j]=(imm_model_t){p.q+k*e,p.v+l*e,p.a+n*e,k,l,n,
                                p.vv-l*p.qv,p.va-l*p.qa,p.aa-n*p.qa};
        // Bound the exponent to avoid underflow across all three modes.
        next.prob[j]=prior*sqrtf(inv)*expf(-.5f*fminf(80.f,e*e*inv));
        total+=next.prob[j];
    }
    if(!(total>0)) return false;
    float norm=1.f/total;
    for(int j=0;j<3;j++){
        next.prob[j]*=norm;
        next.rad_s+=next.prob[j]*next.m[j].v*.007f;
    }
    if(!isfinite(next.rad_s)) return false;
    *s=next;
    return true;
}
