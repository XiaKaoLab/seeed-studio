// Host harness for the same C observers compiled for ESP32-S3.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#include <stdio.h>
#include "j6_velocity.h"
#include "j6_imm.h"
#include "j6_projection.h"

int main(void) {
    velocity_filter_t ab={0}, kf={0};
    adaptive_velocity_t adaptive={0};
    imm_t imm={0};
    j6_projection_t projection={0};
    unsigned us;
    float q;
    while (scanf("%u %f",&us,&q)==2) {
        if (!us) { projection=(j6_projection_t){0}; imm=(imm_t){0}; adaptive=(adaptive_velocity_t){0}; ab=kf=(velocity_filter_t){0}; continue; }
        if (!velocity_update(&ab,us,q,false) || !velocity_update(&kf,us,q,true)) return 2;
        if (!adaptive_update(&adaptive,us,q)) return 2;
        if (!imm_update(&imm,us,q)) return 3;
        if (!j6_project(&projection,us,q,imm.rad_s)) return 4;
        printf("%.9g %.9g %.9g %.9g %d %.9g %.9g %.9g %.9g %.9g\n",ab.v,kf.v,adaptive.x.v,
               adaptive.nis,adaptive.isolated,imm.rad_s,imm.prob[0],imm.prob[1],imm.prob[2],projection.v_rad_s);
    }
    return feof(stdin) ? 0 : 1;
}
