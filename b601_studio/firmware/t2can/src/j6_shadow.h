// J6 shadow jog supervisor. No bus access or motor commands.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#pragma once
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

typedef enum {
    J6_IDLE, J6_TRACK, J6_STOP, J6_FAULT, J6_LIMIT, J6_STALE, J6_EXPIRED
} j6_state_t;

typedef struct {
    int64_t sample_us, heartbeat_us;
    float q_rad, dq_rad_s, torque_nm, temp_c;
    unsigned id;
    bool identity_ok, all_clear, stop;
} j6_input_t;

typedef struct {
    j6_state_t state;
    int64_t start_us, previous_us, sample_us, heartbeat_us;
    float origin_rad, target_rad;
} j6_shadow_t;

// Offline trial envelope only. A measured torque trip is not a motor torque clamp.
static inline j6_state_t j6_tick(j6_shadow_t *s, const j6_input_t *f, int64_t now_us,
                                 bool start) {
    const float step_rad = 0.008726646f; // +0.5 deg
    const float soft_rad = 3.14f - 0.0524f;
    if (s->state != J6_IDLE && s->state != J6_TRACK) return s->state;
    if (f->stop) return s->state = J6_STOP;
    if (s->state == J6_IDLE && !start) return J6_IDLE;
    if (f->id != 6 || !f->identity_ok || !f->all_clear ||
        !isfinite(f->q_rad) || !isfinite(f->dq_rad_s) ||
        !isfinite(f->torque_nm) || !isfinite(f->temp_c))
        return s->state = J6_FAULT;
    if (f->sample_us < 0 || f->sample_us > now_us || now_us-f->sample_us >= 15000 ||
        f->heartbeat_us < 0 || f->heartbeat_us > now_us || now_us-f->heartbeat_us >= 50000)
        return s->state = J6_STALE;
    if (fabsf(f->q_rad) >= soft_rad || fabsf(f->dq_rad_s) >= 0.1f ||
        fabsf(f->torque_nm) >= 0.5f || f->temp_c >= 65 || f->temp_c < 0)
        return s->state = J6_LIMIT;
    if (s->state == J6_IDLE) {
        if (f->q_rad + step_rad >= soft_rad) return s->state = J6_LIMIT;
        s->origin_rad = s->target_rad = f->q_rad;
        s->start_us = now_us;
    } else {
        if (start || now_us <= s->previous_us || now_us-s->previous_us >= 15000 ||
            f->sample_us < s->sample_us || f->sample_us-s->sample_us >= 15000 ||
            f->heartbeat_us < s->heartbeat_us || f->heartbeat_us-s->heartbeat_us >= 50000)
            return s->state = J6_STALE;
        if (now_us-s->start_us >= 500000) return s->state = J6_EXPIRED;
        if (fabsf(f->q_rad-s->origin_rad) >= 2*step_rad ||
            fabsf(f->q_rad-s->target_rad) >= step_rad)
            return s->state = J6_LIMIT;
        if (f->sample_us > s->sample_us) {
            float dt_s = (now_us-s->previous_us)*1e-6f;
            s->target_rad = fminf(s->origin_rad+step_rad, s->target_rad+0.025f*dt_s);
        }
    }
    s->sample_us = f->sample_us;
    s->heartbeat_us = f->heartbeat_us;
    s->previous_us = now_us;
    return s->state = J6_TRACK;
}
