// Fused MuJoCo integration and pad wrench reduction for the virtual contact scene.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
#include <mujoco/mujoco.h>
#include <math.h>

_Static_assert(sizeof(mjtNum) == sizeof(double), "double precision required");

__declspec(dllexport) int contact_version(void) {
    return mj_version() == mjVERSION_HEADER ? mjVERSION_HEADER : -1;
}

// out: world force and moment at TCP, two normal loads, table contact flag.
__declspec(dllexport) int contact_step(mjModel *m, mjData *d, const double *target,
                                      double gap, double dt, int steps,
                                      int box, int table, int left, int right, double *out) {
    if (m->nq != 16 || m->nv != 14 || m->nu != 2 || steps < 1) return 0;
    double velocity[14];
    m->opt.timestep = dt / steps;
    mj_differentiatePos(m, velocity, dt, d->qpos, target);
    for (int j = 6; j < 12; ++j) d->qvel[j] = velocity[j];
    d->ctrl[0] = d->ctrl[1] = gap;
    for (int i = 0; i < steps; ++i) mj_step(m, d);
    for (int i = 0; i < 9; ++i) out[i] = 0;
    for (int i = 0; i < d->ncon; ++i) {
        const mjContact *c = d->contact + i;
        int a = c->geom[0], b = c->geom[1];
        if (a != box && b != box) continue;
        int other = a == box ? b : a;
        if (other == table) out[8] = 1;
        if (other != left && other != right) continue;
        double local[6], f[3], r[3], moment[3];
        mj_contactForce(m, d, i, local);
        out[other == left ? 6 : 7] += local[0];
        mju_mulMatTVec3(f, c->frame, local);
        if (other == a) mju_scl3(f, f, -1);
        mju_sub3(r, c->pos, target + 7);
        mju_cross(moment, r, f);
        mju_addTo3(out, f);
        mju_addTo3(out + 3, moment);
    }
    for (int j = 0; j < 16; ++j) if (!isfinite(d->qpos[j])) return 0;
    for (int j = 0; j < 9; ++j) if (!isfinite(out[j])) return 0;
    return 1;
}

