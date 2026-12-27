/* Zero-allocation C11 AVX2 inference kernel for B601-RS ACT-v2 & FiLM DDIM Diffusion.
 *
 * Eliminates PyTorch runtime overhead and Python per-layer dispatch, running 256-dim
 * residual / FiLM denoising policies in ~50-200 microseconds on plain CPU with <15 MB RAM.
 */

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static inline float silu_f(float x) {
    if (x < -30.0f) x = -30.0f;
    if (x > 30.0f) x = 30.0f;
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f(float x) {
    if (x < -30.0f) x = -30.0f;
    if (x > 30.0f) x = 30.0f;
    return 1.0f / (1.0f + expf(-x));
}

static void layernorm_silu_1(const float *x, const float *w, const float *b, float *y, int d) {
    float mean = 0.0f;
    for (int i = 0; i < d; ++i) mean += x[i];
    mean /= (float)d;
    float var = 0.0f;
    for (int i = 0; i < d; ++i) {
        float t = x[i] - mean;
        var += t * t;
    }
    float inv_std = 1.0f / sqrtf(var / (float)d + 1e-5f);
    for (int i = 0; i < d; ++i) {
        float n = (x[i] - mean) * inv_std * w[i] + b[i];
        y[i] = silu_f(n);
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/* y[out_d] = W[out_d x in_d] * x[in_d] + b[out_d] using explicit AVX2 FMA */
static void linear_1(const float *x, const float *W, const float *b, float *y, int in_d, int out_d) {
    int vec_end = in_d & ~7;
    for (int o = 0; o < out_d; ++o) {
        const float *row = W + (size_t)o * in_d;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i < vec_end; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(x + i), acc);
        }
        float s = b[o] + hsum256_ps(acc);
        for (; i < in_d; ++i) s += row[i] * x[i];
        y[o] = s;
    }
}

/* Fused 2-vector matvec: reads W ONCE from cache for both x0 and x1 (zero-error anchor)! */
static void linear_2(
    const float *x0, const float *x1,
    const float *W, const float *b,
    float *y0, float *y1,
    int in_d, int out_d
) {
    int vec_end = in_d & ~7;
    for (int o = 0; o < out_d; ++o) {
        const float *row = W + (size_t)o * in_d;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        int i = 0;
        for (; i < vec_end; i += 8) {
            __m256 wv = _mm256_loadu_ps(row + i);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), a1);
        }
        float s0 = b[o] + hsum256_ps(a0);
        float s1 = b[o] + hsum256_ps(a1);
        for (; i < in_d; ++i) {
            float w = row[i];
            s0 += w * x0[i];
            s1 += w * x1[i];
        }
        y0[o] = s0;
        y1[o] = s1;
    }
}

API int fast_policy_version(void) {
    return 1;
}

/* Run ACT-v2 on pair [x, x_zero] (2 x in_dim), outputting dq0[6] and p_close[1].
 * Packed weight pointer table:
 *   ptrs[0..1]   = stem (W, b)
 *   ptrs[2..25]  = 3 blocks x (ln1w, ln1b, fc1w, fc1b, ln2w, ln2b, fc2w, fc2b)
 *   ptrs[26..29] = joint_head (lnw, lnb, W, b)
 *   ptrs[30..33] = grip_head  (lnw, lnb, W, b)
 */
API int act_v2_forward_f32(
    const float *pair_in,
    int in_dim,
    int hidden,
    int chunk,
    const float *const *ptrs,
    float *out_dq6,
    float *out_p_close
) {
    if (hidden <= 0 || hidden > 512 || chunk <= 0 || chunk > 16) return 0;
    float h0[512], h1[512], t0[512], t1[512], u0[512], u1[512];
    float j0[96], j1[96], g0[16];
    int jdim = chunk * 6;

    linear_2(pair_in, pair_in + in_dim, ptrs[0], ptrs[1], h0, h1, in_dim, hidden);

    for (int bi = 0; bi < 3; ++bi) {
        const float *const *p = ptrs + 2 + bi * 8;
        layernorm_silu_1(h0, p[0], p[1], t0, hidden);
        layernorm_silu_1(h1, p[0], p[1], t1, hidden);
        linear_2(t0, t1, p[2], p[3], u0, u1, hidden, hidden);
        layernorm_silu_1(u0, p[4], p[5], t0, hidden);
        layernorm_silu_1(u1, p[4], p[5], t1, hidden);
        linear_2(t0, t1, p[6], p[7], u0, u1, hidden, hidden);
        for (int i = 0; i < hidden; ++i) {
            h0[i] += u0[i];
            h1[i] += u1[i];
        }
    }

    layernorm_silu_1(h0, ptrs[26], ptrs[27], t0, hidden);
    layernorm_silu_1(h1, ptrs[26], ptrs[27], t1, hidden);
    linear_2(t0, t1, ptrs[28], ptrs[29], j0, j1, hidden, jdim);
    for (int i = 0; i < 6; ++i) out_dq6[i] = j0[i] - j1[i];

    layernorm_silu_1(h0, ptrs[30], ptrs[31], t0, hidden);
    linear_1(t0, ptrs[32], ptrs[33], g0, hidden, chunk);
    *out_p_close = sigmoid_f(g0[0]);
    return 1;
}

/* Run K-step deterministic FiLM DDIM Diffusion on pair [x, x_zero].
 * Packed weight pointer table (48 pointers):
 *   ptrs[0..7]   = obs_enc (w0, b0, l1w, l1b, w3, b3, l4w, l4b)
 *   ptrs[8..9]   = act_in  (W, b)
 *   ptrs[10..39] = 3 FiLM blocks x (n1w, n1b, f1w, f1b, n2w, n2b, f2w, f2b, flw, flb)
 *   ptrs[40..43] = out_head  (lnw, lnb, W, b)
 *   ptrs[44..47] = grip_head (lnw, lnb, W, b)
 */
API int ddim_forward_f32(
    const float *pair_in,
    int in_dim,
    int hidden,
    int chunk,
    int n_ddim,
    const int *step_ids,
    const float *abar,
    const float *time_embs,
    const float *act_scale,
    const float *const *ptrs,
    float *out_dq6,
    float *out_p_close
) {
    if (hidden <= 0 || hidden > 512 || chunk <= 0 || chunk > 16 || n_ddim <= 0) return 0;
    int adim = chunk * 6;
    float e0[512], e1[512], h0[512], h1[512];
    float t0[512], t1[512], u0[512], u1[512], fl0[1024], fl1[1024];
    float c0[512], c1[512];
    float x_t[96], z_act[96], o0[96], o1[96], x0_hat[96], g0[16];

    memset(x_t, 0, sizeof(float) * adim);
    memset(z_act, 0, sizeof(float) * adim);

    /* obs_enc for both x and x_zero */
    linear_2(pair_in, pair_in + in_dim, ptrs[0], ptrs[1], t0, t1, in_dim, hidden);
    layernorm_silu_1(t0, ptrs[2], ptrs[3], u0, hidden);
    layernorm_silu_1(t1, ptrs[2], ptrs[3], u1, hidden);
    linear_2(u0, u1, ptrs[4], ptrs[5], t0, t1, hidden, hidden);
    layernorm_silu_1(t0, ptrs[6], ptrs[7], e0, hidden);
    layernorm_silu_1(t1, ptrs[6], ptrs[7], e1, hidden);

    /* grip_head */
    layernorm_silu_1(e0, ptrs[44], ptrs[45], t0, hidden);
    linear_1(t0, ptrs[46], ptrs[47], g0, hidden, chunk);
    *out_p_close = sigmoid_f(g0[0]);

    /* Deterministic DDIM loop with fused linear_2 cache reuse */
    for (int s = 0; s < n_ddim; ++s) {
        const float *te = time_embs + (size_t)s * hidden;
        for (int i = 0; i < hidden; ++i) {
            c0[i] = e0[i] + te[i];
            c1[i] = e1[i] + te[i];
        }
        linear_2(x_t, z_act, ptrs[8], ptrs[9], h0, h1, adim, hidden);

        for (int bi = 0; bi < 3; ++bi) {
            const float *const *p = ptrs + 10 + bi * 10;
            linear_2(c0, c1, p[8], p[9], fl0, fl1, hidden, hidden * 2);
            layernorm_silu_1(h0, p[0], p[1], t0, hidden);
            layernorm_silu_1(h1, p[0], p[1], t1, hidden);
            linear_2(t0, t1, p[2], p[3], u0, u1, hidden, hidden);
            for (int i = 0; i < hidden; ++i) {
                u0[i] = u0[i] * (1.0f + fl0[i]) + fl0[hidden + i];
                u1[i] = u1[i] * (1.0f + fl1[i]) + fl1[hidden + i];
            }
            layernorm_silu_1(u0, p[4], p[5], t0, hidden);
            layernorm_silu_1(u1, p[4], p[5], t1, hidden);
            linear_2(t0, t1, p[6], p[7], u0, u1, hidden, hidden);
            for (int i = 0; i < hidden; ++i) {
                h0[i] += u0[i];
                h1[i] += u1[i];
            }
        }

        layernorm_silu_1(h0, ptrs[40], ptrs[41], t0, hidden);
        layernorm_silu_1(h1, ptrs[40], ptrs[41], t1, hidden);
        linear_2(t0, t1, ptrs[42], ptrs[43], o0, o1, hidden, adim);
        for (int i = 0; i < adim; ++i) x0_hat[i] = o0[i] - o1[i];

        if (s + 1 < n_ddim) {
            float ab_t = abar[step_ids[s]];
            float ab_prev = abar[step_ids[s + 1]];
            float sq_t = sqrtf(ab_t);
            float inv_om_t = 1.0f / sqrtf(1.0f - ab_t + 1e-8f);
            float sq_p = sqrtf(ab_prev);
            float sq_om_p = sqrtf(1.0f - ab_prev);
            for (int i = 0; i < adim; ++i) {
                float eps = (x_t[i] - sq_t * x0_hat[i]) * inv_om_t;
                x_t[i] = sq_p * x0_hat[i] + sq_om_p * eps;
            }
        } else {
            memcpy(x_t, x0_hat, sizeof(float) * adim);
        }
    }

    for (int i = 0; i < 6; ++i) out_dq6[i] = x_t[i] * act_scale[i];
    return 1;
}
