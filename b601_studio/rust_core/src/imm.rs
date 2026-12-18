// Fixed-size D415 IMM math. Build in rust_core with rustc --edition=2021 -O --crate-type cdylib src/imm.rs -o target/release/b601_imm.dll
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
type V = [f64; 3];
type M = [V; 3];
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn mul(a: M, b: V) -> V {
    a.map(|r| dot(r, b))
}

/// # Safety
/// Nonaliasing contiguous f64 arrays with the indicated dimensions. Params:
/// three measurement variances, acceleration SD, jerk SD, chi-square threshold.
#[no_mangle]
pub unsafe extern "C" fn imm_update_v1(
    xs: &mut [[V; 2]; 3],
    ps: &mut [[M; 2]; 3],
    ws: &mut [[f64; 2]; 3],
    params: &[f64; 6],
    dt: f64,
    x: f64,
    y: f64,
    z: f64,
) {
    let switch = 1. - (-3. * dt).exp();
    let tr = [
        [1. - 0.2 * switch, 0.2 * switch],
        [0.8 * switch, 1. - 0.8 * switch],
    ];
    let h = dt * dt / 2.;
    let f = [
        [[1., dt, 0.], [0., 1., 0.], [0.; 3]],
        [[1., dt, h], [0., 1., dt], [0., 0., 1.]],
    ];
    let g = [
        [h * params[3], dt * params[3], 0.],
        [dt * h / 3. * params[4], h * params[4], dt * params[4]],
    ];
    for a in 0..3 {
        let (old, cov, w) = (xs[a], ps[a], ws[a]);
        let mut log = [0.; 2];
        for j in 0..2 {
            let joint = [w[0] * tr[0][j], w[1] * tr[1][j]];
            let prior = joint[0] + joint[1];
            let weights = joint.map(|v| v / prior);
            let mean: V = std::array::from_fn(|i| weights[0] * old[0][i] + weights[1] * old[1][i]);
            let mut mixed = [[0.; 3]; 3];
            for k in 0..2 {
                for i in 0..3 {
                    for l in 0..3 {
                        mixed[i][l] += weights[k]
                            * (cov[k][i][l] + (old[k][i] - mean[i]) * (old[k][l] - mean[l]));
                    }
                }
            }
            let pred = mul(f[j], mean);
            let mut p = [[0.; 3]; 3];
            for l in 0..3 {
                let col = mul(mixed, f[j][l]);
                for i in 0..3 {
                    p[i][l] = dot(f[j][i], col) + g[j][i] * g[j][l];
                }
            }
            let error = [x, y, z][a] - pred[0];
            let s = p[0][0] + params[a];
            log[j] = prior.ln() - 0.5 * (s.ln() + error * error / s);
            for i in 0..3 {
                let gain = p[i][0] / s;
                xs[a][j][i] = pred[i] + gain * error;
                for l in 0..3 {
                    ps[a][j][i][l] = p[i][l] - gain * p[0][l];
                }
            }
        }
        let high = log[0].max(log[1]);
        let prob = log.map(|v| (v - high).exp());
        ws[a] = prob.map(|v| v / (prob[0] + prob[1]));
    }
}

/// # Safety
/// Same inputs as imm_update_v1. Output holds three centers and three radii.
#[no_mangle]
pub unsafe extern "C" fn imm_forecast_v1(
    xs: &[[V; 2]; 3],
    ps: &[[M; 2]; 3],
    ws: &[[f64; 2]; 3],
    params: &[f64; 6],
    dt: f64,
    scale: f64,
    out: &mut [f64; 6],
) {
    let h = dt * dt / 2.;
    let f = [[1., dt, 0.], [1., dt, h]];
    let noise = [h * params[3], dt * h * params[4] / 3.];
    for a in 0..3 {
        let pos = [dot(xs[a][0], f[0]), dot(xs[a][1], f[1])];
        let center = ws[a][0] * pos[0] + ws[a][1] * pos[1];
        let mut variance = params[a];
        for j in 0..2 {
            variance += ws[a][j]
                * (dot(f[j], mul(ps[a][j], f[j])) + noise[j].powi(2) + (pos[j] - center).powi(2));
        }
        out[a] = center;
        out[a + 3] = (params[5] * variance).sqrt() * scale;
    }
}
