// Six-axis URDF inertia, velocity bias and forward dynamics for virtual CAN.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
use super::{feedback::FeedbackV1, mat3_vec, vec_add, vec_sub};
use pyo3::{exceptions::PyValueError, prelude::*};

#[path = "coupled.rs"]
mod coupled;
pub(crate) use coupled::Arm18;

type V = [f64; 3];
type Q = [f64; 6];
type M = [Q; 6];
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn scale(v: V, s: f64) -> V {
    v.map(|x| x * s)
}
fn transport(w: V, alpha: V, r: V) -> V {
    vec_add(cross(alpha, r), cross(w, cross(w, r)))
}

fn factor(mut m: M) -> PyResult<M> {
    for i in 0..6 {
        for j in 0..=i {
            let mut a = m[i][j];
            for k in 0..j {
                a -= m[i][k] * m[j][k];
            }
            if i == j {
                if !a.is_finite() || a <= 0. {
                    return Err(PyValueError::new_err("Invalid mass matrix"));
                }
                m[i][j] = a.sqrt();
            } else {
                m[i][j] = a / m[j][j];
            }
        }
    }
    Ok(m)
}
fn solve(l: &M, mut b: Q) -> Q {
    for i in 0..6 {
        for j in 0..i {
            b[i] -= l[i][j] * b[j];
        }
        b[i] /= l[i][i];
    }
    for i in (0..6).rev() {
        for j in i + 1..6 {
            b[i] -= l[j][i] * b[j];
        }
        b[i] /= l[i][i];
    }
    b
}

#[derive(Clone)]
#[pyclass(frozen)]
pub(crate) struct MultibodyV1 {
    geometry: FeedbackV1,
    inertia: [[V; 3]; 9],
    // Reflected rotor inertia, viscous damping, lower/upper position, speed limit.
    axes: [[f64; 5]; 6],
    stop: V,
}

impl MultibodyV1 {
    fn assemble(&self, q: Q, dq: Q, travel: f64, gravity: f64) -> (M, Q) {
        let chain = self.geometry.poses(q, travel);
        let mut mass = [[0.; 6]; 6];
        let mut bias = [0.; 6];
        let mut axes = [[0.; 3]; 6];
        let mut omega = [0.; 3];
        let mut alpha = [0.; 3];
        let mut accel = [0., 0., gravity];
        for i in 0..9 {
            let pose = chain[i + 1];
            let last = i.min(5);
            if i < 6 {
                mass[i][i] += self.axes[i][0];
                axes[i] = pose.r.map(|row| row[2] * self.geometry.signs[i]);
                accel = vec_add(accel, transport(omega, alpha, vec_sub(pose.p, chain[i].p)));
                let spin = scale(axes[i], dq[i]);
                alpha = vec_add(alpha, cross(omega, spin));
                omega = vec_add(omega, spin);
            }
            // Finger opening is frozen for this arm solve. Each finger retains its own pose.
            let [x, y, z, m] = self.geometry.centers[i];
            let center = vec_add(pose.p, mat3_vec(pose.r, [x, y, z]));
            let offset = vec_sub(center, chain[last + 1].p);
            let force = scale(vec_add(accel, transport(omega, alpha, offset)), m);
            let inertia_times = |v: V| {
                let local = std::array::from_fn(|k| {
                    pose.r[0][k] * v[0] + pose.r[1][k] * v[1] + pose.r[2][k] * v[2]
                });
                mat3_vec(pose.r, mat3_vec(self.inertia[i], local))
            };
            let torque = vec_add(inertia_times(alpha), cross(omega, inertia_times(omega)));
            let mut linear = [[0.; 3]; 6];
            for j in 0..=last {
                linear[j] = cross(axes[j], vec_sub(center, chain[j + 1].p));
                bias[j] += dot(linear[j], force) + dot(axes[j], torque);
                let angular = inertia_times(axes[j]);
                for k in 0..=j {
                    mass[j][k] += m * dot(linear[j], linear[k]) + dot(angular, axes[k]);
                }
            }
        }
        for j in 0..6 {
            for k in 0..j {
                mass[k][j] = mass[j][k];
            }
        }
        (mass, bias)
    }

    // Project the implicit stop impulse through M^-1, so other axes also respond.
    fn contact(&self, l: &M, q: Q, v: &mut Q, h: f64) {
        let [k, d, _] = self.stop;
        for i in 0..6 {
            let [_, _, lo, hi, _] = self.axes[i];
            let free = q[i] + h * v[i];
            let (sign, depth) = if free > hi {
                (1., q[i] - hi)
            } else if free < lo {
                (-1., lo - q[i])
            } else {
                continue;
            };
            let mut e = [0.; 6];
            e[i] = 1.;
            let column = solve(l, e);
            let effective = 1. / column[i];
            let speed = sign * v[i];
            let mut num = effective * speed - h * k * depth;
            let mut den = effective + h * h * k;
            if depth < 0. || num > 0. {
                num -= d * depth.min(0.);
                den += h * d;
            }
            let impulse = sign * effective * (num / den - speed);
            for j in 0..6 {
                v[j] += column[j] * impulse;
            }
        }
    }
}

#[pymethods]
impl MultibodyV1 {
    #[new]
    fn new(geometry: &FeedbackV1, inertia: [[V; 3]; 9], axes: [[f64; 5]; 6], stop: V) -> Self {
        Self {
            geometry: geometry.clone(),
            inertia,
            axes,
            stop,
        }
    }
    fn arm_filter(&self, travel: f64, variance: f64, jerk: f64) -> PyResult<coupled::Arm18> {
        coupled::Arm18::new(self.clone(), travel, variance, jerk)
    }
    fn terms(&self, q: Q, dq: Q, travel: f64, gravity: f64) -> (M, Q) {
        self.assemble(q, dq, travel, gravity)
    }
    fn acceleration(&self, q: Q, dq: Q, travel: f64, gravity: f64, tau: Q) -> PyResult<Q> {
        let (m, b) = self.assemble(q, dq, travel, gravity);
        Ok(solve(&factor(m)?, std::array::from_fn(|i| tau[i] - b[i])))
    }
    fn step(
        &self,
        mut q: Q,
        mut v: Q,
        travel: f64,
        gravity: f64,
        commands: [[f64; 7]; 6],
        dt: f64,
    ) -> PyResult<(Q, Q, Q)> {
        if !(dt > 0. && dt <= 0.04) {
            return Err(PyValueError::new_err("Invalid simulation interval"));
        }
        let steps = (dt / 0.001).ceil().max(5.) as usize;
        let h = dt / (steps as f64);
        let mut motor = [0.; 6];
        for _ in 0..steps {
            let (m, b) = self.assemble(q, v, travel, gravity);
            let l = factor(m)?;
            let mut rhs = [0.; 6];
            for i in 0..6 {
                let [kp, kd, target, speed, feed, limit, external] = commands[i];
                if !limit.is_finite() || limit < 0. {
                    return Err(PyValueError::new_err("Invalid motor torque limit"));
                }
                motor[i] = (kp * (target - q[i]) + kd * (speed - v[i]) + feed).clamp(-limit, limit);
                rhs[i] = motor[i] + external
                    - b[i]
                    - self.axes[i][1] * v[i]
                    - 0.08 * (12. * v[i]).tanh();
            }
            let a = solve(&l, rhs);
            for i in 0..6 {
                v[i] += h * a[i];
            }
            self.contact(&l, q, &mut v, h);
            for i in 0..6 {
                let [_, _, lo, hi, speed] = self.axes[i];
                v[i] = v[i].clamp(-speed, speed);
                q[i] += h * v[i];
                if q[i] < lo - self.stop[2] {
                    q[i] = lo - self.stop[2];
                    v[i] = v[i].max(0.);
                }
                if q[i] > hi + self.stop[2] {
                    q[i] = hi + self.stop[2];
                    v[i] = v[i].min(0.);
                }
                if !q[i].is_finite() || !v[i].is_finite() {
                    return Err(PyValueError::new_err("Non-finite multibody state"));
                }
            }
        }
        Ok((q, v, motor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coupled_solve() {
        let mut m = [[0.; 6]; 6];
        for i in 0..6 {
            m[i][i] = 2.;
        }
        m[0][1] = 1.;
        m[1][0] = 1.;
        let a = solve(&factor(m).unwrap(), [1., 0., 0., 0., 0., 0.]);
        assert!((a[0] - 2. / 3.).abs() < 1e-14 && (a[1] + 1. / 3.).abs() < 1e-14);
        assert!(factor([[0.; 6]; 6]).is_err());
    }
}
