// Batch and asynchronous 18-state inertial Kalman filter with asynchronous scalar observations.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
use super::*;
use pyo3::types::PyList;
type State = [f64; 18];
type Cov = [State; 18];

#[derive(Clone, Copy)]
struct Estimate {
    x: State,
    p: Cov,
    last: [u64; 6],
    us: u64,
}

#[pyclass]
pub(crate) struct Arm18 {
    model: MultibodyV1,
    travel: f64,
    variance: f64,
    jerk: f64,
    state: Estimate,
}

impl Arm18 {
    pub(super) fn new(model: MultibodyV1, travel: f64, variance: f64, jerk: f64) -> PyResult<Self> {
        if ![travel, variance, jerk].iter().all(|v| v.is_finite())
            || travel < 0.
            || variance <= 0.
            || jerk < 0.
        {
            return Err(PyValueError::new_err("invalid noise or geometry"));
        }
        let mut p = [[0.; 18]; 18];
        for i in 0..18 {
            p[i][i] = [16., 0.25, 4.][i / 6];
        }
        Ok(Self {
            model,
            travel,
            variance,
            jerk,
            state: Estimate {
                x: [0.; 18],
                p,
                last: [0; 6],
                us: 0,
            },
        })
    }

    fn noise(&self) -> PyResult<M> {
        let q = std::array::from_fn(|i| self.state.x[i]);
        let (mut m, _) = self.model.assemble(q, [0.; 6], self.travel, 0.);
        for i in 0..6 {
            m[i][i] -= self.model.axes[i][0];
        }
        let l = factor(m)?;
        let inv: M = std::array::from_fn(|i| {
            let mut e = [0.; 6];
            e[i] = 1.;
            solve(&l, e)
        });
        let scale: Q = std::array::from_fn(|i| 1. / inv[i][i].sqrt());
        Ok(std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i == j {
                    self.jerk
                } else {
                    0.5 * self.jerk * inv[i][j] * scale[i] * scale[j]
                }
            })
        }))
    }
}

impl Estimate {
    fn advance(&mut self, stamp: u64, noise: &M) {
        let t = (stamp - self.us) as f64 * 1e-6;
        let initial = self.us == 0;
        self.us = stamp;
        if initial || t == 0. {
            return;
        }
        let h = t * t * 0.5;
        let w = [
            [t * t * t * t * t / 20., t * t * t * t / 8., t * t * t / 6.],
            [t * t * t * t / 8., t * t * t / 3., h],
            [t * t * t / 6., h, t],
        ];
        // F P followed by right multiplication by F transpose, in place.
        for i in 0..6 {
            self.x[i] += t * self.x[i + 6] + h * self.x[i + 12];
            self.x[i + 6] += t * self.x[i + 12];
            for j in 0..18 {
                self.p[i][j] += t * self.p[i + 6][j] + h * self.p[i + 12][j];
                self.p[i + 6][j] += t * self.p[i + 12][j];
            }
        }
        for (i, row) in self.p.iter_mut().enumerate() {
            for j in 0..6 {
                row[j] += t * row[j + 6] + h * row[j + 12];
                row[j + 6] += t * row[j + 12];
            }
            for b in 0..3 {
                for j in 0..6 {
                    row[6 * b + j] += w[i / 6][b] * noise[i % 6][j];
                }
            }
        }
    }

    fn observe(&mut self, k: usize, q: f64, r: f64) {
        let col = self.p[k];
        let inv = 1. / (col[k] + r);
        let err = q - self.x[k];
        // Scalar Joseph update simplified for optimal gain. Avoid cancellation on measured row.
        for i in 0..18 {
            let gain = col[i] * inv;
            self.x[i] += gain * err;
            for j in 0..18 {
                self.p[i][j] -= gain * col[j];
            }
            self.p[i][k] = gain * r;
        }
        for i in 0..18 {
            self.p[k][i] = self.p[i][k];
        }
    }

    fn check(&mut self) -> PyResult<()> {
        // Factor the upper triangle in scratch space, updating contiguous row tails.
        let mut u = [[0.; 18]; 18];
        for i in 0..18 {
            for j in i..18 {
                let a = (self.p[i][j] + self.p[j][i]) * 0.5;
                self.p[i][j] = a;
                self.p[j][i] = a;
                u[i][j] = a;
            }
        }
        for i in 0..18 {
            let pivot = u[i][i];
            if !pivot.is_finite() || pivot <= 0. || !self.x[i].is_finite() {
                return Err(PyValueError::new_err("invalid posterior"));
            }
            let root = pivot.sqrt();
            for j in i + 1..18 {
                u[i][j] /= root;
            }
            let row = u[i];
            for j in i + 1..18 {
                for k in j..18 {
                    u[j][k] -= row[j] * row[k];
                }
            }
        }
        Ok(())
    }
}

#[pymethods]
impl Arm18 {
    #[getter]
    fn last(&self) -> [u64; 6] {
        self.state.last
    }
    #[getter]
    fn p(&self) -> Cov {
        self.state.p
    }
    // BIN2 gives one completion stamp for all six arm joints. Gripper excluded.
    pub(crate) fn update_batch(&mut self, stamp: u64, q: Q) -> PyResult<(State, State)> {
        if stamp <= self.state.us
            || self
                .state
                .last
                .iter()
                .any(|&prev| prev != 0 && stamp - prev >= 15000)
            || q.iter()
                .any(|v| !v.is_finite() || v.abs() > 4. * std::f64::consts::PI)
        {
            return Err(PyValueError::new_err("invalid or stale batch"));
        }
        let mut s = self.state;
        if s.us == 0 {
            s.us = stamp;
        } else {
            s.advance(stamp, &self.noise()?);
        }
        for (k, value) in q.into_iter().enumerate() {
            s.observe(k, value, self.variance);
        }
        s.last = [stamp; 6];
        s.check()?;
        self.state = s;
        Ok((s.x, std::array::from_fn(|i| s.p[i][i].sqrt())))
    }
    fn update(&mut self, target_us: u64, events: &Bound<'_, PyList>) -> PyResult<(State, State)> {
        let mut s = self.state;
        let noise = self.noise()?;
        for item in events.iter() {
            let (stamp, axis, q): (u64, usize, f64) = item.extract()?;
            if !(1..=6).contains(&axis)
                || stamp < s.us
                || stamp > target_us
                || !q.is_finite()
                || q.abs() > 4. * std::f64::consts::PI
            {
                return Err(PyValueError::new_err("invalid event"));
            }
            let k = axis - 1;
            let prev = s.last[k];
            if stamp <= prev || (prev != 0 && stamp - prev >= 15000) {
                return Err(PyValueError::new_err("stale event"));
            }
            s.advance(stamp, &noise);
            s.observe(k, q, self.variance);
            s.last[k] = stamp;
        }
        if target_us <= self.state.us || s.last.iter().any(|&us| us == 0 || target_us - us >= 15000)
        {
            return Err(PyValueError::new_err("invalid snapshot"));
        }
        s.advance(target_us, &noise);
        s.check()?;
        self.state = s;
        Ok((s.x, std::array::from_fn(|i| s.p[i][i].sqrt())))
    }
}
