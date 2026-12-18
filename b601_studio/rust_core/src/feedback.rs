// URDF-derived seven-axis simulation feedback for the Python controller.
// Created on 2026-12-18
// @author: https://github.com/Linmoqian
use super::{mat3_mul, mat3_vec, rot_z, vec_add, vec_sub};
use pyo3::{prelude::*, types::PyBytes};

type Matrix = [[f64; 3]; 3];

#[derive(Clone, Copy)]
pub(crate) struct Pose {
    pub(crate) r: Matrix,
    pub(crate) p: [f64; 3],
}

impl Pose {
    fn compose(self, child: Self) -> Self {
        Self {
            r: mat3_mul(self.r, child.r),
            p: vec_add(self.p, mat3_vec(self.r, child.p)),
        }
    }

    fn write(self, dst: &mut [f64]) {
        for i in 0..3 {
            dst[i * 4..i * 4 + 3].copy_from_slice(&self.r[i]);
            dst[i * 4 + 3] = self.p[i];
        }
        dst[15] = 1.0;
    }
}

fn abs_det(mut a: [[f64; 6]; 6]) -> f64 {
    let mut det = 1.0;
    for k in 0..6 {
        let mut pivot = k;
        for i in k + 1..6 {
            if a[i][k].abs() > a[pivot][k].abs() {
                pivot = i;
            }
        }
        a.swap(pivot, k);
        if a[k][k] == 0.0 {
            return 0.0;
        }
        det *= a[k][k];
        for i in k + 1..6 {
            let ratio = a[i][k] / a[k][k];
            for j in k + 1..6 {
                a[i][j] -= ratio * a[k][j];
            }
        }
    }
    det.abs()
}

#[derive(Clone)]
#[pyclass(frozen)]
pub(crate) struct FeedbackV1 {
    origins: [Pose; 9],
    pub(crate) signs: [f64; 9],
    pub(crate) centers: [[f64; 4]; 9],
    tcp: [f64; 3],
}

impl FeedbackV1 {
    pub(crate) fn poses(&self, q: [f64; 6], travel: f64) -> [Pose; 10] {
        let mut chain = [Pose {
            r: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            p: [0.; 3],
        }; 10];
        for i in 0..9 {
            // Both fingers descend from the fixed gripper mount.
            let mut pose = chain[i.min(7)].compose(self.origins[i]);
            if i < 6 {
                pose.r = mat3_mul(pose.r, rot_z(q[i], self.signs[i]));
            } else if i >= 7 {
                for k in 0..3 {
                    pose.p[k] += pose.r[k][2] * travel * self.signs[i];
                }
            }
            chain[i + 1] = pose;
        }
        chain
    }
}

#[pymethods]
impl FeedbackV1 {
    #[new]
    fn new(
        origins: [[f64; 16]; 9],
        signs: [f64; 9],
        centers: [[f64; 4]; 9],
        tcp: [f64; 3],
    ) -> Self {
        let origins = origins.map(|a| Pose {
            r: std::array::from_fn(|i| std::array::from_fn(|j| a[i * 4 + j])),
            p: [a[3], a[7], a[11]],
        });
        Self {
            origins,
            signs,
            centers,
            tcp,
        }
    }

    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        q: [f64; 6],
        travel: f64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        // Row-major: base + nine links + TCP, Jacobian, gravity, manipulability.
        let mut out = [0.0; 11 * 16 + 36 + 6 + 1];
        let chain = self.poses(q, travel);
        chain[0].write(&mut out[..16]);
        let mut jac = [[0.; 6]; 6];
        let mut moment = [[0.; 3]; 6];
        let mut masses = [0.; 6];
        for i in 0..9 {
            let pose = chain[i + 1];
            if i < 6 {
                for k in 0..3 {
                    jac[k + 3][i] = pose.r[k][2] * self.signs[i];
                }
            }
            pose.write(&mut out[16 * (i + 1)..16 * (i + 2)]);
            let [x, y, z, m] = self.centers[i];
            let world = mat3_vec(pose.r, [x, y, z]);
            let owner = i.min(5);
            masses[owner] += m;
            for k in 0..3 {
                moment[owner][k] += m * (world[k] + pose.p[k]);
            }
        }
        let mut tip = chain[6];
        tip.p = vec_add(tip.p, mat3_vec(tip.r, self.tcp));
        tip.write(&mut out[160..176]);
        for i in (0..6).rev() {
            let p = chain[i + 1].p;
            let [x, y, z] = vec_sub(tip.p, p);
            let (a, b, c) = (jac[3][i], jac[4][i], jac[5][i]);
            jac[0][i] = b * z - c * y;
            jac[1][i] = c * x - a * z;
            jac[2][i] = a * y - b * x;
            if i < 5 {
                moment[i] = vec_add(moment[i], moment[i + 1]);
                masses[i] += masses[i + 1];
            }
            let dx = moment[i][0] - masses[i] * p[0];
            let dy = moment[i][1] - masses[i] * p[1];
            out[212 + i] = 9.81 * (a * dy - b * dx);
        }
        for i in 0..6 {
            out[176 + i * 6..182 + i * 6].copy_from_slice(&jac[i]);
        }
        out[218] = abs_det(jac);
        PyBytes::new_with(py, out.len() * 8, |buf| {
            for (dst, v) in buf.chunks_exact_mut(8).zip(out) {
                dst.copy_from_slice(&v.to_ne_bytes());
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::abs_det;
    #[test]
    fn pivot_and_rank_loss() {
        let mut j = [[0.; 6]; 6];
        for i in 0..6 {
            j[i][5 - i] = (i + 1) as f64;
        }
        assert_eq!(abs_det(j), 720.);
        j[5] = j[4];
        assert_eq!(abs_det(j), 0.);
    }
}
