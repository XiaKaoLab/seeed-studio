// Optional CPython entry point for the same v3 policy kernels.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
#[path = "bin2.rs"]
mod bin2;
use super::RffModel128;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(frozen)]
struct Tracking {
    model: Option<Box<RffModel128>>,
}

#[pymethods]
impl Tracking {
    #[new]
    #[pyo3(signature = (packed=None))]
    fn new(packed: Option<&[u8]>) -> PyResult<Self> {
        let Some(bytes) = packed else {
            return Ok(Self { model: None });
        };
        if bytes.len() != std::mem::size_of::<RffModel128>() {
            return Err(PyValueError::new_err("Invalid v3 RFF model length"));
        }
        let mut data = bytes.chunks_exact(8);
        let mut read = |_| f64::from_ne_bytes(data.next().unwrap().try_into().unwrap());
        let model = RffModel128 {
            mean: std::array::from_fn(&mut read),
            std: std::array::from_fn(&mut read),
            projection: std::array::from_fn(|_| std::array::from_fn(&mut read)),
            bias: std::array::from_fn(&mut read),
            weights: std::array::from_fn(|_| std::array::from_fn(&mut read)),
        };
        Ok(Self {
            model: Some(Box::new(model)),
        })
    }

    fn predict(&self, data: &[u8]) -> PyResult<([f64; 7], &'static str)> {
        let input: &[u8; 136] = data
            .try_into()
            .map_err(|_| PyValueError::new_err("Expected 17 native-endian doubles"))?;
        let step = super::rs_tracking_v3(input, self.model.as_deref());
        let phase = [
            "TRACK_ABOVE",
            "DESCEND",
            "GRASP",
            "CARRY_TO_PLACE",
            "LOWER_PLACE",
            "RELEASE",
        ][step.phase_code as usize];
        Ok((step.q_next, phase))
    }
}

#[pymodule]
fn _b601_tracking(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<super::feedback::FeedbackV1>()?;
    m.add_class::<super::multibody::MultibodyV1>()?;
    m.add_class::<bin2::Bin2>()?;
    m.add_class::<Tracking>()
}
