//! Native amplitude distribution similarity, separate from legacy stages.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use numpy::ndarray::Array1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

fn ks_sorted(x: &[f64], y: &[f64]) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut distance = 0.0_f64;
    while i < x.len() || j < y.len() {
        let v = match (x.get(i), y.get(j)) {
            (Some(a), Some(b)) => a.min(*b),
            (Some(a), None) => *a,
            (None, Some(b)) => *b,
            (None, None) => break,
        };
        while i < x.len() && x[i] <= v { i += 1; }
        while j < y.len() && y[j] <= v { j += 1; }
        let d = i.abs_diff(j) as f64 / x.len() as f64;
        distance = distance.max(d);
    }
    distance
}

#[pyfunction]
pub fn ks_distance_sorted_rows<'py>(py: Python<'py>, rows: PyReadonlyArray2<f64>,
    reference: PyReadonlyArray1<f64>, threads: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rv = rows.as_array(); let yv = reference.as_array();
    let t = rv.shape()[1];
    let x = rv.as_slice().ok_or_else(|| PyValueError::new_err("C-contiguous rows required"))?;
    let y = yv.as_slice().ok_or_else(|| PyValueError::new_err("contiguous reference required"))?;
    let valid = |a: &[f64]| a.iter().all(|v| v.is_finite()) && a.windows(2).all(|p| p[0] <= p[1]);
    if t < 2 || t != y.len() || threads == 0 || !valid(y) || !x.chunks(t).all(valid) {
        return Err(PyValueError::new_err("finite sorted rows, matching reference and positive threads required"));
    }
    let values = if threads == 1 {
        py.detach(move || x.chunks(t).map(|row| ks_sorted(row, y)).collect::<Vec<_>>())
    } else {
        let pool = ThreadPoolBuilder::new().num_threads(threads).build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(move || pool.install(|| x.par_chunks(t).map(|row| ks_sorted(row, y)).collect::<Vec<_>>()))
    };
    Ok(Array1::from_vec(values).into_pyarray(py))
}


pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ks_distance_sorted_rows, m)?)?;
    Ok(())
}
