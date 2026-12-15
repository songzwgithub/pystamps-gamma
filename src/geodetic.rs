//! Exact top-two bounded double-coordinate integer hypotheses, no Python callbacks.
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

type PairResult = (f64, f64, usize, usize, usize, usize);

fn scan(gram: &[f64], cross: &[f64], indices: &[i64], single: &[f64], cycles: &[f64], scale: f64) -> PairResult {
    let t = cross.len();
    let nc = cycles.len();
    let (mut best, mut second) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut ba, mut bb, mut bi, mut bj) = (0, 1, 0, 0);
    // Same enumeration and arithmetic order as the NumPy reference. Stable
    // first maximum, and ties counted separately as competing hypotheses.
    for a in 0..indices.len() - 1 {
        let u = indices[a] as usize;
        for b in a + 1..indices.len() {
            let v = indices[b] as usize;
            let cov = (gram[v * t + u] - cross[v] * cross[u]) / scale;
            for i in 0..nc {
                for j in 0..nc {
                    let val = single[a * nc + i] + single[b * nc + j]
                        - ((2.0 * cov) * cycles[i]) * cycles[j];
                    if val > best {
                        second = best;
                        best = val;
                        (ba, bb, bi, bj) = (a, b, i, j);
                    } else if val > second {
                        second = val;
                    }
                }
            }
        }
    }
    (best, second, ba, bb, bi, bj)
}

#[pyfunction]
pub fn sparse_integer_top2_pairs(
    py: Python<'_>,
    gram: PyReadonlyArray2<f64>,
    cross: PyReadonlyArray1<f64>,
    indices: PyReadonlyArray1<i64>,
    single: PyReadonlyArray2<f64>,
    cycles: PyReadonlyArray1<f64>,
    scale: f64,
) -> PyResult<PairResult> {
    let g = gram.as_array();
    let c = cross.as_array();
    let ix = indices.as_array();
    let s = single.as_array();
    let d = cycles.as_array();
    let t = c.len();
    let n = ix.len();
    let nc = d.len();
    if n < 2 || nc < 2 || nc > 32 || g.shape() != [t, t] || s.shape() != [n, nc]
        || !scale.is_finite() || scale <= 0.0
        || ix.iter().any(|&i| i < 0 || i as usize >= t)
        || !ix.iter().zip(ix.iter().skip(1)).all(|(a, b)| a < b)
        || !g.iter().chain(c.iter()).chain(s.iter()).chain(d.iter()).all(|x| x.is_finite())
    {
        return Err(PyValueError::new_err("invalid finite integer hypothesis arrays"));
    }
    let g = g.as_slice().ok_or_else(|| PyValueError::new_err("C-contiguous Gram required"))?;
    let c = c.as_slice().ok_or_else(|| PyValueError::new_err("contiguous correction required"))?;
    let ix = ix.as_slice().ok_or_else(|| PyValueError::new_err("contiguous indices required"))?;
    let s = s.as_slice().ok_or_else(|| PyValueError::new_err("C-contiguous singles required"))?;
    let d = d.as_slice().ok_or_else(|| PyValueError::new_err("contiguous cycles required"))?;
    // Existing Python entry point checks max_hypotheses before dispatch.
    let result = py.detach(move || scan(g, c, ix, s, d, scale));
    if !result.0.is_finite() || !result.1.is_finite() {
        return Err(PyValueError::new_err("nonfinite integer hypothesis score"));
    }
    Ok(result)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sparse_integer_top2_pairs, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_top_two_and_tie() {
        let g = [1., 0., 0., 1.];
        let result = scan(&g, &[0., 0.], &[0, 1], &[1., 3., 2., 4.], &[-1., 1.], 1.);
        assert_eq!(result, (7., 5., 0, 1, 1, 1));
        let tied = scan(&g, &[0., 0.], &[0, 1], &[1., 1., 2., 2.], &[-1., 1.], 1.);
        assert_eq!(tied, (3., 3., 0, 1, 0, 0));
    }
}
