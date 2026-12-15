"""Amplitude distribution similarity and sample covariance for DS candidates."""
from __future__ import annotations
import numpy as np
from pystamps.runtime.resources import ResourceBudget


def ks_distances(amplitude, reference, *, backend='auto', threads=1):
    """Two-sample KS statistic only (no p-value; temporal independence not assumed)."""
    x = np.asarray(amplitude, dtype=np.float64)
    y = np.asarray(reference, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 1 or x.shape[1] != len(y) or len(y) < 2:
        raise ValueError('equal nonempty time axes required')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('finite amplitudes required')
    if backend not in ('auto', 'native', 'python') or threads < 1:
        raise ValueError('invalid backend or threads')
    if backend != 'python':
        try:
            from pystamps.kernels import _stage2_native as native
            fn = native.ks_distance_sorted_rows
        except (ImportError, AttributeError):
            if backend == 'native':
                raise RuntimeError('native KS kernel not installed')
        else:
            return np.asarray(fn(np.sort(x, axis=1), np.sort(y), threads))
    ys = np.sort(y)
    out = np.empty(len(x))
    for i, row in enumerate(x):
        xs = np.sort(row)
        knots = np.r_[xs, ys]
        out[i] = np.max(np.abs(np.searchsorted(xs, knots, side='right') -
                               np.searchsorted(ys, knots, side='right'))) / len(ys)
    return out


def select_homogeneous_samples(slc, center, *, max_ks, min_samples=8,
                               backend='auto', threads=1):
    """Rows are candidate pixels, columns acquisitions. Reject missing/zero samples.

    A caller-selected effect-size threshold is required; this is not a
    calibrated SHP significance test. SLCs must be co-registered, radiometrically
    comparable, and corrected for deterministic spatial phase ramps.
    """
    z = np.asarray(slc)
    if z.ndim != 2 or not np.iscomplexobj(z) or z.shape[1] < 2 or not 0 <= center < len(z):
        raise ValueError('complex neighborhood (pixels, epochs) required')
    if not 0 <= max_ks <= 1 or min_samples < 2:
        raise ValueError('invalid homogeneity settings')
    amp = np.abs(z)
    valid = np.isfinite(z).all(axis=1) & np.isfinite(amp).all(axis=1) & (amp>0).all(axis=1)
    selected = np.zeros(len(z), dtype=bool)
    if not valid[center]:
        return selected
    ids = np.flatnonzero(valid)
    selected[ids] = ks_distances(amp[ids], amp[center], backend=backend, threads=threads) <= max_ks
    if selected.sum() < min_samples:
        selected[:] = False
    return selected


def sample_covariance(samples, *, budget=None):
    """Uncentered complex sample covariance C[i,j] = E[S_i conj(S_j)]."""
    z = np.asarray(samples)
    if z.ndim != 2 or not np.iscomplexobj(z) or len(z) < 2 or z.shape[1] < 2 or not np.isfinite(z).all():
        raise ValueError('finite complex samples (looks, epochs) required')
    budget = budget or ResourceBudget.detect()
    n,t = z.shape
    if 64*n*t+128*t*t > budget.work_bytes:
        raise MemoryError('sample covariance exceeds working-array budget')
    a = z.astype(np.complex128, copy=False)
    return (a.T @ a.conj()) / n
