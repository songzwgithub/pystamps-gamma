"""Block-wise amplitude quality metrics for candidate scatterers.

Input is real, nonnegative calibrated amplitude, (points, acquisitions).
No amplitude zero or missing sample is silently interpreted as valid.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from pystamps.runtime.resources import ResourceBudget

@dataclass(frozen=True, slots=True)
class AmplitudeQuality:
    dispersion: np.ndarray
    normalized_mad: np.ndarray
    count: np.ndarray

def amplitude_quality(amplitude, *, min_observations=3, budget=None):
    if len(amplitude.shape) != 2 or amplitude.shape[1] < 1 or min_observations < 2:
        raise ValueError("expected (points, acquisitions) and min_observations >= 2")
    if np.dtype(amplitude.dtype).kind not in "fiu":
        raise TypeError("real amplitude required")
    n, t = amplitude.shape
    budget = budget or ResourceBudget.detect()
    block = budget.block_rows(total_rows=n, bytes_per_row=max(1, 96*t))
    da = np.full(n, np.nan); nm = da.copy(); counts = np.zeros(n, dtype=np.int64)
    for start in range(0, n, max(1, block)):
        stop = min(n, start+block)
        x = np.asarray(amplitude[start:stop], dtype=np.float64)
        valid = np.isfinite(x) & (x > 0)
        c = valid.sum(axis=1); counts[start:stop] = c
        keep = c >= min_observations
        if not np.any(keep):
            continue
        y = np.where(valid[keep], x[keep], np.nan)
        mu = np.nanmean(y, axis=1)
        med = np.nanmedian(y, axis=1)
        # Population std (ddof=0), and unscaled MAD / median.
        ids = start + np.flatnonzero(keep)
        da[ids] = np.nanstd(y, axis=1) / mu
        nm[ids] = np.nanmedian(np.abs(y-med[:,None]), axis=1) / med
    return AmplitudeQuality(da, nm, counts)
