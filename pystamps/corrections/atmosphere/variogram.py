from __future__ import annotations
import numpy as np
from scipy import optimize

def _fit_exp_variogram(
    h: np.ndarray,
    gamma: np.ndarray,
    a0: float,
    c10: float,
    c20: float,
) -> tuple[float, float, float]:
    h = np.asarray(h, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    good = np.isfinite(h) & np.isfinite(gamma)
    h = h[good]
    gamma = gamma[good]
    if h.size < 4:
        return float("nan"), float("nan"), float("nan")

    def model(x: np.ndarray, a: float, c1: float, c2: float) -> np.ndarray:
        aa = max(float(a), 1.0e-12)
        return c1 * (1.0 - np.exp(-x / aa)) + c2

    # StaMPS ps_fit_vario.m parity:
    #
    # lsqcurvefit(..., [0 0 0], [])
    #
    # Range, sill and nugget are constrained only to be
    # non-negative. There is NO artificial upper bound.
    try:
        popt, _ = optimize.curve_fit(
            model,
            h,
            gamma,
            p0=(
                max(a0, 1.0e-6),
                max(c10, 0.0),
                max(c20, 0.0),
            ),
            bounds=(
                (0.0, 0.0, 0.0),
                (np.inf, np.inf, np.inf),
            ),
            maxfev=20000,
        )
    except Exception:
        return float("nan"), float("nan"), float("nan")
    return float(popt[0]), float(popt[1]), float(popt[2])


def _empirical_variogram_from_pairs(
    distances: np.ndarray,
    semivariance: np.ndarray,
    decor_dist: float,
    nlags: int,
) -> tuple[np.ndarray, np.ndarray]:
    """StaMPS ps_fit_vario binning, without constructing an NxN matrix."""
    d = np.asarray(distances, dtype=np.float64).reshape(-1)
    g = np.asarray(semivariance, dtype=np.float64).reshape(-1)
    good = np.isfinite(d) & np.isfinite(g) & (d >= 0.0) & (d < decor_dist)
    d = d[good]
    g = g[good]
    if d.size == 0:
        return np.empty(0), np.empty(0)

    lags = np.linspace(0.0, decor_dist, int(nlags), dtype=np.float64)
    nb = len(lags) - 1
    which = np.searchsorted(lags, d, side="right") - 1
    valid = (which >= 0) & (which < nb)
    which = which[valid]
    g = g[valid]

    sums = np.bincount(which, weights=g, minlength=nb)
    counts = np.bincount(which, minlength=nb)
    mids = 0.5 * (lags[:-1] + lags[1:])
    keep = counts > 0
    mids = mids[keep]
    vals = sums[keep] / counts[keep]

    original_intervals = nb
    last_lag = min(len(vals), int(round(original_intervals / 1.75)))
    return mids[:last_lag], vals[:last_lag]


def _temporal_pair_geometry(years: np.ndarray, decor_dist: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i, j = np.triu_indices(len(years), 1)
    d = np.abs(years[j] - years[i])
    keep = d < decor_dist
    return i[keep], j[keep], d[keep]
