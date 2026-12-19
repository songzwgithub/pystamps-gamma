"""R5 stochastic model, coherence diagnostics, adaptive SHP, ENL and multiscale graph.

Built strictly on top of consolidated baseline 7204d4b without modifying any
frozen integer solver modules (solver.py, solver_r4.py, integer_graph.py,
conditional_lattice.py, component_sync.py, spacetime_datum.py,
spatial_increment.py, integer_reliability.py).

Archive diagnostics and A/B empirical covariance calibration perform zero SAR
raster reads. Adaptive SHP and ENL estimators operate on bounded complex stacks
for the upcoming single-pass RSLC frontend.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import gammaln, hyp2f1
from scipy.stats import chi2

from .model import Axis, require, whiten_psd
from .native_frontend import temporal_bottleneck
from .store import SCHEMA as ARCHIVE_SCHEMA
from .store import emit, read_axis, stats

R5_DIAGNOSTIC_SCHEMA = "pystamps.measurement.r5_stochastic_diagnostics.v2"
R5_CALIBRATION_SCHEMA = "pystamps.measurement.r5_calibration.v1"
R5_PAIRS_SCHEMA = "pystamps.measurement.r5_multiscale_pairs.v1"
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
DEFAULT_COH_BINS: tuple[float, ...] = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.00)
MAX_UNIFORM_PHASE_VAR = float(np.pi ** 2 / 3.0)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


# ------------------------------------------------------------------
# 1. Exact Goodman phase PDF variance & CRLB
# ------------------------------------------------------------------
def crlb_phase_variance(coherence: np.ndarray | float, enl: np.ndarray | float) -> np.ndarray:
    """Asymptotic Cramer-Rao lower bound: (1 - gamma^2) / (2 * L * gamma^2)."""
    g = np.clip(np.asarray(coherence, dtype=float), 1e-6, 1.0 - 1e-12)
    L = np.maximum(np.asarray(enl, dtype=float), 1.0)
    return (1.0 - g * g) / (2.0 * L * g * g)


def goodman_phase_pdf(dphi: np.ndarray, coherence: float, enl: float) -> np.ndarray:
    """Exact Goodman (1963) / Lee et al. (1994) multilook phase PDF on (-pi, pi].

    Uses Euler's transformation 2F1(L, 1; 1/2; z) = (1-z)^(-L-1/2) *
    2F1(1/2-L, -1/2; 1/2; z) and log-gamma scaling for numerical stability.
    """
    phi = np.asarray(dphi, dtype=float)
    g = float(np.clip(coherence, 0.0, 1.0 - 1e-12))
    L = float(max(enl, 1.0))
    if g < 1e-12:
        return np.full_like(phi, 1.0 / (2.0 * np.pi))
    beta = g * np.cos(phi)
    z = beta * beta
    om_g2 = 1.0 - g * g
    om_b2 = np.maximum(1.0 - z, 1e-30)
    log_pref = L * np.log(om_g2) - (L + 0.5) * np.log(om_b2)
    log_t1 = log_pref - np.log(2.0 * np.pi)
    log_t2 = gammaln(L + 0.5) - gammaln(L) - np.log(2.0 * np.sqrt(np.pi)) + log_pref
    f_euler = hyp2f1(0.5 - L, -0.5, 0.5, z)
    t1 = np.where(log_t1 > -700.0, np.exp(np.clip(log_t1, -745.0, 700.0)) * f_euler, 0.0)
    t2 = np.where(log_t2 > -700.0, np.exp(np.clip(log_t2, -745.0, 700.0)) * beta, 0.0)
    return np.maximum(t1 + t2, 0.0)


def goodman_phase_variance(coherence: float, enl: float) -> float:
    """Exact wrapped variance E[phi^2] of multilook phase on (-pi, pi]."""
    g = float(np.clip(coherence, 0.0, 1.0 - 1e-12))
    L = float(max(enl, 1.0))
    if g < 1e-9:
        return MAX_UNIFORM_PHASE_VAR
    crlb = float((1.0 - g * g) / (2.0 * L * g * g))
    if crlb < 0.004:
        hi = min(np.pi, 10.0 * np.sqrt(crlb))
        n = 512
        phi = (np.arange(n) + 0.5) * (hi / n)
        pdf = goodman_phase_pdf(phi, g, L)
        norm = float(2.0 * np.sum(pdf) * (hi / n))
        if np.isfinite(norm) and abs(norm - 1.0) < 0.02:
            var = float(2.0 * np.sum(phi * phi * pdf) * (hi / n) / norm)
            return float(np.clip(var, 0.0, MAX_UNIFORM_PHASE_VAR))
        return float(np.clip(crlb, 0.0, MAX_UNIFORM_PHASE_VAR))
    n = 1024
    phi = (np.arange(n) + 0.5) * (np.pi / n)
    pdf = goodman_phase_pdf(phi, g, L)
    norm = float(2.0 * np.sum(pdf) * (np.pi / n))
    if not np.isfinite(norm) or norm <= 0.0:
        return float(np.clip(crlb, 0.0, MAX_UNIFORM_PHASE_VAR))
    var = float(2.0 * np.sum(phi * phi * pdf) * (np.pi / n) / norm)
    return float(np.clip(var, 0.0, MAX_UNIFORM_PHASE_VAR))


def goodman_phase_variance_vec(coherence: np.ndarray, enl: np.ndarray | float) -> np.ndarray:
    """Vectorized convenience wrapper over goodman_phase_variance."""
    c_arr = np.asarray(coherence, dtype=float)
    l_arr = np.broadcast_to(np.asarray(enl, dtype=float), c_arr.shape)
    out = np.empty(c_arr.shape, dtype=float)
    for idx in np.ndindex(c_arr.shape):
        out[idx] = goodman_phase_variance(float(c_arr[idx]), float(l_arr[idx]))
    return out


def debias_coherence_sq(coh_mag: np.ndarray, enl: np.ndarray | float) -> np.ndarray:
    """First-order unbiased coherence magnitude estimate from sample |gamma|."""
    g = np.clip(np.asarray(coh_mag, dtype=float), 0.0, 1.0)
    L = np.maximum(np.asarray(enl, dtype=float), 1.001)
    return np.sqrt(np.clip((L * g * g - 1.0) / (L - 1.0), 0.0, 1.0))


# ------------------------------------------------------------------
# 2. Effective number of looks (ENL) & seasonal-aware adaptive SHP
# ------------------------------------------------------------------
def estimate_enl_from_samples(complex_samples: np.ndarray, *, robust: bool = True) -> dict[str, Any]:
    """Estimate ENL from homogeneous single-look complex samples (looks, epochs).

    For pure circular Gaussian speckle, intensity I = |z|^2 is exponential
    with E[I]^2 / Var(I) = 1 per independent look. Across spatial looks,
    Kish effective degrees of freedom from signed intensity correlations
    quantifies redundancy. This is an uncalibrated proxy; temporal dependence
    and nonstationary intensity can bias it.
    """
    z = np.asarray(complex_samples, dtype=np.complex128)
    require(z.ndim == 2 and z.shape[0] >= 4 and z.shape[1] >= 1, "expected (looks, epochs) with >=4 looks")
    valid = np.all(np.isfinite(z) & (np.abs(z) > 0), axis=1)
    z = z[valid]
    require(z.shape[0] >= 4, "insufficient valid looks for ENL estimation")
    intens = np.abs(z) ** 2
    n_looks = int(intens.shape[0])
    mu = np.mean(intens, axis=0)
    var = np.var(intens, axis=0, ddof=1)
    ratio = np.divide(mu * mu, var, out=np.full_like(mu, np.nan), where=var > 0)
    # Intensity correlation already equals squared complex correlation
    # under circular Gaussian speckle. Do not square it again.
    x = intens - np.mean(intens, axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1)
    if z.shape[1] >= 6 and np.all(norms > 0):
        xn = x / norms[:, None]
        # Sum the Gram matrix without allocating a looks-by-looks array.
        summed = np.sum(xn, axis=0)
        off_mean = (float(summed @ summed) - n_looks) / (n_looks * (n_looks - 1))
        enl_eff = n_looks / (1.0 + (n_looks - 1) * np.clip(off_mean, 0.0, 1.0))
        enl_status = "intensity_correlation_proxy"
    else:
        # No evidence for independent looks when temporal support is inadequate.
        enl_eff = 1.0
        enl_status = "insufficient_temporal_information"
    finite_r = ratio[np.isfinite(ratio)]
    speckle_cv_inv2 = (
        float(np.median(finite_r) if (robust and finite_r.size) else np.mean(finite_r))
        if finite_r.size
        else float("nan")
    )
    return {
        "nominal_looks": float(n_looks),
        "enl_effective": float(np.clip(enl_eff, 1.0, float(n_looks))),
        "enl_ratio": float(np.clip(enl_eff / n_looks, 0.0, 1.0)),
        "enl_status": enl_status,
        "speckle_mean2_over_var": speckle_cv_inv2,
    }


def _seasonal_group_indices(dates: np.ndarray) -> list[np.ndarray]:
    """Partition acquisition dates (YYYYMMDD) into meteorological seasons (DJF/MAM/JJA/SON)."""
    d_str = np.asarray(dates).astype("U8")
    months = np.array([int(s[4:6]) for s in d_str], dtype=int)
    groups = [
        np.flatnonzero(np.isin(months, (12, 1, 2))),
        np.flatnonzero(np.isin(months, (3, 4, 5))),
        np.flatnonzero(np.isin(months, (6, 7, 8))),
        np.flatnonzero(np.isin(months, (9, 10, 11))),
    ]
    return [g for g in groups if len(g) >= 3]


def adaptive_shp_support(
    complex_stack: np.ndarray,
    points: np.ndarray,
    dates: np.ndarray | None = None,
    *,
    half: tuple[int, int] = (7, 14),
    alpha_strict: float = 0.02,
    alpha_relaxed: float = 0.001,
    min_looks: int = 20,
    temporal_neff_factor: float = 1.0,
    seasonal_aware: bool = True,
    seasonal_mode: str = "joint",
    exclude_center: bool = True,
) -> dict[str, np.ndarray]:
    """Adaptive SHP selection addressing seasonal land-cover & temporal correlation.

    Improvements over fixed native_ds.support():
    1. Scales GLRT degrees by effective independent epochs n_eff = T * temporal_neff_factor.
    2. When dates are provided and seasonal_aware=True, evaluates intensity homogeneity
       across meteorological seasons (DJF/MAM/JJA/SON):
         - seasonal_mode="joint" (default): asymptotic joint multi-season GLRT
           G_joint = sum_s G_s ~ chi2(S), accumulating evidence across all S seasons
           without Bonferroni power loss.
         - seasonal_mode="max": conservative Bonferroni-adjusted max(G_all, max_s G_s).
    3. Two-tier adaptive significance: applies alpha_strict first and falls back to
       alpha_relaxed only for centers falling below min_looks, recording tier and alpha.
    """
    z = np.asarray(complex_stack)
    p = np.asarray(points)
    require(z.ndim == 3 and np.iscomplexobj(z) and z.shape[0] >= 2, "complex (T, H, W) stack required")
    require(p.ndim == 2 and p.shape[1] == 2 and p.dtype.kind in "iu", "integer (N, 2) points required")
    require(seasonal_mode in ("joint", "max"), "seasonal_mode must be 'joint' or 'max'")
    hy, hx = int(half[0]), int(half[1])
    require(hy >= 1 and hx >= 1 and 0.0 < alpha_relaxed <= alpha_strict < 1.0, "invalid SHP parameters")
    require(0.0 < temporal_neff_factor <= 1.0 and min_looks >= 2, "invalid n_eff/min_looks")
    T, H, W = z.shape
    require(np.all(p >= np.array([hy, hx])) and np.all(p + np.array([hy, hx]) < np.array([H, W])), "missing halo")

    if dates is not None:
        require(len(dates) == T, "dates length must match stack epochs")
        season_groups = _seasonal_group_indices(dates) if seasonal_aware else []
    else:
        season_groups = []

    valid = np.all(np.isfinite(z) & (np.abs(z) > 0), axis=0)
    intens = np.where(valid[None, :, :], np.abs(z).astype(np.float64) ** 2, np.nan)
    power_all = np.where(valid, np.mean(np.where(valid[None, :, :], intens, 0.0), axis=0), np.nan)

    dy, dx = np.meshgrid(np.arange(-hy, hy + 1), np.arange(-hx, hx + 1), indexing="ij")
    idx = (p[:, 0, None] + dy.ravel()) * W + (p[:, 1, None] + dx.ravel())
    center_slot = len(dy.ravel()) // 2

    def _glrt_stat(field: np.ndarray, n_eff: float) -> tuple[np.ndarray, np.ndarray]:
        a = field[p[:, 0], p[:, 1]][:, None]
        b = field.ravel()[idx]
        good = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        la = np.log(np.where(good, a, 1.0))
        lb = np.log(np.where(good, b, 1.0))
        stat = 2.0 * n_eff * (2.0 * (np.logaddexp(la, lb) - np.log(2.0)) - la - lb)
        return stat, good

    n_eff_all = max(2.0, float(T) * temporal_neff_factor)
    stat_all, good_all = _glrt_stat(power_all, n_eff_all)

    if len(season_groups) >= 2:
        season_stats = []
        season_good = good_all.copy()
        for g_idx in season_groups:
            p_s = np.where(valid, np.mean(np.where(valid[None, :, :], intens[g_idx], 0.0), axis=0), np.nan)
            st_s, gd_s = _glrt_stat(p_s, max(1.0, float(len(g_idx)) * temporal_neff_factor))
            season_stats.append(st_s)
            season_good &= gd_s
        n_tests = len(season_groups)
        if seasonal_mode == "joint":
            # Asymptotic joint GLRT under independent seasonal samples
            combined = np.sum(np.stack(season_stats, axis=0), axis=0)
            thr_strict = float(chi2.ppf(1.0 - alpha_strict, df=n_tests))
            thr_relax = float(chi2.ppf(1.0 - alpha_relaxed, df=n_tests))
        else:
            combined = np.maximum.reduce([stat_all, *season_stats])
            thr_strict = float(chi2.ppf(1.0 - alpha_strict / n_tests, df=1))
            thr_relax = float(chi2.ppf(1.0 - alpha_relaxed / n_tests, df=1))
        good = season_good
    else:
        thr_strict = float(chi2.ppf(1.0 - alpha_strict, df=1))
        thr_relax = float(chi2.ppf(1.0 - alpha_relaxed, df=1))
        combined = stat_all
        good = good_all

    m_strict = good & (combined <= thr_strict)
    m_relax = good & (combined <= thr_relax)
    if exclude_center:
        m_strict[:, center_slot] = False
        m_relax[:, center_slot] = False

    n_strict = m_strict.sum(axis=1)
    n_relax = m_relax.sum(axis=1)
    use_strict = n_strict >= min_looks
    use_relax = (~use_strict) & (n_relax >= min_looks)

    mask = np.where(use_strict[:, None], m_strict, np.where(use_relax[:, None], m_relax, False))
    tier = np.where(use_strict, 1, np.where(use_relax, 2, 0)).astype(np.uint8)
    alpha_used = np.where(use_strict, alpha_strict, np.where(use_relax, alpha_relaxed, np.nan))
    looks = mask.sum(axis=1).astype(np.int32)
    return {
        "look_indices": idx.astype(np.int32),
        "mask": mask,
        "looks": looks,
        "tier": tier,
        "alpha_used": alpha_used,
        "statistic": combined,
        "threshold_strict": np.full(len(p), thr_strict, dtype=float),
        "threshold_relaxed": np.full(len(p), thr_relax, dtype=float),
    }


# ------------------------------------------------------------------
# 3. Multi-timescale temporal network builder
# ------------------------------------------------------------------
def build_multiscale_temporal_pairs(
    dates: np.ndarray,
    *,
    short_lags: tuple[int, ...] = (1, 2, 3),
    target_days: tuple[float, ...] = (180.0, 365.0),
    tol_days: float = 36.0,
    max_bridges_per_epoch: int = 2,
    holdout_lag: int | None = 2,
    wavelength_m: float = 0.055465759531382094,
) -> dict[str, Any]:
    """Build a calendar-aware multi-timescale temporal network compatible with Axis."""
    d_str = np.asarray(dates).astype("U8")
    require(len(d_str) >= 3, "at least 3 dates required")
    dt = np.array([np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:]}") for s in d_str])
    require(np.all(np.diff(dt).astype(int) > 0), "strictly increasing dates required")
    days = (dt - dt[0]).astype(int)
    T = len(d_str)

    edge_set: set[tuple[int, int]] = set()
    bridge_set: set[tuple[int, int]] = set()
    for lag in short_lags:
        lg = int(lag)
        require(lg >= 1, "short_lags must be positive")
        for i in range(T - lg):
            edge_set.add((i, i + lg))

    for i in range(T):
        added_for_epoch = 0
        for td in target_days:
            if added_for_epoch >= max_bridges_per_epoch:
                break
            dt_forward = days - days[i]
            cand = np.flatnonzero((np.arange(T) > i) & (np.abs(dt_forward - float(td)) <= float(tol_days)))
            if cand.size == 0:
                continue
            best_j = int(cand[np.argmin(np.abs(dt_forward[cand] - float(td)))])
            if (i, best_j) not in edge_set:
                edge_set.add((i, best_j))
                bridge_set.add((i, best_j))
                added_for_epoch += 1

    pairs = np.array(sorted(edge_set), dtype=np.int64)
    lags = pairs[:, 1] - pairs[:, 0]
    spans = days[pairs[:, 1]] - days[pairs[:, 0]]
    is_bridge = np.array([tuple(p) in bridge_set for p in pairs], dtype=bool)

    if holdout_lag is not None:
        train = lags != int(holdout_lag)
        if not train.any() or not (~train).any():
            train = np.ones(len(pairs), dtype=bool)
            if len(pairs) > T:
                train[-1] = False
    else:
        train = np.ones(len(pairs), dtype=bool)
        if len(pairs) >= T:
            drop_ix = int(np.flatnonzero(lags >= 2)[-1]) if np.any(lags >= 2) else len(pairs) - 1
            train[drop_ix] = False

    ax = Axis(d_str, pairs, train, float(wavelength_m))
    D_tr = ax.D[ax.train]
    eigs = np.linalg.eigvalsh(D_tr.T @ D_tr)
    fiedler = float(eigs[1]) if len(eigs) >= 2 else 0.0
    deg = np.bincount(pairs.ravel(), minlength=T)

    return {
        "schema": R5_PAIRS_SCHEMA,
        "dates": d_str,
        "pairs": pairs,
        "train_mask": train,
        "is_bridge": is_bridge,
        "lags": lags,
        "temporal_baseline_days": spans,
        "axis": ax,
        "summary": {
            "dates": int(T),
            "total_edges": int(len(pairs)),
            "train_edges": int(train.sum()),
            "holdout_edges": int((~train).sum()),
            "short_edges": int((~is_bridge).sum()),
            "bridge_edges": int(is_bridge.sum()),
            "mean_degree": float(np.mean(deg)),
            "min_degree": int(np.min(deg)),
            "max_lag": int(np.max(lags)),
            "max_baseline_days": int(np.max(spans)),
            "train_fiedler_value": fiedler,
            "train_components": int(ax.components(ax.train)),
        },
    }


# ------------------------------------------------------------------
# 4. Empirical calibration from A/B split differences (zero RSLC reads)
# ------------------------------------------------------------------
def calibrate_from_ab_differences(
    coh_a: np.ndarray,
    coh_b: np.ndarray,
    looks_a: np.ndarray,
    looks_b: np.ndarray,
    *,
    bins: tuple[float, ...] = DEFAULT_COH_BINS,
    min_bin_samples: int = 30,
    min_fit_coh: float = 0.50,
    max_fit_var_rad2: float = 0.45,
) -> dict[str, Any]:
    """Fit effective-look ratio kappa = L_eff / L_nom and floor variance from A/B splits.

    Cross-support unbiased squared-coherence proxy:
        g_bin = sqrt(clip(mean(Re(C_A * conj(C_B))), 0, 1))
    Robust wrapped phase variance proxy:
        var_mad = (1.4826 * median(|angle(C_A * conj(C_B))|))^2
    """
    ca = np.asarray(coh_a, dtype=np.complex128).ravel()
    cb = np.asarray(coh_b, dtype=np.complex128).ravel()
    la = np.asarray(looks_a, dtype=float).ravel()
    lb = np.asarray(looks_b, dtype=float).ravel()
    require(ca.shape == cb.shape == la.shape == lb.shape, "aligned 1D arrays required")

    valid = (
        np.isfinite(ca) & np.isfinite(cb) & (np.abs(ca) > 0) & (np.abs(cb) > 0)
        & np.isfinite(la) & np.isfinite(lb) & (la >= 2) & (lb >= 2)
    )
    ca, cb, la, lb = ca[valid], cb[valid], la[valid], lb[valid]
    if len(ca) < min_bin_samples:
        return {
            "schema": R5_CALIBRATION_SCHEMA,
            "status": "insufficient_samples",
            "valid_edges": int(len(ca)),
            "kappa_enl_ratio": 1.0,
            "floor_var_rad2": 0.0,
            "bins": [],
        }

    dphi = np.angle(ca * np.conj(cb))
    obs_g = 0.5 * (np.abs(ca) + np.abs(cb))
    cross_re = np.real(ca * np.conj(cb))

    bin_rows: list[dict[str, Any]] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (obs_g >= lo) & (obs_g < hi if hi < 1.0 else obs_g <= hi)
        cnt = int(m.sum())
        if cnt < min_bin_samples:
            continue
        dp = dphi[m]
        g_cross = float(np.sqrt(np.clip(np.mean(cross_re[m]), 0.0, 1.0)))
        var_raw = float(np.mean(dp * dp))
        var_mad = float((1.4826 * np.median(np.abs(dp))) ** 2)
        r_len = float(np.abs(np.mean(np.exp(1j * dp))))
        var_circ = float(-2.0 * np.log(max(r_len, 1e-12)))
        bin_rows.append(
            {
                "coh_lo": float(lo),
                "coh_hi": float(hi),
                "count": cnt,
                "coh_obs_mean": float(np.mean(obs_g[m])),
                "coh_cross_unbiased": g_cross,
                "looks_a_median": float(np.median(la[m])),
                "looks_b_median": float(np.median(lb[m])),
                "var_raw_rad2": var_raw,
                "var_mad_rad2": var_mad,
                "var_circ_rad2": var_circ,
                "std_mad_rad": float(np.sqrt(var_mad)),
                "nominal_goodman_sum_var_rad2": float(
                    goodman_phase_variance(g_cross, float(np.median(la[m])))
                    + goodman_phase_variance(g_cross, float(np.median(lb[m])))
                ),
            }
        )

    if len(bin_rows) < 2:
        return {
            "schema": R5_CALIBRATION_SCHEMA,
            "status": "insufficient_bins",
            "valid_edges": int(len(ca)),
            "kappa_enl_ratio": 1.0,
            "floor_var_rad2": 0.0,
            "bins": bin_rows,
        }

    fit_rows = [
        r for r in bin_rows
        if r["coh_cross_unbiased"] >= float(min_fit_coh) and r["var_mad_rad2"] <= float(max_fit_var_rad2)
    ]
    fit_regime = "unwrapped_high_coh"
    if len(fit_rows) < 2:
        fit_rows = bin_rows
        fit_regime = "all_bins_fallback"
    fit_keys = {(r["coh_lo"], r["coh_hi"]) for r in fit_rows}
    for r in bin_rows:
        r["used_in_fit"] = (r["coh_lo"], r["coh_hi"]) in fit_keys

    gs = np.array([r["coh_cross_unbiased"] for r in fit_rows], dtype=float)
    las = np.array([r["looks_a_median"] for r in fit_rows], dtype=float)
    lbs = np.array([r["looks_b_median"] for r in fit_rows], dtype=float)
    y_obs = np.array([r["var_mad_rad2"] for r in fit_rows], dtype=float)
    weights = np.array([r["count"] for r in fit_rows], dtype=float)
    weights /= np.sum(weights)

    def _loss(params: np.ndarray) -> float:
        kappa, floor_v = float(params[0]), float(params[1])
        pred = np.array(
            [
                goodman_phase_variance(float(g), max(1.0, kappa * float(l1)))
                + goodman_phase_variance(float(g), max(1.0, kappa * float(l2)))
                + floor_v
                for g, l1, l2 in zip(gs, las, lbs)
            ],
            dtype=float,
        )
        r = np.log(np.maximum(pred, 1e-8)) - np.log(np.maximum(y_obs, 1e-8))
        return float(np.sum(weights * r * r))

    best_x = np.array([1.0, 0.0])
    best_f = float("inf")
    for k0 in (0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00):
        for fv0 in (0.0, 0.002, 0.01):
            val = _loss(np.array([k0, fv0]))
            if val < best_f:
                best_f = val
                best_x = np.array([k0, fv0])

    res = minimize(
        _loss,
        best_x,
        method="L-BFGS-B",
        bounds=[(0.02, 1.0), (0.0, 0.5)],
        options={"ftol": 1e-12, "maxiter": 200},
    )
    kappa_hat = float(res.x[0])
    floor_hat = float(res.x[1])
    for r in bin_rows:
        pred = (
            goodman_phase_variance(r["coh_cross_unbiased"], max(1.0, kappa_hat * r["looks_a_median"]))
            + goodman_phase_variance(r["coh_cross_unbiased"], max(1.0, kappa_hat * r["looks_b_median"]))
            + floor_hat
        )
        r["model_var_rad2"] = float(pred)
        r["model_std_rad"] = float(np.sqrt(pred))
        r["ratio_obs_to_nominal"] = float(r["var_mad_rad2"] / max(r["nominal_goodman_sum_var_rad2"], 1e-12))

    return {
        "schema": R5_CALIBRATION_SCHEMA,
        "status": "calibrated_ab_upper_bound",
        "valid_edges": int(len(ca)),
        "kappa_enl_ratio": kappa_hat,
        "floor_var_rad2": floor_hat,
        "floor_std_rad": float(np.sqrt(floor_hat)),
        "log_var_weighted_rms": float(np.sqrt(res.fun)),
        "fit_regime": fit_regime,
        "fit_bins": len(fit_rows),
        "bins": bin_rows,
        "limitations": [
            "Interleaved A/B supports share adjacent pixels; spatial correlation makes kappa_enl_ratio an upper bound on independent ENL ratio.",
            "A/B split differences cancel common atmospheric, deformation, orbit and homogeneous fading-bias signals; inspect triplet closure separately.",
        ],
    }


def calibrated_edge_covariance(
    coherence: np.ndarray,
    nominal_looks: np.ndarray | float,
    calibration: dict[str, Any],
    *,
    method: str = "goodman",
) -> np.ndarray:
    """Return calibrated diagonal edge phase variance vector (rad^2)."""
    g = np.clip(np.asarray(coherence, dtype=float), 0.0, 1.0 - 1e-9)
    L_nom = np.maximum(np.asarray(nominal_looks, dtype=float), 1.0)
    kappa = float(np.clip(calibration.get("kappa_enl_ratio", 1.0), 0.02, 1.0))
    floor_v = float(max(calibration.get("floor_var_rad2", 0.0), 0.0))
    L_eff = np.maximum(1.0, kappa * L_nom)
    if method == "goodman":
        var = goodman_phase_variance_vec(g, L_eff)
    elif method == "crlb":
        var = np.minimum(crlb_phase_variance(g, L_eff), MAX_UNIFORM_PHASE_VAR)
    else:
        raise ValueError(f"unknown variance method: {method}")
    return np.clip(var + floor_v, 1e-8, MAX_UNIFORM_PHASE_VAR + floor_v)


def calibrated_epoch_covariance_from_fisher(
    coherence_matrix: np.ndarray,
    enl_effective: float,
    *,
    shrink: float = 0.1,
    floor: float = 1e-3,
    floor_var_rad2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build epoch covariance (T, T) on fixed epoch-0 gauge from ENL-scaled Fisher info."""
    C = np.asarray(coherence_matrix, dtype=np.complex128)
    n = len(C)
    require(C.shape == (n, n) and np.allclose(np.diag(C), 1.0, atol=1e-6), "invalid coherence matrix")
    require(enl_effective >= 1.0, "enl_effective must be >= 1")
    G = np.abs(C)
    eig_min = float(np.linalg.eigvalsh(G)[0])
    rho = max(float(shrink), (floor - eig_min) / (1.0 - eig_min) if eig_min < floor else 0.0)
    Gr = (1.0 - rho) * G + rho * np.eye(n)
    Gi = np.linalg.solve(Gr, np.eye(n))
    F = 2.0 * (Gi * Gr - np.eye(n))
    F = 0.5 * (F + F.T)
    F_sub = float(enl_effective) * F[1:, 1:]
    evals, evecs = np.linalg.eigh(F_sub)
    tol = 1e-8 * max(float(np.max(np.abs(evals))), 1.0)
    inv_evals = np.where(evals > tol, 1.0 / np.maximum(evals, tol), 1.0 / tol)
    Q_sub = (evecs * inv_evals) @ evecs.T
    Q_sub = 0.5 * (Q_sub + Q_sub.T)
    if floor_var_rad2 > 0.0:
        Q_sub = Q_sub + float(floor_var_rad2) * np.eye(n - 1)
    Q_epoch = np.zeros((n, n), dtype=float)
    Q_epoch[1:, 1:] = Q_sub
    return Q_epoch, evals


def verify_linked_covariance(axis: Axis, Q_epoch: np.ndarray) -> dict[str, Any]:
    """Validate PSD rank compatibility of Q_epoch with model.whiten_psd."""
    Q_edge = axis.D @ Q_epoch @ axis.D.T
    Q_edge = 0.5 * (Q_edge + Q_edge.T)
    W, N = whiten_psd(Q_edge)
    return {"edge_shape": list(Q_edge.shape), "positive_rank": int(W.shape[0]), "nullity": int(N.shape[0])}


# ------------------------------------------------------------------
# 5. Full zero-raster-read R5 diagnostic runner on observations.h5
# ------------------------------------------------------------------
def _find_triplets(pairs: np.ndarray) -> np.ndarray:
    lookup = {(int(u), int(v)): i for i, (u, v) in enumerate(pairs)}
    tri = []
    for (i, j), u in lookup.items():
        for (j2, k), v in lookup.items():
            if j2 == j and (i, k) in lookup:
                tri.append((u, v, lookup[(i, k)]))
    return np.array(tri, dtype=np.int64) if tri else np.empty((0, 3), dtype=np.int64)


def run_r5_diagnostics(
    archive_path: str | Path,
    out_dir: str | Path,
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    coh_bins: tuple[float, ...] = DEFAULT_COH_BINS,
    min_bin_samples: int = 30,
) -> dict[str, Any]:
    """Execute complete R5 archive diagnostic & A/B covariance calibration (0 RSLC reads)."""
    archive = Path(archive_path).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    thr = sorted({float(t) for t in thresholds if 0.0 <= float(t) <= 1.0})
    require(len(thr) > 0, "at least one threshold in [0, 1] required")

    with h5py.File(archive, "r") as h:
        require(h.attrs.get("schema") == ARCHIVE_SCHEMA, f"unexpected schema: {h.attrs.get('schema')!r}")
        ax = read_axis(h)
        T, E = ax.T, ax.E
        lags = ax.pairs[:, 1] - ax.pairs[:, 0]
        tr = ax.train
        n_tr = int(tr.sum())
        tr_pairs = ax.pairs[tr]
        triplets = _find_triplets(ax.pairs)

        cat = h["catalog"]
        lg = h["legacy_arcs"]
        occ = lg["catalog_occurrence_index"][:]
        edges = lg["edges"][:].astype(int)
        n_nodes = len(occ)
        site = lg["site"][:] if "site" in lg else np.zeros(n_nodes, int)
        kind = cat["kind"][:][occ]
        src = cat["source_id"][:][occ]
        ix = cat["source_index"][:][occ]
        group_paths = {
            tuple(k): v.decode()
            for k, v in zip(cat["source_group_ids"][:], cat["source_group_paths"][:])
        }

        strong_counts = {t: np.zeros(n_nodes, dtype=np.int32) for t in thr}
        bottleneck = np.full(n_nodes, -1.0, dtype=float)
        edge_coh_sum_ps = np.zeros(E, dtype=float)
        edge_coh_cnt_ps = np.zeros(E, dtype=np.int64)
        edge_coh_sum_ds = np.zeros(E, dtype=float)
        edge_coh_cnt_ds = np.zeros(E, dtype=np.int64)
        edge_strong_ds = {t: np.zeros(E, dtype=np.int64) for t in thr}
        edge_strong_ps = {t: np.zeros(E, dtype=np.int64) for t in thr}

        cal_ca_tr: list[np.ndarray] = []
        cal_cb_tr: list[np.ndarray] = []
        cal_la_tr: list[np.ndarray] = []
        cal_lb_tr: list[np.ndarray] = []
        cal_ca_ho: list[np.ndarray] = []
        cal_cb_ho: list[np.ndarray] = []
        cal_la_ho: list[np.ndarray] = []
        cal_lb_ho: list[np.ndarray] = []

        clo_edges = np.array(coh_bins, dtype=float)
        n_cbin = len(clo_edges) - 1
        clo_vals_ds: list[list[np.ndarray]] = [[] for _ in range(n_cbin)]
        clo_vals_ps: list[list[np.ndarray]] = [[] for _ in range(n_cbin)]

        looks_all: list[np.ndarray] = []
        emi_scores_all: list[np.ndarray] = []
        ds_blocks = ps_blocks = valid_epoch_ds = total_ds_supports = 0

        for key in sorted(group_paths):
            j = np.flatnonzero((src == key[0]) & (kind == key[1]))
            if not len(j):
                continue
            gp = group_paths[key]
            a_idx = ix[j]
            if key[1] == 0:
                ps_blocks += 1
                z = h[gp]["direct_complex"][:][a_idx].astype(np.complex128)
                coh = np.where(np.isfinite(z), np.abs(z), 0.0)
                coh_tr = coh[:, tr]
                for t in thr:
                    strong_counts[t][j] = (coh_tr >= t).sum(axis=1)
                    edge_strong_ps[t] += (coh >= t).sum(axis=0)
                edge_coh_sum_ps += np.sum(coh, axis=0)
                edge_coh_cnt_ps += np.sum(np.isfinite(z) & (np.abs(z) > 0), axis=0)
                bottleneck[j] = temporal_bottleneck(tr_pairs, coh_tr.T, T)
                if len(triplets):
                    u, v, w = triplets.T
                    c_tri = z[:, u] * z[:, v] * np.conj(z[:, w])
                    m_tri = np.isfinite(c_tri) & (np.abs(z[:, u]) > 0) & (np.abs(z[:, v]) > 0) & (np.abs(z[:, w]) > 0)
                    g_min = np.minimum.reduce([np.abs(z[:, u]), np.abs(z[:, v]), np.abs(z[:, w])])
                    ang = np.angle(c_tri)
                    for bi in range(n_cbin):
                        lo, hi = clo_edges[bi], clo_edges[bi + 1]
                        bm = m_tri & (g_min >= lo) & (g_min < hi if hi < 1.0 else g_min <= hi)
                        if bm.any():
                            clo_vals_ps[bi].append(ang[bm])
            else:
                ds_blocks += 1
                ga = h[gp + "/a"]
                gb = h[gp + "/b"]
                za = ga["direct_complex"][:][a_idx].astype(np.complex128)
                zb = gb["direct_complex"][:][a_idx].astype(np.complex128)
                ca_abs = np.where(np.isfinite(za), np.abs(za), 0.0)
                cb_abs = np.where(np.isfinite(zb), np.abs(zb), 0.0)
                cmin = np.minimum(ca_abs, cb_abs)
                cmin_tr = cmin[:, tr]
                for t in thr:
                    strong_counts[t][j] = (cmin_tr >= t).sum(axis=1)
                    edge_strong_ds[t] += (cmin >= t).sum(axis=0)
                ok_ab = np.isfinite(za) & np.isfinite(zb) & (ca_abs > 0) & (cb_abs > 0)
                edge_coh_sum_ds += np.sum(np.where(ok_ab, cmin, 0.0), axis=0)
                edge_coh_cnt_ds += np.sum(ok_ab, axis=0)
                bottleneck[j] = temporal_bottleneck(tr_pairs, cmin_tr.T, T)

                la = ga["quality/looks_count"][:][a_idx].astype(float) if "quality/looks_count" in ga else np.full(len(j), np.nan)
                lb = gb["quality/looks_count"][:][a_idx].astype(float) if "quality/looks_count" in gb else np.full(len(j), np.nan)
                for g_sub in (ga, gb):
                    if "epoch_valid" in g_sub:
                        ev = g_sub["epoch_valid"][:][a_idx].astype(bool)
                        valid_epoch_ds += int(ev.sum())
                        total_ds_supports += int(len(ev))
                    if "quality/looks_count" in g_sub:
                        looks_all.append(g_sub["quality/looks_count"][:][a_idx].astype(float))
                    if "quality/emi_score" in g_sub:
                        emi_scores_all.append(g_sub["quality/emi_score"][:][a_idx].astype(float))

                if np.any(np.isfinite(la)) and np.any(np.isfinite(lb)):
                    la_mat = np.broadcast_to(la[:, None], za.shape)
                    lb_mat = np.broadcast_to(lb[:, None], zb.shape)
                    obs_g_blk = 0.5 * (ca_abs + cb_abs)
                    m_tr_ok = ok_ab[:, tr] & (obs_g_blk[:, tr] >= float(coh_bins[0]))
                    m_ho_ok = ok_ab[:, ~tr] & (obs_g_blk[:, ~tr] >= float(coh_bins[0]))
                    if m_tr_ok.any():
                        cal_ca_tr.append(za[:, tr][m_tr_ok].astype(np.complex64))
                        cal_cb_tr.append(zb[:, tr][m_tr_ok].astype(np.complex64))
                        cal_la_tr.append(la_mat[:, tr][m_tr_ok].astype(np.float32))
                        cal_lb_tr.append(lb_mat[:, tr][m_tr_ok].astype(np.float32))
                    if m_ho_ok.any():
                        cal_ca_ho.append(za[:, ~tr][m_ho_ok].astype(np.complex64))
                        cal_cb_ho.append(zb[:, ~tr][m_ho_ok].astype(np.complex64))
                        cal_la_ho.append(la_mat[:, ~tr][m_ho_ok].astype(np.float32))
                        cal_lb_ho.append(lb_mat[:, ~tr][m_ho_ok].astype(np.float32))

                if len(triplets):
                    u, v, w = triplets.T
                    c_tri = za[:, u] * za[:, v] * np.conj(za[:, w])
                    m_tri = np.isfinite(c_tri) & (ca_abs[:, u] > 0) & (ca_abs[:, v] > 0) & (ca_abs[:, w] > 0)
                    g_min = np.minimum.reduce([ca_abs[:, u], ca_abs[:, v], ca_abs[:, w]])
                    ang = np.angle(c_tri)
                    for bi in range(n_cbin):
                        lo, hi = clo_edges[bi], clo_edges[bi + 1]
                        bm = m_tri & (g_min >= lo) & (g_min < hi if hi < 1.0 else g_min <= hi)
                        if bm.any():
                            clo_vals_ds[bi].append(ang[bm])

        if cal_ca_tr:
            cal_train = calibrate_from_ab_differences(
                np.concatenate(cal_ca_tr),
                np.concatenate(cal_cb_tr),
                np.concatenate(cal_la_tr),
                np.concatenate(cal_lb_tr),
                bins=coh_bins,
                min_bin_samples=min_bin_samples,
            )
            cal_holdout = (
                calibrate_from_ab_differences(
                    np.concatenate(cal_ca_ho),
                    np.concatenate(cal_cb_ho),
                    np.concatenate(cal_la_ho),
                    np.concatenate(cal_lb_ho),
                    bins=coh_bins,
                    min_bin_samples=min_bin_samples,
                )
                if cal_ca_ho
                else {"schema": R5_CALIBRATION_SCHEMA, "status": "insufficient_samples", "kappa_enl_ratio": 1.0, "floor_var_rad2": 0.0, "bins": []}
            )
        else:
            cal_train = {"schema": R5_CALIBRATION_SCHEMA, "status": "no_ds_split_looks", "kappa_enl_ratio": 1.0, "floor_var_rad2": 0.0, "bins": []}
            cal_holdout = {"schema": R5_CALIBRATION_SCHEMA, "status": "no_ds_split_looks", "kappa_enl_ratio": 1.0, "floor_var_rad2": 0.0, "bins": []}

        has_sites = bool(np.any(site == 1) and np.any(site == 2))
        if len(edges):
            u_e, v_e = edges.T
            base_adj = coo_matrix(
                (np.ones(2 * len(edges), dtype=np.int8), (np.r_[u_e, v_e], np.r_[v_e, u_e])),
                shape=(n_nodes, n_nodes),
            ).tocsr()
            n_comp_base, lab_base = connected_components(base_adj, directed=False, return_labels=True)
            largest_base = int(np.bincount(lab_base).max())
            cross_base = int(len(np.intersect1d(lab_base[site == 1], lab_base[site == 2]))) if has_sites else 0
        else:
            n_comp_base, largest_base, cross_base = n_nodes, (1 if n_nodes else 0), 0

        min_req = T - 1 + min(20, max(0, n_tr - (T - 1)))
        ps_mask = kind == 0
        ds_mask = kind == 1
        sensitivity = []
        sens_rows = []
        for t in thr:
            cnt = strong_counts[t]
            keep_node = (cnt >= min_req) & (bottleneck >= t)
            if len(edges) and int(keep_node.sum()) > 1:
                ok_e = keep_node[edges[:, 0]] & keep_node[edges[:, 1]]
                ee = edges[ok_e]
                if len(ee):
                    adj_t = coo_matrix(
                        (np.ones(2 * len(ee), dtype=np.int8), (np.r_[ee[:, 0], ee[:, 1]], np.r_[ee[:, 1], ee[:, 0]])),
                        shape=(n_nodes, n_nodes),
                    ).tocsr()
                    _, lb_t = connected_components(adj_t, directed=False, return_labels=True)
                    cs_t = int(len(np.intersect1d(lb_t[site == 1], lb_t[site == 2]))) if has_sites else 0
                    largest_t = int(np.bincount(lb_t[keep_node]).max())
                else:
                    cs_t, largest_t = 0, 1
                ok_e_cnt = int(ok_e.sum())
            else:
                ok_e_cnt, cs_t, largest_t = 0, 0, 0
            rec = {
                "threshold": t,
                "min_strong_train_edges_ref": int(min_req),
                "ps_pass": int(np.sum(ps_mask & (cnt >= min_req))),
                "ds_pass": int(np.sum(ds_mask & (cnt >= min_req))),
                "total_pass": int(np.sum(cnt >= min_req)),
                "ps_bottleneck_connected": int(np.sum(ps_mask & (bottleneck >= t))),
                "ds_bottleneck_connected": int(np.sum(ds_mask & (bottleneck >= t))),
                "joint_pass_nodes": int(keep_node.sum()),
                "surviving_candidate_arcs": ok_e_cnt,
                "largest_component": largest_t,
                "cross_site_candidate_components": cs_t,
            }
            sensitivity.append(rec)
            sens_rows.append([rec[k] for k in rec.keys()])

        epoch_rows = []
        edge_mean_ds = np.divide(edge_coh_sum_ds, edge_coh_cnt_ds, out=np.full(E, np.nan), where=edge_coh_cnt_ds > 0)
        edge_mean_ps = np.divide(edge_coh_sum_ps, edge_coh_cnt_ps, out=np.full(E, np.nan), where=edge_coh_cnt_ps > 0)
        for ti in range(T):
            inc = (ax.pairs[:, 0] == ti) | (ax.pairs[:, 1] == ti)
            inc_adj = inc & (lags == 1)
            epoch_rows.append(
                [
                    str(ax.dates[ti]),
                    int(inc.sum()),
                    float(np.nanmean(edge_mean_ps[inc])) if np.any(np.isfinite(edge_mean_ps[inc])) else float("nan"),
                    float(np.nanmean(edge_mean_ds[inc])) if np.any(np.isfinite(edge_mean_ds[inc])) else float("nan"),
                    float(np.nanmean(edge_mean_ds[inc_adj])) if np.any(np.isfinite(edge_mean_ds[inc_adj])) else float("nan"),
                    float(np.nanmedian(edge_mean_ds[inc])) if np.any(np.isfinite(edge_mean_ds[inc])) else float("nan"),
                ]
            )

        lag_summary = {}
        for lg_k in sorted(set(int(x) for x in lags)):
            lm = lags == lg_k
            lag_summary[str(lg_k)] = {
                "total": int(lm.sum()),
                "train": int(np.sum(lm & tr)),
                "holdout": int(np.sum(lm & (~tr))),
                "ps_mean_coherence": float(np.nanmean(edge_mean_ps[lm])) if np.any(np.isfinite(edge_mean_ps[lm])) else None,
                "ds_mean_coherence": float(np.nanmean(edge_mean_ds[lm])) if np.any(np.isfinite(edge_mean_ds[lm])) else None,
            }

        closure_rows = []
        closure_summary = []
        for bi in range(n_cbin):
            lo, hi = float(clo_edges[bi]), float(clo_edges[bi + 1])
            ds_arr = np.concatenate(clo_vals_ds[bi]) if clo_vals_ds[bi] else np.empty(0, float)
            ps_arr = np.concatenate(clo_vals_ps[bi]) if clo_vals_ps[bi] else np.empty(0, float)
            rec = {
                "coh_lo": lo,
                "coh_hi": hi,
                "ds_count": int(ds_arr.size),
                "ds_rms_rad": float(np.sqrt(np.mean(ds_arr ** 2))) if ds_arr.size else None,
                "ds_mad_std_rad": float(1.4826 * np.median(np.abs(ds_arr))) if ds_arr.size else None,
                "ps_count": int(ps_arr.size),
                "ps_rms_rad": float(np.sqrt(np.mean(ps_arr ** 2))) if ps_arr.size else None,
                "ps_mad_std_rad": float(1.4826 * np.median(np.abs(ps_arr))) if ps_arr.size else None,
            }
            closure_summary.append(rec)
            closure_rows.append(list(rec.values()))

    _write_csv(out / "s2_coherence_sensitivity.csv", list(sensitivity[0].keys()), sens_rows)
    _write_csv(
        out / "s2_epoch_coherence.csv",
        ["date", "incident_edges", "ps_mean_coh", "ds_mean_coh", "ds_lag1_mean_coh", "ds_median_coh"],
        epoch_rows,
    )
    var_rows = [
        [
            r["coh_lo"], r["coh_hi"], r["count"], r["coh_obs_mean"], r["coh_cross_unbiased"],
            r["looks_a_median"], r["looks_b_median"], r["var_raw_rad2"], r["var_mad_rad2"],
            r["var_circ_rad2"], r["nominal_goodman_sum_var_rad2"], r.get("model_var_rad2", ""),
        ]
        for r in cal_train.get("bins", [])
    ]
    _write_csv(
        out / "s2_empirical_variance.csv",
        [
            "coh_lo", "coh_hi", "count", "coh_obs_mean", "coh_cross_unbiased",
            "looks_a_median", "looks_b_median", "var_raw_rad2", "var_mad_rad2",
            "var_circ_rad2", "nominal_goodman_sum_var_rad2", "model_var_rad2",
        ],
        var_rows,
    )
    _write_csv(
        out / "s2_closure_by_bin.csv",
        ["coh_lo", "coh_hi", "ds_count", "ds_rms_rad", "ds_mad_std_rad", "ps_count", "ps_rms_rad", "ps_mad_std_rad"],
        closure_rows,
    )

    calibration_payload = {
        "schema": R5_CALIBRATION_SCHEMA,
        "archive": str(archive),
        "sar_raster_reads": 0,
        "train_fit": cal_train,
        "holdout_check": cal_holdout,
    }
    _atomic_json(out / "s2_calibration.json", calibration_payload)

    looks_cat = np.concatenate(looks_all) if looks_all else np.empty(0, float)
    emi_cat = np.concatenate(emi_scores_all) if emi_scores_all else np.empty(0, float)
    report = {
        "schema": R5_DIAGNOSTIC_SCHEMA,
        "archive": str(archive),
        "sar_raster_reads": 0,
        "covariance_status": str(cal_train.get("status", "not_calibrated")),
        "axis": {
            "dates": int(T),
            "temporal_edges": int(E),
            "train_edges": n_tr,
            "holdout_edges": int((~tr).sum()),
            "train_components": int(ax.components(tr)),
            "train_lag_max": int(np.max(tr_pairs[:, 1] - tr_pairs[:, 0])),
            "triplets": int(len(triplets)),
            "lags": lag_summary,
        },
        "graph": {
            "nodes": int(n_nodes),
            "ps_nodes": int(ps_mask.sum()),
            "ds_nodes": int(ds_mask.sum()),
            "candidate_arcs": int(len(edges)),
            "connected_components": int(n_comp_base),
            "largest_component": largest_base,
            "cross_site_candidate_components": cross_base,
        },
        "ds_support": {
            "ps_blocks": ps_blocks,
            "ds_blocks": ds_blocks,
            "valid_linked_supports": valid_epoch_ds,
            "total_ds_supports": total_ds_supports,
            "looks_count": stats(looks_cat),
            "emi_score": stats(emi_cat),
            "calibrated_kappa_enl_ratio_upper_bound": float(cal_train.get("kappa_enl_ratio", 1.0)),
            "calibrated_floor_std_rad": float(np.sqrt(cal_train.get("floor_var_rad2", 0.0))),
        },
        "temporal_bottleneck_ps": stats(bottleneck[ps_mask]),
        "temporal_bottleneck_ds": stats(bottleneck[ds_mask]),
        "coherence_sensitivity": sensitivity,
        "closure_by_coherence_bin": closure_summary,
        "artifacts": {
            "diagnostics_json": str(out / "s2_stochastic_diagnostics.json"),
            "calibration_json": str(out / "s2_calibration.json"),
            "sensitivity_csv": str(out / "s2_coherence_sensitivity.csv"),
            "epoch_coherence_csv": str(out / "s2_epoch_coherence.csv"),
            "empirical_variance_csv": str(out / "s2_empirical_variance.csv"),
            "closure_by_bin_csv": str(out / "s2_closure_by_bin.csv"),
        },
        "r5_notes": [
            "Zero SAR raster reads performed.",
            "Frozen integer solvers remain untouched.",
            "A/B variance calibration provides an upper bound on independent ENL ratio due to residual spatial adjacency; triplet closure captures non-closure / fading bias separately.",
        ],
    }
    _atomic_json(out / "s2_stochastic_diagnostics.json", report)
    emit(
        "R5_DIAGNOSTICS_DONE",
        output=str(out / "s2_stochastic_diagnostics.json"),
        nodes=n_nodes,
        arcs=int(len(edges)),
        kappa_enl_ratio=float(cal_train.get("kappa_enl_ratio", 1.0)),
        floor_std_rad=float(np.sqrt(cal_train.get("floor_var_rad2", 0.0))),
    )
    return report


def selftest() -> list[str]:
    """Deterministic unit checks for R5 stochastic modeling & multiscale graph."""
    # 1. Goodman PDF variance matches CRLB asymptotically & stays bounded
    v_low = goodman_phase_variance(0.0, 10.0)
    assert abs(v_low - MAX_UNIFORM_PHASE_VAR) < 1e-6
    v_hi = goodman_phase_variance(0.95, 200.0)
    c_hi = float(crlb_phase_variance(0.95, 200.0))
    assert 0.99 <= v_hi / c_hi <= 1.03

    # 2. ENL estimator distinguishes independent vs duplicated/correlated looks
    rng = np.random.default_rng(2026)
    z_ind = (rng.normal(size=(40, 24)) + 1j * rng.normal(size=(40, 24))) / np.sqrt(2.0)
    e_ind = estimate_enl_from_samples(z_ind)
    assert e_ind["enl_ratio"] > 0.7
    z_dup = np.repeat(z_ind[:10], 4, axis=0)
    e_dup = estimate_enl_from_samples(z_dup)
    assert e_dup["enl_ratio"] < 0.35

    # 3. Seasonal-aware joint GLRT SHP rejects opposite-phenology pixels
    dates = np.array([f"2019{m:02d}15" for m in range(1, 13)] + [f"2020{m:02d}15" for m in range(1, 13)])
    T, H, W = len(dates), 11, 11
    months = np.array([int(s[4:6]) for s in dates])
    is_summer = np.isin(months, (6, 7, 8))
    rng_s = np.random.default_rng(9)
    stack = np.empty((T, H, W), dtype=np.complex128)
    for y in range(H):
        for x in range(W):
            amp = np.where(is_summer, 3.0, 1.0) if x <= 5 else np.where(is_summer, 1.0, 3.0)
            stack[:, y, x] = amp * np.exp(1j * rng_s.uniform(-np.pi, np.pi, T))
    shp = adaptive_shp_support(
        stack, np.array([[5, 5]]), dates, half=(4, 4), seasonal_aware=True, seasonal_mode="joint", min_looks=8
    )
    sel_cols = shp["look_indices"][0][shp["mask"][0]] % W
    assert shp["looks"][0] >= 8 and np.all(sel_cols <= 5), "seasonal joint GLRT SHP leaked across boundary"

    # 4. Equal-mean opposite-season pixel (exact 3-month shift) also rejected by joint GLRT
    amp_a = np.where(np.isin(months, (6, 7, 8, 9, 10, 11)), 3.0, 1.0)
    amp_b = np.where(np.isin(months, (12, 1, 2, 3, 4, 5)), 3.0, 1.0)
    assert abs(np.mean(amp_a ** 2) - np.mean(amp_b ** 2)) < 1e-12
    stack2 = np.empty((T, 9, 9), dtype=np.complex128)
    for y in range(9):
        for x in range(9):
            amp = amp_a if x <= 4 else amp_b
            stack2[:, y, x] = amp * np.exp(1j * rng_s.uniform(-np.pi, np.pi, T))
    shp2 = adaptive_shp_support(
        stack2, np.array([[4, 4]]), dates, half=(3, 3), seasonal_aware=True, seasonal_mode="joint", min_looks=8
    )
    assert np.all((shp2["look_indices"][0][shp2["mask"][0]] % 9) <= 4), "equal-mean opposite-season leak"

    # 5. Multiscale temporal pairs guarantee connected Axis with annual bridges
    d36 = np.array([str(np.datetime64("2018-01-01") + np.timedelta64(12 * i, "D")).replace("-", "") for i in range(40)])
    mp = build_multiscale_temporal_pairs(d36, short_lags=(1, 2, 3), target_days=(180.0, 365.0), tol_days=15.0)
    assert mp["summary"]["bridge_edges"] > 0 and mp["summary"]["train_components"] == 1

    # 6. Calibrated epoch covariance passes model.whiten_psd
    t_ax = np.arange(8)
    C = (0.8 ** np.abs(t_ax[:, None] - t_ax[None, :])).astype(np.complex128)
    Q_ep, _ = calibrated_epoch_covariance_from_fisher(C, enl_effective=15.0, floor_var_rad2=0.002)
    p_small = np.array([(i, j) for i in range(8) for j in range(i + 1, min(8, i + 4))])
    ax_small = Axis(d36[:8], p_small, (p_small[:, 1] - p_small[:, 0]) != 2, 0.055)
    ver = verify_linked_covariance(ax_small, Q_ep)
    assert ver["positive_rank"] == 7

    checks = [
        "goodman_phase_variance asymptotic CRLB convergence",
        "ENL correlation separation (independent vs duplicated looks)",
        "seasonal joint GLRT SHP rejects opposite-phenology & equal-mean pixels",
        "multiscale temporal network Axis connectivity & bridges",
        "ENL-scaled Fisher covariance PSD compatibility with model.whiten_psd",
    ]
    emit("R5_STOCHASTIC_SELFTEST", passed=True, checks=checks)
    return checks
