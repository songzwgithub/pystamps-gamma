from __future__ import annotations
import math
import numpy as np
from pystamps.core.errors import PortedStageError

def _weighted_affine_fit(time_diff: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time_diff, dtype=np.float64).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    y_2d = np.asarray(y, dtype=np.float64)
    if y_2d.ndim != 2:
        raise PortedStageError("weighted_affine_fit expects a 2-D target matrix")
    if y_2d.shape[1] != t.size or w.size != t.size:
        raise PortedStageError("weighted_affine_fit dimensions must match time axis")

    s0 = float(np.sum(w))
    s1 = float(np.sum(w * t))
    s2 = float(np.sum(w * t * t))
    det = s0 * s2 - s1 * s1
    if det == 0.0:
        base = np.sum(y_2d * w[None, :], axis=1)
        intercept = np.divide(base, s0, out=np.zeros_like(base), where=s0 != 0)
        slope = np.zeros_like(intercept)
        return intercept, slope

    wy0 = np.sum(y_2d * w[None, :], axis=1)
    wy1 = np.sum(y_2d * (w * t)[None, :], axis=1)
    intercept = (wy0 * s2 - wy1 * s1) / det
    slope = (wy1 * s0 - wy0 * s1) / det
    return intercept, slope


def _prefer_positive_pi_branch(
    values: np.ndarray,
    time_diff: np.ndarray | None = None,
    *,
    atol: float = 2e-7,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = arr.copy()
    mask = np.isclose(out, -np.pi, atol=atol, rtol=0.0)
    if time_diff is not None:
        td = np.asarray(time_diff, dtype=np.float64).reshape(-1)
        if td.size != out.shape[-1]:
            raise PortedStageError("positive-pi branch stabilization requires time_diff aligned to wrapped axis")
        mask = mask & (td[None, :] > 0)
    out[mask] = np.pi
    return out


def _single_master_close_master_ix(day: np.ndarray) -> np.ndarray:
    day_arr = np.asarray(day, dtype=np.float64).reshape(-1)
    if day_arr.size == 0:
        return np.zeros((0,), dtype=np.int64)
    day_pos_ix = np.flatnonzero(day_arr > 0)
    if day_pos_ix.size == 0:
        return np.asarray([day_arr.size - 1], dtype=np.int64)
    insert_ix = int(day_pos_ix[np.argmin(day_arr[day_pos_ix])])
    if insert_ix > 0:
        return np.asarray([insert_ix - 1, insert_ix], dtype=np.int64)
    return np.asarray([insert_ix], dtype=np.int64)


def _single_master_insert_master_ix(day: np.ndarray) -> int:
    close_master_ix = _single_master_close_master_ix(day)
    if close_master_ix.size == 0:
        return 0
    return int(close_master_ix[-1])


def _estimate_la_error_single_master(
    dph_space: np.ndarray,
    *,
    day: np.ndarray,
    bperp: np.ndarray,
    n_trial_wraps: float,
    chunk_edges: int = 32768,
) -> np.ndarray:
    n_edge = dph_space.shape[0]
    if n_edge == 0:
        return np.zeros((0,), dtype=np.float32)
    day_arr = np.asarray(day, dtype=np.float64).reshape(-1)
    bperp_arr = np.asarray(bperp, dtype=np.float64).reshape(-1)
    if dph_space.shape[1] != day_arr.size or dph_space.shape[1] != bperp_arr.size:
        raise PortedStageError("single-master LA estimation expects day/bperp aligned with uw_grid.ph columns")
    insert_ix = _single_master_insert_master_ix(day_arr)
    bperp_master = np.insert(bperp_arr, insert_ix, 0.0)
    bperp_diff = np.diff(bperp_master)
    bperp_range_orig = float(np.max(bperp_arr) - np.min(bperp_arr))
    bperp_range = float(np.max(bperp_diff) - np.min(bperp_diff))
    n_trial_wraps_sub = float(n_trial_wraps)
    if bperp_range_orig != 0.0:
        n_trial_wraps_sub *= bperp_range / bperp_range_orig
    ix = bperp_diff != 0
    bperp_diff = bperp_diff[ix]

    trial_mult = np.arange(-int(math.ceil(8.0 * n_trial_wraps_sub)), int(math.ceil(8.0 * n_trial_wraps_sub)) + 1)
    trial_phase = bperp_diff / max(bperp_range, 1e-12) * np.pi / 4.0
    trial_phase_mat = np.exp(-1j * np.outer(trial_phase, trial_mult)).astype(np.complex128)

    K = np.zeros((n_edge,), dtype=np.float32)
    coh = np.zeros((n_edge,), dtype=np.float32)
    for start in range(0, n_edge, max(1, int(chunk_edges))):
        stop = min(start + max(1, int(chunk_edges)), n_edge)
        dph_chunk = np.asarray(dph_space[start:stop, :], dtype=np.complex128)
        dph_temp = np.concatenate(
            (
                dph_chunk[:, :insert_ix],
                np.mean(np.abs(dph_chunk), axis=1, keepdims=True).astype(np.complex128),
                dph_chunk[:, insert_ix:],
            ),
            axis=1,
        )
        cpxphase = dph_temp[:, 1:] * np.conj(dph_temp[:, :-1])
        abs_cpxphase = np.abs(cpxphase)
        cpxphase = np.divide(cpxphase, abs_cpxphase, out=np.zeros_like(cpxphase), where=abs_cpxphase != 0)
        cpxphase = cpxphase[:, ix]
        denom = np.sum(np.abs(cpxphase), axis=1)
        phaser_sum = cpxphase @ trial_phase_mat
        coh_trial = np.divide(
            np.abs(phaser_sum),
            denom[:, None],
            out=np.zeros_like(phaser_sum.real, dtype=np.float32),
            where=denom[:, None] != 0,
        )
        for row in range(stop - start):
            row_trial = coh_trial[row]
            coh_max_ix = int(np.argmax(row_trial))
            coh_max = float(row_trial[coh_max_ix])
            peak_start_ix = 0
            falling_ix = np.flatnonzero(np.diff(row_trial[: coh_max_ix + 1]) < 0)
            if falling_ix.size > 0:
                peak_start_ix = int(falling_ix[-1] + 1)
            peak_end_ix = row_trial.size - 1
            rising_ix = np.flatnonzero(np.diff(row_trial[coh_max_ix:]) > 0)
            if rising_ix.size > 0:
                peak_end_ix = int(coh_max_ix + rising_ix[0])
            next_trial = row_trial.copy()
            next_trial[peak_start_ix : peak_end_ix + 1] = 0.0
            if coh_max - float(np.max(next_trial)) <= 0.1:
                continue
            K0 = (np.pi / 4.0 / max(bperp_range, 1e-12)) * trial_mult[coh_max_ix]
            cpx_row = cpxphase[row]
            resphase = cpx_row * np.exp(-1j * (K0 * bperp_diff))
            offset_phase = np.sum(resphase)
            resphase_angle = np.angle(resphase * np.conj(offset_phase))
            weight = np.abs(cpx_row)
            den = np.sum((weight * bperp_diff) ** 2)
            num = np.sum((weight * bperp_diff) * (weight * resphase_angle))
            mopt = num / den if den != 0 else 0.0
            kval = K0 + mopt
            phase_residual = cpx_row * np.exp(-1j * (kval * bperp_diff))
            mean_phase_residual = np.sum(phase_residual)
            coh_val = abs(mean_phase_residual) / np.sum(np.abs(phase_residual)) if np.any(phase_residual) else 0.0
            K[start + row] = np.float32(kval)
            coh[start + row] = np.float32(coh_val)
    K[coh < 0.31] = 0.0
    return K


def _smooth_3d_full_single_master(
    dph_space: np.ndarray,
    *,
    day: np.ndarray,
    time_win: float,
    chunk_edges: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    day_arr = np.asarray(day, dtype=np.float64).reshape(-1)
    if dph_space.shape[1] != day_arr.size:
        raise PortedStageError("single-master smoothing expects day aligned with uw_grid.ph columns")
    n_edge = dph_space.shape[0]
    n_ifg = day_arr.size
    dph_noise = np.zeros((n_edge, n_ifg), dtype=np.float32)
    dph_smooth_uw = np.zeros((n_edge, n_ifg), dtype=np.float32)
    time_win_f = max(float(time_win), 1e-6)
    close_master_ix = _single_master_close_master_ix(day_arr)
    chunk = max(1, int(chunk_edges))
    for start in range(0, n_edge, chunk):
        stop = min(start + chunk, n_edge)
        dph_space_chunk = np.asarray(dph_space[start:stop, :], dtype=np.complex128)
        dph_space_angle = np.angle(dph_space_chunk).astype(np.float64)
        dph_smooth = np.zeros((stop - start, n_ifg), dtype=np.complex128)
        for i1 in range(n_ifg):
            time_diff = day_arr[i1] - day_arr
            weight = np.exp(-(time_diff**2) / (2.0 * time_win_f**2))
            weight = weight / max(np.sum(weight), 1e-12)
            dph_mean = dph_space_chunk @ weight
            dph_mean_adj = (
                np.mod(dph_space_angle - np.angle(dph_mean)[:, None] + np.pi, 2.0 * np.pi) - np.pi
            ).astype(np.float64)
            dph_mean_adj = _prefer_positive_pi_branch(dph_mean_adj, time_diff)
            m0, _m1 = _weighted_affine_fit(time_diff, dph_mean_adj, weight)
            dph_smooth[:, i1] = dph_mean * np.exp(1j * m0)
        dph_noise_chunk = np.angle(dph_space_chunk * np.conj(dph_smooth)).astype(np.float32)
        dph_smooth_c64 = dph_smooth.astype(np.complex64, copy=False)
        dph_smooth_uw_chunk = np.cumsum(
            np.concatenate(
                (
                    np.angle(dph_smooth_c64[:, :1]).astype(np.float32),
                    np.angle(dph_smooth_c64[:, 1:] * np.conj(dph_smooth_c64[:, :-1])).astype(np.float32),
                ),
                axis=1,
            ),
            axis=1,
            dtype=np.float32,
        )
        dph_close_master = np.mean(dph_smooth_uw_chunk[:, close_master_ix], axis=1).astype(np.float32)
        dph_smooth_uw_chunk = dph_smooth_uw_chunk - (
            dph_close_master - np.angle(np.exp(1j * dph_close_master)).astype(np.float32)
        )[:, None]
        dph_noise[start:stop, :] = dph_noise_chunk
        dph_smooth_uw[start:stop, :] = dph_smooth_uw_chunk
    return dph_smooth_uw, dph_noise


def _compute_active_single_master_uw_space_time(
    uw_ph: np.ndarray,
    edgs: np.ndarray,
    *,
    day: np.ndarray,
    master_ix: int,
    bperp: np.ndarray,
    unwrap_ifg: np.ndarray,
    time_win: float,
    n_trial_wraps: float,
    chunk_edges: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    node_a = edgs[:, 1].astype(np.int64) - 1
    node_b = edgs[:, 2].astype(np.int64) - 1
    dph_space = (uw_ph[node_b, :] * np.conj(uw_ph[node_a, :])).astype(np.complex64)
    abs_dph_space = np.abs(dph_space)
    dph_space = np.divide(
        dph_space,
        abs_dph_space,
        out=np.zeros_like(dph_space),
        where=abs_dph_space != 0,
    )
    day_full = np.asarray(day, dtype=np.float64).reshape(-1)
    bperp_arr = np.asarray(bperp, dtype=np.float64).reshape(-1)
    unwrap_ifg_arr = np.asarray(unwrap_ifg, dtype=np.int64).reshape(-1)
    day_use = day_full[unwrap_ifg_arr - 1] - day_full[master_ix - 1]
    if dph_space.shape[1] != day_use.size or dph_space.shape[1] != bperp_arr.size:
        raise PortedStageError("active single-master unwrap expects uw_grid.ph columns to match unwrap_ifg/day/bperp")
    G = _build_single_master_G(day_full.size, master_ix, unwrap_ifg_arr)
    K = _estimate_la_error_single_master(
        dph_space,
        day=day_use,
        bperp=bperp_arr,
        n_trial_wraps=n_trial_wraps,
    )
    dph_space *= np.exp(-1j * (K[:, None] * bperp_arr[None, :])).astype(np.complex64)
    dph_smooth_uw, dph_noise = _smooth_3d_full_single_master(
        dph_space,
        day=day_use,
        time_win=time_win,
        chunk_edges=chunk_edges,
    )
    bad_noise = np.std(dph_noise, axis=1, ddof=1 if dph_noise.shape[1] > 1 else 0) > 1.2
    dph_noise[bad_noise, :] = np.nan
    dph_space_uw = dph_smooth_uw + dph_noise + (K[:, None] * bperp_arr[None, :]).astype(np.float32)
    return G, dph_space, dph_smooth_uw, dph_noise, dph_space_uw


def _build_single_master_ifg_geometry(
    n_ifg: int,
    master_ix: int,
) -> tuple[np.ndarray, np.ndarray]:
    unwrap_ifg = np.asarray([i for i in range(1, n_ifg + 1) if i != master_ix], dtype=np.int64)
    if unwrap_ifg.size == 0:
        raise PortedStageError("single-master unwrap requires at least one non-master interferogram")
    ifgday_ix = np.column_stack(
        (
            np.full(unwrap_ifg.size, master_ix, dtype=np.int64),
            unwrap_ifg,
        )
    )
    return unwrap_ifg, ifgday_ix


def _build_single_master_G(n_image: int, master_ix: int, unwrap_ifg: np.ndarray) -> np.ndarray:
    G = np.zeros((unwrap_ifg.size, n_image), dtype=np.float64)
    rows = np.arange(unwrap_ifg.size, dtype=np.int64)
    G[rows, master_ix - 1] = -1.0
    G[rows, unwrap_ifg - 1] = 1.0
    return G
