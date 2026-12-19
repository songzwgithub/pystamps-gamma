"""Tests for R5 stochastic modeling, empirical calibration, adaptive SHP & multiscale graph."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

from pystamps.measurement import MeasurementWorkflow
from pystamps.measurement.model import Axis, ObservationBlock
from pystamps.measurement.stochastic_r5 import (
    MAX_UNIFORM_PHASE_VAR,
    adaptive_shp_support,
    build_multiscale_temporal_pairs,
    calibrate_from_ab_differences,
    calibrated_edge_covariance,
    calibrated_epoch_covariance_from_fisher,
    crlb_phase_variance,
    estimate_enl_from_samples,
    goodman_phase_variance,
    run_r5_diagnostics,
    selftest as r5_selftest,
    verify_linked_covariance,
)
from pystamps.measurement.store import SCHEMA, put, write_block


def _draw_wishart_pair(g_vec: np.ndarray, L: int, rng: np.random.Generator) -> np.ndarray:
    n = len(g_vec)
    s1 = (rng.normal(size=(n, L)) + 1j * rng.normal(size=(n, L))) / np.sqrt(2.0)
    n2 = (rng.normal(size=(n, L)) + 1j * rng.normal(size=(n, L))) / np.sqrt(2.0)
    s2 = g_vec[:, None] * s1 + np.sqrt(1.0 - g_vec[:, None] ** 2) * n2
    num = np.sum(s1 * s2.conj(), axis=1)
    den = np.sqrt(np.sum(np.abs(s1) ** 2, axis=1) * np.sum(np.abs(s2) ** 2, axis=1))
    return num / den


def test_goodman_matches_wishart_mc():
    rng = np.random.default_rng(101)
    for L, g in ((4, 0.5), (16, 0.7), (40, 0.4), (40, 0.9)):
        gv = goodman_phase_variance(g, L)
        c = _draw_wishart_pair(np.full(25000, g), L, rng)
        mv = float(np.mean(np.angle(c) ** 2))
        assert abs(gv - mv) / max(gv, 1e-3) < 0.08, f"L={L} g={g}: good={gv} mc={mv}"
    assert abs(goodman_phase_variance(0.0, 25) - MAX_UNIFORM_PHASE_VAR) < 1e-6
    assert goodman_phase_variance(0.95, 200) / float(crlb_phase_variance(0.95, 200)) < 1.03


def test_calibration_recovers_kappa_and_floor():
    rng = np.random.default_rng(202612)
    n = 18000
    g_true = rng.uniform(0.30, 0.95, size=n)
    ca = _draw_wishart_pair(g_true, 16, rng)
    cb = _draw_wishart_pair(g_true, 16, rng)
    floor_std = 0.08
    cb = cb * np.exp(1j * rng.normal(0.0, floor_std, size=n))
    cal = calibrate_from_ab_differences(ca, cb, np.full(n, 40.0), np.full(n, 40.0))
    assert cal["status"] == "calibrated_ab_upper_bound"
    assert 0.34 <= cal["kappa_enl_ratio"] <= 0.48, f"unexpected kappa={cal['kappa_enl_ratio']}"
    assert 0.003 <= cal["floor_var_rad2"] <= 0.012, f"unexpected floor={cal['floor_var_rad2']}"
    assert cal["fit_regime"] == "unwrapped_high_coh"
    ev = calibrated_edge_covariance(np.array([0.4, 0.8]), np.array([40.0, 40.0]), cal)
    assert ev.shape == (2,) and ev[0] > ev[1] > 0


def test_enl_and_adaptive_shp_and_multiscale_pairs():
    r5_selftest()
    rng = np.random.default_rng(7)
    z_ind = (rng.normal(size=(30, 20)) + 1j * rng.normal(size=(30, 20))) / np.sqrt(2.0)
    z_rep = np.repeat(z_ind[:6], 5, axis=0)
    assert estimate_enl_from_samples(z_ind)["enl_effective"] > estimate_enl_from_samples(z_rep)["enl_effective"] * 2.0

    # Check empirical joint seasonal GLRT false-positive control under H0 (exponential speckle)
    dates = np.array([f"2019{m:02d}15" for m in range(1, 13)] + [f"2020{m:02d}15" for m in range(1, 13)])
    T = len(dates)
    rng_h0 = np.random.default_rng(314)
    z_h0 = (rng_h0.normal(size=(T, 21, 21)) + 1j * rng_h0.normal(size=(T, 21, 21))) / np.sqrt(2.0)
    shp_h0 = adaptive_shp_support(
        z_h0, np.array([[10, 10]]), dates, half=(9, 9), alpha_strict=0.05, alpha_relaxed=0.01, seasonal_aware=True, seasonal_mode="joint", min_looks=10
    )
    # Under H0 with alpha=0.05, roughly 95% of 360 neighbors should be kept (~342)
    assert 290 <= int(shp_h0["looks"][0]) <= 360, f"unexpected H0 looks={shp_h0['looks'][0]}"

    # Multi-timescale annual bridges on 84-scene 12-day stack
    d84 = np.array([str(np.datetime64("2018-01-03") + np.timedelta64(12 * i, "D")).replace("-", "") for i in range(84)])
    plan = build_multiscale_temporal_pairs(d84, short_lags=(1, 2, 3), target_days=(180.0, 365.0), tol_days=18.0)
    assert plan["summary"]["dates"] == 84
    assert plan["summary"]["bridge_edges"] >= 100
    assert plan["summary"]["train_components"] == 1
    assert plan["summary"]["train_fiedler_value"] > 0.25


def test_r5_diagnostics_and_workflow_s2_zero_raster(tmp_path: Path):
    rng = np.random.default_rng(55)
    T = 16
    dates = np.array([str(np.datetime64("2019-01-01") + np.timedelta64(12 * i, "D")).replace("-", "") for i in range(T)])
    pairs = np.array([(i, j) for i in range(T) for j in range(i + 1, min(T, i + 4))], dtype=np.int64)
    train = (pairs[:, 1] - pairs[:, 0]) != 2
    ax = Axis(dates, pairs, train, 0.055465759531382094)

    n_ps, n_ds = 2, 40
    n_tot = n_ps + n_ds
    rad = np.column_stack((np.arange(n_tot), np.zeros(n_tot, dtype=int)))
    xy = rad.astype(float) * 20.0
    kind = np.r_[np.zeros(n_ps, dtype=int), np.ones(n_ds, dtype=int)]
    g_true = np.broadcast_to(rng.uniform(0.30, 0.92, size=(n_ds, ax.E)), (n_ds, ax.E))
    ca = _draw_wishart_pair(g_true.ravel(), 20, rng).reshape(n_ds, ax.E)
    cb = _draw_wishart_pair(g_true.ravel(), 20, rng).reshape(n_ds, ax.E)
    ep_ps = np.exp(1j * np.zeros((n_ps, T)))
    ps_c = ax.edges_from_epoch(ep_ps)

    archive = tmp_path / "r5_synth.h5"
    with h5py.File(archive, "x") as f:
        f.attrs.update(schema=SCHEMA, status="complete_observation_migration", wavelength_m=ax.wavelength_m, covariance_status="not_calibrated")
        ag = f.create_group("axis")
        put(ag, "dates", dates); put(ag, "pairs", pairs); put(ag, "train_mask", train)
        gp = f.create_group("blocks/control_HS01/ps")
        write_block(gp, ObservationBlock(ax, rad[:n_ps], xy[:n_ps], "PS", ps_c, np.zeros((n_ps, ax.E)), ep_ps, np.ones(n_ps, bool)), np.zeros(n_ps), lineage="synth", rank=np.ones(n_ps), source_id=-1)
        gd = f.create_group("blocks/tile_001/ds")
        for s_name, c_arr in (("a", ca), ("b", cb)):
            gs = gd.create_group(s_name)
            ep_ds = np.ones((n_ds, T), dtype=np.complex128)
            write_block(gs, ObservationBlock(ax, rad[n_ps:], xy[n_ps:], "DS", c_arr, np.zeros((n_ds, ax.E)), ep_ds, np.ones(n_ds, bool)), np.zeros(n_ds), lineage="synth", rank=np.ones(n_ds), source_id=1, quality={"looks_count": np.full(n_ds, 40), "emi_score": np.full(n_ds, 0.8)})
        cg = f.create_group("catalog")
        src = np.r_[np.full(n_ps, -1), np.full(n_ds, 1)]
        ix = np.r_[np.arange(n_ps), np.arange(n_ds)]
        for k, v in dict(radar_xy=rad, xy_m=xy, source_id=src, source_index=ix, kind=kind, source_group_ids=np.array([[-1, 0], [1, 1]]), source_group_paths=np.array(["/blocks/control_HS01/ps", "/blocks/tile_001/ds"])).items():
            put(cg, k, v)
        lg = f.create_group("legacy_arcs")
        edges = np.column_stack((np.arange(n_tot - 1), np.arange(1, n_tot)))
        site = np.zeros(n_tot, dtype=int); site[0] = 1; site[-1] = 2
        for k, v in dict(catalog_occurrence_index=np.arange(n_tot), edges=edges, radar_xy=rad, kind=kind, tile_source=src, source_index=ix, site=site, accepted=np.zeros(len(edges), bool)).items():
            put(lg, k, v)

    out_dir = tmp_path / "r5_out"
    rep = run_r5_diagnostics(archive, out_dir, min_bin_samples=15)
    assert rep["sar_raster_reads"] == 0
    assert 0.30 <= rep["ds_support"]["calibrated_kappa_enl_ratio_upper_bound"] <= 0.70
    for fn in (
        "s2_calibration.json",
        "s2_coherence_sensitivity.csv",
        "s2_epoch_coherence.csv",
        "s2_empirical_variance.csv",
        "s2_closure_by_bin.csv",
        "s2_stochastic_diagnostics.json",
    ):
        assert (out_dir / fn).is_file(), f"missing {fn}"

    wf_out = tmp_path / "wf_r5"
    wf = MeasurementWorkflow({"s1_observations": {"reuse_archive": str(archive)}, "s2_stochastic_network": {"min_bin_samples": 15}}, wf_out)
    res = wf.run(to_stage="s2_stochastic_network")
    assert res["stages"]["s2_stochastic_network"]["status"] == "done"
    assert "kappa_enl_ratio_upper_bound" in res["stages"]["s2_stochastic_network"]["metrics"]

    C = (0.7 ** np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])).astype(np.complex128)
    Q_ep, _ = calibrated_epoch_covariance_from_fisher(C, enl_effective=12.0, floor_var_rad2=0.001)
    ver = verify_linked_covariance(ax, Q_ep)
    assert ver["positive_rank"] == T - 1


if __name__ == "__main__":
    test_goodman_matches_wishart_mc()
    test_calibration_recovers_kappa_and_floor()
    test_enl_and_adaptive_shp_and_multiscale_pairs()
    with tempfile.TemporaryDirectory() as td:
        test_r5_diagnostics_and_workflow_s2_zero_raster(Path(td))
    print("[R5_TESTS_PASS] all 4 comprehensive R5 tests succeeded")
