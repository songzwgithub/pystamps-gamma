"""Consolidated pytest suite for pySTAMPS-GAMMA V2 measurement baseline (R1-R4)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import h5py
import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - allows standalone execution
    pytest = None

from pystamps.measurement import (
    MeasurementWorkflow,
    STAGE_ORDER,
    solver,
    solver_r4,
)
from pystamps.measurement.component_sync import selftest as component_sync_selftest
from pystamps.measurement.conditional_lattice import selftest as conditional_lattice_selftest
from pystamps.measurement.full_support_r4 import selftest as full_support_r4_selftest
from pystamps.measurement.integer_reliability import selftest as integer_reliability_selftest
from pystamps.measurement.optimal_phase_link import selftest as optimal_phase_link_selftest
from pystamps.measurement.precision_audit import selftest as precision_audit_selftest
from pystamps.measurement.r2_selftest import core_tests as r2_core_tests
from pystamps.measurement.r2_selftest import fixture as r2_fixture
from pystamps.measurement.r2_selftest import full_test as r2_full_test
from pystamps.measurement.r3_selftest import selftest as r3_selftest
from pystamps.measurement.selftest import run as r1_selftest
from pystamps.measurement.spacetime_datum import selftest as spacetime_datum_selftest
from pystamps.measurement.spatial_increment import selftest as spatial_increment_selftest


def test_r1_store_roundtrip():
    r1_selftest()


def test_r2_core_and_real_kernel():
    r2_core_tests()
    r2_full_test()


def test_r3_adapter_and_audit():
    r3_selftest()


def test_r4_full_support_and_phase_link():
    full_support_r4_selftest()
    optimal_phase_link_selftest()


def test_frozen_integer_and_datum_selftests():
    conditional_lattice_selftest()
    component_sync_selftest()
    spacetime_datum_selftest()
    spatial_increment_selftest()
    integer_reliability_selftest()
    precision_audit_selftest()


def test_physical_validation_selftest_if_rasterio():
    try:
        import rasterio  # noqa: F401
    except ImportError:
        if pytest is not None:
            pytest.skip("rasterio not installed")
        return
    from pystamps.measurement.physical_validation import selftest as physical_validation_selftest

    physical_validation_selftest()


def test_solver_and_solver_r4_parity_and_propagation():
    p = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    D = np.eye(4)[p[:, 1]] - np.eye(4)[p[:, 0]]
    adj = np.flatnonzero(p[:, 1] - p[:, 0] == 1)
    ep = np.array([0.0, 2.9, 5.8, 8.7])
    phi = np.zeros((2, 2, len(p)))
    phi[1, 0] = np.angle(np.exp(1j * (D @ ep)))
    H = np.zeros_like(phi)
    g = np.ones_like(phi)
    kind = np.zeros(2, int)

    def fake_fit(w, *args):
        return SimpleNamespace(
            status=0,
            parameters=(0.0, 0.0),
            unwrapped=np.full(len(adj), 2.9),
            model_score=1.0,
            objective_gap=20.0,
            tested_hypotheses=2,
        )

    r_merged, st_merged = solver.arc_fit(
        phi, H, g, kind, 0, 1, 0, D, np.zeros(len(D)), adj, "linked",
        None, fake_fit, None, (None, np.eye(3)), None, np.ones((2, 2)),
        lambda scale: None, exact_temporal_propagation=True,
    )
    r_shim, st_shim = solver_r4.arc_fit(
        phi, H, g, kind, 0, 1, 0, D, np.zeros(len(D)), adj, "linked",
        None, fake_fit, None, (None, np.eye(3)), None, np.ones((2, 2)),
        lambda scale: None,
    )
    assert st_merged == st_shim == 0
    np.testing.assert_array_equal(r_merged["k"], r_shim["k"])
    np.testing.assert_allclose(r_merged["ep"], ep, atol=1e-12)
    np.testing.assert_allclose(r_shim["ep"], ep, atol=1e-12)
    np.testing.assert_allclose(phi[1, 0] + 2 * np.pi * r_shim["k"], D @ ep, atol=1e-12)

    # Confirm R2 default mode preserves historical rejection on linear-model discrepancy.
    _, st_r2 = solver.arc_fit(
        phi, H, g, kind, 0, 1, 0, D, np.zeros(len(D)), adj, "linked",
        None, fake_fit, None, (None, np.eye(3)), None, np.ones((2, 2)),
        lambda scale: None, exact_temporal_propagation=False,
    )
    assert st_r2 == 9


def test_workflow_cache_reuse_fingerprint_skip_and_r5_diagnostic(tmp_path: Path):
    archive = tmp_path / "r1_synth.h5"
    r2_fixture(archive)
    out = tmp_path / "wf_run"
    cfg = {
        "s1_observations": {"reuse_archive": str(archive)},
        "s2_stochastic_network": {"coherence_thresholds": [0.3, 0.35, 0.5]},
        "s3_arc_and_sync": {"exact_temporal_propagation": True, "representations": ["linked"]},
    }
    wf = MeasurementWorkflow(cfg, out)
    res1 = wf.run()
    assert tuple(res1["stages"].keys()) == STAGE_ORDER
    assert res1["stages"]["s1_observations"]["status"] == "reused"
    assert res1["stages"]["s2_stochastic_network"]["status"] == "done"
    assert res1["stages"]["s3_arc_and_sync"]["status"] == "done"
    assert res1["stages"]["s4_full_support"]["status"] == "deferred"
    assert res1["stages"]["s5_spacetime_datum"]["status"] == "deferred"
    assert res1["stages"]["s6_audit_and_validation"]["status"] == "done"

    diag = json.loads(Path(res1["stages"]["s2_stochastic_network"]["artifact"]).read_text())
    assert diag["sar_raster_reads"] == 0
    assert diag["graph"]["nodes"] == 3
    assert len(diag["coherence_sensitivity"]) == 3

    sol_h5 = Path(res1["stages"]["s3_arc_and_sync"]["artifact"])
    with h5py.File(sol_h5, "r") as h:
        assert "exact temporal propagation" in str(h["linked"].attrs["integer_status"])

    # Second run skips everything via SHA-256 fingerprints (no recompute).
    res2 = wf.run()
    for st in STAGE_ORDER:
        assert res2["stages"][st]["status"] == "skipped"

    # Partial resume from s2 with --force leaves s1 reused untouched.
    res3 = wf.run(from_stage="s2_stochastic_network", to_stage="s2_stochastic_network", force=True)
    assert list(res3["stages"].keys()) == ["s2_stochastic_network"]
    assert res3["stages"]["s2_stochastic_network"]["status"] == "done"


if __name__ == "__main__":
    test_r1_store_roundtrip()
    test_r2_core_and_real_kernel()
    test_r3_adapter_and_audit()
    test_r4_full_support_and_phase_link()
    test_frozen_integer_and_datum_selftests()
    test_physical_validation_selftest_if_rasterio()
    test_solver_and_solver_r4_parity_and_propagation()
    with tempfile.TemporaryDirectory() as td:
        test_workflow_cache_reuse_fingerprint_skip_and_r5_diagnostic(Path(td))
    print("[BASELINE_TESTS_PASS] all 8 checks succeeded")
