"""Independent Python execution on a Rust-generated single-master fixture."""
from pathlib import Path
import sys
import numpy as np
from pystamps.io.mat import read_mat
from pystamps.pipeline.ported import (
    _as_ps_ifg_complex, _build_single_master_ifg_geometry,
    _compute_active_single_master_uw_space_time, _mat_scalar,
)

def compare(root: Path) -> None:
    ps = read_mat(root / "ps2.mat")
    grid = read_mat(root / "uw_grid.mat")
    interp = read_mat(root / "uw_interp.mat")
    parms = read_mat(root / "parms.mat")
    rust = read_mat(root / "uw_space_time.mat")
    def scalar(source, key, default):
        return float(_mat_scalar(source.get(key, default), default))
    day = np.asarray(ps["day"], dtype=np.float64).reshape(-1)
    bp = np.asarray(ps["bperp"], dtype=np.float64).reshape(-1)
    master = int(scalar(ps, "master_ix", 1))
    n_ifg = int(scalar(ps, "n_ifg", len(day)))
    ix, _ = _build_single_master_ifg_geometry(n_ifg, master)
    kmax = scalar(parms, "max_topo_err", 20.) / (
        scalar(parms, "lambda", .0555) * scalar(ps, "mean_range", 830000.)
        * np.sin(scalar(ps, "mean_incidence", np.deg2rad(23.))) / (4*np.pi)
    )
    ph = _as_ps_ifg_complex(grid["ph"], int(scalar(grid, "n_ps", 0)), "uw_grid.ph").astype(np.complex64)
    edges = np.asarray(interp["edgs"], dtype=np.float64)
    g, _, _, noise, space = _compute_active_single_master_uw_space_time(
        ph, edges, day=day-day[master-1], master_ix=master,
        bperp=bp[ix-1], unwrap_ifg=ix,
        time_win=scalar(parms, "unwrap_time_win", 730.),
        n_trial_wraps=np.ptp(bp)*kmax/(2*np.pi),
    )
    # For this fixture the original spatial differences are unambiguous.
    expected = np.angle(ph[edges[:,2].astype(int)-1] * np.conj(ph[edges[:,1].astype(int)-1]))
    np.testing.assert_allclose(space, expected, atol=1e-5, rtol=0)
    for name, reference in (("G",g),("dph_noise",noise),("dph_space_uw",space)):
        actual=np.asarray(rust[name])
        assert actual.shape == reference.shape, (name,actual.shape,reference.shape)
        assert np.isfinite(actual).all() and np.isfinite(reference).all(), name
        print(name, "max_abs=",float(np.max(np.abs(actual-reference))))
        np.testing.assert_allclose(actual,reference,atol=1e-5,rtol=0,err_msg=name)
    print("STAGE8_INDEPENDENT_REFERENCE_PASS")

if __name__ == "__main__":
    compare(Path(sys.argv[1]))
