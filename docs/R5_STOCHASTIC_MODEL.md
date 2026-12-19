# R5 Stochastic Model & Observation Diagnostics

Baseline commit: `7204d4bb24930eea18e692ff10d90bb469d6222a` (`refactor/v2-architecture`).
Frozen integer solver modules (`solver.py`, `solver_r4.py`, `integer_graph.py`,
`conditional_lattice.py`, `component_sync.py`, `spacetime_datum.py`,
`spatial_increment.py`, `integer_reliability.py`) remain unmodified.

## Capabilities Added (`pystamps/measurement/stochastic_r5.py`)

1. **Exact Goodman (1963) / Lee et al. (1994) wrapped phase variance** using Euler-transformed `2F1`, avoiding CRLB bias at low/moderate coherence and finite looks.
2. **Zero-RSLC-read A/B empirical covariance calibration** (`calibrate_from_ab_differences`): fits effective-look ratio `kappa_enl_ratio` (`L_eff / L_nom`) and additive phase variance floor `floor_var_rad2` against cross-support unbiased coherence `sqrt(max(0, mean(Re(C_A * conj(C_B)))))` and robust MAD variance `(1.4826 * median(|dphi_AB|))^2`.
3. **Triplet phase closure vs A/B split separation** (`run_r5_diagnostics`): writes `s2_stochastic_diagnostics.json`, `s2_calibration.json`, and 4 CSV diagnostic tables (`s2_coherence_sensitivity.csv`, `s2_epoch_coherence.csv`, `s2_empirical_variance.csv`, `s2_closure_by_bin.csv`).
4. **Adaptive seasonal-aware SHP & ENL estimation** (`adaptive_shp_support`, `estimate_enl_from_samples`): uses asymptotic joint multi-season GLRT (`sum_s G_s ~ chi2(S)`) by default (with `"max"` option) so equal-mean opposite-phenology agricultural pixels are rejected, plus two-tier fallback significance.
5. **Calendar-aware multi-timescale temporal baseline graph** (`build_multiscale_temporal_pairs`): adds seasonal/annual bridge edges (e.g. 180 d, 365 d) alongside short lags (1-3), compatible with `model.Axis` and reporting Fiedler algebraic connectivity.

## Methodological Caveat

Interleaved A/B supports share adjacent pixels; residual spatial correlation makes `kappa_enl_ratio` an **upper bound** on the true independent ENL ratio. A/B phase differences cancel common atmospheric, deformation, orbit and homogeneous fading-bias terms; inspect `s2_closure_by_bin.csv` separately and validate ultimate accuracy against independent GNSS.
