# S01: physical GAMMA arc estimation

Base: `b5d8d8d`. The audited StaMPS-SBAS production workflow, old control/DS/hybrid
profiles and Rust ABI are unchanged. The new `geodetic-psi` research profile
contains `arcs.estimate`. It writes a versioned arc product for S02 network
adaptation, not a displacement time series. Use the same `pystamps process`
configuration, plan, step selection, receipts, and explicit `--rerun` behavior.

## DePSI comparison

The reference is Van Leijen's geodetic PSI approach and the Python DePSI
`depsi/arc_estimation.py` (`periodogram`, `_periodogram_arc`, `_compute_dd`):
height/velocity model, complex-domain initial search, integer estimation and
phase-domain refinement. See https://github.com/TUDelftGeodesy/DePSI/blob/main/depsi/arc_estimation.py .
The implementation here is independent: exact per-arc mean endpoint geometry
at the search stage, no free constant offset in directed differential IFGs,
multiple local peaks, full covariance GLS. It is not a port or equivalence claim.

## Geometry and stochastic model

GAMMA's existing `build_radar_geometry`, `calculate_candidate_geometry`,
`read_baseline_model` and `calculate_bperp_column` are reused. The multilook
pixel centre is mapped to the coextensive single-look radar grid; this is a
coordinate mapping, not a complex phase resampling. Only complete multilooks
with common origin are accepted. The reference acquisition for geometry is
explicit (default first RSLC). The spherical look geometry approximation is
inherited from the production path. Sign calibration and flat-earth/DEM
subtraction must be confirmed by the operator. LOS positive is toward radar.

For each point and IFG, export `b = topo_sign*4*pi/lambda*Bperp/(R*sin(incidence))`
(rad/m), and `v = los_sign*4*pi/(1000*lambda)*dt_years` (rad/(mm/year)).
Arc v-u uses `mean(b_u,b_v)*(h_v-h_u) + v*(velocity_v-velocity_u)`. The exact
height contribution is `b_v*h_v - b_u*h_u`; the omitted term
`(b_v-b_u)*(h_v+h_u)/2` is bounded using declared `max_abs_node_height_m`.
Arcs exceeding `max_geometry_error_rad` on available observations are rejected.
Absolute endpoint coefficients are exported for S02's node-based model. A full
per-master orbit/terrain geometry and arbitrary crop offsets are not implemented.

The assumed per-point IFG covariance is `D diag(epoch_sigma_rad^2) D.T +
diag(ifg_sigma_rad^2)`. The directed incidence matrix preserves negative
covariance for opposite shared endpoints. Independent equal-noise spatial
endpoints give marginal arc covariance `2Q`. Cross-arc covariance from shared
nodes must be considered in network adjustment; no independent-arc precision
claim. Input sigmas are assumptions or calibrated values supplied by the user,
not estimated by this algorithm. Optional aligned sigma vectors in the NPZ
override scalar YAML values. Missing/zero complex samples are excluded per
arc, and missing-pattern Cholesky factors are cached within a bounded LRU.

## Estimation and output

Search a symmetric, explicitly bounded height and velocity grid using separable
complex products and diagonal inverse-variance weighted cosine. Search all
coarse grid points, identify local maxima, and refine up to `max_seeds` distinct
peaks with iterative integer rounding and full covariance GLS; compare
converged distinct integer hypotheses by Mahalanobis objective. Reject low
fixed-datum weighted mean cosine (the `min_coherence` setting), ill-conditioning, geometric mismatch, boundary solutions and
insufficient separation of tested hypotheses. `arc_objective_gap=NaN` means
no second converged hypothesis was tested; acceptance is local, not global
integer certification. `arc_candidate_peaks` and `arc_tested_hypotheses` expose
search coverage. Parameter covariance is conditional on fixed integers and
assumed observation covariance, excludes APS and geometry error, and is NaN at
active bounds. No MHT or independent statistical validation is implied.

Input NPZ contains only scatterer metadata: `rows`, `cols` (zero-based multilook
DIFF pixel coordinates), `xy_m` (projected metric coordinates), `quality`
(higher is better), `dates` (ISO acquisition order), `ifg_pairs` (zero-based
ordered directed pairs). No external design or candidate grid required. S01
still requires candidate metadata; automatic quality/STM discovery is S03.

Example (illustrative settings, signs and scales must be verified per project):

```yaml
application: {workflow: geodetic-psi}
paths: {work_dir: ./geodetic_work, data_dir: /path/to/gamma}
geodetic:
  input: points.npz
  xy_crs: EPSG:32650
  phase_geometry_confirmed: true
  topo_sign: 1
  los_sign: -1
  cell_m: 1000
  max_arc_m: 3000
  reference_point_id: 0
  epoch_sigma_rad: 0.15
  ifg_sigma_rad: 0.1
  height_bound_m: 20
  height_step_m: 1
  velocity_bound_mm_yr: 100
  velocity_step_mm_yr: 2
  max_abs_node_height_m: 20
```

```sh
pystamps process pystamps.yaml --plan
pystamps process pystamps.yaml --dostep arcs.estimate
pystamps geodetic-arcs --help
```

Output `research/geodetic_arcs.h5` contains node coordinates, geometry, IFG
covariance, raw node phase, arc parameters, conditional covariance, integers,
validity, unwrapped arc phase, model residuals and status codes, plus input
signs and estimation settings. Raw node histories/height coefficients use
scratch memmaps, arc fits are written in blocks, grid search uses separable
BLAS products; the per-arc outer loop is serial in S01. Existing Rust production
kernels are untouched. The budget estimates arrays, not total process RSS.

## Remaining gates

S02: network redundancy and MHT, cross-arc covariance, exact joint node model,
spatial/temporal integer adaptation. S03: quality selection, corrected
single-/multi-look PS/DS observations, EMI, APS and corrected displacement.
S04: scalable native kernels, real DePSI/StaMPS/geodetic validation. Do not
promote this arc-only profile to a production displacement workflow.
