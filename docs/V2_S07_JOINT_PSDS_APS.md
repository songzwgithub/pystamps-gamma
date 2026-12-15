# S07: minimum-variance differential APS and optional linked DS inversion

S07 extends S06 without altering the compatibility StaMPS numerical path.

## Differential APS

The default `geodetic_aps.kriging_solver: joint` predicts the latent field
difference on the union of target and reference neighborhoods. Let K be the
exponential covariance with observation nugget, c the vector of covariance
differences between each anchor and the target/reference, and v0 the prior
variance of the difference. Solve K w + 1 mu = c with 1^T w = 0 by Cholesky.
The predicted difference is w^T z, and conditional error variance is
v0 - 2 w^T c + w^T K w. Common spatial-reference observation errors cancel
because the weights sum to zero. On the same union, the former separate
ordinary predictors' difference is feasible, so its modeled variance cannot
be lower than the joint solution's. `separate` reproduces the previous
predictor. Both control and densification use the selected solver. For old APS
files with no solver attribute, densification uses `separate`.

`covariance_method: fixed` retains the user's calibrated range, sill, nugget.
`pooled_robust` fits the exponential residual semivariogram after the existing
actual-date deformation-protecting temporal filter. Sample eligible controls
and nonreference epochs deterministically; use logarithmic distance bins and
Gaussian-consistent median squared pair differences, with equal weighting of
per-epoch bin medians. Robust log-semivariance least squares fits positive
range/sill/nugget. The three configured covariance parameters are initial
values, not additional observations. Poorly supported, zero-variance, or
poorly identifiable fits fail explicitly. The HDF5 output records the initial
values, fitted covariance parameters, sampled lag-bin counts, and fit
condition. Densification uses these exact fitted parameters. The empirical
model is pooled across epochs and is not an independent APS-only calibration;
uncertainty due to filtering, covariance parameter estimation, anisotropy,
geometry and correlated deformation is not included in the kriging variance.

## Direct linked observation

`geodetic_densification.ds_observation: raw_diff` retains S06's final raw DIFF
observations. `linked` uses the EMI/EVD target observation itself for the final
fixed-integer GLS while continuing to use raw DIFF support agreement as a
quality gate. PS controls and the spatial reference retain their raw DIFF
observations. The two target observations are not combined or double counted.
`linked_epoch_sigma_rad` is required in linked mode and is a calibrated
positive scalar latent acquisition noise standard deviation, not an estimate
from the EMI eigenvalue gap. With directed incidence D, reference noise
covariance Q_r=s_r Q and target epoch variance sigma^2, the assumed covariance
of the relative DS IFGs is D sigma^2 I D^T + Q_r. Nonoverlapping target/reference
support is assumed independent for this measurement-noise model; selection,
APS and integer uncertainty are outside it. The raw DS variance scale is not
reused. The identical covariance is used in the fixed-integer parameter
estimate, temporal GLS, conditional phase variance and temporal diagnostic.

Linked IFGs are differences of an acquisition phase and must be representable
in the incidence space. Project the raw target residual-height coefficient H
onto col(D); reject targets where max|H-H_proj| times the maximum allowed
absolute residual height exceeds `max_linked_geometry_error_rad`. The reference
and anchors keep their measured raw geometry. The projection is a controlled
approximation, not a new exact orbit model. Since linked phase has built-in
closure, the temporal diagnostic cannot independently establish its noise
quality or detect epoch-consistent wrong cycles. Multiple-anchor proposals
are still conditional and may share errors. `point_observation_type`,
`linked_geometry_error_bound_rad`, and `ds_linked_relative_ifg_covariance_rad2`
record the observation choice and model used. The output remains research
height/APS-corrected LOS with residual orbit errors and separate conditional
uncertainty components. No new claim of total precision or deformation bias
removal follows from a successful numerical solve.

## Configuration and execution

```yaml
geodetic_aps:
  kriging_solver: joint
  covariance_method: pooled_robust  # fixed is default
  variogram_max_points: 256
  variogram_max_epochs: 64
  variogram_bins: 12
geodetic_densification:
  ds_observation: linked            # raw_diff is default
  linked_epoch_sigma_rad: 0.1        # example only; calibrate first
  max_linked_geometry_error_rad: 0.3
```

Other required physical settings remain unchanged. `pystamps process
pystamps.yaml --plan` lists missing linked sigma when linked mode is selected.
The software-signature mechanism invalidates old research receipts after an
upgrade: use a new work directory or rerun the dependent tasks with `--rerun`.
No external data have been validated by this migration. Larger adaptive SHP
neighborhoods, data-derived full DS noise covariance, jointly iterative
APS/geometry/deformation estimation and native scientific acceleration remain
open. The new direct observation pathway does not remove existing DIFF quality
screening and cannot automatically recover every low-coherence cell.

## Regression

`tests/test_v2_s07.py` checks the joint weights against an independently solved
augmented system, conditional variance, datum invariance, pooled covariance
calibration and HDF5/CLI integration, linked covariance and geometry projection.
`tests/test_v2_s04.py` runs both final observation pathways; for linked mode a
known coherent raw-only target velocity perturbation must not enter the final
linked estimate. The existing full repository Python and Rust tests gate commit.
