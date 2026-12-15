# S03: APS, scatterer quality and EMI

Base `beedc1e`. No change to the original StaMPS scientific kernels or native ABI.

## Managed geodetic workflow

`geodetic-psi` now has `arcs.estimate`, `network.adjust`, `corrections.aps`.
APS consumes the current S02 receipt, not another input NPZ. To stop at S02,
use `--end network.adjust`. To rerun only APS after changing APS parameters,
use `--dostep corrections.aps --rerun`. The managed application protects inputs
and archives stale outputs according to its established receipt rules.

The S02 acquisition phase is already height-corrected, but may contain orbit,
APS and integer/model errors. S03 fits a referenced linear, linear+annual, or
quadratic+annual model, then subtracts a Gaussian local-linear smoother from
the model residual on actual acquisition dates. The high-pass residual is
re-referenced temporally. The temporal model reduces leakage of specified
motion signals but does not guarantee their separation from the atmosphere.
Spatial kriging predicts a differential field, target minus spatial reference,
using exponential covariance and caller-supplied positive range, sill and nugget.
The target and spatial datum are excluded from both sets of samples; a common
spatial reference offset cancels because both ordinary kriging weight vectors
sum to one. The conditional spatial prediction error variance uses the union of
both neighborhoods, including their cross-covariance. It is not a variance of
final deformation or a full temporal covariance. No prediction is used to fill
missing phase. Insufficient spatial or temporal support gives missing results.

The output `pystamps.geodetic_aps.v1` includes APS, spatial prediction variance,
anchor counts, corrected source phase, equivalent LOS in mm (toward radar),
model coefficients, residual RMS and valid counts. The descriptive final OLS
fit is not a propagated GLS uncertainty estimate. Orbit removal, joint height
and APS re-estimation, automatic variogram calibration and external precision
validation are outstanding. Spatially correlated nonlinear deformation may
leak into APS; perform model and bandwidth sensitivity tests.

## Optional segmented amplitude quality

`geodetic.quality_method: external` preserves the old default. Set
`segmented_amplitude` to replace the external quality array with a score based
on valid fraction and within-regime normalized MAD. Supply `amplitude` in NPZ
with shape `(points, acquisitions)` in the original chronological GAMMA order;
these must be radiometrically calibrated positive amplitudes on the same
multilook support, not power. A robust adjacent-window log-amplitude change
heuristic identifies regimes, then masks large within-regime outliers and
missing epochs. Any IFG sharing an invalid acquisition is masked before arc
estimation. Segment counts and selected epoch validity are recorded. The
heuristic is not a port of DePSI's PELT/NMAD statistical calibration and does
not automatically assign absolute phase variances.

## DS phase linking

The existing `ds-link` and `hybrid-psds` profiles accept `ds.method: evd_ks`
(default) or `emi_ks`. The latter forms the normalized coherence R, applies
explicit diagonal shrinkage, and uses the smallest eigenvector of the Hermitian
`inv(abs(R)) * R` matrix (elementwise product). Non-PD magnitude matrices or
degenerate estimates are rejected without fallback. Both methods export a
weighted circular phase model score and status; `eigen_gap` is estimator-specific.
The EMI implementation follows the inverse-magnitude formulation, not a bytewise
port of DePSI. Full-epoch eigenproblems remain per target. Inputs must be calibrated
and phase aligned; raw RSLC phase does not automatically satisfy this condition.
The existing hybrid path still requires the same radar grid and phase convention.
No automatic PS/DS fusion with the S02 multilook geometry is asserted. The next
scientific batch must solve matching observation support, PS/DS joint densification,
full network adaptation, uncertainty propagation and real-data validation.
