# S05: temporal hypothesis tests, conditional precision and performance profiling

Base `024a998`. The established StaMPS-SBAS production and native kernels are
unchanged. This migration adds scientific screening to the S02 and S04
research workflows, propagates conditional precision through residual-height
subtraction, and caches the S03 actual-date temporal residual operator.

## Correlated integer-hypothesis diagnostics

For one spatially referenced point, the null observation model is

```
y = D*x + h*delta_height + (h-h_ref)*reference_height + noise
Cov(noise) = 2*Q_point
```

`D` is the directed temporal incidence matrix. `x` is an arbitrary acquisition
phase history, not a linear deformation constraint. After subtracting the
known reference-height contribution, the temporal closure basis is obtained
by Cholesky whitening and SVD. The unknown residual-height column is projected
out as a rank-one update. Missing IFGs are handled using the actual mask;
the closure basis and column norms are cached within a byte budget.

The global whitened residual sum of squares is compared with the chi-square
null distribution using residual-space rank. For failed null models, the
finite set of additive single-IFG integer alternatives is enumerated. The
best alternative must pass a Bonferroni-adjusted one-coordinate improvement
test, have sufficient objective separation from the runner-up, and leave an
acceptable global residual. A triangle with equal alternatives is ambiguous.
An epoch-consistent integer shift is unobservable by this test. Multi-error
hypotheses and full spatial DePSI MHT adaptation are not implemented here.
These are conditional diagnostics after data-dependent selection, not
calibrated integer-fix probabilities. No integer alternative is applied.

In `network_adjustment` and `geodetic_densification`:

```yaml
temporal_qc: diagnose          # off | diagnose | reject
temporal_alpha: 0.01
temporal_max_cycles: 2
temporal_min_gap: 9.0
```

`diagnose` records the test and preserves the existing acceptance policy.
`reject` excludes an entire nonpassing control point before joint physical
GLS (S02), or excludes a nonpassing DS target before temporal inversion
(S04). `off` disables the new tests. The spatial reference is not tested.
S04 continues to use its original temporal RMS and redundancy gates as well.
The output records status, residual degrees of freedom, candidate IFG index,
additive candidate cycles, diagnostic p-value, and candidate separation.
Use `reject` only after calibrating the covariance on representative data.

## Conditional uncertainty

For fixed integer and observation choices, known reference height, and the
specified observation covariance, write `A=[h,v]`, `Cpar=Cov(beta_hat)`,
`C=Cov(y)`, and `P` for the actual reference-connected temporal GLS operator.
For BLUE, `Cov(y,beta_hat)=A*Cpar`; this also holds for a marginal point block
of the joint shared-reference fit. The diagonal of the pre-APS temporal
phase covariance is calculated as

```
diag(P C P.T) + (P h)^2 * Cpar[0,0]
    - 2 * (P h) * (P A Cpar[:,0])
```

The cross term avoids treating an estimated height and the observations
from which it was fitted as independent. The reference epoch and point
are exact zero by definition. Unconnected epochs remain NaN.

S02 adds `acquisition_phase_variance_rad2`. S03 and S04 add
`height_corrected_los_std_mm` and `aps_prediction_std_mm`. Historical inputs
without the new S02 variance carry NaN for the corresponding pre-APS
standard deviations. No sum of these separate variances is reported as
final corrected LOS precision. Their cross covariance, integer selection,
APS parameter calibration, orbit and geometry uncertainty are not modeled.
The existing physical parameter covariance remains conditional; the final
APS-corrected deformation model is still a descriptive OLS fit.

## Performance

`APSResidualProjector` caches the local-linear temporal smoothing operator
and deformation fit by exact observation mask. It uses the same dates,
Gaussian bandwidth, rank and temporal support checks as S03. Both S03 and
S04 use the cached implementation. This does not change the APS spatial
model or accelerate its kriging loop. In a single-thread synthetic benchmark
with 100 points and 245 acquisitions sharing a missing pattern, the
uncached and cached outputs differed by less than 1e-14 radians. Runtime
measurements are environment-specific and not whole-pipeline speedups.

On an actual Linux/WSL project, run a new work directory or explicitly
request `--rerun` for a controlled benchmark. For example:

```bash
python tools/profile_geodetic.py /path/to/pystamps.yaml \
  --step arcs.estimate --step network.adjust --step corrections.aps \
  --step ds.support --step points.densify \
  --log-dir /path/to/profile_s05 --rerun
```

GNU time records each step's elapsed time, user/system CPU time, maximum
RSS, faults and filesystem I/O counters. The report records commit, config
hash, output logs and whether a step was skipped. Maximum RSS is not the
sum of simultaneously resident memory across all worker processes. A cached
skip is not a valid performance benchmark. No profiling results from real
GAMMA projects or independent geodetic accuracy data are claimed by this
migration. Those are release acceptance gates.
