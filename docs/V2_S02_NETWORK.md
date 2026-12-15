# S02: integer consistency and correlated physical network adjustment

Base: `88226b7`. The S01 arc file is the only scientific input for this
step. The legacy StaMPS path and native ABI are unchanged. Reference:
DePSI `depsi/network.py` (`spatial_integration`, network adaptation and
ambiguity adaptation) and Van Leijen's geodetic PSI. This implementation
uses a bounded consensus test and correlated GLS, not a port of full MHT.

## Integer consistency

For independently model-unwrapped arc observations, convert each lift to
an integer difference with respect to the *raw* two node phases. This
avoids the invalid assumption that principal-valued wrapped arc phases
sum to zero around a cycle. The integers must be differences of node
integers on the reference-connected graph. An initial quality-ordered
spanning tree is tested on all eligible edges. On conflict, evaluate
single-tree-edge exclusions along conflicting fundamental cycles. Compare
numbers of inconsistent arcs; reject tied or insufficiently separated
assignments and reject searches exceeding the configured trial cap. A
uniquely supported assignment is only unique in the evaluated candidate
set. Coherent but wrong node-wise integer shifts are not identifiable by
spatial closure alone. S01's locally rejected arcs are not reinstated.
Disconnected points are missing, not assigned an artificial datum.
Supported cycles identify bridge-dependent points, excluded by default.
The output records per-IFG status, graph redundancy, trials, and per-arc
support/disagreement counts for accepted epochs. No full MHT or global
integer ambiguity certification is claimed.

## Exact endpoint geometry and shared reference noise

Given a fixed reference residual height `h0` and relative node height `dh`,
use `b_i*dh + (b_i-b_ref)*h0 + vcoef*dv`, where b is the actual S01
endpoint height coefficient and dv is the relative LOS velocity in mm/yr.
Do not use the average endpoint approximation in this network fit.
The reference height must be supplied, not inferred from zero relative
phase; its uncertainty is not propagated by this version.

For fixed integer assignments, S01 assumes independent point errors with
shared IFG covariance Q. Referencing to one spatial point gives cross-point
covariance `delta_ij Q + Q`. For each point's valid IFG mask, eliminate its
two model parameters and solve the common reference-noise Schur system in
IFG space. Back-substitution yields the joint GLS estimates and marginal
2x2 covariance blocks, including shared reference noise. This avoids a
large singular full arc covariance and a dense (points*IFGs)^2 matrix.
The conditional covariance does not cover geometry, APS, model or integer
uncertainty. Marginal chi-square and Bonferroni flags and the global model
statistic are diagnostics, not calibrated p-values after data-dependent
selection. Large physical residuals are flagged rather than automatically
removed (they may contain APS or nonlinear motion). Inferred absolute
heights outside the S01 bound are flagged and excluded from the phase
series. The reference noise estimate is not an atmospheric correction.

After exact modeled residual-height subtraction, GLS integrates the
reference-connected temporal graph, leaving disconnected epochs NaN.
This is source phase with APS and orbit still present. No displacement
product or formal temporal covariance is asserted. A bounded cache reuses
temporal GLS projectors with identical observation masks. Disk-backed
histories avoid materializing all arc-by-IFG observations in RAM; the
network search and Schur accumulation are CPU reference implementations.
Full process RSS, numerical performance at scale and true precision
require real data benchmarking.

## Use

`geodetic-psi` now has two steps:

```sh
pystamps process pystamps.yaml --dostep arcs.estimate
pystamps process pystamps.yaml --dostep network.adjust
```

The second task requires a current first-task receipt. Add to the project:

```yaml
network_adjustment:
  method: integer_consensus_gls
  reference_height_m: 0.0  # example only; must establish actual residual-height datum
  reference_epoch: 0
  min_redundancy: 1
  max_tree_trials: 128
  min_consensus_gap: 1
  bridge_policy: reject
  alpha: 0.01
```

`--rerun` archives existing selected research outputs. The software signature
changes with S02, so S01 receipts from the older revision must be refreshed
by rerunning `arcs.estimate` with `--rerun` (or use a separate work_dir).
The standalone `geodetic-network --arcs ... --output ...` can consume a
previous compatible S01 HDF5 file without a managed receipt. Such standalone
files do not automatically satisfy managed task provenance.
