# S06: bounded multiple-integer hypotheses and heteroscedastic GLS

Base `9da9273`. The established StaMPS-SBAS path and native kernels remain unchanged. The new geodetic workflows retain their S01–S04 HDF5 schemas; the added fields are backward-compatible. Older products without a variance-scale field imply scale=1, not a calibrated uncertainty.

## Spatial integer consistency

`network_adjustment.integer_solver` selects `tree_exchange` (legacy) or `conflict_branch` (new template default). The latter searches inconsistent-cycle hitting sets. Each branch excludes one edge of an inconsistent cycle. A candidate must keep the original spatial-reference component connected and satisfy `min_redundancy`. It minimizes the number of inconsistent arcs subject to `spatial_max_errors`; `min_consensus_gap` applies to the distinct connected integer assignments, with a conservative lower bound on candidates outside the allowed error count. `spatial_max_states` bounds exploration and pending states. The solver rejects a capped search (status 3), competing assignments (2), and an exhausted search without a feasible assignment (4). It never accepts a partially searched optimum. Bridge-dependent nodes follow the existing bridge policy. Quality is only a deterministic search-order heuristic, not a calibrated probability or inverse variance. This is a bounded maximum-consensus search, not global geodetic integer least squares or a complete DePSI MHT. Large inconsistent components may require subnetwork decomposition or a larger error budget; no unbounded performance claim follows.

## Temporal integer hypotheses

The existing correlated closure projection removes arbitrary acquisition deformation and the residual-height column. `temporal_max_errors=1` retains single-coordinate tests; `2` evaluates every one- and two-IFG signed-cycle alternative on detectable closure columns within `temporal_max_cycles`. For projected closure gradient g and Gram G, objective improvement is `-2*d.T@g-d.T@G@d`, with d in radians. A cap on required hypotheses (`temporal_max_hypotheses`) produces status 4, not a truncated candidate. A conservative chi-square bound over real-valued support alternatives and a Bonferroni factor, a minimum objective gap, and a passing alternative residual test are all required to label a candidate unique within the searched family. Post-selection probabilities are diagnostics; invisible epoch-consistent integer shifts and larger error supports are not certified. Candidate corrections are NOT applied. `temporal_qc=reject` excludes nonpassing point histories as before.

New datasets: `temporal_qc_candidate_ifgs` (two zero-based IFG indices, -1 padding), `temporal_qc_candidate_cycle_vector` (additive signed cycles, zero padding), `temporal_qc_hypotheses` (required non-null hypotheses; on cap these were not evaluated). The old scalar index/cycle fields represent only single-IFG alternatives; for two-error proposals they are -1/0. Combined PS/DS products copy the control diagnostics and compute target diagnostics with their own settings.

## Arc search policy

`geodetic.search_policy` and `geodetic_densification.search_policy` select `local` (legacy default) or `strict`. Strict mode rejects an otherwise locally accepted solution if the grid peak count exceeds `max_seeds`, a selected local seed does not converge, or fewer than two distinct integer hypotheses converge. Status 8 denotes incomplete local integer search. This is intentionally conservative and may reduce coverage; even visiting every discrete grid peak does not certify the global correlated integer solution. The grid remains a two-parameter height/linear-velocity model.

## Calibrated point-dependent covariance

Optional `point_variance_scale` in each S01 or S04 input NPZ is a finite positive dimensionless **variance**, not standard-deviation, multiplier per input point. Its ordering must match rows/cols/xy_m. Missing scales explicitly default to one. The base point covariance remains `Q = D diag(epoch_sigma_rad^2) D.T + diag(ifg_sigma_rad^2)`, with calibration supplied by the user. For independent point noises with `Cov(e_i)=s_i Q`, the marginal arc covariance is `(s_u+s_v)Q`, and the spatial-reference relative covariance is `Cov(y_i,y_j)=delta_ij*s_i*Q+s_ref*Q`. Cholesky factors are reused with scalar rescaling. The joint GLS Schur elimination uses the actual individual and reference scales. Temporal residual projection is unchanged by a scalar covariance factor; closure tests, variance propagation and target GLS use the scaled covariance. The output scale vector is retained in arc, network, support and combined products. For DS, the linked phase still supplies integer proposals only; the final variance model is for measured DIFF. The DS-linked proposal covariance is a search metric, not a calibrated DS covariance. No automatic noise-scale calibration, spatial APS covariance in GLS, or complete APS cross-covariance is introduced.

## Configuration and execution

```yaml
geodetic:
  search_policy: local
  max_seeds: 16
network_adjustment:
  integer_solver: conflict_branch
  spatial_max_errors: 2
  spatial_max_states: 4096
  min_consensus_gap: 1
  temporal_qc: diagnose
  temporal_max_errors: 2
  temporal_max_cycles: 2
  temporal_max_hypotheses: 4000000
geodetic_densification:
  search_policy: local
  temporal_qc: diagnose
  temporal_max_errors: 2
  temporal_max_hypotheses: 4000000
```

Run `pystamps process pystamps.yaml --plan` and the existing named workflow. Software-signature changes invalidate prior receipts; use a fresh work directory or rerun the dependent tasks. In managed execution the new solver is the template default; direct API/CLI defaults retain the previous solver and single-error tests for compatibility. Full regression is gated by the migration driver. Independent small-graph enumeration, full dense GLS, and synthetic HDF5 tests serve as numerical oracles. Real GAMMA performance and precision equivalence to DePSI are still required.
