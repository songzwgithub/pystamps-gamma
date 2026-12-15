# V2 domain migration and research kernels (R02–R07 bundle)

Base: b8f6b69. Production implementations moved without changing the
numerical algorithm; legacy imports and module entry points are aliases.
Existing native Rust code, kernel dispatch, MAT data, production settings,
resource controls, and provenance remain intact. The compatibility workflow
still uses the original eight-stage execution contract internally.

## Domain ownership

- `io.gamma`: GAMMA binary reading, discovery and R01 window adapter.
- `compat.stamps`: legacy StaMPS algorithm adapter (large file remains).
- `workflows.stamps`: existing production orchestration.
- `phase.sbas`: SBAS unwrap implementation; `phase.single_master`: extracted
  single-master phase/LA/smoothing routines.
- `scatterers.merge`: existing streaming merge implementation.
- `corrections.scla`, `corrections.orbit`, `corrections.atmosphere.scn`,
  `kriging_workflow`, `gacos`: existing production implementation.
- `corrections.atmosphere.variogram`, `kriging`: exact extraction of selected
  existing numerical functions (not new approximations).
- `deformation.stamps_model`: exact extraction of legacy time design.

`pystamps plan --workflow stamps-sbas` displays the named compatibility plan.
`pystamps run --workflow stamps-sbas --from-task phase.unwrap` maps to the
same legacy execution/provenance semantics. It is not a new DAG scheduler.

## Independent research interfaces

`ResourceBudget` bounds estimated per-block temporary allocation, not total
process RSS or sparse factorization fill-in. `amplitude_quality` uses
positive finite amplitudes; dispersion uses population std, normalized MAD
is unscaled MAD / median. `build_control_network` chooses balanced control
points and a bounded-neighbor graph; disconnected networks are reported,
not repaired with uncontrolled long arcs. `adjust_network` solves connected
independent directed real-valued arc observations with shared weights and
one datum. Its residuals are not independent if input arcs come from an
already integrated phase field. `search_arc_parameters` profiles a phase
offset and searches a caller-defined parameter grid; coherence is not a
validated integer ambiguity confidence metric. `fit_shared_design` reports
absolute GLS parameter covariance for a known shared observation covariance;
identity covariance is unit variance, not an empirically estimated uncertainty.
`time_design` defines acceleration and harmonic terms; dates use a 365.2425-d
year (legacy extracted model retains its original 365.25-d convention).
`link_covariance` is an EVD research estimator with a reference epoch,
not SHP selection, EMI, or end-to-end Dolphin processing.

An experimental `estimate_gamma_control_parameters` workflow samples only
selected control pixels from raw GAMMA DIFF and stores arc phases in scratch
files; its signed design and parameter grid are caller-supplied. It produces
relative parameters, not a time series or ambiguity-certified solution.
These research interfaces are tested on synthetic known signals; they are not
wired into production mode. Full MHT/integer ambiguity adjustment, robust
control-net integration/densification, SHP/DS end-to-end processing, Rust
domain-level extraction, true DAG and large-scale performance/scientific
validation remain. No automatic switch from the audited production workflow.
External Golden tests still require the historical dataset (BLOCKED if absent).
