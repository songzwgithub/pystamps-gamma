# Configurable project application

`pystamps process` uses the packaged production defaults plus a project YAML
(template values override defaults recursively, following MintPy's template
concept). `pystamps -g` writes the full documented template. The existing
`run`, `plan`, `status`, `control-estimate`, `ds-link`, and `hybrid-fuse` remain
available. No change to numerical kernels or default production parameters.

## Run a project

```sh
pystamps -g pystamps.yaml
pystamps process pystamps.yaml --show-config
pystamps process pystamps.yaml --plan
pystamps process pystamps.yaml --end scatterers.merge
pystamps process pystamps.yaml --dostep phase.unwrap
pystamps process pystamps.yaml --start corrections.scla
pystamps process pystamps.yaml --dostep products.export
```

The production profile delegates to the existing audited compatibility runner
and its stage-level provenance. Its public tasks are `gamma.prepare`,
`scatterers.coherence`, `scatterers.select`, `scatterers.weed`,
`scatterers.merge`, `phase.unwrap`, `corrections.scla`, `corrections.scn`, and
`products.export`. GACOS and optional post-unwrapping deramp remain part of
phase materialization before SCLA/SCN; they are not falsely advertised as
independently executable tasks. SCLA uses the implemented L2 path. The SCN
selector is `stamps_parameters.scn_kriging_flag` (`'n'` filter, `'y'` kriging);
parity kriging requires GACOS and the additional deramp disabled. The
managed production profile requires Python orchestration, but uses the
existing native/GPU/CPU kernel dispatch. Legacy native CLI is unchanged.

The `gamma_prepare` section controls candidate source, dispersion, valid
fraction, multilooking, reference date, PS thinning and patch settings.
The original defaults are retained. For new candidate preparation a
signature is written; changed preparation settings require a new work_dir.
Do not overwrite a prepared historical directory whose candidate parameters
are unknown. `stamps_parameters` overrides only supported scalar variables
in MATLAB-v5 `parms.mat`. Null means preserve the current value. The file is
backed up before atomic replacement. A pending-step receipt prevents skipping
known downstream steps after scalar parameter changes. When changing other
production scientific configuration (e.g. IFG selection, reference, GACOS),
choose the earliest affected task and run all affected downstream tasks;
legacy provenance is checked within selected steps. The new application is
not a general DAG engine for the legacy runner. For all production output
comparison use `v2-acceptance` on separately generated products.

## Research profiles

Set `application.workflow` to `adaptive-psi`, `ds-link`, or `hybrid-psds`.
The hybrid plan is `control.estimate`, `ds.link`, `hybrid.fuse`; the last
requires current receipts from both predecessor tasks. Each scientific step
is driven by the existing command and its configuration. Control
`method: ols` explicitly omits robust scales; `method: huber` requires
`parameter_scales` in its NPZ. DS has implemented `evd_ks` only; the hybrid
method is `multi_anchor`. The existing physical NPZ designs, candidates,
references, phase signs and calibration confirmations remain required.
No automatic PS/DS displacement or APS correction is implied.

The template directory is the managed invocation cwd. `paths.work_dir` is
relative to that directory, `paths.data_dir` is relative to work_dir (legacy
convention); component paths use existing GAMMA discovery. Research input
NPZs are relative to the template directory, output HDF5 paths to work_dir.
Use absolute paths to avoid ambiguity. `--plan` reports missing mandatory
research fields without reading GAMMA data. `--status` reports the last
receipts (not an independent validity certificate).

Research execution records actual command options, upstream product and input
metadata, source SAR file metadata and implementation signature in
`.pystamps-app/state.json`. It reuses only completed matching outputs.
`--rerun` explicitly archives selected old products with unique backup names
before recomputation; stale downstream tasks are not accepted as current.
A project lock prevents concurrent managed research runs. The metadata
fingerprint is not a full content checksum of large SAR files; retain input
files immutably during a run. External standalone results must be run through
the managed workflow or processed using the existing standalone CLI.

## Validation

No claim of new scientific accuracy or performance is made. Regression tests
cover configuration validation, actual argument construction, independent
step selection, parameter changes, pending step tracking and research
receipts. Full external StaMPS Golden tests, real GAMMA performance and
independent geodetic validation remain release gates.
