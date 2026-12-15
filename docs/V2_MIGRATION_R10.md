# R10: hybrid phase densification and production regression gate

Base: `4bc1e89`. The production compatibility workflow (`stamps-sbas`) is unchanged. R10 adds an **experimental** hybrid phase path and an actual engineering-product regression comparator. It does not certify DePSI-equivalent MHT, global integer ambiguity resolution, independent geodetic accuracy, corrected hybrid displacement, or production performance.

## Hybrid workflow

1. `pystamps control-estimate`: independent arc model search and prior-constrained integer adjustment. Optional `parameter_scales` in its existing NPZ input (one positive scale in each candidate parameter's units) enables Huber IRLS on vector arc residuals. Export weights, residuals and convergence status. No arcs are deleted and no significance level is inferred. The positive relative weights are used for the spatial integer adjustment. A redundant graph is required when robust adjustment is enabled.
2. `pystamps ds-link`: existing aligned RSLC SHP/complex coherence EVD output. The original acquisition and radar-target order is retained.
3. `pystamps hybrid-fuse`: sample RSLC phasors at PS control points and compare their wrapped phase differences against the control solution. Require identical dates, directed interferogram order, reference epoch, equal radar dimensions, and an explicitly declared common radar grid, phase preprocessing and metric CRS. A phase sign is explicitly supplied. Anchors with excessive phase mismatch are excluded.
4. For each DS, evaluate candidate differential temporal models against its relative linked phase to each nearby eligible anchor. The acquisition design is zero at the reference epoch; the search uses mean cosine residual without a free phase offset. Apply the nearest modeled integer cycle, add the anchor's integrated phase, and retain the nearest accepted anchor only when enough nearby anchor solutions agree. Reject candidate ties and insufficient quality, preserve NaN and explicit status codes. Multi-anchor agreement is a diagnostic: shared integer errors remain possible, especially with overly restrictive parameter grids. This is not a globally certified ambiguity solution.
5. The combined HDF5 holds PS and DS rows with `source_type` (0=PS control, 1=DS target), source index, radar coordinates, metric coordinates, phase series, reference, status, SHP counts, per-anchor candidate indices, model scores and score gaps, and inter-anchor spread. Duplicate DS/PS radar positions are rejected. Optional wavelength and explicit phase-to-LOS sign produce `los_equivalent_mm`, positive toward radar; this is source-phase equivalent, not independently atmosphere-corrected displacement. No automatic vertical projection or APS correction is applied. There is no claim of independent uncertainty from correlated anchor fits.

### Input preparation and execution

The `control-estimate`, `ds-link`, and `hybrid-fuse` NPZ inputs use the exact acquisition order from `import_gamma_project`. For hybrid input supply `rows`, `cols`, `xy_m`, `dates`, `acquisition_design`, and `candidates`. Coordinates and dates must align exactly to the DS product. The design maps differential parameters to phase radians; for a linear parameter in rad/year use `years = (dates-dates[reference]).astype(int)/365.2425` and `acquisition_design = years[:,None]`. For the control input a compatible linear interferogram design is `acquisition_design[pairs[:,1]]-acquisition_design[pairs[:,0]]`. Specify a candidate grid that spans physically plausible **differential** rates and checks possible aliases; a grid adequate for a control network is not automatically adequate for DS. For a common model with annual terms, subtract the design row at the datum before searching. Source DIFF sign and wavelength conversion must be verified before interpretation. See all arguments using `pystamps hybrid-fuse --help`.

A multilooked DIFF grid cannot be combined directly with full-resolution RSLC indices. Align/geocode the products explicitly before fusion; identical dimensions alone are not proof of identical geometry. Deterministic phase ramps and unmodeled terrain effects must be corrected consistently before linking. Independent source path identities and processing histories must be checked by the operator. ResourceBudget bounds estimated dense work arrays and the HDF5 phase product is streamed by target blocks; sparse factorization fill, filesystem buffers and system-wide RSS require real measurements.

## Engineering production regression

Use distinct baseline and candidate work/product directories generated with the same inputs, reference, configuration, workload and hardware. Do not run V2 against the sole historical output directory. Capture each actual production run with `LC_ALL=C /usr/bin/time -v -o /path/to/time.log ...`; use comparable cache conditions and thread counts. GNU time reports max RSS, not concurrent aggregate process-tree RSS.

```bash
pystamps v2-acceptance --baseline /path/to/baseline/products \
    --candidate /path/to/v2/products --output /path/to/acceptance.json \
    --baseline-time-log /path/to/baseline-time.log \
    --candidate-time-log /path/to/v2-time.log --work-mib 2048
```

This reads `corrected_timeseries.h5`, `velocity_full.npz`, and `annual_velocity.npz` directly. Exact coordinate order, dates, reference IDs, sign/formula metadata and annual-model epoch metadata are required. No silent nearest-neighbor matching or reference shift is allowed. Compare cumulative and master-referenced LOS time series, full-period/endpoint/annual rates, residual RMS, final cumulative displacement, finite/NaN patterns, bias, RMSE and maximum absolute difference. HDF5 is read in row blocks; NPZ compressed members are bounded by a configurable memory estimate. Default migration acceptance tolerances are 0.1 mm and 0.1 mm/year maximum absolute difference, with 1.10 maximum runtime and peak-RSS ratios. These are configurable engineering choices, not observational accuracy thresholds. Exit code 0 = numerical and measured performance regression gates passed; 1 = numerical/performance failure; 2 = numerical gate passed but performance not measured. This comparison does not certify external Golden or leveling/GNSS accuracy.

## Release checklist

- All available Python/Rust tests, including native KS parity: run by the migration script.
- External StaMPS Golden tests: explicitly run with the actual dataset (`PYSTAMPS_GOLDEN_ROOT`); otherwise BLOCKED.
- Real GAMMA production regression: run the comparator on independent baseline and V2 products; measure full workload and actual process-tree memory as needed.
- Experimental hybrid validation: run known-motion tests and then independent field/reference and spatial/temporal holdout tests with realistic aliasing, missing observations, APS and DEM errors. Test large scenes before selecting a default.
- No version bump, release tag or merge to main is performed automatically. The compatibility executor still implements the legacy Stage 1–8 semantics; the named workflow is a mapping, not a fully independent DAG. Full DePSI MHT, independently calibrated uncertainty, EMI/advanced phase linking and a production-scale integrated hybrid correction pipeline remain research tasks.
