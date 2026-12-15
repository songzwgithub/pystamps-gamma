# R08/R09: adaptive control-network and DS research workflows

Base commit: c175e7c. The StaMPS compatibility workflow and its existing native kernels are retained.

## New scientific paths

- `network.ambiguity.resolve_arc_ambiguities`: nearest-prior initialization and bounded integer coordinate adjustment of independent arc estimates; minimizes weighted spatial residual plus explicit prior penalty. Sparse factorization is shared between epochs. Local search status and residuals are exported. This is not global integer ambiguity resolution, LAMBDA, or DePSI's MHT. Integer shifts of all incident arcs consistent with node shifts cannot be uniquely identified from closure alone.
- `workflows.control_parameters`: opt-in source-phase control network adjustment and acquisition-domain graph inversion with a declared spatial and temporal datum. Input design and candidate grid are required; neither LOS sign nor displacement conversion is inferred. Arc phase estimates are obtained before node integration. Temporal graph residuals are diagnostics, not independent validation.
- `quality.temporal`: acquisition-calendar rolling DA and normalized MAD.
- `scatterers.homogeneity` and `workflows.ds_gamma`: neighborhood KS effect-size selection, complex sample covariance, coherence EVD phase linking, bounded GAMMA RSLC tiles, HDF5 outputs in original target order. No independent-sample p-values are claimed. Radiometrically comparable, phase-aligned co-registered RSLCs are prerequisites. No DEM/flat-earth correction or EMI estimator is implemented here.
- `src/quality.rs`: native sorted empirical-CDF KS kernel exposed through the existing PyO3 extension. Uses Rayon with an explicit thread limit; Python fallback remains available. DS tile loop uses one native thread per small neighborhood to avoid per-target thread-pool overhead. Covariance and eigendecomposition remain BLAS/LAPACK operations.

## CLI

`pystamps control-estimate --help` and `pystamps ds-link --help` describe the experimental commands. The NPZ dates must use ISO `YYYY-MM-DD` strings in original GAMMA acquisition order. Control `ifg_pairs` must use zero-based directed indices, exactly matching the GAMMA network order. The design maps parameter hypotheses to radians; columns must be identifiable after profiling a constant arc offset. Control point and epoch references are explicit zero-based indices. `xy_m` is in a consistent projected metric CRS, supplied by the caller. The DS output is linked complex phase relative to the reference, not ground displacement. Both workflows refuse to overwrite existing HDF5 output.

## Validation and release gates

Synthetic tests check phase sign, integer correction, rank/redundancy, temporal consistency, native KS parity (including ties), rolling metrics, tiled GAMMA DS phase linking and control-network HDF5 output. ResourceBudget bounds dense working allocations approximately; sparse factorization fill, allocator overhead, I/O buffers and system-wide RSS still require production measurements. Missing control samples currently fail explicitly; DS insufficient looks yield NaN. Full PS/DS integration, robust network adaptation (MHT), large-scene uncertainty propagation, external StaMPS Golden validation and real GAMMA performance benchmarks remain open. No new research path is the default production workflow.
