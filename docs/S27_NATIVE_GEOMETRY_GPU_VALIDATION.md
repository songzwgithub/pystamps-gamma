# S27: native geometry acceleration and GPU precision validation

Status: additive, opt-in numerical kernels. Existing production defaults remain unchanged.
Baseline native_orbit.py blob: 0545f1f1767df96fdb0e56a70033604368953d0e.

## Accelerated geometry API

```python
from pystamps.io.gamma import native_orbit_fast as orbit
orbs = [orbit.CachedOrbit.load(p) for p in pars]
diagnostics = []
ranges, xyz, times = orbit.sim_points(
    radar_xy, height_m, pars, orbs, reference_index, scene_ecef,
    method="poly8", diagnostics=diagnostics,
)
```

Reuse orbit instances across blocks. Same return values, WGS84 and phase conventions as S22. Cached polynomial derivatives, analytic height derivatives and early termination are extracted from the S27 diagnostic driver. Strict final residual failures fall back to the S22 solver for that block; invalid metadata, singular geometry or extrapolation still raise errors. Non-poly8 methods delegate to S22. No process-global monkey patches or diagnostic counters. Inputs must satisfy the S22 geometry contract. The extracted module was tested synthetically, not rerun on real data.

## Reported real-data validation (user-supplied S27 log, December 2026)

Hengshui, one 256x320 input block, 10x2 output strides, 4096 output locations, 15 actual acquisitions and 10 historical compressed SLCs. No full-scene timing, new compression or time-series inversion.

- Geometry: 2.773058 -> 0.647001 s (4.286x); 1,228,800 valid phase samples, RMSE 2.441669e-8 rad, max 2.776783e-7 rad, no mask mismatch or fallback. RDR 5 iterations; GEO 1-2.
- Original Dolphin GPU kernel, default precision: CPU/GPU phase RMSE 9.958528e-4 rad; max 0.067110 rad; failed the S27 gate.
- Original Dolphin GPU kernel, highest matmul precision: CPU/GPU phase RMSE 1.591897e-5 rad; max 6.937133e-4 rad; no mask mismatch. Coherence difference RMSE 5.430984e-7; CRLB absolute RMSE 3.787293e-6, relative P95 7.132207e-6 and relative maximum 0.096527. Passed the S27 gate (relative P95, not a maximum bound on CRLB).
- CPU 0.752448 s, GPU highest 0.052608 s, 14.303x warm median, 3 runs. The archived linked phase comparison had RMSE 0.001089846 rad, with 47,040 valid comparison samples and no mask mismatch.
- S26 custom GEMM was slower per point on CPU and GPU and failed its GPU covariance gate. Do not select it. Retain CRLB.

## GPU runtime contract for the validated environment

The WSL host successfully initialized CUDA with `LD_LIBRARY_PATH=/usr/lib/wsl/lib`, `JAX_PLATFORMS=cuda,cpu`, and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Set these before the Python process, not after loading libraries. Initialize JAX and verify a GPU operation before importing GDAL/Rasterio/Dolphin. Use `jax.config.update("jax_default_matmul_precision", "highest")` before compiling kernels and select the GPU explicitly. Reject silent CPU fallback when GPU is required. This is a validated host-specific startup procedure, not a universal environment configuration. The repository does not add a mandatory JAX or Dolphin dependency in this patch.

## Next integration

Use the opt-in geometry API in a tile-oriented workflow; reuse SHP masks only for identical full-stack statistics, grid and SHP settings. Use a halo around tiles, read contiguous blocks, and preserve phase-reference and compression semantics. Validate end-to-end including block boundaries, compression, geocoding and independent ground observations before changing release defaults. The real-data benchmark measured a cached small tile and is not a full-scene throughput prediction.

## Quick regression

`python -m pytest -q tests/test_native_observations_s22.py tests/test_native_orbit_s27.py`
