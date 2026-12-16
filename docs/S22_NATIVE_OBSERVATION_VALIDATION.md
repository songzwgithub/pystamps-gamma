# S22 native observation kernels: Aletsch validation milestone

Status: additive, experimental kernels; no default workflow or configuration change.
Baseline: S17 freeze f0440a891ff32d0e64fedde55fb0271255fc16c9.

## Scope

- Zero-Doppler range-Doppler geometry with ECEF state vectors and WGS84 ellipsoidal heights. The Aletsch validation uses local eight-position polynomial interpolation (poly8); Hermite is retained for comparison.
- 9x1 to 27x3 DEM arithmetic reduction and tensor-product quadratic Lagrange interpolation of the unwrapped coarse simulated phase onto full-resolution samples. Subtract the deterministic phase before normalized coherent multilooking, with strict footprint validity.
- Single-look unit phasors in master*conj(slave) convention, with the supplied height-coefficient correction.
- No external GAMMA commands in these kernels. No official point phases, deformation, or archived simulated phase are required by the kernel APIs.

The S22A-D experiment drivers are not included here. This commit extracts their numerical kernels, adds input checks and synthetic pytest tests. The drivers used an existing coregistered RSLC stack, radar DEM, point metadata and S17 height coefficients/geometry. Their Aletsch reference files were used to validate the results. This is not a standalone end-to-end RSLC preparation workflow. Neither the extracted modules nor the existing production defaults have been rerun on Aletsch after extraction.

## Reported case validation (user-supplied S22D execution, December 2026)

25 acquisitions; 66 interferograms. Candidate records: 72,110 single and 103,008 multi. Geometry-valid records: 72,064 and 102,973 respectively.

| Metric | Single | Multi |
| --- | ---: | ---: |
| Relative phase RMSE (rad), geometry-valid observations | 0.0000970452 | 0.0038634536 |
| Relative phase within 0.3 rad | 100% | 100% |
| Maximum per-IFG relative RMSE (rad) | 0.0001927183 | 0.0104959543 |
| S18D accepted | 48,351 | 40,179 |
| S22D accepted | 48,351 | 40,206 |
| Fixed old official-common records | 35,108 | 38,811 |
| S18D C rate RMSE (mm/yr) | 4.573755 | 6.208513 |
| S22D C rate RMSE (mm/yr) | 4.571296 | 6.207184 |
| S18D C LOS RMSE (mm) | 3.632407 | 3.686127 |
| S22D C LOS RMSE (mm) | 3.632738 | 3.684609 |

S22C passed 66/66 sampled IFG gates including 60/60 held-out IFGs. S22D reran the frozen S18D solver with native single/multi observations. The agreement metrics are relative to GAMMA, not independent geodetic accuracy. S20 mixed APS/GLS and S21B densification have not been rerun on native observations.

## Local synthetic regression

Run: python -m pytest -q tests/test_native_observations_s22.py

Five test cases cover polynomial interpolation, strict validity, DEM reduction, phase orientation, height correction, and Hermite/poly8 range-Doppler round trips. The extracted files passed these tests in a standalone Python environment before submission; repository-wide CI is separate.

## Remaining work

Generalize look geometry and invalid samples; integrate the kernels into production adapters with explicit metadata; replace any remaining historical observation/geometry dependencies; implement precise lookup-table geocoding in Python; validate S20/S21 and independent long time series; complete SHP/EMI and the joint PS/DS network. No change to release defaults until those gates pass. Common-band filtering and non-zero-Doppler range phase conventions are outside this validated case (the archived Aletsch run disabled both common-band filters).

## References

- ISCE3 geometry overview: https://isce-framework.github.io/isce3-docs/overview_geometry.html
- GAMMA DIFF/GEO reference manual, phase_sim_orb and SLC_diff_intf (the supplied SLC_diff_intf manual is dated 25 November 2020). The tensor interpolation was identified by numerical parity experiments, not by inspecting proprietary C source.
