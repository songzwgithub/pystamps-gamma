# Standalone point backend (S38)

Migrates the validated S37 point backend numerical routines into the package, using ordinary relative imports only. No external InSAR application, benchmark scripts, reference product, or validation-directory path is required by this backend. Native point-workflow observations, geometry and solve caches are inputs; this is not yet a raw-RSLC-to-product command. `--compare` is optional regression evaluation only. GAMMA EQA parameter files are optional data-format inputs; an explicit metric grid via `--map-step` and `--map-origin` is also supported.

Run `python -m pystamps.phase.native_backend --help` and `python -m pystamps.phase.native_backend --selftest`. To reproduce the prior benchmark, use the same explicit config, grid and output parameters as S37. Set BLAS/OpenMP environment variables before launching the Python process when comparing to S37 (all four variables were set to 1 in that script). Numerical acceptance: same identities, quality tiers and LOS/rates/datum to 1e-6.

This patch does not change legacy entry points, replace phase linking, implement a joint PS/DS solve, or remove external dependencies from the rest of the repository.
