# Production chain acceptance roadmap

Target: registered GAMMA RSLC + orbit + DEM -> geocoded LOS time series, velocity, quality and uncertainty, without external InSAR processing software or precomputed observation archives.

1. R5: correct SHP fallback; calibrate ENL and cross-support covariance using known correlated complex simulations and held-out observations. Seasonal GLRT uses asymptotic thresholds. Build actual multiscale complex observations, not date-only edges. Single-pass tile frontend.
2. R6: integrate calibrated covariance into integer estimation and spatial-temporal datum. Preserve disconnected gauges and report identifiable contrasts; never fabricate links.
3. R7: joint deformation, residual height, orbit and APS estimation; preserve nonlinear deformation; propagate uncertainty.
4. R8: geocoding, LOS time series and velocity export, quality masks, reproducible config and resume; one command from RSLC, no mandatory cached candidates. Validate with independent GNSS and leveling.

Hengshui network-loss audit (2026-12-19): coherence gate reduces potentially identifiable station date pairs from 3486 to 89; final accepted network has 78. GNSS within-class comparison: 20 dates, 3 blocks, 63 pairs, 15.915 mm pair RMS (total LOS). No continuous rate comparison. Prioritize observation quality rather than relaxing integer gates.

Acceptance requires actual raw-input end-to-end runs, independent external accuracy and calibrated uncertainty. The current patch only corrects SHP fallback and adds regression coverage; remaining stages are not implemented by this patch.
