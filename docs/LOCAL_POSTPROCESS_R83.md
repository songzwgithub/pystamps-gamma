# R83 local postprocessing integration

The existing six-stage `run` workflow is unchanged. The new `local-postprocess`
command consumes the R66 local mosaic contract (site_N_los.h5,
site_N_native_gauge.npz, site_N_tile_J/physical.h5 and native observations).
The configuration maps missing native archive paths explicitly. No SAR reread.

Stages: R67 baseline transfer -> R70 empirical weights -> R71 candidate selection
and LOO prediction -> R72 internal audit -> R73 comparison NPZ. R67 is a required
fallback and selection comparator, not an optional historical artifact. Output
folders are new-only; INCOMPLETE remains on failure. No automatic resume yet.
The candidate preserves linear, quadratic and annual coefficients; no external
accuracy or common spatial datum is asserted. The R71 audit uses held edges but
not independent epoch holdout. A rejected candidate retains R67 (or its zero
screen). The quality report distinguishes this fallback from accepted R71.

Run `python -m pystamps.cli local-postprocess --config config/local_postprocess_r83.json --out /path/new_output`.
The example config is a Hengshui deployment example, not a library default.

`regional-precheck --tiles DIR --out NEW_DIR --root-radar X Y` repeats R82
geometry and PS overlap identity checks. DS support identity, cross-tile phase
arcs and R83 gap analysis are not yet promoted. Geometry is not phase connectivity.

Reported Hengshui R83 results: 42 tiles, 50334 observations, 40552 unique
radar-kind keys, 1408/1408 PS overlaps accepted, 8374 DS overlaps unverified.
At 200 m global geometric radius two components remain. Gap 2695.70 m;
HS01 has 513 local matches, HS02 none, nearest local point 1425.94 m away.
R71 candidate internal audit ratios 0.910969 and 0.906391. These are previously
reported validation results, not a rerun of this integration.

Pending: promote R66 mosaic construction, R68 quality grades, R75–R80 external
validation adapters, R83 gap diagnostics, common regional datum and unified
six-stage workflow integration. Do not tag a production release until real-data
regression and interface integration are complete.
