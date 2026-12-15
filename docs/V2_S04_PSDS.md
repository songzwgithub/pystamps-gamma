# S04: common observation support and DS-assisted geodetic densification

Base `cb18d3a`. The existing StaMPS-SBAS production path, `geodetic-psi` and
experimental `hybrid-psds` retain their numerical behavior and interfaces.
The new `geodetic-psds` profile has five named tasks:

```
arcs.estimate -> network.adjust -> corrections.aps
                                + ds.support (independent input)
                                 -> points.densify
```

## Observation support

`ds.support` takes a target NPZ with `rows`, `cols` (zero-based **multilook**
DIFF coordinates), projected `xy_m`, ISO `dates`, directed `ifg_pairs`, and
optional acquisition `amplitude_scale`. Its configuration explicitly supplies
`range_looks`, `azimuth_looks`, `phase_sign`, `reference_epoch`, and `xy_crs`.
The RSLCs must have been radiometrically calibrated and deterministically
phase-aligned to the DIFF domain. Coregistration alone is not sufficient.
Use the actual corrected RSLC source paths; this implementation does not
calculate orbit/flat-earth/DEM corrections for RSLCs. It checks full complete
multilook footprints using `MultilookGrid`, not a nearest center-pixel phase.

Each cell uses its complete footprint as the sample pool. KS amplitude
similarity selects SHP against a deterministic central sample, subject to
minimum count and support fraction. EVD or regularized EMI estimates a
referenced complex phasor. Directed linked IFG phase is
`phase_sign * angle(S_slave * conj(S_master))`. Every linked IFG is checked
against the actual GAMMA DIFF phase by circular mismatch. Invalid, unmatched
or rejected observations cannot initialize integer proposals. An identity of
source file paths, sizes, mtimes and inodes is saved and rechecked; this is
not a bytewise checksum of large SAR files.

This deliberately does not pretend that the DS covariance-derived phase is
identical to a multilooked DIFF observation. The final stochastic model is
for raw DIFF, so linked phase is used as an integer-search aid and quality
filter, not substituted as a new independent measurement. Support-limited
SHP does not extend beyond the cell. DS-only equivalent-single-mother phase
inversion with calibrated linked-phase covariance is a future algorithm.

## Densification and datum

`points.densify` consumes current S02, S03 and support products, not a second
independent target NPZ. All date, directed IFG, radar grid, reference and
coordinate metadata must agree. Raw source PS phases are verified modulo
2pi, and APS+corrected phase is compared against S02 wherever available.

For target t and anchor a, with height coefficients b and anchor absolute
residual height h_a, the identity

```
b_t*h_t - b_a*h_a = b_t*(h_t-h_a) + (b_t-b_a)*h_a
```

allows the same physical periodogram/GLS search without averaging endpoint
geometry. Linked IFG observations generate integer hypotheses for the actual
raw target-reference DIFF. At least `min_anchors` accepted local arc fits must
agree on the integer at an IFG; any conflicting integer rejects that IFG.
Target parameters are refit from raw integer-lifted DIFF with exact endpoint
geometry and S02's assumed relative covariance `2Q`. The conditional covariance
assumes the integers and reference height are correct. It is not a calibrated
linked-phase or post-APS covariance. Multiple anchors share observations;
consensus is not an independent statistical integer certification.

Temporal GLS requires a connected reference component, minimum redundancy
and a configured IFG residual RMS. The estimated residual height is removed
before temporal inversion. APS predictions at new DS targets reuse S03's
model and control-point residuals. DS targets never participate in their own
or another DS target's APS estimate. The same referenced temporal deformation
model is fit on available APS-corrected LOS observations.

The joint HDF5 output retains original PS control outputs and DS target rows,
source identities/types, status codes, conditional physical parameters and
covariance, integer/temporal diagnostics, phase and APS fields, conditional
APS variance, and modeled LOS/velocity. Rejected DS rows have no accepted
LOS series; diagnostics are retained. The result is a research deformation
product with remaining orbit and model/ambiguity errors. No vertical motion
assumption, GIS export, formal total uncertainty or production certification
is introduced. No full DePSI MHT or independent geodetic validation is claimed.

## Configuration and execution

Generate a fresh template with `pystamps -g <file>`. Set `application.workflow`
to `geodetic-psds`, configure the S01-S03 sections as before and supply the
`ds_support` and `geodetic_densification` sections. `--plan` reports missing
options. Run the entire profile or use `--dostep ds.support` and
`--dostep points.densify`. The managed executor now verifies all ancestors
of requested tasks, not merely their immediate inputs, before reuse.
Its existing global source-code signature invalidates receipts from older
software revisions. Use a new work_dir or run the entire affected range
with `--rerun` (archives existing products). Keep old files as regression
inputs. Threshold defaults are illustrative engineering controls, not
calibrated quality or significance limits.

The support stage groups targets into tiles and reads complex windows.
Densification uses per-block geometry, bounded nearest-anchor searches,
disk-backed control histories and cached temporal GLS. The per-target
search and local kriging are still Python/SciPy orchestration; end-to-end
million-point performance and equivalence to DePSI are unmeasured.
