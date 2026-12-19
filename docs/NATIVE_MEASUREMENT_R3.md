# R3 native end-to-end candidate workflow

This version adds a general bounded raw-RSLC front end to the R1 observation
store and the existing R2 solver. It does not replace the legacy CLI or publish
validated deformation. No external InSAR executable is used after registered
GAMMA RSLC, reference orbit and aligned radar DEM are supplied.

```
python -m pystamps.measurement.r3_cli run project.json --out /new/project
python -m pystamps.measurement.r3_cli audit --solution /previous/solutions.h5 --out /new/quality
```

Config JSON: `rslc_dir`, `dem`, `reference` (YYYYMMDD), `dem_looks_yx`
(`[1,1]` for full resolution or e.g. `[1,9]` for a verified multilooked radar
DEM), `window` (zero-based range, azimuth, width, height), optional `dates`
(otherwise all chronological RSLC filenames), `expected_dates`, `tile`
(default `[320,128]`), `device` (`cpu` or `gpu`), `batch`, `cell_m`, `radius_m`,
`max_arcs`, `max_tiles`, `crs`. Requires a finite complete DEM tile and 25–300
unique acquisitions; complete-case support and the existing R2 linear-model
local integer candidate search remain limitations. DEM dimensions are checked
exactly; coarse height is piecewise constant initial height only. A single
read per acquisition per tile is shared by PS and DS; overlaps are necessary
for support halos and exact source identities are preserved in HDF5.

Optional `compare` is a prior same-grid point_deformation.h5, compared only
on common PS identities, within the new physical component and a deterministic
common spatial/time reference. It is not independent truth. `truth` is an
independently surveyed LOS CSV with radar_x,radar_y,date,los_mm (same point
support, actual acquisition dates and R2 LOS convention). No nearest-pixel
substitution, interpolation or fitted offsets/slopes. Only pairs of matched
points in the same component enter validation. `external_correction` is an NPZ
with exact solution axes dates,radar_xy,kind and additive los_error_mm (N,T)
in the same physical LOS sign convention; the fixed prior is differenced to
the physical component reference and initial date, with no fitted scale.

The QA output retains both Direct and linked products, original total LOS,
conditional height-estimated LOS and proxy standard deviations. Optional
external correction is separate. Neither an internal residual nor an external
comparison automatically selects a correction or promotes an output. Integer
ambiguity probability, stochastic model, cross-component datum and separation
of APS/orbit/DEM/scattering signals remain explicit release blockers. The
solver is bounded multi-seed search, not certified global ILS; adaptive
long-stack/missing-date support and scalable whole-scene scheduling are later
engineering work. The native CLI is an additional entry point, not a change to
existing pystamps run commands.
