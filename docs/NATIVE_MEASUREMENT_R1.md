# Native measurement rebuild R1

R1 establishes a package-level measurement contract; it does not replace the
current `application.py`, native orbit, PS/DS or integer kernels. S67–S74 are
archived verbatim under `research/native_baseline_s67_s74/` and are not runtime
dependencies of the new package. No source cache is edited or raster reread.

## Run

`python -m pystamps.measurement selftest`

`python -m pystamps.measurement migrate --base /home/s/software/pystamps-v2-validation`

The installer invokes the second command automatically. It also records the
local git HEAD/status and snapshots selected actual local modules; does not
reset, pull, commit, push or overwrite divergent files.

## Measurement contract

- HDF5 schema `pystamps.measurement.v1`, point-major, raw radar `(x,y)` zero-based,
  coordinates EPSG:32650, dates YYYYMMDD, directed master/slave edge identity.
- `axis`: dates, pairs, train_mask, incidence. The observed complex IFG is
  master × conjugate(slave); canonical epoch phasors are conjugated and
  referenced to epoch zero, so edge phase is slave minus master of the
  canonical phasors. LOS factor is the archived negative wavelength conversion.
- `blocks`: original per-window PS and two DS supports plus both S68 PS control
  blocks. Preserve source observation lineage, support masks/indices and
  direct complex measurements, edge geometry, initial height, epoch phasor,
  validity, and selection metadata. DS phasor and direct coherence are
  alternative representations of the same acquisition samples, NOT independent.
- `catalog`: every occurrence, one canonical identity view, exact per-block
  source index. `legacy_arcs/catalog_occurrence_index` points to the exact S74
  support, never silently remaps an arc to a different overlapping tile.
- `physical_graph`: physical accepted S74 arcs only, component identities,
  redundancy and fundamental cycle residuals of the archived LOS differences.
  No virtual site edges or alignment of disconnected references. These cycle
  residuals are diagnostics, not integer certification or final displacement.
- `legacy_arcs`: original accepted/rejected S74 arc data (including APS in total
  LOS), explicitly candidate-only. Exact integer hypotheses were not archived
  by S74; they must be recomputed from original measurements in R2.
- Covariance remains explicitly uncalibrated. `linked_edge_covariance` requires
  an explicit epoch covariance; `whiten_psd` preserves rank and returns null
  constraints. No pseudo independent observations or artificial diagonal jitter.
- File SHA256 provenance included. HDF5 published by rename only after migration.

## Next consolidated delivery

R2: adapter from this store to geodetic_arc, integer_sync, conflict_branch and
correlated_network; full multi-hypothesis, correlated estimation with separate
component datums; exact endpoint geometry, calibrated stochastic model and
controlled synthetic integer tests. R3: native front end and unified CLI from
RSLC to product, Aletsch replay, longer Hengshui/Cangzhou regression and held-out
geodetic validation. These are subsequent implementation goals, not R1 claims.
