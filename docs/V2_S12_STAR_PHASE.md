# S12: full-resolution GAMMA deterministic phase correction

Generate a model from a verified 1x1 co-registered radar DEM (big-endian
float32 ellipsoidal height) and an explicit same-grid byte validity mask
(1 valid, 0 invalid). `tools/prepare_gamma_star_phase.py --help` exposes the
GAMMA commands and source path overrides. The geometry epoch is the actual
co-registration reference, not necessarily the time-series datum. The tool
runs `create_offset` and `phase_sim_orb` with 1x1 looks, for N-1 reference-star
pairs and at least one independently simulated non-star IFG (three by
 default). Phase rasters are retained on disk, not all read into RAM.

```yaml
ds_support:
  method: footprint_emi_full
  max_ks: null
  phase_aligned: false             # raw RSLC; do not correct twice
  phase_manifest: phase_model/manifest.json
  phase_sign: -1                  # GAMMA master*conj(slave) convention
  max_star_closure_rad: 0.3
  max_mismatch_rad: 0.3
  min_match_fraction: 0.75
```

The manifest is relative to the YAML file; it binds all model rasters, DEM,
validity mask, ordered source dates, grid dimensions, co-registration reference
and source metadata identity. Input receipts include every listed file. No
phase simulation is fitted to DIFF. The corrected complex values are computed
in bounded reading windows (`S_j exp(+i p_j)` in this GAMMA convention).
There is no full-scene corrected RSLC output. Before linking, require a complete
valid DEM and raw RSLC footprint, independent simulated closure and full-look
complex-sum agreement against the actual directed DIFF. The later linked
phase QC and physical/temporal inversion are unchanged. New HDF5 fields:
`phase_qc_pass`, `phase_qc_max_cycle_rad`, `phase_qc_match_fraction`; status 5
means deterministic phase QC failed. Densification verifies the phase model
identity and geometry epoch against the control network. Legacy externally
corrected mode remains unchanged (`phase_aligned: true`, manifest null).

The source/model identities use file metadata, not content hashing of SAR
rasters. The user must verify DEM geometry, height datum, support mask and
GAMMA phase convention. This module does not perform new DEM registration or
fill missing elevations. The prior test DEM was filled only at tested target
footprints, not a fully validated scene-wide DEM.

Aletsch prior experiment: 240/240 target phase-compatible, median absolute
DIFF residual 0.0138545 rad, P95 0.0375205 rad, 169 EMI supports and 161 new
multilook points plus 45 controls. Compare against original numerical HDF5
products in migration replay. Independent accuracy, long-stack I/O and
scene-wide DEM coverage remain separate validation tasks.
