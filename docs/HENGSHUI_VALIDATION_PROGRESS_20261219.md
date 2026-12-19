# Native pySTAMPS-GAMMA V2 Development Progress

Updated: 2026-12-19

## Development objectives

- Standalone InSAR processing from GAMMA registered SLC,
  orbit parameters and DEM.
- Unified PS/DS observation and stochastic models.
- High-precision integer ambiguity estimation.
- Joint spatial-temporal datum adjustment.
- Joint deformation, DEM error and atmospheric estimation.
- Efficient CPU/GPU processing and reduced raster I/O.
- Independent GNSS validation without parameter fitting.

## Implemented modules

- S39-S48: Native PS/DS processing and scene backend.
- R1: Unified observation model, graph and HDF5 storage.
- R2: Integer graph synchronization and joint adjustment.
- R3: Native frontend, geometry and precision validation.
- R4: Redundant-edge consistency and full-support phase linking.
- Conditional integer lattice estimation.
- Integer reliability and physical validation.
- Component synchronization.
- Spatial increment adjustment.
- Joint space-time datum estimation.
- Exact datum identifiability audit.
- Staged network-loss diagnosis.

## Hengshui validation

Observation period: 2018-01-03 to 2020-12-30.

| Metric | Result |
|---|---:|
| SAR acquisitions | 84 |
| Temporal edges | 246 |
| Spatial nodes | 68979 |
| Spatial arcs | 457264 |
| R4 split candidates | 22314 |
| R4 full-support candidates | 22276 |
| PS-reference groups | 97 |
| Joint integer factors | 19836 |
| Integer unknowns | 7968 |
| Design rank | 6956 |
| Structural nullity | 1012 |
| Integer L1 objective | 94 |
| LP lower bound | 94 |
| Nonzero residual factors | 93 |
| Certified integer coordinates | 2357 |
| Fully identifiable groups | 25 |
| Full-support datum candidates | 7821 |
| Lag-2 held-out factors | 6578 |
| Testable held-out factors | 6499 |
| Held-out coverage | 98.80% |
| Held-out integer disagreements | 24 |
| Held-out disagreement rate | 0.369% |
| HS01 selected PS | 4 |
| HS02 selected PS | 5 |
| Identifiable station date pairs | 78/3486 |
| Identifiable date blocks | 6, 7, 9, 4 |
| GNSS overlapping dates | 73 |

## Current findings

The reduced integer L1 solution reaches its certified
objective lower bound.

The station contrast reaches the structural identifiability
limit of the current observation network.

The held-out factors share linked observations and therefore
do not constitute independent external validation.

The four identifiable date blocks retain separate datums.
A continuous three-year GNSS rate comparison is not yet
available.

## Current bottlenecks

1. Seasonal spatial-temporal network fragmentation.
2. Incomplete cross-station datum connectivity.
3. Uncalibrated observation covariance.
4. Joint physical deformation and atmospheric estimation.
5. Repeated SAR raster reads.

## Next steps

1. Complete the ten-stage network-loss diagnosis.
2. Identify the first material loss of station observability.
3. Improve adaptive PS/DS observations and network construction.
4. Repeat the fixed independent GNSS validation.
5. Extend processing to the full HS01-HS02 rectangle.
6. Integrate joint physical estimation and uncertainty.
7. Consolidate the native processing pipeline and optimize I/O.

## Validation policy

GNSS observations must not be used for model selection
or parameter tuning.

Internal consistency is not equivalent to external accuracy.

Experimental candidates must not automatically replace
validated production solutions.

Large SAR, HDF5, NPZ and generated raster products remain
outside the source repository.
