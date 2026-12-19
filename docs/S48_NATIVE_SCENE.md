# S48 bounded autonomous RSLC-to-point workflow

`python -m pystamps.workflows.native_scene --help`

Requires the S43/S45/S46 modules. Takes aligned RSLC + orbit parameters + a 9x1 radar DEM. One tile read, no S43 all-candidate inversion, S45 frozen PS seed/densify, S46 direct 27x3 DS with fixed PS controls, all tiers independently geocoded. No external InSAR runtime, candidate inventory, baseline, lookup table or comparison product required. Optional comparison is read only after the product is complete. A failed stage leaves INCOMPLETE in the output directory. Use a fresh directory to rerun.

This is a bounded integration candidate (3–30 acquisitions, <=250000 raw pixels, <=6000 PS candidates, <=2000 seed cap). It is not full joint adjustment, large-area tiling, Sentinel-1 raw SLC coregistration, EMI long-stack production, or S38 GLS. Linear trend protected. Tier 1 is PS seed quality; tier 2 is PS/DS candidate only. Do not equate tiers to validated absolute accuracy. The S43/S46 standalone entry points retain their previous defaults.

Tests exercise stage identity, single-read reuse, strict PS retention, tier separation, output and optional comparison. Real orbit/MCF integration requires the Aletsch RSLC dataset and is not exercised by synthetic tests.
