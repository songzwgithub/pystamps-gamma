# Regional V2 checkpoint — 2026-12-20

Validated Hengshui rectangle: 30 × 70 km, 84 acquisitions, 1692 native tiles.

| Stage | Recorded real-data result |
|---|---|
| Catalog | 1,230,071 candidates |
| Dense integer backbone | 150,984 nodes; 1,045,996 retained arcs |
| Integer convention audit | 0 spatial mismatches; 4000 sampled raw temporal conventions passed |
| Physical / APS | 143,039 valid; 112,303 APS applied; 174.00 s |
| Densification | 73,201 added; 216,240 total; 507.65 s |
| Dolphin comparison | 216,150 matches; median point RMSE 5.20 mm; rate difference RMSE 2.58 mm/yr |
| GNSS | HS01/HS02 detrended RMSE 6.16/5.80 mm; rate bias +59.17/+54.87 mm/yr under negative sign |
| Datum ties | 14 accepted; 758 groups; largest 82,968 points; 54.26 s |

These are recorded stage runs, not a fresh integrated end-to-end benchmark. Dolphin comparison is same-source and component-relative. LOS physical sign, absolute datum, independent low-resolution reference field, and post-merge external validation remain open. No claim of absolute regional accuracy.

## Entry point

From the repository root, in the pystamps-v2 environment:

```bash
python tools/regional_pipeline.py --project /path/to/new_project --config config/regional_hengshui.json --workers 8
```

Input starts at GAMMA registered SLCs and DEM, not raw SAFE products. Edit the example configuration for the actual input paths. Optional `--validate-base /path/to/dolphin` runs the existing Hengshui-specific validation on the pre-merge finalize product; it is not a generic GNSS validator. Stage logs and outputs are under `pipeline_v1`. Re-run the same command for stage-level reuse; full integer, dense and finalize have their own batch resume. Explicit `--reuse` JSON maps stage names to previously completed directories; the operator must ensure common provenance, because legacy products do not share a complete manifest. Do not reuse outputs from different acquisitions or regions. The frontend uses the standard runner, not the SSD stripe-cache runner. The latter remains available separately in the existing cache patch.

Selftests: `python tools/regional_pipeline.py --project /tmp/unused --selftest`. Nine existing stage selftests passed against the archived Phase 3 source. Integrated real-data execution and current remote branch compatibility still require verification. Output status remains `group_relative_conditional`.
