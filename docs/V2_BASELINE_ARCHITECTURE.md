# pySTAMPS-GAMMA V2 Baseline Architecture

Consolidated from commit `af7e89bbc566e9dfaeeefda16929eaa8fc8f3934`.
Pre-consolidation history (V1 StaMPS compat, old 8-stage Rust crates, `rust-hdf5`,
pilot workflows, and historical `research/` scripts) is preserved on Git tag
`archive/pre-v2-baseline-af7e89b` and branch `archive/pre-v2-baseline-20261219`.

## Unified 6-Stage Workflow (`python -m pystamps.measurement` / `pystamps`)

| Stage | Artifact / Schema | Role |
|---|---|---|
| `s1_observations` | `observations.h5` (`pystamps.measurement.v1`) | Reuse Hengshui 84-scene archive (zero RSLC re-reads) or run `native_project.prepare` |
| `s2_stochastic_network` | `s2_stochastic_diagnostics.json` | **R5 active slot**: coherence-threshold sensitivity, lag/graph connectivity, nominal looks/EMI diagnostics |
| `s3_arc_and_sync` | `solutions.h5` (`pystamps.measurement.r2.v1`) | **Frozen integer core**: unified `solver.py` (`exact_temporal_propagation=True` for R4, `False` for R2) |
| `s4_full_support` | `full_support_candidates.h5` (`pystamps.measurement.r4.full_support.v1`) | Reuse cached full-support candidates; never triggers implicit RSLC reads |
| `s5_spacetime_datum` | `spacetime_datum.h5` (`pystamps.measurement.spacetime_datum.v1`) | **Frozen integer datum core**: reuse cached datum or invoke `spacetime_datum` explicitly |
| `s6_audit_and_validation` | `summary.json` | Read-only acceptance gate plus optional `diagnostics/hengshui_datum_audit.py` and `diagnostics/hengshui_network_loss.py` |

## Rust Native Extension

Root crate `pystamps_stage2_native` (`src/lib.rs`, `src/geodetic.rs`, `src/quality.rs`) builds
`pystamps.kernels._stage2_native` via PyO3 without any dependency on the archived `crates/*` packages.

## Common Commands

```bash
# Consolidated self-tests and pytest baseline
python -m pystamps.measurement selftest
pytest tests/test_measurement_v2_baseline.py

# Dry-run or execute workflow reusing existing Hengshui observations.h5
pystamps run --config config/v2_measurement_template.yaml \
  --out /path/to/run_dir \
  --reuse-archive /path/to/observations.h5 \
  --to-stage s2_stochastic_network

# Read-only promoted Hengshui audits
pystamps audit --out /path/to/audit_dir --diagnostic hengshui_datum_audit -- --selftest
pystamps audit --out /path/to/loss_dir --diagnostic hengshui_network_loss -- --selftest
```
