"""Unified CLI entry point for pySTAMPS-GAMMA V2 measurement workflows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sp_run = sub.add_parser("run", help="Run or resume the unified 6-stage V2 workflow")
    sp_run.add_argument("--config", type=Path, required=True, help="YAML or JSON config file")
    sp_run.add_argument("--out", type=Path, required=True, help="Workflow output directory")
    sp_run.add_argument("--from-stage", default=None)
    sp_run.add_argument("--to-stage", default=None)
    sp_run.add_argument("--force", action="store_true")
    sp_run.add_argument("--dry-run", action="store_true")
    sp_run.add_argument("--reuse-archive", type=Path, default=None)
    sp_run.add_argument("--reuse-solution", type=Path, default=None)
    sp_run.add_argument("--reuse-full-support", type=Path, default=None)
    sp_run.add_argument("--reuse-datum", type=Path, default=None)

    sp_st = sub.add_parser("status", help="Show stage statuses and artifact fingerprints")
    sp_st.add_argument("--out", type=Path, required=True)

    sp_mig = sub.add_parser("migrate", help="Migrate S68/S73/S74 caches into R1 observations.h5")
    sp_mig.add_argument("--base", type=Path, required=True)
    sp_mig.add_argument("--out", type=Path, default=None)
    sp_mig.add_argument("--control", type=Path, default=None)
    sp_mig.add_argument("--tiles", type=Path, default=None)
    sp_mig.add_argument("--arcs", type=Path, default=None)

    sp_sol = sub.add_parser("solve", help="Run unified solver (R4 default, R2 optional)")
    sp_sol.add_argument("--archive", type=Path, required=True)
    sp_sol.add_argument("--out", type=Path, required=True)
    sp_sol.add_argument("--mode", choices=("r4", "r2"), default="r4")
    sp_sol.add_argument("--representation", choices=("both", "direct", "linked"), default="linked")

    sp_aud = sub.add_parser("audit", help="Read-only acceptance audit or promoted Hengshui audits")
    sp_aud.add_argument("--solution", type=Path, default=None)
    sp_aud.add_argument("--out", type=Path, required=True)
    sp_aud.add_argument("--compare", type=Path, default=None)
    sp_aud.add_argument("--truth", type=Path, default=None)
    sp_aud.add_argument("--correction", type=Path, default=None)
    sp_aud.add_argument("--diagnostic", choices=("hengshui_datum_audit", "hengshui_network_loss"), default=None)
    sp_aud.add_argument("diagnostic_args", nargs=argparse.REMAINDER)

    sp_r5 = sub.add_parser("r5-diagnose", help="R5 zero-raster-read diagnostics & A/B covariance calibration")
    sp_r5.add_argument("--archive", type=Path, required=True, help="Existing observations.h5 (pystamps.measurement.v1)")
    sp_r5.add_argument("--out", type=Path, required=True, help="Output directory for JSON/CSV diagnostics")
    sp_r5.add_argument("--thresholds", default="0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55")
    sp_r5.add_argument("--min-bin-samples", type=int, default=30)

    sp_r5p = sub.add_parser("r5-plan-pairs", help="Plan calendar-aware multi-timescale temporal baseline graph")
    sp_r5p.add_argument("--archive", type=Path, required=True, help="Existing observations.h5 (reads axis/dates only)")
    sp_r5p.add_argument("--out", type=Path, required=True, help="Output JSON summary & pairs file")
    sp_r5p.add_argument("--short-lags", default="1,2,3")
    sp_r5p.add_argument("--target-days", default="180,365")
    sp_r5p.add_argument("--tol-days", type=float, default=36.0)
    sp_r5p.add_argument("--max-bridges-per-epoch", type=int, default=2)
    sp_r5p.add_argument("--holdout-lag", type=int, default=2)

    sp_test = sub.add_parser("selftest", help="Run consolidated measurement selftests")
    sp_test.add_argument("--core-only", action="store_true", help="Skip frozen lattice/datum selftests")

    sp = sub.add_parser("local-postprocess", help="Run R71 candidate from a local mosaic")
    sp.add_argument("--config", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp = sub.add_parser("regional-precheck", help="Geometry and PS identity diagnostics")
    sp.add_argument("--tiles", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--root-radar", nargs=2, type=int, action="append", default=[])
    sp = sub.add_parser("local-mosaic", help="Build local mosaic from cached physical tiles")
    sp.add_argument("--config", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp = sub.add_parser("local-workflow", help="Run or resume cached local processing")
    sp.add_argument("--config", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.command == "local-workflow":
        from .local_workflow import run
        run(args.config,args.out,args.resume)
        return 0
    if args.command == "local-mosaic":
        from .local_mosaic import run
        run(args.config,args.out)
        return 0
    if args.command == "local-postprocess":
        from .local_pipeline import run
        run(args.config,args.out)
        return 0
    if args.command == "regional-precheck":
        from .regional_precheck import run
        run(args.tiles,args.out,args.root_radar)
        return 0

    if args.command == "selftest":
        from .workflow import run_selftest

        run_selftest(include_frozen=not args.core_only)
        return 0

    if args.command == "status":
        from .workflow import inspect_status

        print(json.dumps(inspect_status(args.out), indent=2, ensure_ascii=False))
        return 0

    if args.command == "run":
        from .workflow import MeasurementWorkflow, load_workflow_config

        cfg = load_workflow_config(args.config)
        wf = MeasurementWorkflow(cfg, args.out)
        wf.run(
            from_stage=args.from_stage,
            to_stage=args.to_stage,
            force=args.force,
            dry_run=args.dry_run,
            reuse_archive=args.reuse_archive,
            reuse_solution=args.reuse_solution,
            reuse_full_support=args.reuse_full_support,
            reuse_datum=args.reuse_datum,
        )
        return 0

    if args.command == "migrate":
        from .store import migrate

        out = args.out or args.base / ("native_measurement_r1_" + time.strftime("%Y%m%d_%H%M%S") + ".h5")
        migrate(args.base, out, control=args.control, tiles=args.tiles, arcs=args.arcs)
        return 0

    if args.command == "solve":
        from .solver import run as solve_run

        reps = ("direct", "linked") if args.representation == "both" else (args.representation,)
        solve_run(args.archive, args.out, representations=reps, exact_temporal_propagation=(args.mode == "r4"))
        return 0

    if args.command == "audit":
        if args.diagnostic:
            from .workflow import run_diagnostic_script

            extra = list(args.diagnostic_args)
            if extra and extra[0] == "--":
                extra = extra[1:]
            if "--out" not in extra:
                extra.extend(["--out", str(args.out)])
            return run_diagnostic_script(args.diagnostic, extra)
        if args.solution is None:
            p.error("--solution is required unless --diagnostic is set")
        from .acceptance import audit

        audit(
            args.solution,
            args.out,
            compare=args.compare,
            truth=args.truth,
            correction=args.correction,
        )
        return 0

    if args.command == "r5-diagnose":
        from .stochastic_r5 import run_r5_diagnostics

        thr = tuple(float(x.strip()) for x in args.thresholds.split(",") if x.strip())
        run_r5_diagnostics(args.archive, args.out, thresholds=thr, min_bin_samples=args.min_bin_samples)
        return 0

    if args.command == "r5-plan-pairs":
        import h5py
        from .store import read_axis
        from .stochastic_r5 import _atomic_json, build_multiscale_temporal_pairs

        with h5py.File(args.archive, "r") as h:
            ax = read_axis(h)
        short = tuple(int(x.strip()) for x in args.short_lags.split(",") if x.strip())
        targets = tuple(float(x.strip()) for x in args.target_days.split(",") if x.strip())
        plan = build_multiscale_temporal_pairs(
            ax.dates,
            short_lags=short,
            target_days=targets,
            tol_days=args.tol_days,
            max_bridges_per_epoch=args.max_bridges_per_epoch,
            holdout_lag=args.holdout_lag,
            wavelength_m=ax.wavelength_m,
        )
        payload = {
            "schema": plan["schema"],
            "summary": plan["summary"],
            "dates": plan["dates"].tolist(),
            "pairs": plan["pairs"].tolist(),
            "train_mask": plan["train_mask"].tolist(),
            "is_bridge": plan["is_bridge"].tolist(),
            "temporal_baseline_days": plan["temporal_baseline_days"].tolist(),
        }
        _atomic_json(args.out, payload)
        print(json.dumps(plan["summary"], indent=2, ensure_ascii=False))
        return 0

    p.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
