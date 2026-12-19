"""Unified CLI entry point for pySTAMPS-GAMMA V2 Baseline.

Routes workflow commands (run, status, migrate, solve, audit, selftest)
directly to pystamps.measurement.__main__ while retaining lightweight
inspection commands (describe-backends, describe-inputs).
Legacy V1 StaMPS commands are archived on branch archive/pre-v2-baseline-20261219.
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    v2_commands = {"run", "status", "migrate", "solve", "audit", "selftest", "r5-diagnose", "r5-plan-pairs", "local-postprocess", "regional-precheck", "local-mosaic", "local-workflow"}
    if args and args[0] in v2_commands:
        from pystamps.measurement.__main__ import main as measurement_main

        return int(measurement_main(args))

    p = argparse.ArgumentParser(
        prog="pystamps",
        description="pySTAMPS-GAMMA V2 unified CLI (measurement baseline)",
    )
    sub = p.add_subparsers(dest="command", required=True)
    for cmd, desc in (
        ("run", "Run or resume the unified 6-stage V2 workflow (delegates to pystamps.measurement)"),
        ("status", "Show workflow stage statuses and fingerprints"),
        ("migrate", "Migrate S68/S73/S74 caches into R1 observations.h5"),
        ("solve", "Run unified solver (R4 default, R2 optional)"),
        ("audit", "Read-only acceptance audit or promoted Hengshui diagnostics"),
        ("selftest", "Run consolidated measurement selftests"),
        ("r5-diagnose", "R5 zero-raster-read diagnostics & A/B covariance calibration"),
        ("r5-plan-pairs", "Plan calendar-aware multi-timescale temporal baseline graph"),
        ("local-postprocess", "Run local mosaic APS candidate and audit"),
        ("regional-precheck", "Audit regional geometry and PS identities"),
        ("describe-backends", "Report available Python/Rust/GPU compute backends"),
    ):
        sub.add_parser(cmd, help=desc)

    sp_in = sub.add_parser("describe-inputs", help="Describe stage input contract (legacy metadata)")
    sp_in.add_argument("--stage", required=True)
    sp_in.add_argument("--dataset", default=None)
    sp_in.add_argument("--patch", default=None)

    parsed = p.parse_args(args)
    if parsed.command == "describe-backends":
        from pystamps.kernels import describe_backend_matrix

        print(json.dumps(describe_backend_matrix(), indent=2, ensure_ascii=False))
        return 0
    if parsed.command == "describe-inputs":
        from pystamps.input_contracts import describe_stage_inputs, parse_stage_spec

        stage_id = parse_stage_spec(parsed.stage)
        print(json.dumps(describe_stage_inputs(stage_id), indent=2, ensure_ascii=False))
        return 0

    from pystamps.measurement.__main__ import main as measurement_main

    return int(measurement_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
