from __future__ import annotations

import argparse
import json
import os
import subprocess
from importlib.resources import files as resource_files
from pathlib import Path

from pystamps.compat.legacy import discover_legacy_commands
from pystamps.config import ConfigError, RunConfig, load_config
from pystamps.input_contracts import describe_stage_inputs, parse_stage_spec
from pystamps.kernels import describe_backend_matrix
from pystamps.notebooks.dataset_inspection import inspect_stage1_inputs
from pystamps.native import native_binary_command
from pystamps.workflows.stamps import (
    ensure_stage1_dataset,
    run_pipeline,
)
from pystamps.pipeline.types import PipelineContext
from pystamps.project_paths import (
    ProjectPathError,
    export_project_paths,
    print_project_paths,
    resolve_project_paths,
)
from pystamps.status import collect_status
from pystamps.verify import comparison_failure_payload, verify_run_against_golden


def _native_binary_command() -> tuple[list[str], Path | None]:
    return native_binary_command()


def _run_native_pipeline(
    args: argparse.Namespace,
    run_config: RunConfig,
) -> list[dict[str, object]]:
    command, cwd = _native_binary_command()
    command.extend(
        [
            "run",
            "--dataset",
            str(Path(args.dataset).resolve()),
            "--start-step",
            str(args.start_step),
            "--end-step",
            str(args.end_step),
        ]
    )
    if args.dry_run:
        command.append("--dry-run")

    backend = str(getattr(run_config.runtime, "backend", "auto"))
    command.extend(["--backend", backend])

    stage2_kernel_backend = str(getattr(run_config.runtime, "stage2_kernel_backend", "auto"))
    command.extend(["--stage2-kernel-backend", stage2_kernel_backend])

    command.extend(["--io-workers", str(run_config.runtime.io_workers)])
    command.extend(["--cpu-workers", str(run_config.runtime.cpu_workers)])
    stage2_native_threads = str(getattr(run_config.runtime, "stage2_native_threads", 0))
    command.extend(["--stage2-native-threads", stage2_native_threads])

    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip() or f"exit code {completed.returncode}"
        raise SystemExit(f"Rust execution failed: {detail}")

    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit("Rust execution returned malformed JSON payload") from exc


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pystamps", description="StaMPS-compatible GAMMA SBAS/InSAR processing runtime")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "YAML/JSON config file. If omitted, "
            "pySTAMPS searches the current directory."
        ),
    )

    # === LOCAL_CONFIG_GENERATOR_V2 ===
    parser.add_argument(
        "-g",
        "--generate-config",
        nargs="?",
        const="pystamps.yaml",
        default=None,
        metavar="FILE",
        help=(
            "Generate a production configuration in the current "
            "directory. Default: ./pystamps.yaml"
        ),
    )
    parser.add_argument(
        "--force-config",
        action="store_true",
        help=(
            "Overwrite an existing generated configuration."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=False,
    )

    run_parser = subparsers.add_parser("run", help="Run pipeline stages")
    run_parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            "pySTAMPS work directory. "
            "Priority: CLI > config paths.work_dir > current directory."
        ),
    )
    run_parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=(
            "GAMMA source-data directory. "
            "Priority: CLI > config paths.data_dir > work_dir parent."
        ),
    )
    run_parser.add_argument("--start-step", type=int, default=None)
    run_parser.add_argument("--end-step", type=int, default=None)
    run_parser.add_argument("--workflow", default="stamps-sbas", choices=["stamps-sbas"])
    run_parser.add_argument("--from-task", default=None)
    run_parser.add_argument("--to-task", default=None)
    plan_parser = subparsers.add_parser("plan", help="Show named workflow tasks")
    plan_parser.add_argument("--workflow", default="stamps-sbas", choices=["stamps-sbas"])
    plan_parser.add_argument("--from-task", default=None)
    plan_parser.add_argument("--to-task", default=None)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--io-workers", type=int, default=None)
    run_parser.add_argument("--cpu-workers", type=int, default=None)

    status_parser = subparsers.add_parser("status", help="Inspect stage progress in dataset")
    status_parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            "Dataset/work directory. "
            "Defaults to config paths.work_dir or current directory."
        ),
    )

    verify_parser = subparsers.add_parser("verify", help="Verify run outputs against golden outputs")
    verify_parser.add_argument("--run", type=str, required=True)
    verify_parser.add_argument("--golden", type=str, required=True)

    legacy_parser = subparsers.add_parser("list-legacy", help="List discoverable legacy scripts")
    legacy_parser.add_argument(
        "--stamps-root",
        type=str,
        default=None,
        help="Explicit StaMPS checkout root. Defaults to $STAMPS_ROOT when set.",
    )

    describe_parser = subparsers.add_parser(
        "describe-inputs",
        help="Describe the logical inputs required by one stage or all stages",
    )
    describe_parser.add_argument(
        "--stage",
        type=str,
        default="all",
        help="Stage number, comma-separated stage numbers, or 'all'",
    )
    describe_parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional dataset root for a real Stage-1 input check",
    )
    describe_parser.add_argument(
        "--patch",
        type=str,
        default="PATCH_1",
        help="Patch name used with --dataset for Stage-1 checks",
    )
    subparsers.add_parser(
        "describe-backends",
        help="Describe registered kernel backends and current backend coverage",
    )

    from pystamps.workflows.adaptive_cli import register_adaptive_commands
    register_adaptive_commands(subparsers)
    from pystamps.workflows.final_cli import register_final_commands
    register_final_commands(subparsers)
    from pystamps.workflows.application import register_application_commands
    register_application_commands(subparsers)

    return parser.parse_args()




# === LOCAL_CONFIG_HELPERS_V2 ===

_LOCAL_CONFIG_CANDIDATES = (
    "pystamps.yaml",
    "pystamps.yml",
    "production.yaml",
    "production.yml",
)


def _packaged_production_config_text() -> str:
    """Read production.yaml installed inside the pySTAMPS package."""

    resource = (
        resource_files("pystamps")
        .joinpath("data")
        .joinpath("production.yaml")
    )

    try:
        return resource.read_text(
            encoding="utf-8"
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            "Installed pySTAMPS package does not contain "
            "pystamps/data/production.yaml."
        ) from exc


def _generate_local_config(
    destination: str | Path = "pystamps.yaml",
    *,
    force: bool = False,
) -> Path:

    target = Path(
        destination
    ).expanduser()

    if not target.is_absolute():
        target = (
            Path.cwd()
            / target
        )

    target = target.resolve()

    if target.suffix.lower() not in {
        ".yaml",
        ".yml",
    }:
        raise SystemExit(
            "Generated config filename must end in "
            ".yaml or .yml"
        )

    if (
        target.exists()
        and not force
    ):
        raise SystemExit(
            f"Configuration already exists: {target}\n"
            "Use --force-config to overwrite it."
        )

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    text = (
        _packaged_production_config_text()
    )

    tmp = target.with_name(
        target.name + ".tmp"
    )

    tmp.write_text(
        text,
        encoding="utf-8",
    )

    tmp.replace(
        target
    )

    return target


def _resolve_config_path(
    explicit: str | Path | None,
    *,
    cwd: str | Path | None = None,
) -> Path | None:

    current = (
        Path(cwd).expanduser().resolve()
        if cwd is not None
        else Path.cwd().resolve()
    )

    if explicit:
        p = Path(
            explicit
        ).expanduser()

        if not p.is_absolute():
            p = (
                current
                / p
            )

        return p.resolve()

    for name in _LOCAL_CONFIG_CANDIDATES:
        candidate = (
            current
            / name
        )

        if candidate.is_file():
            return candidate.resolve()

    return None


def _cmd_generate_config(
    destination: str,
    *,
    force: bool,
) -> int:

    target = _generate_local_config(
        destination,
        force=force,
    )

    cwd = Path.cwd().resolve()

    print(
        "============================================================"
    )
    print(
        "pySTAMPS CONFIG GENERATED"
    )
    print(
        "============================================================"
    )
    print(
        f"config   : {target}"
    )
    print(
        f"work_dir : {cwd}"
    )
    print(
        f"data_dir : {cwd.parent}"
    )
    print()
    print(
        "Next:"
    )
    print(
        "  pystamps run --start-step 1 --end-step 8"
    )
    print(
        "============================================================"
    )

    return 0


def _load_run_config(path: str | None) -> RunConfig:
    try:
        return load_config(path)
    except ConfigError as exc:
        raise SystemExit(f"Config error: {exc}") from exc


def _cmd_status(dataset: str) -> int:
    status = collect_status(dataset)
    payload = {
        "dataset": str(status.dataset),
        "merged_stage": status.merged_stage,
        "patches": [{"patch": p.patch, "stage": p.stage} for p in status.patch_statuses],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace, run_config: RunConfig) -> int:
    if args.io_workers is not None:
        run_config.runtime.io_workers = args.io_workers
    if args.cpu_workers is not None:
        run_config.runtime.cpu_workers = args.cpu_workers

    backend = str(
        getattr(
            run_config.runtime,
            "backend",
            "auto",
        )
    ).strip().lower()

    if (
        backend == "native"
        and bool(run_config.gacos.enabled)
        and args.end_step >= 7
        and args.start_step <= 8
    ):
        raise SystemExit(
            "Config error: GACOS correction for Stage 7/8 "
            "requires Python pipeline orchestration. "
            "Set runtime.backend to auto, threads, processes, "
            "or gpu."
        )

    # === STAGE1_AUTO_PREP_CLI_V1 ===
    context = PipelineContext(
        dataset_root=Path(args.dataset).resolve(),
        run_config=run_config,
        start_step=args.start_step,
        end_step=args.end_step,
        dry_run=args.dry_run,
    )

    from pystamps.workflow_settings import (
        apply_stamps_parameters, execution_environment, check_pending_parameters,
        pending_parameter_step, advance_pending_parameters,
    )
    requested_parameters = any(v is not None for v in run_config.stamps_parameters.values())
    if requested_parameters or pending_parameter_step(context.dataset_root) is not None:
        if backend == "native" or not run_config.runtime.validate_stage_provenance:
            raise SystemExit("Config error: managed StaMPS parameter overrides require Python orchestration and validate_stage_provenance=true")
    check_pending_parameters(context.dataset_root, args.start_step, args.end_step)
    os.environ.update(execution_environment(run_config.runtime_tuning))
    ensure_stage1_dataset(context)
    apply_stamps_parameters(context.dataset_root, run_config.stamps_parameters,
        args.start_step, dry_run=args.dry_run, gacos_enabled=run_config.gacos.enabled,
        deramp_enabled=run_config.post_unwrap_deramp.enabled)

    if backend == "native":
        payload = _run_native_pipeline(
            args,
            run_config,
        )
        print(
            json.dumps(
                payload,
                indent=2,
            )
        )
        return (
            1
            if any(
                result["status"] == "failed"
                for result in payload
            )
            else 0
        )

    report = run_pipeline(context)
    payload = [
        {
            "stage": r.stage_id,
            "scope": r.scope,
            "target": r.target,
            "status": r.status,
            "details": r.details,
            "duration_sec": r.duration_sec,
        }
        for r in report.results
    ]
    print(json.dumps(payload, indent=2))

    if not args.dry_run and not report.failures:
        advance_pending_parameters(context.dataset_root, args.start_step, args.end_step)
    return 1 if report.failures else 0


def _cmd_verify(run: str, golden: str, run_config: RunConfig) -> int:
    report = verify_run_against_golden(run, golden, run_config.tolerance)
    payload = {
        "ok": report.ok,
        "checked": len(report.comparisons),
        "failed": [comparison_failure_payload(c) for c in report.comparisons if not c.ok],
    }
    print(json.dumps(payload, indent=2))
    return 0 if report.ok else 1


def _resolve_stamps_root(stamps_root: str | None) -> str:
    if stamps_root:
        return stamps_root
    env_root = os.environ.get("STAMPS_ROOT")
    if env_root:
        return env_root
    raise SystemExit("Config error: list-legacy requires --stamps-root or STAMPS_ROOT")


def _cmd_list_legacy(stamps_root: str | None) -> int:
    commands = discover_legacy_commands(_resolve_stamps_root(stamps_root))
    print(json.dumps([str(path) for path in commands], indent=2))
    return 0


def _cmd_describe_inputs(stage: str, dataset: str | None, patch: str) -> int:
    try:
        stages = parse_stage_spec(stage)
    except ValueError as exc:
        raise SystemExit(f"Config error: {exc}") from exc

    payload: dict[str, object] = {
        "stages": describe_stage_inputs(stage),
    }
    if dataset is not None and 1 in stages:
        summary = inspect_stage1_inputs(dataset, patch_name=patch)
        payload["stage1_dataset_check"] = {
            "dataset": Path(dataset).name or str(dataset),
            "patch": patch,
            "metadata_mode": summary["metadata_mode"],
            "overview": summary["overview_rows"],
            "consistency": summary["consistency_rows"],
            "warnings": summary["warnings"],
        }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_describe_backends() -> int:
    print(json.dumps(describe_backend_matrix(), indent=2))
    return 0


def main() -> int:
    args = _parse_args()

    # pystamps -g
    if getattr(
        args,
        "generate_config",
        None,
    ) is not None:
        return _cmd_generate_config(
            args.generate_config,
            force=bool(
                getattr(
                    args,
                    "force_config",
                    False,
                )
            ),
        )

    if args.command is None:
        raise SystemExit(
            "No command specified. "
            "Use 'pystamps -g' to generate ./pystamps.yaml "
            "or run 'pystamps run'."
        )

    if args.command == "process":
        from pystamps.workflows.application import run_application_command
        try:
            return run_application_command(args)
        except (ValueError, TypeError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Application error: {exc}") from exc

    if args.command in {"hybrid-fuse", "v2-acceptance"}:
        from pystamps.workflows.final_cli import run_final_command
        return run_final_command(args)

    if args.command in {"control-estimate", "ds-link", "geodetic-arcs", "geodetic-network", "geodetic-aps", "geodetic-support", "geodetic-densify"}:
        from pystamps.workflows.adaptive_cli import run_adaptive_command
        return run_adaptive_command(args)

    from pystamps.workflows.catalog import resolve_steps, select_tasks
    try:
        if args.command == "plan":
            from dataclasses import asdict
            tasks = select_tasks(args.workflow, args.from_task, args.to_task)
            print(json.dumps([asdict(task) for task in tasks], indent=2))
            return 0
        if args.command == "run":
            args.start_step, args.end_step = resolve_steps(
                args.start_step, args.end_step, args.from_task, args.to_task, args.workflow
            )
    except ValueError as exc:
        raise SystemExit(f"Workflow error: {exc}") from exc

    resolved_config = _resolve_config_path(
        args.config
    )

    if resolved_config is not None:
        args.config = str(
            resolved_config
        )

        if args.command in {
            "run",
            "status",
        }:
            print(
                f"[CONFIG] {resolved_config}",
                flush=True,
            )
    else:
        args.config = None

    run_config = _load_run_config(
        args.config
    )

    resolved_paths = None

    if args.command in {
        "run",
        "status",
    }:
        try:
            resolved_paths = resolve_project_paths(
                config_path=args.config,
                cli_work_dir=getattr(
                    args,
                    "dataset",
                    None,
                ),
                cli_data_dir=getattr(
                    args,
                    "data_dir",
                    None,
                ),
                strict_gamma=False,
            )
        except ProjectPathError as exc:
            raise SystemExit(
                f"Project path error: {exc}"
            ) from exc

        args.dataset = str(
            resolved_paths.work_dir
        )

        export_project_paths(
            resolved_paths
        )

        if args.command == "run":
            print_project_paths(
                resolved_paths
            )

    if args.command == "status":
        return _cmd_status(args.dataset)
    if args.command == "run":
        return _cmd_run(args, run_config)
    if args.command == "verify":
        return _cmd_verify(args.run, args.golden, run_config)
    if args.command == "list-legacy":
        return _cmd_list_legacy(args.stamps_root)
    if args.command == "describe-inputs":
        return _cmd_describe_inputs(args.stage, args.dataset, args.patch)
    if args.command == "describe-backends":
        return _cmd_describe_backends()

    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
