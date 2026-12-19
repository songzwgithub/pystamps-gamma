"""Unified V2 measurement workflow orchestrator (R1-R4 baseline, R5-ready).

Uses existing verified HDF5 contracts as the single data bus between stages:
  s1_observations         -> pystamps.measurement.v1
  s2_stochastic_network   -> R5 read-only diagnostics JSON
  s3_arc_and_sync         -> pystamps.measurement.r2.v1 (unified solver.py; frozen core)
  s4_full_support         -> pystamps.measurement.r4.full_support.v1 (reuse cached HDF5)
  s5_spacetime_datum      -> pystamps.measurement.spacetime_datum.v1 (frozen core; reuse)
  s6_audit_and_validation -> read-only acceptance & promoted Hengshui audits

No global thread env-var mutation on import. No hardcoded user paths.
No GNSS fitting or parameter selection inside the workflow.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .model import require
from .store import SCHEMA as ARCHIVE_SCHEMA
from .store import emit, read_axis, stats

STAGE_ORDER: tuple[str, ...] = (
    "s1_observations",
    "s2_stochastic_network",
    "s3_arc_and_sync",
    "s4_full_support",
    "s5_spacetime_datum",
    "s6_audit_and_validation",
)

STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "s1_observations": (),
    "s2_stochastic_network": ("s1_observations",),
    "s3_arc_and_sync": ("s1_observations", "s2_stochastic_network"),
    "s4_full_support": ("s1_observations", "s3_arc_and_sync"),
    "s5_spacetime_datum": ("s1_observations", "s3_arc_and_sync", "s4_full_support"),
    "s6_audit_and_validation": ("s3_arc_and_sync",),
}

STATE_SCHEMA = "pystamps.measurement.workflow.v1"
SOLUTION_SCHEMA = "pystamps.measurement.r2.v1"
FULL_SUPPORT_SCHEMA = "pystamps.measurement.r4.full_support.v1"
DATUM_SCHEMA = "pystamps.measurement.spacetime_datum.v1"
DEFAULT_COHERENCE_THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _file_identity(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {
        "path": str(path.resolve()),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_workflow_config(path: str | Path) -> dict[str, Any]:
    """Load JSON or YAML workflow config without guessing missing sections."""
    p = Path(path).expanduser().resolve()
    require(p.is_file(), f"workflow config not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to read YAML configs; install PyYAML or pass a .json config"
            ) from exc
        data = yaml.safe_load(text)
    require(isinstance(data, dict), "workflow config must decode to a mapping")
    return data


def _validate_archive(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"observation archive not found: {path}")
    with h5py.File(path, "r") as h:
        require(
            h.attrs.get("schema") == ARCHIVE_SCHEMA,
            f"unexpected archive schema: {h.attrs.get('schema')!r} (expected {ARCHIVE_SCHEMA})",
        )
        require(
            h.attrs.get("status") == "complete_observation_migration",
            f"archive incomplete: status={h.attrs.get('status')!r}",
        )
        ax = read_axis(h)
        n_blocks = len(h["blocks"]) if "blocks" in h else 0
        n_occ = int(len(h["catalog/radar_xy"])) if "catalog/radar_xy" in h else 0
        n_arcs = int(len(h["legacy_arcs/edges"])) if "legacy_arcs/edges" in h else 0
        n_arc_nodes = (
            int(len(h["legacy_arcs/catalog_occurrence_index"]))
            if "legacy_arcs/catalog_occurrence_index" in h
            else 0
        )
        return {
            "schema": ARCHIVE_SCHEMA,
            "dates": int(ax.T),
            "date_start": str(ax.dates[0]),
            "date_end": str(ax.dates[-1]),
            "temporal_edges": int(ax.E),
            "train_edges": int(ax.train.sum()),
            "holdout_edges": int((~ax.train).sum()),
            "wavelength_m": float(ax.wavelength_m),
            "blocks": int(n_blocks),
            "catalog_occurrences": n_occ,
            "graph_nodes": n_arc_nodes,
            "graph_arcs": n_arcs,
            "covariance_status": str(h.attrs.get("covariance_status", "unknown")),
        }


def _validate_solution(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"solution archive not found: {path}")
    with h5py.File(path, "r") as h:
        require(
            h.attrs.get("schema") == SOLUTION_SCHEMA,
            f"unexpected solution schema: {h.attrs.get('schema')!r}",
        )
        require(
            h.attrs.get("status") == "complete_candidate_adjustment",
            f"solution incomplete: status={h.attrs.get('status')!r}",
        )
        branches = {}
        for name in ("direct", "linked"):
            if name in h:
                g = h[name]
                cand = g["candidate"][:].astype(bool)
                branches[name] = {
                    "candidate_nodes": int(cand.sum()),
                    "integer_status": str(g.attrs.get("integer_status", "unknown")),
                    "covariance_status": str(g.attrs.get("covariance_status", "unknown")),
                }
        return {
            "schema": SOLUTION_SCHEMA,
            "source": str(h.attrs.get("source", "")),
            "branches": branches,
        }


def _validate_hdf5_schema(path: Path, expected_schema: str, expected_status: str) -> dict[str, Any]:
    require(path.is_file(), f"artifact not found: {path}")
    with h5py.File(path, "r") as h:
        require(
            h.attrs.get("schema") == expected_schema,
            f"unexpected schema in {path}: {h.attrs.get('schema')!r} (expected {expected_schema})",
        )
        require(
            h.attrs.get("status") == expected_status,
            f"incomplete artifact {path}: status={h.attrs.get('status')!r}",
        )
        return {
            "schema": expected_schema,
            "status": expected_status,
            "source": str(h.attrs.get("source", "")),
            "publication_allowed": bool(h.attrs.get("publication_allowed", False)),
            "datasets": sorted(h.keys()),
        }


def diagnose_stochastic_network(
    archive_path: Path,
    out_json: Path,
    *,
    thresholds: tuple[float, ...] = DEFAULT_COHERENCE_THRESHOLDS,
) -> dict[str, Any]:
    """R5 read-only diagnostic on observations.h5 (zero SAR raster reads)."""
    thr = sorted({float(t) for t in thresholds if 0.0 <= float(t) <= 1.0})
    require(len(thr) > 0, "at least one coherence threshold in [0, 1] required")

    with h5py.File(archive_path, "r") as h:
        require(h.attrs.get("schema") == ARCHIVE_SCHEMA, "archive schema mismatch")
        ax = read_axis(h)
        lags = ax.pairs[:, 1] - ax.pairs[:, 0]
        unique_lags, lag_counts = np.unique(lags, return_counts=True)
        lag_summary = {
            str(int(k)): {
                "total": int(v),
                "train": int(np.sum((lags == k) & ax.train)),
                "holdout": int(np.sum((lags == k) & (~ax.train))),
            }
            for k, v in zip(unique_lags, lag_counts)
        }

        cat = h["catalog"]
        lg = h["legacy_arcs"]
        occ = lg["catalog_occurrence_index"][:]
        edges = lg["edges"][:].astype(int)
        n_nodes = len(occ)
        site = lg["site"][:] if "site" in lg else np.zeros(n_nodes, int)
        kind = cat["kind"][:][occ]
        src = cat["source_id"][:][occ]
        ix = cat["source_index"][:][occ]
        group_paths = {
            tuple(k): v.decode()
            for k, v in zip(cat["source_group_ids"][:], cat["source_group_paths"][:])
        }

        n_tr = int(ax.train.sum())
        tr_pairs = ax.pairs[ax.train]
        strong_counts = {t: np.zeros(n_nodes, dtype=np.int32) for t in thr}
        looks_all: list[np.ndarray] = []
        emi_scores_all: list[np.ndarray] = []
        ds_blocks = 0
        ps_blocks = 0
        valid_epoch_ds = 0
        total_ds_supports = 0

        for key in sorted(group_paths):
            j = np.flatnonzero((src == key[0]) & (kind == key[1]))
            if not len(j):
                continue
            gp = group_paths[key]
            a_idx = ix[j]
            if key[1] == 0:
                ps_blocks += 1
                coh = np.abs(h[gp]["direct_complex"][:][a_idx][:, ax.train])
                coh = np.where(np.isfinite(coh), coh, 0.0)
                for t in thr:
                    strong_counts[t][j] = (coh >= t).sum(axis=1)
            else:
                ds_blocks += 1
                ga = h[gp + "/a"]
                gb = h[gp + "/b"]
                ca = np.abs(ga["direct_complex"][:][a_idx][:, ax.train])
                cb = np.abs(gb["direct_complex"][:][a_idx][:, ax.train])
                cmin = np.where(np.isfinite(ca) & np.isfinite(cb), np.minimum(ca, cb), 0.0)
                for t in thr:
                    strong_counts[t][j] = (cmin >= t).sum(axis=1)
                for g_sub in (ga, gb):
                    if "epoch_valid" in g_sub:
                        ev = g_sub["epoch_valid"][:][a_idx].astype(bool)
                        valid_epoch_ds += int(ev.sum())
                        total_ds_supports += int(len(ev))
                    if "quality/looks_count" in g_sub:
                        looks_all.append(g_sub["quality/looks_count"][:][a_idx])
                    if "quality/emi_score" in g_sub:
                        emi_scores_all.append(g_sub["quality/emi_score"][:][a_idx])

        if len(edges):
            adj = coo_matrix(
                (np.ones(2 * len(edges), dtype=np.int8), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                shape=(n_nodes, n_nodes),
            ).tocsr()
            n_comp, labels = connected_components(adj, directed=False, return_labels=True)
            comp_sizes = np.bincount(labels)
            cross_site = (
                int(len(np.intersect1d(labels[site == 1], labels[site == 2])))
                if (np.any(site == 1) and np.any(site == 2))
                else 0
            )
            largest_comp = int(comp_sizes.max()) if len(comp_sizes) else 0
        else:
            n_comp, cross_site, largest_comp = n_nodes, 0, (1 if n_nodes else 0)

        sensitivity = []
        min_req = ax.T - 1 + min(20, max(0, n_tr - (ax.T - 1)))
        for t in thr:
            cnt = strong_counts[t]
            ds_mask = kind == 1
            ps_mask = kind == 0
            sensitivity.append(
                {
                    "threshold": t,
                    "min_strong_train_edges_ref": int(min_req),
                    "ps_pass": int(np.sum(ps_mask & (cnt >= min_req))),
                    "ds_pass": int(np.sum(ds_mask & (cnt >= min_req))),
                    "total_pass": int(np.sum(cnt >= min_req)),
                    "strong_edges_per_node": stats(cnt),
                }
            )

        looks_cat = np.concatenate(looks_all) if looks_all else np.empty(0, float)
        emi_cat = np.concatenate(emi_scores_all) if emi_scores_all else np.empty(0, float)
        report: dict[str, Any] = {
            "schema": "pystamps.measurement.r5_stochastic_diagnostics.v1",
            "archive": str(archive_path.resolve()),
            "sar_raster_reads": 0,
            "covariance_status": str(h.attrs.get("covariance_status", "not_calibrated")),
            "axis": {
                "dates": int(ax.T),
                "temporal_edges": int(ax.E),
                "train_edges": n_tr,
                "holdout_edges": int((~ax.train).sum()),
                "train_components": int(ax.components(ax.train)),
                "train_lag_max": int(np.max(tr_pairs[:, 1] - tr_pairs[:, 0])),
                "lags": lag_summary,
            },
            "graph": {
                "nodes": int(n_nodes),
                "ps_nodes": int(np.sum(kind == 0)),
                "ds_nodes": int(np.sum(kind == 1)),
                "candidate_arcs": int(len(edges)),
                "connected_components": int(n_comp),
                "largest_component": largest_comp,
                "cross_site_candidate_components": cross_site,
            },
            "ds_support": {
                "ps_blocks": ps_blocks,
                "ds_blocks": ds_blocks,
                "valid_linked_supports": valid_epoch_ds,
                "total_ds_supports": total_ds_supports,
                "looks_count": stats(looks_cat),
                "emi_score": stats(emi_cat),
                "effective_looks_status": "proxy_nominal_looks_not_calibrated",
            },
            "coherence_sensitivity": sensitivity,
            "r5_notes": [
                "Read-only diagnostic; frozen integer solvers are unchanged.",
                "Candidate arc connectivity is an upper bound prior to local arc acceptance and integer synchronization.",
            ],
        }

    _atomic_json(out_json, report)
    emit(
        "R5_DIAGNOSTIC",
        output=str(out_json),
        nodes=report["graph"]["nodes"],
        arcs=report["graph"]["candidate_arcs"],
        components=report["graph"]["connected_components"],
    )
    return report


@dataclass
class MeasurementWorkflow:
    """Deterministic 6-stage orchestrator with SHA-256 fingerprint resume."""

    config: dict[str, Any]
    out_dir: Path

    def _state_path(self) -> Path:
        return self.out_dir / "workflow_state.json"

    def _load_state(self) -> dict[str, Any]:
        sp = self._state_path()
        if sp.is_file():
            data = json.loads(sp.read_text(encoding="utf-8"))
            if data.get("schema") == STATE_SCHEMA:
                return data
        return {"schema": STATE_SCHEMA, "stages": {}}

    def _save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _atomic_json(self._state_path(), state)

    def _stage_cfg(self, stage: str) -> dict[str, Any]:
        section = self.config.get(stage, {})
        return section if isinstance(section, dict) else {}

    def _fingerprint(self, stage: str, cfg: dict[str, Any], upstream: dict[str, str], extra: dict[str, Any]) -> str:
        return _sha256_json(
            {
                "stage": stage,
                "config": cfg,
                "upstream": {d: upstream.get(d, "") for d in STAGE_DEPS[stage]},
                "extra": extra,
            }
        )

    def _resolve_reuse(self, stage: str, key: str, cli_override: Path | None) -> Path | None:
        if cli_override is not None:
            return Path(cli_override).expanduser().resolve()
        raw = self._stage_cfg(stage).get(key)
        if raw:
            return Path(raw).expanduser().resolve()
        return None

    def run(
        self,
        *,
        from_stage: str | None = None,
        to_stage: str | None = None,
        force: bool = False,
        dry_run: bool = False,
        reuse_archive: Path | None = None,
        reuse_solution: Path | None = None,
        reuse_full_support: Path | None = None,
        reuse_datum: Path | None = None,
    ) -> dict[str, Any]:
        if from_stage is not None:
            require(from_stage in STAGE_ORDER, f"unknown from_stage: {from_stage}")
        if to_stage is not None:
            require(to_stage in STAGE_ORDER, f"unknown to_stage: {to_stage}")
        start_i = STAGE_ORDER.index(from_stage) if from_stage else 0
        end_i = STAGE_ORDER.index(to_stage) if to_stage else len(STAGE_ORDER) - 1
        require(start_i <= end_i, f"from_stage ({from_stage}) comes after to_stage ({to_stage})")

        self.out_dir = Path(self.out_dir).expanduser().resolve()
        state = self._load_state()
        stages_state: dict[str, Any] = state.setdefault("stages", {})
        artifacts: dict[str, str] = {}
        for name in STAGE_ORDER:
            rec = stages_state.get(name, {})
            if rec.get("artifact"):
                artifacts[name] = str(rec["artifact"])

        results: dict[str, Any] = {}
        upstream_fp = {n: str(stages_state.get(n, {}).get("fingerprint", "")) for n in STAGE_ORDER}

        for stage in STAGE_ORDER[start_i : end_i + 1]:
            cfg = self._stage_cfg(stage)
            extra: dict[str, Any] = {}
            reuse_path: Path | None = None
            if stage == "s1_observations":
                reuse_path = self._resolve_reuse(stage, "reuse_archive", reuse_archive)
                if reuse_path:
                    extra["reuse"] = _file_identity(reuse_path) if reuse_path.is_file() else str(reuse_path)
            elif stage == "s3_arc_and_sync":
                reuse_path = self._resolve_reuse(stage, "reuse_solution", reuse_solution)
                if reuse_path:
                    extra["reuse"] = _file_identity(reuse_path) if reuse_path.is_file() else str(reuse_path)
            elif stage == "s4_full_support":
                reuse_path = self._resolve_reuse(stage, "reuse_full_support", reuse_full_support)
                if reuse_path:
                    extra["reuse"] = _file_identity(reuse_path) if reuse_path.is_file() else str(reuse_path)
            elif stage == "s5_spacetime_datum":
                reuse_path = self._resolve_reuse(stage, "reuse_datum", reuse_datum)
                if reuse_path:
                    extra["reuse"] = _file_identity(reuse_path) if reuse_path.is_file() else str(reuse_path)

            fp = self._fingerprint(stage, cfg, upstream_fp, extra)
            prev = stages_state.get(stage, {})
            prev_art = Path(prev["artifact"]) if prev.get("artifact") else None
            if (
                not force
                and prev.get("status") in ("done", "reused", "deferred")
                and prev.get("fingerprint") == fp
                and prev_art is not None
                and prev_art.exists()
            ):
                results[stage] = {"status": "skipped", "fingerprint": fp, "artifact": str(prev_art)}
                upstream_fp[stage] = fp
                artifacts[stage] = str(prev_art)
                emit("WORKFLOW_SKIP", stage=stage, fingerprint=fp)
                continue

            if dry_run:
                results[stage] = {
                    "status": "dry_run",
                    "fingerprint": fp,
                    "reuse": str(reuse_path) if reuse_path else None,
                    "config": cfg,
                }
                upstream_fp[stage] = fp
                emit("WORKFLOW_DRY_RUN", stage=stage, fingerprint=fp)
                continue

            self.out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            if stage == "s1_observations":
                if reuse_path is not None:
                    metrics = _validate_archive(reuse_path)
                    art, status = reuse_path, "reused"
                else:
                    prep_cfg = cfg.get("prepare_config")
                    require(isinstance(prep_cfg, dict), "s1_observations requires reuse_archive or prepare_config")
                    from .native_project import prepare

                    prep_out = self.out_dir / f"s1_prepare_{time.strftime('%Y%m%d_%H%M%S')}"
                    art = prepare(prep_cfg, prep_out)
                    metrics = _validate_archive(art)
                    status = "done"

            elif stage == "s2_stochastic_network":
                from .stochastic_r5 import DEFAULT_COH_BINS, run_r5_diagnostics

                archive = Path(artifacts["s1_observations"])
                thr = tuple(float(x) for x in cfg.get("coherence_thresholds", DEFAULT_COHERENCE_THRESHOLDS))
                bins = tuple(float(x) for x in cfg.get("coherence_bins", DEFAULT_COH_BINS))
                min_bin = int(cfg.get("min_bin_samples", 30))
                rep = run_r5_diagnostics(
                    archive,
                    self.out_dir,
                    thresholds=thr,
                    coh_bins=bins,
                    min_bin_samples=min_bin,
                )
                art = self.out_dir / "s2_stochastic_diagnostics.json"
                metrics = {
                    "sar_raster_reads": 0,
                    "nodes": rep["graph"]["nodes"],
                    "arcs": rep["graph"]["candidate_arcs"],
                    "connected_components": rep["graph"]["connected_components"],
                    "cross_site_candidate_components": rep["graph"]["cross_site_candidate_components"],
                    "covariance_status": rep["covariance_status"],
                    "kappa_enl_ratio_upper_bound": rep["ds_support"]["calibrated_kappa_enl_ratio_upper_bound"],
                    "calibrated_floor_std_rad": rep["ds_support"]["calibrated_floor_std_rad"],
                }
                status = "done"

            elif stage == "s3_arc_and_sync":
                if reuse_path is not None:
                    metrics = _validate_solution(reuse_path)
                    art, status = reuse_path, "reused"
                else:
                    from .solver import run as solve_run

                    archive = Path(artifacts["s1_observations"])
                    reps = tuple(cfg.get("representations", ("linked",)))
                    exact_r4 = bool(cfg.get("exact_temporal_propagation", True))
                    solve_dir = self.out_dir / ("s3_solve_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                    solve_run(archive, solve_dir, representations=reps, exact_temporal_propagation=exact_r4)
                    art = solve_dir / "solutions.h5"
                    metrics = _validate_solution(art)
                    metrics["exact_temporal_propagation"] = exact_r4
                    status = "done"

            elif stage == "s4_full_support":
                if reuse_path is not None:
                    metrics = _validate_hdf5_schema(reuse_path, FULL_SUPPORT_SCHEMA, "complete_candidate")
                    art, status = reuse_path, "reused"
                else:
                    art = self.out_dir / "s4_full_support_deferred.json"
                    metrics = {
                        "deferred": True,
                        "reason": (
                            "No reuse_full_support archive supplied; full-support MLE requires RSLC "
                            "tile access and is never launched implicitly."
                        ),
                    }
                    _atomic_json(art, metrics)
                    status = "deferred"

            elif stage == "s5_spacetime_datum":
                if reuse_path is not None:
                    metrics = _validate_hdf5_schema(reuse_path, DATUM_SCHEMA, "complete_candidate")
                    art, status = reuse_path, "reused"
                else:
                    art = self.out_dir / "s5_spacetime_datum_deferred.json"
                    metrics = {
                        "deferred": True,
                        "reason": (
                            "Integer datum module is frozen; supply reuse_datum or invoke "
                            "pystamps.measurement.spacetime_datum explicitly."
                        ),
                    }
                    _atomic_json(art, metrics)
                    status = "deferred"

            elif stage == "s6_audit_and_validation":
                from .acceptance import audit as acceptance_audit

                sol_path = Path(artifacts["s3_arc_and_sync"])
                audit_dir = self.out_dir / ("s6_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                compare = Path(cfg["compare"]) if cfg.get("compare") else None
                truth = Path(cfg["truth"]) if cfg.get("truth") else None
                correction = Path(cfg["correction"]) if cfg.get("correction") else None
                metrics = acceptance_audit(
                    sol_path, audit_dir, compare=compare, truth=truth, correction=correction
                )
                art = audit_dir / "summary.json"
                if not art.is_file():
                    _atomic_json(art, metrics)
                status = "done"

            else:
                raise ValueError(f"unhandled stage: {stage}")

            elapsed = round(time.monotonic() - t0, 3)
            rec = {
                "status": status,
                "fingerprint": fp,
                "artifact": str(art.resolve()),
                "elapsed_s": elapsed,
                "metrics": metrics,
            }
            stages_state[stage] = rec
            upstream_fp[stage] = fp
            artifacts[stage] = str(art.resolve())
            results[stage] = rec
            self._save_state(state)
            emit("WORKFLOW_STAGE", stage=stage, status=status, elapsed_s=elapsed, artifact=str(art))

        return {"out_dir": str(self.out_dir), "stages": results}


def inspect_status(out_dir: str | Path) -> dict[str, Any]:
    """Read workflow_state.json and validate referenced artifact existence."""
    root = Path(out_dir).expanduser().resolve()
    sp = root / "workflow_state.json"
    require(sp.is_file(), f"workflow state not found: {sp}")
    state = json.loads(sp.read_text(encoding="utf-8"))
    summary = {"out_dir": str(root), "schema": state.get("schema"), "updated_at": state.get("updated_at"), "stages": {}}
    for name in STAGE_ORDER:
        rec = state.get("stages", {}).get(name)
        if rec is None:
            summary["stages"][name] = {"status": "not_run"}
        else:
            art = Path(rec["artifact"]) if rec.get("artifact") else None
            summary["stages"][name] = {
                "status": rec.get("status"),
                "fingerprint": rec.get("fingerprint"),
                "elapsed_s": rec.get("elapsed_s"),
                "artifact": rec.get("artifact"),
                "artifact_exists": bool(art and art.exists()),
            }
    return summary


def run_selftest(*, include_frozen: bool = True) -> dict[str, Any]:
    """Execute consolidated deterministic selftests for pystamps.measurement."""
    passed: list[str] = []
    skipped: list[str] = []

    from .selftest import run as r1_run
    r1_run()
    passed.append("r1_store")

    from .r2_selftest import core_tests, full_test
    core_tests()
    passed.append("r2_core")
    full_test()
    passed.append("r2_kernel")

    from .r3_selftest import selftest as r3_selftest
    r3_selftest()
    passed.append("r3_adapter_and_audit")

    from .full_support_r4 import selftest as r4_full_selftest
    r4_full_selftest()
    passed.append("r4_full_support")

    from .optimal_phase_link import selftest as opl_selftest
    opl_selftest()
    passed.append("optimal_phase_link")

    from .precision_audit import selftest as pa_selftest
    pa_selftest()
    passed.append("precision_audit")

    from .stochastic_r5 import selftest as r5_selftest
    r5_selftest()
    passed.append("r5_stochastic_model")

    if include_frozen:
        from .conditional_lattice import selftest as cl_selftest
        cl_selftest()
        passed.append("conditional_lattice")

        from .component_sync import selftest as cs_selftest
        cs_selftest()
        passed.append("component_sync")

        from .spacetime_datum import selftest as sd_selftest
        sd_selftest()
        passed.append("spacetime_datum")

        from .spatial_increment import selftest as si_selftest
        si_selftest()
        passed.append("spatial_increment")

        from .integer_reliability import selftest as ir_selftest
        ir_selftest()
        passed.append("integer_reliability")

        try:
            from .physical_validation import selftest as pv_selftest
            pv_selftest()
            passed.append("physical_validation")
        except ImportError as exc:
            skipped.append(f"physical_validation: {exc}")

    rep = {"passed": passed, "skipped": skipped, "count": len(passed)}
    emit("MEASUREMENT_SELFTEST_SUMMARY", **rep)
    return rep


def run_diagnostic_script(module_name: str, extra_args: list[str]) -> int:
    """Invoke relocated read-only diagnostic script as an isolated subprocess."""
    allowed = {"hengshui_datum_audit", "hengshui_network_loss"}
    require(module_name in allowed, f"unsupported diagnostic: {module_name}")
    script = Path(__file__).resolve().parent / "diagnostics" / f"{module_name}.py"
    require(script.is_file(), f"diagnostic script not installed: {script}")
    cmd = [sys.executable, "-u", str(script), *extra_args]
    return int(subprocess.run(cmd, check=False).returncode)
