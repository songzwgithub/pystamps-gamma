#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import ndimage

TWOPI = 2.0 * np.pi
EXPECTED_PYSTAMPS_HEAD = "7d10c8d908ebb1ff227f9a6dccca50f467d2e4b2"
DEFAULT_IFGS = (34, 44, 51, 58, 81, 139, 149, 151, 153, 159, 162, 178)


def wrap_phase(x):
    x = np.asarray(x)
    return np.arctan2(np.sin(x), np.cos(x))


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save(path: Path, arr) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def git_head(repo: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        return None


def parse_ifgs(text: str) -> list[int]:
    vals = sorted(set(int(x.strip()) for x in text.replace(";", ",").split(",") if x.strip()))
    if not vals or vals[0] < 1:
        raise ValueError("IFGs must be non-empty 1-based positive IDs")
    return vals


def load_itab(path: Path, ndate: int) -> list[tuple[int, int]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            x = raw.split()
            if len(x) < 2:
                continue
            i = int(x[0]) - 1
            j = int(x[1]) - 1
            if not (0 <= i < ndate and 0 <= j < ndate and i != j):
                raise RuntimeError(f"Invalid ITAB: {raw.rstrip()}")
            out.append((i, j))
    if not out:
        raise RuntimeError(f"No edges in {path}")
    return out


def integer_mode(v: np.ndarray) -> int:
    a = np.asarray(v, dtype=np.int64).reshape(-1)
    if a.size == 0:
        return 0
    u, c = np.unique(a, return_counts=True)
    m = c.max()
    cand = u[c == m]
    order = np.lexsort((cand, np.abs(cand)))
    return int(cand[order[0]])


def remove_global_gauge(v: np.ndarray) -> tuple[np.ndarray, int]:
    g = integer_mode(v)
    return np.asarray(v, dtype=np.int64) - g, g


def remove_component_gauge(v: np.ndarray, component_by_node: np.ndarray):
    out = np.asarray(v, dtype=np.int64).copy()
    comp = np.asarray(component_by_node, dtype=np.int32)
    gauges = {}
    for lab in np.unique(comp):
        if lab <= 0:
            continue
        ids = np.flatnonzero(comp == lab)
        if ids.size == 0:
            continue
        g = integer_mode(out[ids])
        out[ids] -= g
        gauges[int(lab)] = int(g)
    return out, gauges


def bad_fraction(v: np.ndarray, mask: np.ndarray | None = None) -> float:
    a = np.asarray(v)
    if mask is not None:
        a = a[np.asarray(mask, dtype=bool)]
    if a.size == 0:
        return float("nan")
    return float(np.count_nonzero(a != 0) / a.size)


def date_ordinals(dates: list[str]) -> np.ndarray:
    return np.asarray(
        [dt.datetime.strptime(x, "%Y%m%d").date().toordinal() for x in dates],
        dtype=np.float64,
    )


def build_r200_components(node_grid, support_distance_m, radius_m=200.0, min_nodes=100):
    occ = node_grid >= 0
    mask = np.asarray(support_distance_m <= radius_m + 1e-6, dtype=bool)
    mask[occ] = True
    structure4 = np.asarray([[0,1,0],[1,1,1],[0,1,0]], dtype=np.uint8)
    labels, ncomp = ndimage.label(mask, structure=structure4)
    nnode = int(np.max(node_grid)) + 1
    comp = np.zeros(nnode, dtype=np.int32)
    ids = node_grid[occ].astype(np.int64)
    comp[ids] = labels[occ].astype(np.int32)
    counts = np.bincount(comp, minlength=ncomp + 1)
    counts[0] = 0
    large_labels = np.flatnonzero(counts >= int(min_nodes))
    large_mask = np.isin(comp, large_labels)
    return comp, large_mask, int(ncomp), counts


def ensure_virtual_ifg_phasors(path, node_phase, edges, batch_ifg=8, force=False):
    nnode, _ = node_phase.shape
    nifg = len(edges)
    if path.is_file() and not force:
        arr = np.load(path, mmap_mode="r")
        if arr.shape == (nnode, nifg) and arr.dtype == np.complex64:
            print(f"[CACHE] reuse {path}", flush=True)
            return arr
        raise RuntimeError(f"Bad IFG cache contract: {arr.shape}/{arr.dtype}")

    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.complex64, shape=(nnode, nifg)
    )
    ii = np.asarray([i for i, _ in edges], dtype=np.int64)
    jj = np.asarray([j for _, j in edges], dtype=np.int64)

    t0 = time.perf_counter()
    for e0 in range(0, nifg, max(1, int(batch_ifg))):
        e1 = min(nifg, e0 + max(1, int(batch_ifg)))
        raw = (
            np.asarray(node_phase[:, jj[e0:e1]], dtype=np.float32)
            - np.asarray(node_phase[:, ii[e0:e1]], dtype=np.float32)
        )
        out[:, e0:e1] = np.exp(1j * raw).astype(np.complex64)
        if e1 == nifg or e1 % 32 < batch_ifg:
            print(f"[VIRTUAL IFG] {e1}/{nifg} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    out.flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/ningbo_process/ds")
    ap.add_argument("--pystamps-repo", default="/mnt/ningbo_process/ds/pystamps-gamma-ref")
    ap.add_argument("--ifgs", default=",".join(map(str, DEFAULT_IFGS)))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--grid-size-m", type=float, default=200.0)
    ap.add_argument("--gold-win", type=int, default=32)
    ap.add_argument("--gold-alpha", type=float, default=0.8)
    ap.add_argument("--time-win-days", type=float, default=730.0)
    ap.add_argument("--max-topo-err-m", type=float, default=20.0)
    ap.add_argument("--wavelength-m", type=float, default=0.0555)
    ap.add_argument("--mean-incidence-deg", type=float, default=23.0)
    ap.add_argument("--edge-chunk", type=int, default=32768)
    ap.add_argument("--no-la", action="store_true")
    ap.add_argument("--strict-anneal", action="store_true")
    ap.add_argument("--anneal-workers", type=int, default=8)
    ap.add_argument("--anneal-runs", type=int, default=15)
    ap.add_argument("--force-grid", action="store_true")
    ap.add_argument("--force-ifg-cache", action="store_true")
    ap.add_argument("--keep-snaphu", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    psrepo = Path(args.pystamps_repo).expanduser().resolve()
    if not (psrepo / "pystamps").is_dir():
        raise RuntimeError(f"pySTAMPS source not found: {psrepo}")

    phead = git_head(psrepo)
    if phead != EXPECTED_PYSTAMPS_HEAD:
        print(
            "[WARNING] pySTAMPS HEAD differs from audited reference:\n"
            f" expected {EXPECTED_PYSTAMPS_HEAD}\n current  {phead}",
            flush=True,
        )

    sys.path.insert(0, str(psrepo))
    from pystamps.pipeline import ported
    from pystamps.pipeline import stage6_sbas as s6

    target_ifgs = parse_ifgs(args.ifgs)

    proc = root / "output" / "processing"
    stamps = proc / "stamps3d_unwrap"
    pps = proc / "point_phase_stack"
    network = proc / "network"

    node_phase_path = stamps / "representative_phase_rad.npy"
    node_grid_path = stamps / "coarse_node_grid.npy"
    support_distance_path = stamps / "coarse_support_distance_m.npy"
    old_K_path = stamps / "coarse_ifg_integer_cycles.npy"
    q_path = stamps / "coarse_ifg_principal_wrap_cycles.npy"
    x_path = stamps / "node_acquisition_integer_cycles.npy"
    final_bad_path = stamps / "temporal_edge_final_bad_fraction.npy"
    dates_path = pps / "dates.txt"
    itab_path = network / "network.itab"
    acq_bperp_path = network / "acquisition_bperp_m.npy"

    for p in (
        node_phase_path, node_grid_path, support_distance_path, old_K_path,
        q_path, x_path, final_bad_path, dates_path, itab_path, acq_bperp_path
    ):
        if not p.is_file():
            raise FileNotFoundError(p)

    snaphu = shutil.which("snaphu")
    if snaphu is None:
        raise RuntimeError("snaphu not found on PATH")

    dates = [x.strip() for x in dates_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    node_phase = np.load(node_phase_path, mmap_mode="r")
    node_grid = np.asarray(np.load(node_grid_path, mmap_mode="r"), dtype=np.int32)
    support_distance = np.asarray(np.load(support_distance_path, mmap_mode="r"), dtype=np.float32)
    old_K = np.load(old_K_path, mmap_mode="r")
    principal_q = np.load(q_path, mmap_mode="r")
    acquisition_cycles = np.load(x_path, mmap_mode="r")
    current_final_bad = np.asarray(np.load(final_bad_path), dtype=np.float64)
    acq_bperp = np.asarray(np.load(acq_bperp_path), dtype=np.float64).reshape(-1)

    nnode, ndate = node_phase.shape
    edges = load_itab(itab_path, ndate)
    nifg = len(edges)

    if len(dates) != ndate or acq_bperp.size != ndate:
        raise RuntimeError("date/bperp count mismatch")
    if old_K.shape != (nnode, nifg) or principal_q.shape != old_K.shape:
        raise RuntimeError("old K/principal-q shape mismatch")
    if acquisition_cycles.shape != (nnode, ndate):
        raise RuntimeError("acquisition-cycle shape mismatch")

    outdir = root / "output" / "qa" / "pystamps_stage6_statcost_ab"
    work = outdir / "work"
    work.mkdir(parents=True, exist_ok=True)

    ph_in = ensure_virtual_ifg_phasors(
        work / "representative_virtual_ifg_phasor.npy",
        node_phase,
        edges,
        force=bool(args.force_ifg_cache),
    )

    occ = node_grid >= 0
    rr, cc = np.where(occ)
    ids = node_grid[occ].astype(np.int64)
    if ids.size != nnode or np.unique(ids).size != nnode:
        raise RuntimeError("coarse node_grid is not one-to-one")

    n_i, n_j = node_grid.shape
    lin0 = np.empty(nnode, dtype=np.int64)
    lin0[ids] = cc.astype(np.int64) * int(n_i) + rr.astype(np.int64)

    grid_work = work / "grid_stage6"
    if args.force_grid and grid_work.exists():
        shutil.rmtree(grid_work)
    grid_work.mkdir(parents=True, exist_ok=True)

    print("=" * 116)
    print("NINGBO pySTAMPS STAGE-6 STATISTICAL-COST A/B")
    print("=" * 116)
    print("pySTAMPS HEAD                :", phead)
    print("nodes / dates / IFGs         :", f"{nnode:,}", "/", ndate, "/", nifg)
    print("grid                         :", (n_i, n_j))
    print("Goldstein win / alpha        :", args.gold_win, "/", args.gold_alpha)
    print("time window [days]           :", args.time_win_days)
    print("LA correction                :", not args.no_la)
    print("strict anneal                :", bool(args.strict_anneal))
    print("target IFGs                  :", target_ifgs)
    print("SNAPHU                       :", snaphu)
    print("output                       :", outdir)
    print("=" * 116)

    grid_phase, grid_lowpass, nz_flat, nz_i, nz_j, n_grid_ps, grid_meta = (
        s6._stage6_build_grid_batched(
            ph_in=ph_in,
            lin0=lin0,
            n_i=n_i,
            n_j=n_j,
            n_win=int(args.gold_win),
            alpha=float(args.gold_alpha),
            gold_flag=True,
            work_dir=grid_work,
            progress=True,
        )
    )

    nzix = np.asarray(nz_flat, dtype=bool).reshape((n_i, n_j), order="F")
    grid_node_ids = node_grid.reshape(-1, order="F")[np.asarray(nz_flat, dtype=bool)].astype(np.int64)

    if grid_node_ids.size != n_grid_ps or np.any(grid_node_ids < 0):
        raise RuntimeError("grid-node mapping failed")

    xy_grid = np.column_stack(
        (
            np.arange(1, n_grid_ps + 1, dtype=np.float64),
            (nz_j.astype(np.float64) - 0.5) * float(args.grid_size_m),
            (nz_i.astype(np.float64) - 0.5) * float(args.grid_size_m),
        )
    )
    ij_grid = np.column_stack((nz_i, nz_j)).astype(np.float64)

    grid_i_by_node = np.empty(nnode, dtype=np.int64)
    grid_j_by_node = np.empty(nnode, dtype=np.int64)
    grid_i_by_node[ids] = rr.astype(np.int64) + 1
    grid_j_by_node[ids] = cc.astype(np.int64) + 1
    grid_ij_all = np.column_stack((grid_i_by_node, grid_j_by_node)).astype(np.float64)

    uw_grid_payload = {
        "ph": grid_phase,
        "ph_in": ph_in,
        "ph_lowpass": grid_lowpass,
        "ph_uw_predef": np.empty((0, 0), dtype=np.float32),
        "ph_in_predef": np.empty((0, 0), dtype=np.complex64),
        "xy": xy_grid,
        "ij": ij_grid,
        "nzix": nzix,
        "grid_x_min": np.asarray(0.0, dtype=np.float32),
        "grid_y_min": np.asarray(0.0, dtype=np.float32),
        "n_i": np.asarray(n_i, dtype=np.float32),
        "n_j": np.asarray(n_j, dtype=np.float32),
        "n_ifg": np.asarray(nifg, dtype=np.float64),
        "n_ps": np.asarray(n_grid_ps, dtype=np.float64),
        "grid_ij": grid_ij_all,
        "pix_size": np.asarray(float(args.grid_size_m), dtype=np.float64),
    }

    interp_root = work / "interp"
    interp_root.mkdir(parents=True, exist_ok=True)
    uw_interp = ported._build_uw_interp_payload(
        interp_root,
        uw_grid_payload,
        triangle_path=None,
    )

    day = date_ordinals(dates)
    ifgday_ix = np.asarray([[i + 1, j + 1] for i, j in edges], dtype=np.int64)
    bperp = np.asarray([acq_bperp[j] - acq_bperp[i] for i, j in edges], dtype=np.float64)

    rho = 830000.0
    inc = math.radians(float(args.mean_incidence_deg))
    denom = float(args.wavelength_m) * rho * math.sin(inc) / (4.0 * math.pi)
    max_K = float(args.max_topo_err_m) / max(denom, 1e-12)
    n_trial_wraps = float(np.ptp(bperp)) * max_K / TWOPI

    G, dph_noise, dph_space_uw, network_meta = s6.compute_sbas_space_time(
        uw_ph=grid_phase,
        ph_lowpass=grid_lowpass,
        edgs=uw_interp.get("edgs"),
        day=day,
        ifgday_ix=ifgday_ix,
        bperp=bperp,
        time_win=float(args.time_win_days),
        n_trial_wraps=float(n_trial_wraps),
        unwrap_method="3D",
        la_flag=not bool(args.no_la),
        edge_chunk=max(1024, int(args.edge_chunk)),
        anneal_workers=max(1, int(args.anneal_workers)),
        anneal_runs=max(1, int(args.anneal_runs)),
        strict_anneal=bool(args.strict_anneal),
        progress=True,
        work_dir=work / "space_time",
    )

    rowix = np.asarray(uw_interp.get("rowix"), dtype=np.float64).reshape((n_i - 1, n_j), order="F").copy()
    colix = np.asarray(uw_interp.get("colix"), dtype=np.float64).reshape((n_i, n_j - 1), order="F").copy()
    Z = np.asarray(uw_interp.get("Z"), dtype=np.int64).reshape((n_i, n_j), order="F")
    n_edge = int(round(float(np.asarray(uw_interp.get("n_edge")).reshape(-1)[0])))

    grid_edges = np.concatenate(
        (
            np.abs(colix[np.abs(colix) > 0]),
            np.abs(rowix[np.abs(rowix) > 0]),
        )
    ).astype(np.int64)
    n_edges = np.bincount(grid_edges, minlength=n_edge + 1)[1:]

    sigsq_noise = (np.nanstd(np.asarray(dph_noise), axis=1, ddof=1) / TWOPI) ** 2
    bad = ~np.isfinite(sigsq_noise)
    row_abs = np.abs(np.nan_to_num(rowix, nan=0.0)).astype(np.int64)
    col_abs = np.abs(np.nan_to_num(colix, nan=0.0)).astype(np.int64)
    bad_lookup = np.zeros(n_edge + 1, dtype=bool)
    bad_lookup[np.flatnonzero(bad) + 1] = True
    rowix[bad_lookup[row_abs]] = np.nan
    colix[bad_lookup[col_abs]] = np.nan

    costscale = 100.0
    nshortcycle = 200.0
    maxshort = 32000
    sigsq_raw = s6._matlab_round(
        sigsq_noise * (nshortcycle ** 2) / costscale * n_edges
    )
    sigsq = np.ones(n_edge, dtype=np.int16)
    finite = np.isfinite(sigsq_raw)
    sigsq[finite] = np.clip(
        sigsq_raw[finite], 1, np.iinfo(np.int16).max
    ).astype(np.int16)

    nzrowix = np.abs(rowix) > 0
    nzcolix = np.abs(colix) > 0

    rowcost_base = np.zeros((n_i - 1, n_j * 4), dtype=np.int16)
    colcost_base = np.zeros((n_i, (n_j - 1) * 4), dtype=np.int16)
    rowcost_base[:, 2::4] = maxshort
    colcost_base[:, 2::4] = maxshort
    rowcost_base[:, 3::4] = (
        np.asarray(~np.isnan(rowix), dtype=np.int16) * (-1 - maxshort) + 1
    ).astype(np.int16)
    colcost_base[:, 3::4] = (
        np.asarray(~np.isnan(colix), dtype=np.int16) * (-1 - maxshort) + 1
    ).astype(np.int16)

    rowstd = np.ones(rowix.shape, dtype=np.int16)
    colstd = np.ones(colix.shape, dtype=np.int16)
    rowstd[nzrowix] = sigsq[np.abs(rowix[nzrowix]).astype(np.int64) - 1]
    colstd[nzcolix] = sigsq[np.abs(colix[nzcolix]).astype(np.int64) - 1]
    rowcost_base[:, 1::4] = rowstd
    colcost_base[:, 1::4] = colstd

    component_by_node, large_node_mask, _, _ = build_r200_components(
        node_grid, support_distance, radius_m=200.0, min_nodes=100
    )

    pair_root = outdir / "snaphu_pairs"
    pair_root.mkdir(parents=True, exist_ok=True)

    def run_target(pair_id: int):
        eid = pair_id - 1
        i, j = edges[eid]
        _, grid_values, msd = s6._run_snaphu_column(
            index=eid,
            work_root=pair_root,
            snaphu_exe=snaphu,
            ncol=n_j,
            uw_ph=grid_phase,
            Z=Z,
            nzix=nzix,
            rowix=rowix,
            colix=colix,
            nzrowix=nzrowix,
            nzcolix=nzcolix,
            rowcost_base=rowcost_base,
            colcost_base=colcost_base,
            dph_noise=dph_noise,
            dph_space_uw=dph_space_uw,
            nshortcycle=nshortcycle,
            ported=ported,
        )

        orig_grid = np.asarray(ph_in[grid_node_ids, eid], dtype=np.complex64)
        restored_grid = (
            np.asarray(grid_values, dtype=np.float64)
            + np.angle(
                orig_grid.astype(np.complex128)
                * np.exp(-1j * np.asarray(grid_values, dtype=np.float64))
            )
        )
        wrapped_grid = np.angle(orig_grid.astype(np.complex128))
        k_grid = np.rint((restored_grid - wrapped_grid) / TWOPI).astype(np.int64)

        if k_grid.size and int(np.max(np.abs(k_grid))) >= np.iinfo(np.int16).max:
            raise RuntimeError(f"IFG {pair_id}: cycle exceeds int16")

        k_new = np.empty(nnode, dtype=np.int16)
        k_new[grid_node_ids] = k_grid.astype(np.int16)

        wrap_back = float(np.max(np.abs(wrap_phase(restored_grid - wrapped_grid))))

        q = np.asarray(principal_q[:, eid], dtype=np.int16)
        k_old = np.asarray(old_K[:, eid], dtype=np.int16)
        xdiff = (
            np.asarray(acquisition_cycles[:, j], dtype=np.int32)
            - np.asarray(acquisition_cycles[:, i], dtype=np.int32)
        )

        old_r = (k_old.astype(np.int32) - q.astype(np.int32)) - xdiff
        new_r = (k_new.astype(np.int32) - q.astype(np.int32)) - xdiff

        old_g, old_global = remove_global_gauge(old_r)
        new_g, new_global = remove_global_gauge(new_r)
        old_c, _ = remove_component_gauge(old_r, component_by_node)
        new_c, _ = remove_component_gauge(new_r, component_by_node)

        delta = k_new.astype(np.int32) - k_old.astype(np.int32)
        delta_c, _ = remove_component_gauge(delta, component_by_node)

        tag = f"ifg{pair_id:03d}_{dates[i]}_{dates[j]}"
        atomic_save(outdir / "cycles" / f"{tag}_pystamps_cycles.npy", k_new)

        if not args.keep_snaphu:
            pdir = pair_root / f"ifg_{eid + 1:04d}"
            for name in ("snaphu.in", "snaphu.out", "snaphu.costinfile", "snaphu.conf"):
                try:
                    (pdir / name).unlink()
                except FileNotFoundError:
                    pass

        return {
            "pair_id_1based": int(pair_id),
            "pair_index_0based": int(eid),
            "date1": dates[i],
            "date2": dates[j],
            "current_stored_final_bad_fraction": float(current_final_bad[eid]),
            "old_global_bad_fraction": bad_fraction(old_g),
            "pystamps_global_bad_fraction": bad_fraction(new_g),
            "old_component_bad_fraction_large_components": bad_fraction(old_c, large_node_mask),
            "pystamps_component_bad_fraction_large_components": bad_fraction(new_c, large_node_mask),
            "pystamps_vs_old_branch_bad_fraction_large_components": bad_fraction(delta_c, large_node_mask),
            "old_global_gauge": int(old_global),
            "pystamps_global_gauge": int(new_global),
            "wrap_back_max_rad": wrap_back,
            "snaphu_msd": float(msd),
        }

    rows = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futs = {pool.submit(run_target, p): p for p in target_ifgs}
        done = 0
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            done += 1
            print(
                f"[{done:02d}/{len(target_ifgs):02d}] "
                f"IFG {row['pair_id_1based']:03d} {row['date1']}->{row['date2']} | "
                f"old_final={100*row['current_stored_final_bad_fraction']:.2f}% | "
                f"old_comp={100*row['old_component_bad_fraction_large_components']:.2f}% | "
                f"pystamps_comp={100*row['pystamps_component_bad_fraction_large_components']:.2f}% | "
                f"new-vs-old={100*row['pystamps_vs_old_branch_bad_fraction_large_components']:.2f}% | "
                f"wrap={row['wrap_back_max_rad']:.2e}",
                flush=True,
            )

    rows.sort(key=lambda r: r["pair_id_1based"])

    csv_path = outdir / "PYSTAMPS_STAGE6_STATCOST_AB.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    old_comp = np.asarray([r["old_component_bad_fraction_large_components"] for r in rows])
    new_comp = np.asarray([r["pystamps_component_bad_fraction_large_components"] for r in rows])
    branch = np.asarray([r["pystamps_vs_old_branch_bad_fraction_large_components"] for r in rows])

    summary = {
        "status": "PASS_NUMERICAL" if max(r["wrap_back_max_rad"] for r in rows) <= 1e-4 else "REVIEW_NUMERICAL",
        "pystamps_head": phead,
        "reference_head": EXPECTED_PYSTAMPS_HEAD,
        "algorithm": "pySTAMPS Stage-6 Goldstein grid + interpolation + SBAS 3D time-space noise + statistical SNAPHU COSTINFILE",
        "strict_anneal": bool(args.strict_anneal),
        "la_enabled": not bool(args.no_la),
        "grid_meta": grid_meta,
        "network_meta": network_meta,
        "nodes": int(nnode),
        "grid_points": int(n_grid_ps),
        "spatial_edges": int(n_edge),
        "ifgs_1based": target_ifgs,
        "old_component_bad_percent_p50_p95_max": [float(x) for x in 100*np.percentile(old_comp, [50,95,100])],
        "pystamps_component_bad_percent_p50_p95_max": [float(x) for x in 100*np.percentile(new_comp, [50,95,100])],
        "pystamps_vs_old_branch_bad_percent_p50_p95_max": [float(x) for x in 100*np.percentile(branch, [50,95,100])],
        "wrap_back_max_rad": float(max(r["wrap_back_max_rad"] for r in rows)),
        "elapsed_seconds_target_snaphu": float(time.perf_counter() - t0),
        "scientific_note": "R200 components are used only for secondary gauge-aware QA. No hard spatial mask is imposed.",
    }
    atomic_json(outdir / "PYSTAMPS_STAGE6_STATCOST_AB.json", summary)

    txt = outdir / "PYSTAMPS_STAGE6_STATCOST_AB.txt"
    with txt.open("w", encoding="utf-8") as f:
        f.write("Ningbo pySTAMPS Stage-6 statistical-cost A/B\n")
        f.write("="*78 + "\n")
        f.write(f"pySTAMPS HEAD: {phead}\n")
        f.write(f"strict anneal: {args.strict_anneal}\n")
        f.write(f"LA enabled: {not args.no_la}\n")
        f.write(f"grid points: {n_grid_ps:,}\n")
        f.write(f"spatial edges: {n_edge:,}\n")
        f.write(f"old component bad p50/p95/max [%]: {summary['old_component_bad_percent_p50_p95_max']}\n")
        f.write(f"pySTAMPS component bad p50/p95/max [%]: {summary['pystamps_component_bad_percent_p50_p95_max']}\n")
        f.write(f"pySTAMPS-vs-old branch p50/p95/max [%]: {summary['pystamps_vs_old_branch_bad_percent_p50_p95_max']}\n")
        f.write(f"wrap-back max [rad]: {summary['wrap_back_max_rad']:.6e}\n\n")
        for r in rows:
            f.write(
                f"IFG {r['pair_id_1based']:03d} {r['date1']}->{r['date2']} | "
                f"old_final={100*r['current_stored_final_bad_fraction']:.2f}% | "
                f"old_comp={100*r['old_component_bad_fraction_large_components']:.2f}% | "
                f"pystamps_comp={100*r['pystamps_component_bad_fraction_large_components']:.2f}% | "
                f"new-vs-old={100*r['pystamps_vs_old_branch_bad_fraction_large_components']:.2f}%\n"
            )

    print()
    print("=" * 116)
    print("pySTAMPS STAGE-6 A/B COMPLETE")
    print("=" * 116)
    print("old comp p50/p95/max [%]      :", summary["old_component_bad_percent_p50_p95_max"])
    print("pystamps comp p50/p95/max [%] :", summary["pystamps_component_bad_percent_p50_p95_max"])
    print("new-vs-old p50/p95/max [%]    :", summary["pystamps_vs_old_branch_bad_percent_p50_p95_max"])
    print("wrap-back max [rad]            :", f"{summary['wrap_back_max_rad']:.3e}")
    print("summary                        :", txt)
    print("csv                            :", csv_path)
    print("=" * 116)


if __name__ == "__main__":
    main()
