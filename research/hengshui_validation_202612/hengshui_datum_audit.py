#!/usr/bin/env python3
"""Read-only Hengshui ST_DATUM replay. Run with --selftest or no arguments.
Uses SciPy/NumPy, h5py, pyproj, matplotlib. No raster I/O. Never fits GNSS.
Each group has an unknown integer history. Only differences within a certified
date class are compared. This is conditional on the supplied R4 and factors.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, json, time, zipfile, hashlib
from pathlib import Path
from fractions import Fraction
import numpy as np
import h5py
from pyproj import Transformer
from scipy.sparse import coo_matrix, eye, hstack, vstack, csr_matrix
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

BASE = Path.home() / "software/pystamps-v2-validation"
RUN = "hengshui_spacetime_datum_20261219_080610"
SITES = np.array([[115.549, 37.997], [115.735, 37.494]])


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def emit(k, obj):
    print("[DA_" + k + "]", json.dumps(obj, allow_nan=False), flush=True)


def dt(d):
    return np.array([np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:]}") for s in d])


def table(p, header, rows):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def design(rows, G, T, root):
    idx = np.full((G, T), -1, int)
    use = np.ones_like(idx, bool)
    use[root] = False
    use[:, 0] = False
    idx[use] = np.arange(use.sum())
    u, v, a, b = rows[:, :4].T
    col = np.stack((idx[v, b], idx[v, a], idx[u, b], idx[u, a]), 1).ravel()
    row = np.repeat(np.arange(len(rows)), 4)
    val = np.tile([1.0, -1.0, -1.0, 1.0], len(rows))
    m = col >= 0
    A = coo_matrix((val[m], (row[m], col[m])), shape=(len(rows), int(use.sum()))).tocsr()
    A.eliminate_zeros()
    return A, idx


def add(d, k, v):
    v += d.get(k, 0)
    if v:
        d[k] = v
    else:
        d.pop(k, None)


def divide(v, h):
    return v * h if abs(h) == 1 else Fraction(v) / h


def rat(v):
    return (
        int(round(v)) if abs(v - round(v)) < 1e-9 else Fraction(float(v)).limit_denominator(1000000)
    )


def sparse_rows(A):
    A = A.tocsr()
    for i, j in zip(A.indptr[:-1], A.indptr[1:]):
        yield {int(k): int(v) for k, v in zip(A.indices[i:j], A.data[i:j]) if v}


def reduced(expressions, row):
    z = {}
    for k, v in row.items():
        for j, t in expressions[k].items():
            add(z, j, v * t)
    return z


def quotient(A):
    """Exact rational elimination. Expression of each variable modulo row(A)."""
    piv = {}
    for d in sorted(sparse_rows(A), key=len):
        while d:
            k = max(d)
            h = d.pop(k)
            if k not in piv:
                piv[k] = {j: divide(-v, h) for j, v in d.items()}
                break
            for j, v in piv[k].items():
                add(d, j, h * v)
    Q = []
    for k in range(A.shape[1]):
        Q.append(reduced(Q, piv[k]) if k in piv else {k: 1})
    check(all(not reduced(Q, row) for row in sparse_rows(A)), "row reduction identity")
    return Q, len(piv)


def face(A, b, x, y):
    # All primal optima satisfy rows with strict dual slack. Find further
    # implicit equalities among saturated tight rows using the tangent cone.
    err = A @ x - b
    strict = np.array([abs(v) < 1 for v in y])
    Q, rank = quotient(A[strict])
    info = dict(strict_rows=int(strict.sum()), strict_rank=rank)
    active = np.flatnonzero((err == 0) & ~strict)
    D = []
    selected = []
    for i, row in zip(active, sparse_rows(A[active])):
        z = reduced(Q, row)
        if z:
            D.append({j: -y[i] * v for j, v in z.items()})
            selected.append(int(i))
    info.update(tangent_rows=len(D), face_complete=not D)
    if D:
        # Maximize sum s with 0<=s<=1 and Dd>=s. Positive dual multipliers
        # certify implied equalities. Verify both witnesses in rational arithmetic.
        keys = sorted({j for row in D for j in row})
        col = {k: i for i, k in enumerate(keys)}
        V = [(i, col[j], float(v)) for i, row in enumerate(D) for j, v in row.items()]
        ii, jj, val = zip(*V)
        m, n = len(D), len(keys)
        B = coo_matrix((val, (ii, jj)), shape=(m, n)).tocsr()
        r = linprog(
            np.r_[np.zeros(n), -np.ones(m)],
            A_ub=hstack((-B, eye(m))),
            b_ub=np.zeros(m),
            bounds=[(None, None)] * n + [(0, 1)] * m,
            method="highs-ds",
            options={"time_limit": 60.0},
        )
        if r.success:
            w = [rat(v) for v in -r.ineqlin.marginals]
            d = [rat(v) for v in r.x[:n]]
            witness = {}
            for a, row in zip(w, D):
                for k, v in row.items():
                    add(witness, k, a * v)
            if min(w) >= 0 and not witness:
                extra = [i for i, v in zip(selected, w) if v > 0]
                Q, rank = quotient(vstack((A[strict], A[extra]), format="csr"))
                info["face_complete"] = all(
                    a > 0 or sum(d[col[k]] * v for k, v in row.items()) > 0 for a, row in zip(w, D)
                )
    info.update(face_rank=rank, fixed_coordinates=sum(not z for z in Q))
    return Q, info


def solve(A, b, expected=None):
    m, n = A.shape
    I = eye(m, format="csr")
    M = hstack([A, -I, I], format="csr")
    c = np.r_[np.zeros(n), np.ones(2 * m)]
    r = linprog(
        c,
        A_eq=M,
        b_eq=b,
        bounds=[(None, None)] * n + [(0, None)] * (2 * m),
        method="highs-ds",
        options={"time_limit": 180.0},
    )
    check(r.success, "LP failed: " + r.message)
    x = np.rint(r.x[:n])
    check(np.max(abs(x), initial=0) < 2**45, "oversized coordinates")
    if abs(sum(abs(A @ x - b)) - r.fun) > 1e-6:
        B = vstack((M, csr_matrix(c[None, :])), format="csr")
        lo = np.r_[np.full(n, -np.inf), np.zeros(2 * m)]
        s = milp(
            np.zeros(n + 2 * m),
            integrality=np.r_[np.ones(n), np.zeros(2 * m)],
            bounds=Bounds(lo, np.inf),
            constraints=LinearConstraint(B, np.r_[b, -np.inf], np.r_[b, r.fun + 1e-7]),
            options={"time_limit": 120.0},
        )
        check(s.x is not None, "no integer witness at LP bound")
        x = np.rint(s.x[:n])
    check(np.max(abs(x), initial=0) < 2**45, "oversized integer witness")
    # Exact dual feasibility and zero duality gap for the reduced unit L1 model.
    y = [rat(v) for v in r.eqlin.marginals]
    z = {}
    for v, row in zip(y, sparse_rows(A)):
        for j, t in row.items():
            add(z, j, v * t)
    residual = A @ x - b
    cost = sum(abs(int(v)) for v in residual)
    check(
        not z and max(map(abs, y)) <= 1 and sum(int(t) * v for t, v in zip(b, y)) == cost,
        "dual witness not exactly recovered",
    )
    if expected is not None:
        check(cost == expected, "objective differs from source")
    Q, info = face(A, b, x, y)
    info.update(
        variables=n,
        factors=m,
        integer_cost=cost,
        nonzero_residuals=int(np.count_nonzero(residual)),
        exact_duality=True,
    )
    return x, Q, info


def station(idx, groups, Q, x):
    u, v = groups
    ids = {}
    classes = []
    offset = []
    for a, b in zip(idx[u], idx[v]):
        row = {}
        if a >= 0:
            add(row, int(a), 1)
        if b >= 0:
            add(row, int(b), -1)
        sig = tuple(sorted(reduced(Q, row).items()))
        classes.append(ids.setdefault(sig, len(ids)))
        offset.append(sum(h * x[k] for k, h in row.items()))
    return np.array(classes), np.array(offset)


def same(c):
    return c[:, None] == c[None, :]


def tally(c):
    sizes = np.bincount(c)
    return dict(
        class_sizes=sizes.tolist(),
        first_class=int(sizes[0]),
        nontrivial_dates=int(sizes[sizes > 1].sum()),
        pairs=int(sum(sizes * (sizes - 1) // 2)),
        within_class_differences=int(sum(sizes - 1)),
    )


def holdout(A, b, Q, x):
    rows = list(sparse_rows(A))
    simple = np.array([all(not Q[k] for k in row) for row in rows], bool)
    use = np.array([not reduced(Q, row) for row in rows], bool)
    diff = np.where(use, A @ x - b, np.nan)
    return simple, use, diff


def read_source(p):
    check(not (p / "INCOMPLETE").exists(), "unfinished ST_DATUM input")
    old = json.loads((p / "summary.json").read_text())
    with np.load(p / "quotient_factors.npz", allow_pickle=False) as z:
        rows, refs, pairs = [z[k] for k in ("factors", "reference_indices", "pairs")]
    check(all(np.issubdtype(a.dtype, np.integer) for a in (rows, refs, pairs)), "noninteger arrays")
    with h5py.File(p / "datum_candidates.h5", "r") as h:
        check(
            h.attrs["schema"] == "pystamps.measurement.spacetime_datum.v1"
            and h.attrs["status"] == "complete_candidate",
            "ST_DATUM schema/status",
        )
        np.testing.assert_array_equal(refs, h["reference_indices"][:])
        d = h["dates"][:].astype("U8")
        T = len(d)
        G = len(refs)
        xy = h["xy_m"][:]
        cg = h["ps_reference_group"][:]
        kind = h["kind"][:]
        original = h["station_contrast_identifiable"][:].astype(bool)
        prior = h["station_contrast_mm"][:]
        k0 = h["integer_datum"][:]
        factor = float(h.attrs["los_factor_mm_per_rad"])
        check(
            np.all(np.diff(dt(d)).astype(int) > 0) and len(np.unique(refs)) == G and G > 1,
            "date or reference axis",
        )
        check(
            np.all((refs >= 0) & (refs < len(xy))) and np.all(kind[refs] == 0),
            "bad reference point",
        )
        np.testing.assert_array_equal(cg[refs], np.arange(G))
        root = int(cg[int(h.attrs["reference_index"])])
        check(root >= 0 and refs[root] == old["joint"]["root_reference"], "root mismatch")
        full = Path(h.attrs["r4_full_source"])
        sol = Path(h.attrs["r4_source"])
        check(
            not (full.parent / "INCOMPLETE").exists() and not (sol.parent / "INCOMPLETE").exists(),
            "R4 incomplete",
        )
        with h5py.File(full, "r") as r:
            check(
                r.attrs["schema"] == "pystamps.measurement.r4.full_support.v1"
                and r.attrs["status"] == "complete_candidate"
                and Path(r.attrs["source"]).resolve() == sol.resolve(),
                "R4 source",
            )
            check(float(r.attrs["los_factor_mm_per_rad"]) == factor, "LOS scale")
            for k in ("radar_xy", "xy_m", "dates", "kind"):
                np.testing.assert_array_equal(h[k][:], r[k][:])
            np.testing.assert_array_equal(h["old_component"][:], r["component"][:])
            ok = (
                r["split_candidate"][:].astype(bool)
                & r["full_candidate"][:].astype(bool)
                & (kind == 0)
                & (cg >= 0)
            )
            sites = np.column_stack(
                Transformer.from_crs(4326, 32650, always_xy=True).transform(*SITES.T)
            )
            sup = []
            series = []
            groups = []
            for site, previous in zip(sites, old["gnss"]["support"]):
                dist = np.linalg.norm(xy - site, axis=1)
                ids = np.flatnonzero(ok & (dist <= 100))
                check(len(ids) > 0, "missing original station support")
                g = int(
                    min(
                        np.unique(cg[ids]),
                        key=lambda k: (
                            -int((cg[ids] == k).sum()),
                            dist[ids[cg[ids] == k]].min(),
                            int(k),
                        ),
                    )
                )
                ids = ids[cg[ids] == g]
                ids = ids[np.argsort(dist[ids], kind="stable")[:5]]
                check(
                    previous["group"] == g
                    and previous["selected_ps"] == len(ids)
                    and abs(previous["nearest_m"] - dist[ids[0]]) < 1e-5,
                    "station selection changed",
                )
                j = np.sort(ids)
                ref = int(refs[g])
                check(np.all(r["reference_index"][j] == ref), "reference mapping")
                f = r["full_native_canonical_phasor"][ref].astype(complex)
                check(np.all(np.isfinite(f) & (abs(f) > 0)), "invalid phasor")
                series.append(
                    np.median(r["total_los_mm"][j].astype(float), axis=0)
                    + factor * np.angle(f * f[0].conj())
                )
                groups.append(g)
                sup.append(
                    dict(
                        group=g,
                        site=previous["site"],
                        indices=ids.tolist(),
                        distance_m=dist[ids].tolist(),
                    )
                )
            check(len(series) == 2 and np.isfinite(series).all(), "station series")
    check(rows.shape == (old["joint"]["factors"], 5) and k0.shape == (G, T), "cache shape")
    check(np.max(np.abs(rows[:, 4].astype(float))) < 2**45, "unsafe integer range")
    check(
        np.all((rows[:, :2] >= 0) & (rows[:, :2] < G)) and np.all(rows[:, 0] != rows[:, 1]),
        "group bounds",
    )
    check(
        np.all(pairs[:, 0] >= 0) and np.all(pairs[:, 1] < T) and np.all(pairs[:, 0] < pairs[:, 1]),
        "edge bounds",
    )
    count = {}
    for a, b in rows[:, 2:4]:
        count[a, b] = count.get((a, b), 0) + 1
    check(len(old["epochs"]) == len(pairs) == len(set(map(tuple, pairs))), "edge count")
    for (a, b), rec in zip(pairs, old["epochs"]):
        check(
            [d[a], d[b]] == rec["dates"] and count.pop((a, b), 0) == rec["factors"], "edge replay"
        )
    check(not count, "unlisted temporal edges")
    return rows, G, T, root, d, groups, series[0] - series[1], factor, sup, old, original, prior, k0


def compare(d, c, y, path):
    truth = {}
    res = np.full(len(d), np.nan)
    pred = res.copy()
    obs = res.copy()
    dates = dt(d)
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            check({"date", "gnss_mm"} <= set(r.fieldnames or []), "S61 columns")
            for row in r:
                key = row["date"].strip().replace("-", "")
                check(
                    key not in truth and len(key) == 8 and key.isdigit(),
                    "duplicate or invalid GNSS date",
                )
                truth[key] = float(row["gnss_mm"] or "nan")
    gn = np.array([truth.get(v, np.nan) for v in d])
    stats = []
    for i in np.unique(c):
        a = np.flatnonzero((c == i) & np.isfinite(gn))
        s = dict(group=int(i), size=int((c == i).sum()), matched=len(a))
        if len(a) >= 2:
            pred[a] = y[a] - y[a[0]]
            obs[a] = gn[a] - gn[a[0]]
            res[a] = pred[a] - obs[a]
            s.update(
                start=str(d[a[0]]),
                end=str(d[a[-1]]),
                span_days=int((dates[a[-1]] - dates[a[0]]).astype(int)),
            )
        if len(a) >= 10:
            t = (dates[a] - dates[a[0]]).astype(float) / 365.2425
            t -= t.mean()
            s.update(
                rms_excluding_reference_mm=float(np.sqrt(np.mean(res[a[1:]] ** 2))),
                rate_bias_mm_yr=float(t @ res[a] / (t @ t)),
            )
        stats.append(s)
    qualify = [s for s in stats if s["matched"] >= 10]
    status = (
        "missing_csv"
        if not path.is_file()
        else ("exploratory_within_class" if qualify else "under_10_matches_per_class")
    )
    return (
        pred,
        obs,
        res,
        gn,
        dict(
            status=status,
            dates_in_csv=int(np.isfinite(gn).sum()),
            qualifying_classes=len(qualify),
            largest_matched=max(s["matched"] for s in stats),
            classes=stats,
            scope="Total LOS HS01-HS02, approximate coordinates, S61 sign assumed, earliest common date per class, no fitted alignment. Groups never joined.",
        ),
    )


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=155, bbox_inches="tight")
    plt.close(fig)


def plot(out, d, old, summary, struct, c, original, sup, pred, obs, res, te, use, diff, fixed):
    X = dt(d)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for lag, color in zip([1, 2, 3], ["#076d75", "#d38b26", "#5262ad"]):
        rows = [r for r in old["epochs"] if r["lag"] == lag]
        if not rows:
            continue
        xx = dt([r["dates"][0] for r in rows])
        for a, key in zip(ax, ["eligible_arcs", "factors"]):
            a.plot(xx, [r[key] for r in rows], ".-", lw=1, label=f"lag {lag}", color=color)
    ax[0].set(title="Spatial support per measured time edge", ylabel="Eligible arcs")
    ax[0].legend(ncol=3)
    ax[1].set(ylabel="Retained factors", xlabel="First acquisition of pair")
    save(fig, out, "01_factor_support.png")
    fig, ax = plt.subplots(2, 1, figsize=(11, 6))
    bad = use & (diff != 0)
    for m, name, color in [
        (~use, "Unresolved", "#c8d3db"),
        (use & ~bad, "Agreement", "#147f78"),
        (bad, "Disagreement", "#c24634"),
    ]:
        a = np.bincount(te[m, 2], minlength=len(d))
        if name == "Unresolved":
            bottom = np.zeros(len(d))
        ax[0].bar(X, a, bottom=bottom, width=8, label=name, color=color)
        bottom += a
    ax[0].legend(ncol=3)
    ax[0].set(title="Lag 2 excluded only from the reduced fit", ylabel="Factors")
    if bad.any():
        ax[1].scatter(X[te[bad, 2]], diff[bad], color="#c24634")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set(
        xlabel="First acquisition of pair", ylabel="Disagreement (cycles)", xlim=ax[0].get_xlim()
    )
    save(fig, out, "02_lag2_holdout.png")
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), height_ratios=[3, 1])
    ax[0].imshow(
        fixed[:, 1:],
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(["#e4eaf0", "#117976"]),
        vmin=0,
        vmax=1,
    )
    ax[0].set(
        title="Root-relative integer coordinates | first epoch excluded",
        ylabel="Group",
        xlabel="Epoch index after first acquisition (zero based)",
    )
    ax[1].plot(X[1:], fixed[:, 1:].sum(0), color="#117976")
    ax[1].set(ylabel="Fixed groups incl. root")
    save(fig, out, "03_fixed_coordinates.png")
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, cl, name in zip(
        ax, [struct, c], ["Design row space | upper bound", "Certified on optimal face"]
    ):
        M = same(cl).astype(int)
        np.fill_diagonal(M, 2)
        a.imshow(
            M,
            cmap=ListedColormap(["#e9edf1", "#08796d", "#acb5c2"]),
            interpolation="nearest",
            vmin=0,
            vmax=2,
        )
        a.set(
            title=name + "\n" + str(tally(cl)["pairs"]) + " date pairs",
            xlabel="Epoch index",
            ylabel="Epoch index",
        )
    save(fig, out, "04_station_date_pairs.png")
    fig, ax = plt.subplots(2, 1, figsize=(11, 6))
    for i, s in enumerate(sup):
        ax[0].scatter(s["distance_m"], [i] * len(s["indices"]), s=45, label=s["site"])
    ax[0].set(
        xlim=(0, 101),
        ylim=(-0.5, 1.5),
        yticks=[0, 1],
        yticklabels=["HS01", "HS02"],
        xlabel="Distance to approximate antenna position (m)",
        title="Frozen PS support | 100 m",
    )
    ax[1].scatter(X, c, s=22, color="#107b75", label="Class")
    ax[1].scatter(
        X[original],
        c[original],
        s=60,
        facecolors="none",
        edgecolors="#d86227",
        label="Previous reference mask",
    )
    ax[1].legend()
    ax[1].set(ylabel="Date class", xlabel="Only dates in the same class share a datum")
    save(fig, out, "05_station_support.png")
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    valid = np.isfinite(res)
    if valid.any():
        for i in np.unique(c[valid]):
            m = (c == i) & valid
            ax[0].scatter(X[m], pred[m], s=25, color="#0b7974")
            ax[0].scatter(X[m], obs[m], marker="x", s=25, color="#252945")
            ax[1].scatter(
                X[m],
                res[m],
                s=26,
                c=np.full(m.sum(), i),
                cmap="tab20",
                vmin=0,
                vmax=max(1, c.max()),
            )
        ax[0].legend(["InSAR", "GNSS"])
        ax[1].axhline(0, color="grey", lw=0.6)
    else:
        ax[0].text(0.5, 0.5, "No within-class matched pair", ha="center", transform=ax[0].transAxes)
    ax[0].set(
        title="HS01 - HS02 | separate first common date in each class",
        ylabel="Relative total LOS (mm)",
    )
    ax[1].set(ylabel="InSAR - GNSS (mm)", xlabel=summary["gnss"]["status"])
    save(fig, out, "06_gnss_within_classes.png")


def audit(base, p, out):
    start = time.monotonic()
    rows, G, T, root, d, groups, base_los, factor, sup, old, original, prior, k0 = read_source(p)
    summary = dict(
        source=str(p),
        support=sup,
        epochs=T,
        publication_allowed=False,
        production_solver_changed=False,
        sar_raster_reads=0,
        sha256_factors=hashlib.sha256((p / "quotient_factors.npz").read_bytes()).hexdigest(),
    )
    emit("SUPPORT", sup)
    lag2 = rows[:, 3] - rows[:, 2] == 2
    tr = rows[~lag2]
    te = rows[lag2]
    A, idx = design(tr, G, T, root)
    B, _ = design(te, G, T, root)
    x, Q, cv = solve(A, tr[:, 4], old["temporal_check"]["fit"]["integer_cost"])
    simple, use, diff = holdout(B, te[:, 4], Q, x)
    cv.update(
        previous_testable=old["temporal_check"]["testable"],
        heldout=len(te),
        testable=int(use.sum()),
        separately_fixed=int(simple.sum()),
        contrast_only=int((use & ~simple).sum()),
        disagreements=int(np.count_nonzero(use & (diff != 0))),
        scope="shared linked observations",
    )
    summary["lag2"] = cv
    emit("LAG2", cv)
    A, idx = design(rows, G, T, root)
    x, Q, joint = solve(A, rows[:, 4], old["joint"]["integer_cost"])
    fixed = idx < 0
    fixed[~fixed] = [not z for z in Q]
    known = (idx >= 0) & fixed & np.isfinite(k0)
    np.testing.assert_array_equal(k0[known], x[idx[known]])
    joint.update(
        all_epochs_groups=int(fixed.all(1).sum()),
        prior_coordinates_not_recertified=int(((idx >= 0) & ~fixed & np.isfinite(k0)).sum()),
    )
    summary["joint"] = joint
    emit("JOINT", joint)
    Qall, rank = quotient(A)
    struct, _ = station(idx, groups, Qall, x)
    c, h = station(idx, groups, Q, x)
    check(np.all(~same(c) | same(struct)), "certified pair outside design row space")
    y = base_los + factor * 2 * np.pi * h
    common = original & (c == c[0])
    check(common[0], "first epoch missing")
    np.testing.assert_allclose(y[common] - y[0], prior[common] - prior[0], atol=1e-5, rtol=0)
    s = dict(
        total_pairs=T * (T - 1) // 2,
        design_rank=rank,
        design_nullity=A.shape[1] - rank,
        structural_upper=tally(struct),
        certified=tally(c),
        old_first_class=int(original.sum()),
        old_dates_not_recertified=int((original & ~common).sum()),
        structural_breaks=[str(v) for v in d[1:][np.diff(struct) != 0]],
        certified_breaks=[str(v) for v in d[1:][np.diff(c) != 0]],
    )
    summary["dates"] = s
    emit("DATES", s)
    # No GNSS values are read before the classes and support are frozen.
    pred, obs, res, gn, g = compare(
        d, c, y, base / "hengshui_s61_ultimate_aps_v1/station_differential.csv"
    )
    summary["gnss"] = g
    emit(
        "GNSS",
        {k: v for k, v in g.items() if k != "classes"}
        | {"qualified": [v for v in g["classes"] if v["matched"] >= 10]},
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "INCOMPLETE").touch()
    # Carry the small reduced system for reproducible follow-up checks.
    np.savez_compressed(
        out / "reduced_system.npz",
        factors=rows,
        dates=d,
        groups=groups,
        root=root,
        num_groups=G,
        certified_classes=c,
        design_classes=struct,
        root_fixed_mask=fixed,
    )

    def finite(z):
        return float(z) if np.isfinite(z) else ""

    table(
        out / "lag2.csv",
        ["u", "v", "start", "end", "testable", "individually_fixed", "error_cycles"],
        (
            (u, v, d[a], d[b], int(use[i]), int(simple[i]), finite(diff[i]))
            for i, (u, v, a, b, k) in enumerate(te)
        ),
    )
    table(
        out / "dates.csv",
        [
            "date",
            "design_class",
            "certified_class",
            "old_mask",
            "gnss_available",
            "insar_relative_mm",
            "gnss_relative_mm",
            "residual_mm",
        ],
        (
            (
                d[i],
                struct[i],
                c[i],
                int(original[i]),
                int(np.isfinite(gn[i])),
                finite(pred[i]),
                finite(obs[i]),
                finite(res[i]),
            )
            for i in range(T)
        ),
    )
    table(
        out / "pairs.csv",
        [
            "start",
            "end",
            "structurally_possible",
            "certified",
            "insar_change_mm",
            "gnss_change_mm",
            "difference_mm",
        ],
        (
            (
                d[a],
                d[b],
                int(struct[a] == struct[b]),
                int(c[a] == c[b]),
                finite(y[b] - y[a]) if c[a] == c[b] else "",
                finite(gn[b] - gn[a]) if c[a] == c[b] else "",
                finite(res[b] - res[a]) if c[a] == c[b] else "",
            )
            for a in range(T)
            for b in range(a + 1, T)
        ),
    )
    plot(out, d, old, summary, struct, c, original, sup, pred, obs, res, te, use, diff, fixed)
    summary["seconds"] = time.monotonic() - start
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    archive = out / "hengshui_datum_audit.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in (".png", ".csv", ".json", ".npz"):
                z.write(f, f.name)
    (out / "INCOMPLETE").unlink()
    emit(
        "DONE",
        dict(
            archive=str(archive),
            seconds=summary["seconds"],
            sar_raster_reads=0,
            publication_allowed=False,
        ),
    )


def selftest():
    r = np.array([[1, 2, 1, 2, 3], [1, 2, 2, 3, 2], [1, 2, 4, 5, -2]])
    A, idx = design(r, 3, 6, 0)
    x, Q, rep = solve(A, r[:, 4], 0)
    c, h = station(idx, [1, 2], Q, x)
    np.testing.assert_array_equal(c, [0, 1, 1, 1, 2, 2])
    check(tally(c)["pairs"] == 4 and h[3] - h[1] == -5, "intra-class sign")
    B, _ = design(np.array([[1, 2, 1, 3, 5], [1, 2, 0, 2, 0]]), 3, 6, 0)
    simple, use, diff = holdout(B, [5, 0], Q, x)
    check(not simple.any() and use.tolist() == [True, False] and diff[0] == 0, "holdout contrast")
    for b, known in [([0, 2], False), ([0, 0], True), ([0, 1, 1], True)]:
        x, Q, rep = solve(csr_matrix(np.ones((len(b), 1))), np.array(b))
        check((not Q[0]) == known, "L1 ties")
    Q, rep = face(csr_matrix([[1.0], [1.0]]), np.zeros(2), np.zeros(1), [1, -1])
    check(not Q[0] and rep["face_complete"], "implied equality")
    Q, rk = quotient(csr_matrix([[1.0, 1.0, 0.0], [1.0, -1.0, 1.0]]))
    check(rk == 2 and not reduced(Q, {0: 2, 2: 1}), "rational row space")
    emit(
        "SELFTEST",
        dict(
            passed=True,
            tests=[
                "disconnected dates",
                "sign",
                "contrast-only holdout",
                "L1 ties",
                "implicit constraints",
                "rational elimination",
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    selftest()
    if not args.selftest:
        audit(
            args.base,
            args.source or args.base / RUN,
            args.out or args.base / ("hengshui_datum_audit_" + time.strftime("%Y%m%d_%H%M%S")),
        )
