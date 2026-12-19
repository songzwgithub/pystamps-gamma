#!/usr/bin/env python3
"""Hengshui network loss audit. Input: completed DA, ST_DATUM and R4 caches.
No production writes, no SAR rasters, no parameter or station selection.
Intermediate row spaces are optimistic bounds for the fixed R4 quotient.
Only the existing DA certified classes enter the within-class GNSS diagnostics.
Use --da-only for a portable run with the extracted DA archive.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, json, time, zipfile, hashlib
from pathlib import Path
from fractions import Fraction
import numpy as np
import importlib.util
from scipy.sparse.csgraph import connected_components, depth_first_order
from scipy.sparse import coo_matrix, eye, hstack, vstack, csr_matrix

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
    print("[NET_" + k + "]", json.dumps(obj, allow_nan=False), flush=True)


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


AUDIT = "hengshui_datum_audit_20261219_082123"
REPO = Path.home() / "software/pystamps-gamma-v2"
STAGES = [
    "R4_graph",
    "Geometry",
    "Finite_AB",
    "Coherence",
    "Direct_phase",
    "AB_agreement",
    "Wrap_margin",
    "Two_paths",
    "Random_split",
    "Accepted",
]
DESCRIPTIONS = [
    "All cross-group arcs on the contracted R4 graph, even if unusable",
    "Original distance, node validity and geometry gates",
    "Both temporal observations finite",
    "Minimum A/B magnitude >= 0.35",
    "Direct-to-linked phase discrepancy <= 0.8 rad",
    "Wrapped A/B arc difference <= 0.5 rad",
    "Absolute wrapped arc phase < pi - 0.35 rad",
    "Two edge-disjoint paths on contracted multigraph, ignoring actual fold colors",
    "Connected in both original disjoint arc folds, before the per-fold integer tests",
    "Actual saved factors after spatial optimal-face and A/B integer checks",
]


def module(path, name):
    check(path.is_file(), "Missing historical module " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def labels(n, e):
    e = np.asarray(e, int).reshape(-1, 2)
    A = coo_matrix((np.ones(len(e), dtype=np.int32), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return connected_components(A, directed=False)[1]


def redundant(n, e):
    """Bridge-free blocks. Keep parallel original arcs after R4 contraction.
    Orient DFS tree edges down and every other edge up. SCCs are exactly the
    edge-biconnected blocks. One temporary parent per CC gives a single DFS.
    """
    if not len(e):
        return np.arange(n)
    u, v = e.T
    A = coo_matrix((np.ones(len(e), np.int32), (u, v)), shape=(n, n)).tocsr()
    A = A + A.T
    lab = connected_components(A, directed=False)[1]
    starts = np.unique(lab, return_index=True)[1]
    r, c = A.nonzero()
    B = coo_matrix(
        (
            np.ones(len(r) + len(starts), np.int32),
            (np.r_[r, np.full(len(starts), n)], np.r_[c, starts]),
        ),
        shape=(n + 1, n + 1),
    ).tocsr()
    order, pred = depth_first_order(B, n, directed=True, return_predecessors=True)
    check(len(order) == n + 1, "DFS coverage")
    pos = np.empty(n + 1, int)
    pos[order] = np.arange(n + 1)
    C = A.tocoo()
    m = pos[C.row] < pos[C.col]
    lo, hi = C.row[m], C.col[m]
    tree = pred[hi] == lo
    back = ~tree | (C.data[m] > 1)
    ii = np.r_[lo[tree], hi[back]]
    jj = np.r_[hi[tree], lo[back]]
    D = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n)).tocsr()
    return connected_components(D, directed=True, connection="strong")[1]


def meet(a, b):
    return np.unique(np.column_stack([a, b]), axis=0, return_inverse=True)[1].ravel()


def nested(a, b):
    return not np.any(same(b) & ~same(a))


def basis(lab, a, b):
    roots = {}
    for j, k in enumerate(lab):
        i = roots.setdefault(k, j)
        if i != j:
            yield (i, j, a, b, 0)


def ceiling(rows, G, T, root, groups):
    A, idx = design(np.asarray(rows, int).reshape(-1, 5), G, T, root)
    Q, rk = quotient(A)
    c, _ = station(idx, groups, Q, np.zeros(A.shape[1]))
    # Independent station degrees of freedom left modulo all existing rows.
    u, v = groups
    piv = {}
    needed = []
    for t in range(1, T):
        d = {}
        for g, s in [(u, 1), (v, -1)]:
            j = idx[g, t]
            if j >= 0:
                add(d, j, s)
        z = reduced(Q, d)
        while z:
            k = max(z)
            h = z.pop(k)
            if k not in piv:
                piv[k] = {i: divide(-v, h) for i, v in z.items()}
                needed.append(t)
                break
            for j, vv in piv[k].items():
                add(z, j, h * vv)
    m = tally(c)
    return c, dict(
        rank=rk,
        station_missing_rank=len(needed),
        largest_class=int(np.bincount(c).max()),
        pairs=m["pairs"],
        dates_in_blocks=m["nontrivial_dates"],
    )


def load_da(p):
    check(not (p / "INCOMPLETE").exists(), "incomplete DA")
    meta = json.loads((p / "summary.json").read_text())
    with np.load(p / "reduced_system.npz", allow_pickle=False) as z:
        q = {k: z[k] for k in z.files}
    d = q["dates"].astype("U8")
    check(np.all(np.diff(dt(d)).astype(int) > 0), "date order")
    with (p / "dates.csv").open(encoding="utf-8-sig", newline="") as f:
        tab = list(csv.DictReader(f))
    np.testing.assert_array_equal(d, [r["date"] for r in tab])
    np.testing.assert_array_equal(q["certified_classes"], [int(r["certified_class"]) for r in tab])
    check(tally(q["certified_classes"]) == meta["dates"]["certified"], "class mismatch")
    np.testing.assert_array_equal(q["groups"], [i["group"] for i in meta["support"]])
    check([i["site"] for i in meta["support"]] == ["HS01", "HS02"], "station order")
    return q, d, meta, tab


def gnss_stats(d, c, tab):
    """Offsets cancel within each class. No interclass trend, no sign fitting."""
    vals = np.array(
        [
            [float(r[k] or "nan") for k in ("insar_relative_mm", "gnss_relative_mm", "residual_mm")]
            for r in tab
        ]
    )
    np.testing.assert_allclose(
        vals[:, 0] - vals[:, 1], vals[:, 2], atol=1e-6, rtol=0, equal_nan=True
    )
    obs, truth, res = vals.T
    avail = np.array([bool(int(r["gnss_available"])) for r in tab])
    records = []
    parts = []
    intervals = []
    sse = 0.0
    nd = 0
    matched = 0
    for k in np.unique(c):
        ix = np.flatnonzero(c == k)
        if len(ix) < 2:
            continue
        j = ix[avail[ix]]
        m = len(j)
        record = dict(
            group=int(k), epochs=len(ix), matched=m, start=str(d[ix[0]]), end=str(d[ix[-1]])
        )
        if m >= 2:
            check(
                np.isfinite(vals[j]).all() and np.max(abs(vals[j[0]])) < 1e-5,
                "bad common reference",
            )
            z = res[j]
            z0 = z - z.mean()
            sse += z0 @ z0
            nd += m - 1
            matched += m
            ij = np.triu_indices(m, 1)
            a = j[ij[0]]
            b = j[ij[1]]
            dif = res[b] - res[a]
            record.update(
                first_match=str(d[j[0]]),
                last_match=str(d[j[-1]]),
                pairs=len(a),
                pair_rms_mm=float(np.sqrt(np.mean(dif**2))),
                max_pair_abs_mm=float(np.max(abs(dif))),
                consecutive_rms_mm=float(np.sqrt(np.mean(np.diff(z) ** 2))),
            )
            intervals.extend(
                [
                    (
                        int(k),
                        d[x],
                        d[y],
                        int((dt([d[y]])[0] - dt([d[x]])[0]).astype(int)),
                        float(obs[y] - obs[x]),
                        float(truth[y] - truth[x]),
                        float(res[y] - res[x]),
                    )
                    for x, y in zip(a, b)
                ]
            )
            parts.append((int(k), j, vals[j]))
        records.append(record)
    report = dict(
        status="within_class_short_intervals" if nd else "no_comparable_intervals",
        n_matched_in_usable_groups=matched,
        groups_used=len(parts),
        contrast_dimension=nd,
        pair_count=len(intervals),
        within_class_scatter_mm=float(np.sqrt(sse / nd)) if nd else None,
        all_pairs_rms_mm=(
            float(np.sqrt(np.mean([row[-1] ** 2 for row in intervals]))) if nd else None
        ),
        groups=records,
        scope="Descriptive only. Shared dates, approximate antenna positions, S61 HS01 minus HS02 sign assumed, total LOS. No rate or cross-class tie.",
    )
    return report, parts, intervals


def replay(q, b, st, rows, groups, source, progress=True):
    """Generate nested topological bounds without modifying the accepted data."""
    g = b["group"]
    gr = b["gref"]
    ng = b["ng"]
    G = b["G"]
    u, v = b["u"], b["v"]
    P = q["pairs"]
    d = q["d"]
    check(len(source) == len(P), "edge count")
    idx = np.flatnonzero(b["use"])
    U = u[idx]
    V = v[idx]
    E = np.column_stack((g[U], g[V]))
    fold = b["fold"][idx]
    cross = g[u] != g[v]
    static = [labels(ng, np.column_stack((g[u[cross]], g[v[cross]])))[gr], labels(ng, E)[gr]]
    labs = []
    counts = []
    log = []
    t0 = time.monotonic()
    for i, (a, h) in enumerate(P):
        raw = q["raw"][:, :, i]
        ph = st.wrap(b["theta"][:, :, h] - b["theta"][:, :, a])
        delta = b["z"][:, :, h] - b["z"][:, :, a]
        small = st.wrap(delta[V] - delta[U])
        finite = np.isfinite(raw).all(1)
        mag = finite & (abs(raw).min(1) >= 0.35)
        phase = mag & (abs(st.wrap(np.angle(raw) - ph)).max(1) <= 0.8)
        masks = [m[U] & m[V] for m in (finite, mag, phase)]
        masks.append(masks[-1] & (abs(st.wrap(small[:, 0] - small[:, 1])) <= 0.5))
        masks.append(masks[-1] & (abs(small).max(1) < np.pi - 0.35))
        ok = masks[-1]
        e = E[ok]
        r = source[i]
        check(
            [d[a], d[h]] == r["dates"] and len(e) == r["eligible_arcs"],
            f"eligible arc mismatch on edge {i}",
        )
        ll = list(static)
        prev = None
        for m in masks:
            ll.append(
                ll[-1]
                if (prev is not None and np.array_equal(prev, m)) or m.all()
                else labels(ng, E[m])[gr]
            )
            prev = m
        ll.append(redundant(ng, e)[gr])
        left, right = [labels(ng, E[ok & (fold == s)])[gr] for s in (0, 1)]
        ll.append(meet(left, right))
        actual = rows[(rows[:, 2] == a) & (rows[:, 3] == h), :2]
        check(len(actual) == r["factors"], "accepted row count")
        ll.append(labels(G, actual))
        for k in range(1, len(ll)):
            check(nested(ll[k - 1], ll[k]), f"non-nested network: edge {i}, stage {STAGES[k]}")
        labs.append(ll)
        counts.append([int(cross.sum()), len(E), *[int(m.sum()) for m in masks]])
        tie = [int(l[groups[0]] == l[groups[1]]) for l in ll]
        loss = next((name for name, t in zip(STAGES, tie) if not t), "kept")
        log.append(
            [
                i,
                d[a],
                d[h],
                h - a,
                loss,
                *counts[-1],
                *tie,
                int(left[groups[0]] == left[groups[1]]),
                int(right[groups[0]] == right[groups[1]]),
            ]
        )
        if progress and (i % 40 == 0 or i == len(P) - 1):
            emit("EDGE", dict(done=i + 1, total=len(P), seconds=round(time.monotonic() - t0, 2)))
    return np.array(labs), np.array(counts), log


def summarize(labs, P, G, T, root, groups, original):
    classes = []
    stats = []
    prev = None
    for k, name in enumerate(STAGES):
        rows = [r for l, (a, b) in zip(labs[:, k], P) for r in basis(l, a, b)]
        c, r = ceiling(rows, G, T, root, groups)
        check(prev is None or nested(prev, c), "non-nested temporal result")
        r.update(
            stage=name,
            direct_edges=int(np.sum(labs[:, k, groups[0]] == labs[:, k, groups[1]])),
            pairs_lost=int(stats[-1]["pairs"] - r["pairs"]) if stats else 0,
            missing_rank_added=(
                int(r["station_missing_rank"] - stats[-1]["station_missing_rank"]) if stats else 0
            ),
        )
        stats.append(r)
        classes.append(c)
        prev = c
        emit("STAGE", r)
    np.testing.assert_array_equal(same(classes[-1]), same(original))
    return np.array(classes), stats


def save(f, out, name):
    f.tight_layout()
    f.savefig(out / name, dpi=145, bbox_inches="tight")
    plt.close(f)


def basic_plots(out, d, c, parts, intervals, p):
    x = dt(d)
    f, aa = plt.subplots(2, 1, figsize=(11, 6), height_ratios=[2, 1])
    sizes = np.bincount(c)
    usable = sizes[c] > 1
    for a in aa:
        a.grid(alpha=0.15)
    aa[0].bar(x, sizes[c], width=9, color=np.where(usable, "#0b776d", "#acbbc9"))
    aa[0].set(
        title="Station date classes | dates of equal size can belong to different classes",
        ylabel="Class size",
    )
    for k in np.flatnonzero(sizes > 1):
        j = np.flatnonzero(c == k)
        aa[0].text(x[j[len(j) // 2]], len(j) + 0.2, "C" + str(k), ha="center")
    aa[0].set_ylim(0, max(sizes) + 2)
    with (p / "lag2.csv").open(encoding="utf-8-sig", newline="") as src:
        lr = list(csv.DictReader(src))
    freq = np.zeros((3, len(d)), int)
    ix = {s: i for i, s in enumerate(d)}
    for r in lr:
        m = 0 if not int(r["testable"]) else (1 if float(r["error_cycles"]) == 0 else 2)
        freq[m, ix[r["start"]]] += 1
    for j in (0, 2):
        aa[1].scatter(x, freq[j], label=["Unresolved", "", "Disagreements"][j], s=13)
    aa[1].set(title="Lag 2 holdout by first date | linked observations shared", ylabel="Factors")
    aa[1].legend(ncol=2)
    save(f, out, "01_dates_and_holdout.png")
    f, aa = plt.subplots(
        max(1, len(parts)), 2, figsize=(11, 2.65 * max(1, len(parts))), squeeze=False
    )
    if not parts:
        aa[0, 0].text(0.1, 0.5, "No within-class GNSS overlap")
    for (a, b), (k, j, Y) in zip(aa, parts):
        labels2 = [str(d[t])[2:] for t in j]
        a.plot(x[j], Y[:, 0], "o-", color="#08786e", label="InSAR")
        a.plot(x[j], Y[:, 1], "x--", color="#35456a", label="GNSS")
        b.axhline(0, c=".6", lw=0.8)
        b.scatter(x[j][1:], Y[1:, 2], c="#c15b30")
        a.set(title=f"C{k} | HS01 - HS02 relative LOS", ylabel="mm")
        a.legend(fontsize=8)
        b.set(title="Residual | fixed reference excluded", ylabel="mm")
        step = max(1, len(j) // 9)
        for ax in (a, b):
            ax.set_xticks(x[j][::step], labels2[::step], rotation=30, fontsize=8)
            ax.grid(alpha=0.18)
    save(f, out, "02_short_gnss.png")
    f, aa = plt.subplots(1, 2, figsize=(11, 4))
    for k, _, _ in parts:
        v = np.array([r[3:] for r in intervals if r[0] == k])
        aa[0].scatter(v[:, 2], v[:, 1], label="C" + str(k), alpha=0.7)
        aa[1].scatter(v[:, 0], v[:, 3], alpha=0.75)
    if parts:
        a, b = aa[0].get_xlim()
        u, v = aa[0].get_ylim()
        aa[0].plot([min(a, u), max(b, v)] * 1, [min(a, u), max(b, v)], "--", color="grey")
        aa[0].legend(fontsize=8)
    aa[1].axhline(0, color="grey", lw=0.8)
    aa[0].set(title="Within-class changes | shared dates", xlabel="GNSS (mm)", ylabel="InSAR (mm)")
    aa[1].set(
        title="No cross-class differencing",
        xlabel="Separation (days)",
        ylabel="InSAR minus GNSS (mm)",
    )
    save(f, out, "03_pair_residuals.png")


def network_plots(out, d, P, counts, labs, classes, stats, groups):
    f, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for a, field, title, color in zip(
        ax,
        ["pairs", "station_missing_rank"],
        [
            "Comparable date pairs | optimistic upper bounds",
            "Missing station dimensions | fewer is better",
        ],
        ["#11796d", "#ae532e"],
    ):
        val = [r[field] for r in stats]
        bars = a.barh(range(len(STAGES)), val, color=color)
        a.set_yticks(range(len(STAGES)), STAGES)
        a.bar_label(bars, padding=3)
        a.set_xlim(0, max(1, max(val)) * 1.2)
        a.set_title(title)
    ax[0].invert_yaxis()
    save(f, out, "04_network_bounds.png")
    tie = (labs[:, :, groups[0]] == labs[:, :, groups[1]]).T
    lags = np.unique(P[:, 1] - P[:, 0])
    f, axes = plt.subplots(len(lags), 1, figsize=(12, 3 * len(lags)), squeeze=False)
    for (a,), lag in zip(axes, lags):
        sel = P[:, 1] - P[:, 0] == lag
        a.imshow(
            tie[:, sel],
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=1,
            cmap=ListedColormap(["#e0e6ed", "#08786e"]),
        )
        a.set_yticks(range(len(STAGES)), STAGES, fontsize=8)
        ix = np.arange(0, sel.sum(), 6)
        a.set_xticks(ix, d[P[sel, 0][ix]], rotation=25, fontsize=8)
        a.set_title(f"Lag {lag} | direct spatial route for this time edge (green)")
    save(f, out, "05_direct_routes.png")
    f, ax = plt.subplots(2, 1, figsize=(12, 6))
    for k in range(1, 7):
        ax[0].plot(counts[:, k], lw=1, label=STAGES[k])
    ax[0].set(ylabel="Spatial arcs", title="Nested filters on the same cached observations")
    ax[0].legend(ncol=3, fontsize=8)
    for lag in lags:
        sel = P[:, 1] - P[:, 0] == lag
        ax[1].scatter(np.flatnonzero(sel), np.sum(tie[:, sel], axis=0), s=9, label=f"Lag {lag}")
    ax[1].set(ylabel="Stages with direct path", xlabel="Time edge index")
    ax[1].legend(ncol=3)
    save(f, out, "06_arc_filters.png")
    f, axes = plt.subplots(2, 5, figsize=(14, 6))
    for a, name, cl, r in zip(axes.ravel(), STAGES, classes, stats):
        z = same(cl)
        np.fill_diagonal(z, False)
        a.imshow(
            z, interpolation="nearest", cmap=ListedColormap(["#e6ebef", "#08786e"]), vmin=0, vmax=1
        )
        a.set(title=f"{name}\n{r['pairs']} pairs", xlabel="Epoch", ylabel="Epoch")
    save(f, out, "07_class_matrices.png")


def graph_run(args, da, d, meta, out):
    source = args.source or Path(meta["source"])
    check(not (source / "INCOMPLETE").exists(), "ST_DATUM incomplete")
    factorfile = source / "quotient_factors.npz"
    check(
        hashlib.sha256(factorfile.read_bytes()).hexdigest() == meta["sha256_factors"],
        "source factor hash",
    )
    path = args.repo / "pystamps/measurement"
    old = module(path / "spatial_increment.py", "original_increment")
    st = module(path / "spacetime_datum.py", "original_datum")
    info = json.loads((source / "summary.json").read_text())
    q = st.load(args, old)
    b = st.prepare(q)
    np.testing.assert_array_equal(d, q["d"])
    with np.load(factorfile, allow_pickle=False) as z:
        for k, a in [
            ("pairs", q["pairs"]),
            ("reference_indices", b["refs"]),
            ("factors", da["factors"]),
        ]:
            np.testing.assert_array_equal(z[k], a)
    check((b["G"], b["root"]) == (int(da["num_groups"]), int(da["root"])), "group axis")
    for s in meta["support"]:
        check(np.all(b["cg"][s["indices"]] == s["group"]), "station group changed")
    groups = da["groups"]
    P = q["pairs"]
    labs, counts, log = replay(q, b, st, da["factors"], groups, info["epochs"])
    classes, stats = summarize(labs, P, b["G"], len(d), b["root"], groups, da["design_classes"])
    check(stats[-1]["rank"] == meta["dates"]["design_rank"], "accepted rank mismatch")
    table(
        out / "edges.csv",
        [
            "index",
            "start",
            "end",
            "lag",
            "first_missing_direct_route",
            *["arcs_" + s for s in STAGES[:7]],
            *["tie_" + s for s in STAGES],
            "fold_0",
            "fold_1",
        ],
        log,
    )
    table(out / "bounds.csv", list(stats[0]), [r.values() for r in stats])
    table(out / "classes.csv", ["date", *STAGES], [[dt0, *c] for dt0, c in zip(d, classes.T)])
    np.savez_compressed(
        out / "network.npz",
        stages=STAGES,
        dates=d,
        pairs=P,
        reference_indices=b["refs"],
        groups=groups,
        edge_partitions=labs,
        station_classes=classes,
        arc_counts=counts,
    )
    network_plots(out, d, P, counts, labs, classes, stats, groups)
    return dict(
        stages=stats,
        definitions=dict(zip(STAGES, DESCRIPTIONS)),
        scope="Ordered nested graph ceilings only. Path redundancy is conditional on R4 contraction. No counterfactual phase accepted.",
        module_sha256={
            f: hashlib.sha256((path / f).read_bytes()).hexdigest()
            for f in ["spatial_increment.py", "spacetime_datum.py"]
        },
    )


def selftest():
    E = np.array([[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [3, 4]])
    np.testing.assert_array_equal(same(redundant(6, E)), same(np.array([0, 0, 0, 1, 1, 2])))
    rng = np.random.default_rng(442)
    for _ in range(12):
        e = rng.integers(0, 8, (13, 2))
        e = e[e[:, 0] != e[:, 1]]
        ref = same(labels(8, e))
        for i in range(len(e)):
            ref &= same(labels(8, np.delete(e, i, axis=0)))
        np.testing.assert_array_equal(ref, same(redundant(8, e)))
    r = [[0, 1, 0, 1, 0], [0, 1, 2, 3, 0]]
    c, rep = ceiling(r, 2, 4, 0, [0, 1])
    check(
        c.tolist() == [0, 0, 1, 1] and rep["station_missing_rank"] == 1 and rep["pairs"] == 2,
        "station quotient",
    )
    d = np.array(["20190101", "20190113", "20190125", "20190206"])
    tab = [
        dict(gnss_available="1", insar_relative_mm=str(x), gnss_relative_mm="0", residual_mm=str(x))
        for x in [0, 1, 0, -3]
    ]
    report, _, _ = gnss_stats(d, c, tab)
    check(
        report["pair_count"] == 2 and abs(report["all_pairs_rms_mm"] - np.sqrt(5)) < 1e-6,
        "no cross-group issue",
    )
    emit(
        "SELFTEST",
        dict(
            passed=True,
            checks=["parallel arcs", "bridge deletion", "station rank", "separate GNSS blocks"],
        ),
    )


def run(args):
    t0 = time.monotonic()
    p = args.audit or args.base / AUDIT
    da, d, meta, tab = load_da(p)
    out = args.out or args.base / ("hengshui_network_loss_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    (out / "INCOMPLETE").touch()
    c = da["certified_classes"]
    report, parts, intervals = gnss_stats(d, c, tab)
    emit("GNSS", report)
    table(
        out / "within_class.csv",
        ["group", "start", "end", "days", "insar_mm", "gnss_mm", "residual_mm"],
        intervals,
    )
    basic_plots(out, d, c, parts, intervals, p)
    result = dict(
        source=str(p),
        gnss=report,
        production_solver_changed=False,
        publication_allowed=False,
        sar_raster_reads=0,
    )
    if not args.da_only:
        result["network"] = graph_run(args, da, d, meta, out)
    result.update(seconds=time.monotonic() - t0, figures=len(list(out.glob("*.png"))))
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    archive = out / "hengshui_network_loss.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in (".json", ".npz", ".csv", ".png"):
                z.write(f, f.name)
    (out / "INCOMPLETE").unlink()
    emit(
        "DONE",
        dict(
            archive=str(archive),
            figures=result["figures"],
            seconds=result["seconds"],
            sar_raster_reads=0,
            production_solver_changed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--da-only", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    selftest()
    if not args.selftest:
        run(args)
