"""Prior-constrained integer cycle adjustment of independent arc estimates.

This is bounded coordinate descent, not LAMBDA, MHT, or a certified global
integer optimum. A node-wise integer shift is unidentifiable without a prior.
Use independent wrapped arc estimates and an explicit physical-model prior.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from pystamps.network.adjustment import incidence_matrix
from pystamps.runtime.resources import ResourceBudget


@dataclass(frozen=True, slots=True)
class AmbiguitySolution:
    node_phase_rad: np.ndarray
    integers: np.ndarray
    residual_rad: np.ndarray
    weighted_rss: np.ndarray
    objective: np.ndarray
    updates: np.ndarray
    status: np.ndarray  # 0: local search stationary, 1: update limit, 2: candidate limit
    redundancy: int


def resolve_arc_ambiguities(n_nodes, edges, wrapped_rad, prior_rad, *, reference=0,
                            weights=None, prior_weight=0.05, max_updates=24,
                            max_candidates=16, budget=None):
    """Minimize weighted closure residual + prior penalty over integer cycles.

    weights are positive relative weights, not a statistical test. The prior
    is in the same orientation and radians as the observed independent arcs.
    A sparse factorization is shared across epochs. Exact residual leverage
    is evaluated only for promising single-edge changes. Candidate and update
    caps are reported; even status=0 certifies only a coordinate-wise minimum.
    """
    A = incidence_matrix(n_nodes, edges)
    m = A.shape[0]
    if len(wrapped_rad.shape) != 2 or wrapped_rad.shape != prior_rad.shape or wrapped_rad.shape[0] != m:
        raise ValueError('wrapped and prior arrays must align (arcs, epochs)')
    t = wrapped_rad.shape[1]
    if not t or not 0 <= reference < n_nodes or not np.isfinite(prior_weight) or prior_weight <= 0 or max_updates < 1 or max_candidates < 1:
        raise ValueError('invalid integer adjustment settings')
    if connected_components(abs(A).T @ abs(A), directed=False, return_labels=False) != 1:
        raise ValueError('connected spatial control graph required')
    w = np.ones(m) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (m,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('positive finite arc weights required')
    budget = budget or ResourceBudget.detect()
    # Output and dense working-array estimate; sparse LU fill is not included.
    need = 8 * n_nodes * t + 12 * m * t + 128 * (m + n_nodes) + 32 * t
    if need > budget.work_bytes:
        raise MemoryError(f'control integer arrays need at least {need} bytes; reduce network or epoch count')
    keep = np.arange(n_nodes) != reference
    B = A[:, keep].tocsr()
    BTW = B.T.multiply(w[None, :]).tocsr()
    factor = splu((BTW @ B).tocsc())
    leverage_resid = np.full(m, np.nan)
    node = np.zeros((n_nodes, t)); ints = np.zeros((m, t), dtype=np.int32)
    residual = np.empty((m, t)); rss = np.empty(t); obj = np.empty(t)
    updates = np.zeros(t, dtype=np.int32); status = np.zeros(t, dtype=np.uint8)
    cycle = 2*np.pi
    # Stable deterministic integer rounding; ties use NumPy ties-to-even.
    for j in range(t):
        phi = np.asarray(wrapped_rad[:, j], dtype=np.float64)
        prior = np.asarray(prior_rad[:, j], dtype=np.float64)
        if not np.isfinite(phi).all() or not np.isfinite(prior).all():
            raise ValueError('finite independent arc phases and priors required')
        if np.any(np.abs(phi) > np.pi + 1e-6):
            raise ValueError('wrapped phase outside [-pi, pi]')
        k = np.rint((prior-phi)/cycle)
        if np.any(np.abs(k) > np.iinfo(np.int32).max-max_updates-1):
            raise OverflowError('integer cycles exceed int32 storage')
        k = k.astype(np.int32)
        y = phi + cycle*k
        x = factor.solve(np.asarray(BTW @ y)); r = y-B@x
        for iteration in range(max_updates):
            gradient = w*(r + prior_weight*(y-prior))
            # Lower bound on change in objective: omit nonnegative closure curvature.
            bound = -2*cycle*np.abs(gradient) + cycle**2*prior_weight*w
            order = np.argsort(bound, kind='stable')
            best_change = -1e-10; best_edge = -1; best_delta = 0
            truncated = False
            for position, e in enumerate(order):
                if bound[e] >= best_change:
                    break
                if position >= max_candidates:
                    truncated = True; break
                if not np.isfinite(leverage_resid[e]):
                    row = B.getrow(int(e)).toarray().ravel()
                    h = float(w[e] * (row @ factor.solve(row)))
                    leverage_resid[e] = np.clip(1.0-h, 0.0, 1.0)
                delta = -cycle if gradient[e] > 0 else cycle
                change = 2*delta*gradient[e] + delta**2*w[e]*(leverage_resid[e]+prior_weight)
                if change < best_change:
                    best_change, best_edge, best_delta = float(change), int(e), delta
            if best_edge < 0:
                status[j] = 2 if truncated else 0
                break
            e = best_edge
            k[e] += 1 if best_delta > 0 else -1
            y[e] += best_delta
            x = factor.solve(np.asarray(BTW @ y)); r = y-B@x
            updates[j] += 1
        else:
            status[j] = 1
        node[keep, j] = x; ints[:, j] = k; residual[:, j] = r
        rss[j] = np.dot(w, r*r)
        obj[j] = rss[j] + prior_weight*np.dot(w, (y-prior)**2)
    return AmbiguitySolution(node, ints, residual, rss, obj, updates, status, m-n_nodes+1)
