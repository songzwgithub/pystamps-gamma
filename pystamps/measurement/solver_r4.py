"""R4 compatibility shim delegating to unified pystamps.measurement.solver.

All R4 integer propagation numerics live in solver.py behind
exact_temporal_propagation=True (integer solver module remains frozen).
"""
from . import solver as _solver
from .solver import (
    SIGMA,
    TAU,
    compare_branches,
    load_nodes,
    lifted_from_model,
    node_q,
    project,
    raw_closure,
    solve_component,
    weight,
)


def arc_fit(
    phi, H, g, kind, u, v, b, D, tv, adj, representation,
    config, kernel, white, grams, weights_cache, scale_cache, base_white,
    *, exact_temporal_propagation=True,
):
    return _solver.arc_fit(
        phi, H, g, kind, u, v, b, D, tv, adj, representation,
        config, kernel, white, grams, weights_cache, scale_cache, base_white,
        exact_temporal_propagation=exact_temporal_propagation,
    )


def estimate_arcs(ax, q, representation, *, progress=True, exact_temporal_propagation=True):
    return _solver.estimate_arcs(
        ax, q, representation,
        progress=progress,
        exact_temporal_propagation=exact_temporal_propagation,
    )


def solve_branch(ax, q, out, representation, *, exact_temporal_propagation=True):
    return _solver.solve_branch(
        ax, q, out, representation,
        exact_temporal_propagation=exact_temporal_propagation,
    )


def run(path, out, representations=('direct', 'linked'), *, exact_temporal_propagation=True):
    return _solver.run(
        path, out, representations=representations,
        exact_temporal_propagation=exact_temporal_propagation,
    )


__all__ = [
    'SIGMA',
    'TAU',
    'arc_fit',
    'compare_branches',
    'estimate_arcs',
    'lifted_from_model',
    'load_nodes',
    'node_q',
    'project',
    'raw_closure',
    'run',
    'solve_branch',
    'solve_component',
    'weight',
]
