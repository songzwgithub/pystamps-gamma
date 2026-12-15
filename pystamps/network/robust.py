"""Robust parameter-network adjustment with explicit parameter scales.

This is Huber IRLS on vector arc residuals, not an MHT significance test.
Positive weights retain every accepted edge and preserve connectivity.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from pystamps.network.adjustment import NetworkSolution, adjust_network


@dataclass(frozen=True, slots=True)
class RobustNetworkSolution:
    solution: NetworkSolution
    weights: np.ndarray
    scaled_residual: np.ndarray
    iterations: int
    converged: bool


def robust_adjust_network(n_nodes, edges, observations, *, parameter_scales,
                          reference=0, huber_delta=1.5, max_iterations=30,
                          tolerance=1e-5):
    y = np.asarray(observations, dtype=np.float64)
    scales = np.asarray(parameter_scales, dtype=np.float64)
    if y.ndim != 2 or not y.shape[1] or scales.shape != (y.shape[1],):
        raise ValueError('one explicit scale per arc parameter required')
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('positive finite parameter scales required')
    if not np.isfinite(huber_delta) or huber_delta <= 0 or max_iterations < 1 or tolerance <= 0:
        raise ValueError('invalid robust adjustment settings')
    if len(edges) <= n_nodes - 1:
        raise ValueError('robust residual screening requires redundant arcs')
    weights = np.ones(len(edges), dtype=np.float64)
    converged = False
    for iteration in range(1, max_iterations + 1):
        solution = adjust_network(n_nodes, edges, y, weights=weights, reference=reference)
        residual = np.sqrt(np.mean((solution.residuals / scales)**2, axis=1))
        proposed = np.maximum(1e-6, huber_delta / np.maximum(residual, huber_delta))
        if np.max(np.abs(proposed - weights)) <= tolerance:
            converged = True
            break
        weights = proposed
    # Export the actual weights used by the final solve, not the next iterate.
    solution = adjust_network(n_nodes, edges, y, weights=weights, reference=reference)
    residual = np.sqrt(np.mean((solution.residuals / scales)**2, axis=1))
    return RobustNetworkSolution(solution, weights, residual, iteration, converged)
