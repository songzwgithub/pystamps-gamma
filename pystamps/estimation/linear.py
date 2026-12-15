"""Shared-design GLS with explicit absolute observation covariance."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from pystamps.runtime.resources import ResourceBudget

@dataclass(frozen=True, slots=True)
class LinearSolution:
    parameters: np.ndarray
    parameter_covariance: np.ndarray
    weighted_rss: np.ndarray
    degrees_of_freedom: int

def fit_shared_design(design, observations, *, covariance=None, budget=None):
    """Rows are independent fits; columns align to design rows.
    Covariance is absolute and shared, not inferred from residual scatter.
    NaN/missing-observation patterns must be grouped by the caller.
    """
    A = np.asarray(design,dtype=np.float64)
    if A.ndim != 2 or A.shape[0] < A.shape[1] or A.shape[1] < 1 or not np.isfinite(A).all():
        raise ValueError("finite, overdetermined or square design required")
    t,p = A.shape
    if len(observations.shape) != 2 or observations.shape[1] != t:
        raise ValueError("observations must have shape (series, design rows)")
    if covariance is None:
        C = np.eye(t)
    else:
        C = np.asarray(covariance,dtype=np.float64)
        if C.shape != (t,t) or not np.isfinite(C).all() or not np.allclose(C,C.T,rtol=1e-10,atol=1e-12):
            raise ValueError("symmetric finite covariance required")
    L = cholesky(C,lower=True)
    Aw = solve_triangular(L,A,lower=True)
    U,s,Vt = np.linalg.svd(Aw,full_matrices=False)
    if s[-1] <= np.finfo(float).eps * max(Aw.shape) * s[0]:
        raise ValueError("rank-deficient design")
    P = (Vt.T / s) @ U.T
    Q = (Vt.T / s**2) @ Vt
    n = observations.shape[0]
    budget = budget or ResourceBudget.detect()
    block = budget.block_rows(total_rows=n,bytes_per_row=8*(6*t+3*p))
    beta = np.empty((n,p)); rss = np.empty(n)
    for a in range(0,n,max(1,block)):
        b=min(a+block,n)
        y=np.asarray(observations[a:b],dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("group missing observation patterns before GLS")
        yw=solve_triangular(L,y.T,lower=True)
        beta[a:b] = (P @ yw).T
        v=yw-Aw@beta[a:b].T
        rss[a:b]=np.sum(v*v,axis=0)
    return LinearSolution(beta,Q,rss,t-p)
