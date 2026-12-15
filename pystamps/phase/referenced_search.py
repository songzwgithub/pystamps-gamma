"""Model-based integer initialization for phase series with a fixed datum.

The score is mean cosine of the model residual (not a probability). No
constant offset is profiled out, because the reference epoch is fixed.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from pystamps.runtime.resources import ResourceBudget


@dataclass(frozen=True, slots=True)
class ReferencedSearchResult:
    phase_rad: np.ndarray
    score: np.ndarray
    score_gap: np.ndarray
    candidate_index: np.ndarray


def search_referenced_phase(phasor, design, candidates, *, reference, budget=None):
    z = np.asarray(phasor)
    A = np.asarray(design, dtype=np.float64)
    H = np.asarray(candidates, dtype=np.float64)
    if z.ndim != 2 or not np.iscomplexobj(z) or A.ndim != 2 or A.shape[0] != z.shape[1] or not A.shape[1]:
        raise ValueError('complex phasors and acquisition design must align')
    n, t = z.shape
    if t < 2 or not 0 <= reference < t or H.ndim != 2 or H.shape[1] != A.shape[1] or len(H) < 2:
        raise ValueError('invalid reference or candidate grid (at least two candidates required)')
    if not np.isfinite(A).all() or not np.isfinite(H).all() or not np.isfinite(z).all() or np.any(np.abs(z) == 0):
        raise ValueError('finite nonzero phasors and finite model required')
    if np.linalg.matrix_rank(A) != A.shape[1] or np.max(np.abs(A[reference])) > 1e-10:
        raise ValueError('design must be full rank and zero at reference epoch')
    if not np.allclose(z[:, reference] / np.abs(z[:, reference]), 1, atol=1e-5, rtol=0):
        raise ValueError('phasors must be referenced to the declared acquisition')
    if len(np.unique(H, axis=0)) != len(H):
        raise ValueError('duplicate candidate parameter rows')
    budget = budget or ResourceBudget.detect()
    # Conservative bound for candidate kernels, score blocks and output.
    reserve = 40*n*t + 64*n + 16*H.size + 16*A.size
    available = budget.work_bytes - reserve
    if available < 128*t:
        raise MemoryError('referenced search output exceeds working budget')
    cb = min(len(H), 512, max(1, available // (128*t)))
    rb = min(max(1, n), max(1, (available - 48*t*cb) // (48*(t+cb))))
    if 48*t*cb + 48*(t+cb) > available:
        raise MemoryError('referenced search scratch exceeds budget')
    out = np.empty((n,t), dtype=np.float64)
    best = np.full(n, -np.inf); second = best.copy()
    idx = np.full(n, -1, dtype=np.int64)
    keep = np.arange(t) != reference
    for a in range(0,n,rb):
        b=min(n,a+rb)
        q = np.asarray(z[a:b,keep], dtype=np.complex128)
        q /= np.abs(q)
        rows = np.arange(b-a)
        for c in range(0,len(H),cb):
            d=min(len(H),c+cb)
            kernel=np.exp(-1j*(A[keep]@H[c:d].T))
            score=(q@kernel).real/(t-1)
            j=np.argmax(score,axis=1); val=score[rows,j]
            # Keep the second-best distinct candidate, including across blocks.
            if d-c>1:
                score[rows,j]=-np.inf
                runner=np.max(score,axis=1)
            else:
                runner=np.full(b-a,-np.inf)
            prev=best[a:b].copy(); better=val>prev
            second[a:b]=np.maximum(second[a:b],np.where(better,np.maximum(prev,runner),val))
            best[a:b]=np.maximum(prev,val)
            idx[a:b][better]=c+j[better]
        pred=H[idx[a:b]]@A.T
        phi=np.angle(z[a:b]).astype(np.float64)
        cycles=np.rint((pred-phi)/(2*np.pi))
        out[a:b]=phi+2*np.pi*cycles
        out[a:b,reference]=0
    return ReferencedSearchResult(out,best,np.maximum(0,best-second),idx)
