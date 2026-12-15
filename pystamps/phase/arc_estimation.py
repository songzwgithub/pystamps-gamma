"""Bounded wrapped-phase candidate search, for independent control arcs.

Candidate rows contain physical parameter hypotheses. A shared design maps
them to radians. A constant phase offset is profiled out. Returned scores
are fit diagnostics, not integer-fix probabilities or hypothesis tests.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from pystamps.runtime.resources import ResourceBudget

@dataclass(frozen=True, slots=True)
class ArcSearchResult:
    parameters: np.ndarray
    coherence: np.ndarray
    offset_rad: np.ndarray
    candidate_index: np.ndarray

def search_arc_parameters(wrapped_rad, design, candidates, *, weights=None, budget=None):
    A=np.asarray(design,dtype=np.float64); H=np.asarray(candidates,dtype=np.float64)
    if A.ndim != 2 or A.shape[0] < 2 or A.shape[1] < 1 or H.ndim != 2 or H.shape[1] != A.shape[1] or not len(H):
        raise ValueError("invalid design/candidate dimensions")
    if not np.isfinite(A).all() or not np.isfinite(H).all():
        raise ValueError("finite design and candidates required")
    if len(wrapped_rad.shape) != 2 or wrapped_rad.shape[1] != A.shape[0]:
        raise ValueError("phase must be (arcs, observations)")
    t=A.shape[0]; n=wrapped_rad.shape[0]
    # An offset is profiled out, so a constant design column is not identifiable.
    if np.linalg.matrix_rank(A-A.mean(axis=0)) < A.shape[1]:
        raise ValueError("candidate design is rank deficient after removing phase offset")
    w=np.ones(t) if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape != (t,) or not np.isfinite(w).all() or np.any(w<=0):
        raise ValueError("positive shared observation weights required")
    w=w/w.sum(); budget=budget or ResourceBudget.detect()
    # Bound both candidate and arc batches, including complex scores.
    cblock=min(len(H),1024,max(1,budget.work_bytes//max(1,128*t)))
    rblock=budget.block_rows(total_rows=n,bytes_per_row=64*(t+cblock))
    if 64*(t+cblock)+64*t*cblock > budget.work_bytes:
        raise MemoryError("increase working budget or reduce observation count")
    # Reserve candidate kernel storage before choosing the arc block size.
    rblock=min(rblock,max(1,(budget.work_bytes-64*t*cblock)//(64*(t+cblock)))) if n else 0
    best=np.full(n,-np.inf); ix=np.full(n,-1,dtype=np.int64); offset=np.zeros(n)
    for a in range(0,n,max(1,rblock)):
        b=min(a+rblock,n); y=np.asarray(wrapped_rad[a:b],dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("finite phases required; group missing patterns first")
        z=np.exp(1j*y)*w
        for c in range(0,len(H),cblock):
            d=min(c+cblock,len(H)); kernel=np.exp(-1j*(A@H[c:d].T))
            score=z@kernel; mag=np.abs(score); j=np.argmax(mag,axis=1)
            k=np.arange(b-a); val=mag[k,j]; better=val>best[a:b]
            dest=a+k[better]
            best[dest]=val[better]; ix[dest]=c+j[better]; offset[dest]=np.angle(score[k,j][better])
    return ArcSearchResult(H[ix],best,offset,ix)
