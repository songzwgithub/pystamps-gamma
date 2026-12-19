#!/usr/bin/env python3
"""One-shot V2 migration for b8f6b69; run in repository with active Python.
No external data is modified. Tests gate commit/push; changes stay for inspection on failure.
"""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

BASE = 'b8f6b69'
BRANCH = 'refactor/v2-architecture'
MARKER = 'docs/V2_MIGRATION_R02_R07.md'
FILES = {}

def put(path, content):
    FILES[path] = textwrap.dedent(content).lstrip('\n')

put('pystamps/runtime/resources.py', '''
    """Explicit resource budgets for block-oriented algorithms."""
    from __future__ import annotations
    from dataclasses import dataclass
    import os

    @dataclass(frozen=True, slots=True)
    class ResourceBudget:
        cpu_threads: int
        work_bytes: int

        def __post_init__(self):
            if self.cpu_threads < 1 or self.work_bytes < 1:
                raise ValueError("positive CPU and memory budgets required")

        @classmethod
        def detect(cls, *, cpu_threads: int | None = None,
                   work_bytes: int = 256 * 1024**2) -> ResourceBudget:
            # Explicit working-set budget; not a claim about available system RAM.
            n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            if cpu_threads is not None and cpu_threads < 1:
                raise ValueError("cpu_threads must be positive")
            return cls(min(n, cpu_threads) if cpu_threads is not None else n, work_bytes)

        def block_rows(self, *, total_rows: int, bytes_per_row: int,
                       concurrent_blocks: int = 1) -> int:
            if total_rows < 0 or bytes_per_row < 1 or concurrent_blocks < 1:
                raise ValueError("invalid block dimensions")
            if total_rows == 0:
                return 0
            rows = self.work_bytes // (bytes_per_row * concurrent_blocks)
            if rows < 1:
                raise MemoryError("one row exceeds the declared working-set budget")
            return min(total_rows, rows)
''')
put('pystamps/workflows/catalog.py', '''
    """Named entry points to the audited StaMPS compatibility workflow.

    This is deliberately a linear compatibility plan, not an independent DAG
    executor. The existing orchestrator owns provenance, patch execution,
    resource controls, and correction dependencies.
    """
    from __future__ import annotations
    from dataclasses import dataclass

    @dataclass(frozen=True, slots=True)
    class Task:
        name: str
        legacy_step: int
        depends_on: tuple[str, ...]

    _NAMES = ("gamma.prepare", "scatterers.coherence", "scatterers.select",
              "scatterers.weed", "scatterers.merge", "phase.unwrap",
              "corrections.scla", "corrections.scn")
    STAMPS_TASKS = tuple(Task(name, i + 1, (_NAMES[i-1],) if i else ())
                         for i, name in enumerate(_NAMES))

    def select_tasks(workflow="stamps-sbas", first=None, last=None):
        if workflow != "stamps-sbas":
            raise ValueError(f"workflow not yet production-enabled: {workflow}")
        names = {t.name: t.legacy_step for t in STAMPS_TASKS}
        try:
            a = names[first] if first is not None else 1
            b = names[last] if last is not None else len(STAMPS_TASKS)
        except KeyError as exc:
            raise ValueError(f"unknown task: {exc.args[0]}") from exc
        if a > b:
            raise ValueError("first task is after last task")
        return STAMPS_TASKS[a-1:b]

    def resolve_steps(start, end, first, last, workflow="stamps-sbas"):
        if first is not None or last is not None:
            if start is not None or end is not None:
                raise ValueError("use either named tasks or numeric steps, not both")
            tasks = select_tasks(workflow, first, last)
            return tasks[0].legacy_step, tasks[-1].legacy_step
        select_tasks(workflow)
        a, b = 1 if start is None else start, 8 if end is None else end
        if not 1 <= a <= b <= 8:
            raise ValueError("expected 1 <= start <= end <= 8")
        return a, b
''')
put('pystamps/core/errors.py', '''
    class PortedStageError(RuntimeError):
        """Legacy StaMPS compatibility error, shared by extracted kernels."""
''')
put('pystamps/quality/amplitude.py', '''
    """Block-wise amplitude quality metrics for candidate scatterers.

    Input is real, nonnegative calibrated amplitude, (points, acquisitions).
    No amplitude zero or missing sample is silently interpreted as valid.
    """
    from __future__ import annotations
    from dataclasses import dataclass
    import numpy as np
    from pystamps.runtime.resources import ResourceBudget

    @dataclass(frozen=True, slots=True)
    class AmplitudeQuality:
        dispersion: np.ndarray
        normalized_mad: np.ndarray
        count: np.ndarray

    def amplitude_quality(amplitude, *, min_observations=3, budget=None):
        if len(amplitude.shape) != 2 or amplitude.shape[1] < 1 or min_observations < 2:
            raise ValueError("expected (points, acquisitions) and min_observations >= 2")
        if np.dtype(amplitude.dtype).kind not in "fiu":
            raise TypeError("real amplitude required")
        n, t = amplitude.shape
        budget = budget or ResourceBudget.detect()
        block = budget.block_rows(total_rows=n, bytes_per_row=max(1, 96*t))
        da = np.full(n, np.nan); nm = da.copy(); counts = np.zeros(n, dtype=np.int64)
        for start in range(0, n, max(1, block)):
            stop = min(n, start+block)
            x = np.asarray(amplitude[start:stop], dtype=np.float64)
            valid = np.isfinite(x) & (x > 0)
            c = valid.sum(axis=1); counts[start:stop] = c
            keep = c >= min_observations
            if not np.any(keep):
                continue
            y = np.where(valid[keep], x[keep], np.nan)
            mu = np.nanmean(y, axis=1)
            med = np.nanmedian(y, axis=1)
            # Population std (ddof=0), and unscaled MAD / median.
            ids = start + np.flatnonzero(keep)
            da[ids] = np.nanstd(y, axis=1) / mu
            nm[ids] = np.nanmedian(np.abs(y-med[:,None]), axis=1) / med
        return AmplitudeQuality(da, nm, counts)
''')
put('pystamps/network/control.py', '''
    """Spatially balanced, sparse control network (projected metric coordinates)."""
    from __future__ import annotations
    from dataclasses import dataclass
    import numpy as np
    from scipy import sparse
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    from pystamps.runtime.resources import ResourceBudget

    @dataclass(frozen=True, slots=True)
    class ControlNetwork:
        point_ids: np.ndarray  # indices into the original scatterer table
        xy_m: np.ndarray
        edges: np.ndarray     # zero-based local node indices, u -> v
        component_labels: np.ndarray
        component_count: int

    def balanced_points(xy_m, quality, *, cell_m, per_cell=4, min_quality=0.0):
        xy = np.asarray(xy_m, dtype=np.float64)
        q = np.asarray(quality, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or q.shape != (len(xy),):
            raise ValueError("expected (n,2) coordinates and (n,) quality")
        if not np.isfinite(cell_m) or cell_m <= 0 or per_cell < 1 or not np.isfinite(min_quality):
            raise ValueError("invalid selection settings")
        ids = np.flatnonzero(np.isfinite(xy).all(axis=1) & np.isfinite(q) & (q >= min_quality))
        if not ids.size:
            return ids
        coords = xy[ids]
        cells = np.floor((coords-coords.min(axis=0))/cell_m)
        if not np.isfinite(cells).all() or np.max(cells) >= 2**63:
            raise ValueError("invalid cell coordinates")
        cells = cells.astype(np.int64)
        order = np.lexsort((ids, -q[ids], cells[:,1], cells[:,0]))
        sorted_cells = cells[order]
        starts = np.r_[True, np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)]
        position = np.arange(len(order))
        ranks = position - np.maximum.accumulate(np.where(starts,position,0))
        return np.sort(ids[order[ranks < per_cell]])

    def build_control_network(xy_m, quality, *, cell_m, per_cell=4,
                              min_quality=0.0, neighbors=6, max_arc_m=np.inf,
                              budget=None):
        if neighbors < 1 or np.isnan(max_arc_m) or max_arc_m <= 0:
            raise ValueError("invalid neighborhood")
        ids = balanced_points(xy_m, quality, cell_m=cell_m, per_cell=per_cell,
                              min_quality=min_quality)
        xy = np.asarray(xy_m, dtype=np.float64)[ids]
        n = len(ids)
        if n < 2:
            raise ValueError("at least two selected points required")
        if np.unique(xy, axis=0).shape[0] != n:
            raise ValueError("duplicate selected point coordinates")
        budget = budget or ResourceBudget.detect()
        k = min(n, neighbors+1)
        block = budget.block_rows(total_rows=n, bytes_per_row=64*k)
        tree = cKDTree(xy)
        chunks = []
        for a in range(0,n,block):
            b = min(a+block,n)
            dist, j = tree.query(xy[a:b], k=k, distance_upper_bound=max_arc_m,
                                 workers=budget.cpu_threads)
            i = np.broadcast_to(np.arange(a,b)[:,None], j.shape)
            keep = (j < n) & (j != i) & np.isfinite(dist) & (dist > 0)
            u,v = i[keep],j[keep]
            chunks.append(np.column_stack((np.minimum(u,v),np.maximum(u,v))))
        edges = np.unique(np.concatenate(chunks,axis=0),axis=0)
        u,v = edges.T
        adj = sparse.coo_matrix((np.ones(2*len(edges)),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
        count, labels = connected_components(adj,directed=False)
        return ControlNetwork(ids,xy,edges,labels,int(count))
''')
put('pystamps/network/adjustment.py', '''
    """Grounded weighted least squares on independent directed arc observations.

    Not an integer ambiguity solver. Residuals from edges constructed from an
    already integrated node field are tautological and cannot detect unwrap errors.
    """
    from __future__ import annotations
    from dataclasses import dataclass
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    @dataclass(frozen=True, slots=True)
    class NetworkSolution:
        nodes: np.ndarray
        residuals: np.ndarray
        weighted_rss: np.ndarray
        redundancy: int

    def incidence_matrix(n_nodes, edges):
        raw = np.asarray(edges)
        if n_nodes < 2 or raw.ndim != 2 or raw.shape[1] != 2 or raw.dtype.kind not in "iu":
            raise ValueError("invalid node count or edge table")
        if not raw.size or raw.min() < 0 or raw.max() >= n_nodes:
            raise ValueError("edge endpoint out of bounds or empty graph")
        e = raw.astype(np.int64,copy=False)
        if np.any(e[:,0] == e[:,1]):
            raise ValueError("self edge")
        m = len(e); rows = np.arange(m)
        return sparse.coo_matrix((np.r_[-np.ones(m),np.ones(m)],
            (np.r_[rows,rows],np.r_[e[:,0],e[:,1]])),shape=(m,n_nodes)).tocsr()

    def adjust_network(n_nodes, edges, observations, *, weights=None, reference=0, chunk_epochs=32):
        A = incidence_matrix(n_nodes,edges)
        y = np.asarray(observations,dtype=np.float64)
        if y.ndim == 1:
            y = y[:,None]
        if y.ndim != 2 or y.shape[0] != A.shape[0] or y.shape[1] == 0 or not np.isfinite(y).all():
            raise ValueError("finite independent arc observations (edges, epochs) required")
        if not 0 <= reference < n_nodes or chunk_epochs < 1:
            raise ValueError("invalid reference or chunk size")
        adj = (abs(A).T @ abs(A)).tocsr()
        if connected_components(adj,directed=False,return_labels=False) != 1:
            raise ValueError("disconnected control network; solve each component with an explicit datum")
        w = np.ones(A.shape[0]) if weights is None else np.asarray(weights,dtype=np.float64)
        if w.shape != (A.shape[0],) or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("positive, finite shared arc weights required")
        keep = np.arange(n_nodes) != reference
        B = A[:,keep].tocsc()
        BT_W = B.T.multiply(w[None,:]).tocsr()
        factor = splu((BT_W @ B).tocsc())
        x = np.zeros((n_nodes,y.shape[1])); v = np.empty_like(y)
        rss = np.empty(y.shape[1])
        for start in range(0,y.shape[1],chunk_epochs):
            end = min(start+chunk_epochs,y.shape[1]); z = y[:,start:end]
            x[keep,start:end] = factor.solve(np.asarray(BT_W @ z))
            v[:,start:end] = z - A @ x[:,start:end]
            rss[start:end] = np.sum(w[:,None]*v[:,start:end]**2,axis=0)
        return NetworkSolution(x,v,rss,A.shape[0]-n_nodes+1)
''')
put('pystamps/estimation/linear.py', '''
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
''')
put('pystamps/phase/arc_estimation.py', '''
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
''')
put('pystamps/deformation/models.py', '''
    """Physical time design matrices, independent of StaMPS date numbers."""
    from __future__ import annotations
    import numpy as np

    def time_design(dates, *, reference_date=None, linear=True, quadratic=False,
                    annual=False, semiannual=False, intercept=True, steps=()):
        day=np.asarray(dates,dtype="datetime64[D]")
        if day.ndim != 1 or not len(day) or np.isnat(day).any() or np.unique(day).size!=len(day):
            raise ValueError("unique valid date axis required")
        ref=day[0] if reference_date is None else np.datetime64(reference_date,"D")
        if np.isnat(ref):
            raise ValueError("invalid reference date")
        t=(day-ref).astype(np.int64)/365.2425
        cols=[]; names=[]
        if intercept: cols.append(np.ones_like(t)); names.append("offset")
        if linear: cols.append(t); names.append("velocity_per_year")
        if quadratic: cols.append(0.5*t*t); names.append("acceleration_per_year2")
        for enabled,freq,label in [(annual,1,"annual"),(semiannual,2,"semiannual")]:
            if enabled:
                cols.extend([np.sin(2*np.pi*freq*t),np.cos(2*np.pi*freq*t)])
                names.extend([label+"_sin",label+"_cos"])
        for date in steps:
            d=np.datetime64(date,"D")
            if np.isnat(d): raise ValueError("invalid step date")
            cols.append((day>=d).astype(float)); names.append("step_"+str(d))
        if not cols: raise ValueError("empty model")
        return np.column_stack(cols),tuple(names)
''')
put('pystamps/scatterers/phase_linking.py', '''
    """Eigenvector phase linking for caller-selected homogeneous SLC samples.

    C[i,j] = E[s_i conj(s_j)]. Output is the relative complex phase of
    each acquisition to a declared reference, not a displacement sign.
    This EVD estimator is a research kernel, not EMI or a Dolphin replacement.
    """
    from __future__ import annotations
    from dataclasses import dataclass
    import numpy as np
    from pystamps.runtime.resources import ResourceBudget

    @dataclass(frozen=True, slots=True)
    class LinkedPhase:
        phasor: np.ndarray
        dominant_fraction: np.ndarray
        eigen_gap: np.ndarray

    def link_covariance(covariance, *, reference=0, budget=None):
        if len(covariance.shape)!=3 or covariance.shape[1]!=covariance.shape[2] or covariance.shape[1]<2:
            raise ValueError("covariance must have shape (targets, epochs, epochs)")
        n,t,_=covariance.shape
        if not 0<=reference<t:
            raise ValueError("invalid reference")
        budget=budget or ResourceBudget.detect()
        block=budget.block_rows(total_rows=n,bytes_per_row=128*t*t+128*t)
        out=np.full((n,t),np.nan+1j*np.nan,dtype=np.complex64)
        frac=np.full(n,np.nan); gap=np.full(n,np.nan)
        for a in range(0,n,max(1,block)):
            b=min(a+block,n); C=np.asarray(covariance[a:b],dtype=np.complex128)
            if not np.isfinite(C).all() or not np.allclose(C,C.conj().swapaxes(-1,-2),rtol=1e-8,atol=1e-10):
                raise ValueError("finite Hermitian covariance required")
            diag=C.diagonal(axis1=-2,axis2=-1).real
            if np.any(diag<=0): raise ValueError("positive diagonal required")
            C=C/np.sqrt(diag[:,:,None]*diag[:,None,:])
            lam,V=np.linalg.eigh(C)
            if np.any(lam[:,0] < -1e-8*np.maximum(lam[:,-1],1)):
                raise ValueError("covariance is not positive semidefinite")
            top=lam[:,-1]; g=top-lam[:,-2]; gap[a:b]=g
            frac[a:b]=top/np.sum(lam,axis=1)
            v=V[:,:,-1]; amp=np.abs(v)
            valid=(g>1e-8*np.maximum(top,1)) & (amp[:,reference]>1e-10)
            z=np.divide(v,amp,out=np.full_like(v,np.nan+1j*np.nan),where=amp>1e-10)
            out[a:b][valid]=(z[valid]*z[valid,reference,None].conj()).astype(np.complex64)
        return LinkedPhase(out,frac,gap)
''')
put('tests/test_v2_domains.py', '''
    from importlib import import_module
    import numpy as np
    import pytest
    from pystamps.runtime.resources import ResourceBudget
    from pystamps.workflows.catalog import resolve_steps, select_tasks
    from pystamps.network.control import balanced_points, build_control_network
    from pystamps.network.adjustment import adjust_network, incidence_matrix
    from pystamps.quality.amplitude import amplitude_quality
    from pystamps.estimation.linear import fit_shared_design
    from pystamps.phase.arc_estimation import search_arc_parameters
    from pystamps.deformation.models import time_design
    from pystamps.scatterers.phase_linking import link_covariance

    def test_budget_and_workflow():
        r=ResourceBudget(1,1024)
        assert r.block_rows(total_rows=50,bytes_per_row=128,concurrent_blocks=2)==4
        with pytest.raises(MemoryError): r.block_rows(total_rows=1,bytes_per_row=1025)
        assert resolve_steps(None,None,"phase.unwrap","corrections.scn")== (6,8)
        assert resolve_steps(None,None,None,None)==(1,8)
        with pytest.raises(ValueError): resolve_steps(1,None,"phase.unwrap",None)
        with pytest.raises(ValueError): select_tasks("hybrid-psds")

    def test_amplitude_quality():
        x=np.array([[2,2,2,2],[1,2,3,np.nan],[0,np.nan,1,2]],dtype=np.float32)
        q=amplitude_quality(x,budget=ResourceBudget(1,384))
        np.testing.assert_array_equal(q.count,[4,3,2])
        np.testing.assert_allclose(q.dispersion[:2],[0,np.std([1,2,3])/2])
        np.testing.assert_allclose(q.normalized_mad[:2],[0,0.5])
        assert np.isnan(q.dispersion[-1])

    def test_control_network():
        x=np.array([[0,0],[1,0],[10,0],[11,0],[20,0]],float)
        q=np.array([.5,.9,.8,.2,.9])
        np.testing.assert_array_equal(balanced_points(x,q,cell_m=10,per_cell=1),[1,2,4])
        net=build_control_network(x,q,cell_m=10,per_cell=1,neighbors=2,budget=ResourceBudget(1,192))
        assert net.component_count==1 and len(net.edges)==3
        split=build_control_network(x,q,cell_m=10,per_cell=1,neighbors=2,max_arc_m=9.5)
        assert split.component_count==2

    def test_network_adjustment():
        e=np.array([[0,1],[1,2],[0,2]])
        truth=np.array([[0,0],[1,4],[3,9]],float)
        y=incidence_matrix(3,e)@truth
        s=adjust_network(3,e,y,weights=np.array([1.,2.,3.]),chunk_epochs=1)
        np.testing.assert_allclose(s.nodes,truth,atol=1e-12)
        np.testing.assert_allclose(s.residuals,0,atol=1e-12)
        assert s.redundancy==1
        y[2,0]+=2*np.pi
        s=adjust_network(3,e,y)
        assert s.weighted_rss[0]>1 and s.weighted_rss[1]<1e-20
        with pytest.raises(ValueError,match="disconnected"):
            adjust_network(4,np.array([[0,1],[2,3]]),np.ones(2))

    def test_gls_and_time_model():
        dates=np.datetime64('2020-01-01')+np.arange(12)*np.timedelta64(73,'D')
        A,names=time_design(dates,quadratic=True,annual=True)
        beta=np.array([[2.,-3.,0.4,1.,2.],[3.,5.,-.2,2.,-.8]])
        C=.4**np.abs(np.subtract.outer(np.arange(12),np.arange(12)))
        s=fit_shared_design(A,beta@A.T,covariance=C,budget=ResourceBudget(1,1024))
        np.testing.assert_allclose(s.parameters,beta,atol=1e-10)
        np.testing.assert_allclose(s.parameter_covariance,np.linalg.inv(A.T@np.linalg.solve(C,A)),atol=1e-10)
        assert s.degrees_of_freedom==7 and names[1]=='velocity_per_year'
        with pytest.raises(ValueError,match="rank-deficient"):
            fit_shared_design(np.ones((4,2)),np.ones((2,4)))

    def test_wrapped_arc_search():
        A=np.column_stack(([0,.4,1.1,2.4,3.8],[.2,-.8,1.6,.6,-1.]))
        H=np.array([[v,h] for v in [-2.,0.,2.] for h in [-1.,0.,1.]])
        beta=H[[0,8]]; offset=np.array([.7,-.3])
        y=np.angle(np.exp(1j*(beta@A.T+offset[:,None])))
        s=search_arc_parameters(y,A,H,budget=ResourceBudget(1,8192))
        np.testing.assert_allclose(s.parameters,beta)
        np.testing.assert_allclose(s.offset_rad,offset,atol=1e-12)
        np.testing.assert_allclose(s.coherence,1,atol=1e-12)

    def test_evd_phase_linking():
        phase=np.array([.3,-1.2,2.5]); v=np.exp(1j*phase)
        C=np.stack([v[:,None]*v[None,:].conj(),np.eye(3)])
        result=link_covariance(C,reference=1,budget=ResourceBudget(1,2048))
        np.testing.assert_allclose(result.phasor[0],np.exp(1j*(phase-phase[1])),atol=1e-6)
        assert np.isnan(result.phasor[1]).all()
        np.testing.assert_allclose(result.dominant_fraction,[1,1/3],atol=1e-12)

    @pytest.mark.parametrize("old,new", [
        ("pystamps.prep.gamma_binary","pystamps.io.gamma.binary"),
        ("pystamps.prep.gamma_sbas","pystamps.io.gamma.discovery"),
        ("pystamps.pipeline.ported","pystamps.compat.stamps"),
        ("pystamps.pipeline.stages","pystamps.workflows.stamps"),
        ("pystamps.pipeline.stage5_lowmem","pystamps.scatterers.merge"),
        ("pystamps.pipeline.stage6_sbas","pystamps.phase.sbas"),
        ("pystamps.pipeline.stage7_sbas","pystamps.corrections.scla"),
        ("pystamps.pipeline.stage8_sbas","pystamps.corrections.atmosphere.scn"),
        ("pystamps.pipeline.stage8_sbas_krig","pystamps.corrections.atmosphere.kriging_workflow"),
        ("pystamps.pipeline.gacos_correction","pystamps.corrections.atmosphere.gacos"),
        ("pystamps.pipeline.sbas_production","pystamps.corrections.orbit"),
    ])
    def test_legacy_module_identity(old,new):
        assert import_module(old) is import_module(new)

    def test_extracted_kernels_identity():
        from pystamps.compat import stamps
        from pystamps.phase import single_master
        from pystamps.corrections.atmosphere import kriging_workflow, kriging, variogram
        assert stamps._compute_active_single_master_uw_space_time is single_master._compute_active_single_master_uw_space_time
        assert kriging_workflow._ordinary_kriging_one is kriging._ordinary_kriging_one
        assert kriging_workflow._fit_exp_variogram is variogram._fit_exp_variogram
''')
put(MARKER, '''
    # V2 domain migration and research kernels (R02–R07 bundle)

    Base: b8f6b69. Production implementations moved without changing the
    numerical algorithm; legacy imports and module entry points are aliases.
    Existing native Rust code, kernel dispatch, MAT data, production settings,
    resource controls, and provenance remain intact. The compatibility workflow
    still uses the original eight-stage execution contract internally.

    ## Domain ownership

    - `io.gamma`: GAMMA binary reading, discovery and R01 window adapter.
    - `compat.stamps`: legacy StaMPS algorithm adapter (large file remains).
    - `workflows.stamps`: existing production orchestration.
    - `phase.sbas`: SBAS unwrap implementation; `phase.single_master`: extracted
      single-master phase/LA/smoothing routines.
    - `scatterers.merge`: existing streaming merge implementation.
    - `corrections.scla`, `corrections.orbit`, `corrections.atmosphere.scn`,
      `kriging_workflow`, `gacos`: existing production implementation.
    - `corrections.atmosphere.variogram`, `kriging`: exact extraction of selected
      existing numerical functions (not new approximations).
    - `deformation.stamps_model`: exact extraction of legacy time design.

    `pystamps plan --workflow stamps-sbas` displays the named compatibility plan.
    `pystamps run --workflow stamps-sbas --from-task phase.unwrap` maps to the
    same legacy execution/provenance semantics. It is not a new DAG scheduler.

    ## Independent research interfaces

    `ResourceBudget` bounds estimated per-block temporary allocation, not total
    process RSS or sparse factorization fill-in. `amplitude_quality` uses
    positive finite amplitudes; dispersion uses population std, normalized MAD
    is unscaled MAD / median. `build_control_network` chooses balanced control
    points and a bounded-neighbor graph; disconnected networks are reported,
    not repaired with uncontrolled long arcs. `adjust_network` solves connected
    independent directed real-valued arc observations with shared weights and
    one datum. Its residuals are not independent if input arcs come from an
    already integrated phase field. `search_arc_parameters` profiles a phase
    offset and searches a caller-defined parameter grid; coherence is not a
    validated integer ambiguity confidence metric. `fit_shared_design` reports
    absolute GLS parameter covariance for a known shared observation covariance;
    identity covariance is unit variance, not an empirically estimated uncertainty.
    `time_design` defines acceleration and harmonic terms; dates use a 365.2425-d
    year (legacy extracted model retains its original 365.25-d convention).
    `link_covariance` is an EVD research estimator with a reference epoch,
    not SHP selection, EMI, or end-to-end Dolphin processing.

    An experimental `estimate_gamma_control_parameters` workflow samples only
    selected control pixels from raw GAMMA DIFF and stores arc phases in scratch
    files; its signed design and parameter grid are caller-supplied. It produces
    relative parameters, not a time series or ambiguity-certified solution.
    These research interfaces are tested on synthetic known signals; they are not
    wired into production mode. Full MHT/integer ambiguity adjustment, robust
    control-net integration/densification, SHP/DS end-to-end processing, Rust
    domain-level extraction, true DAG and large-scale performance/scientific
    validation remain. No automatic switch from the audited production workflow.
    External Golden tests still require the historical dataset (BLOCKED if absent).
''')

put('pystamps/workflows/control_parameters.py', '''
    """Experimental DePSI-inspired control-parameter estimation on GAMMA DIFF.

    This is not a displacement time-series or integer ambiguity solution. The
    caller supplies projected coordinates, quality, physical phase design,
    candidate grid and a reference. Raw source phase sign is preserved.
    """
    from __future__ import annotations
    from dataclasses import dataclass
    from pathlib import Path
    import shutil
    import tempfile
    import numpy as np
    from pystamps.network.control import ControlNetwork, build_control_network
    from pystamps.network.adjustment import NetworkSolution, adjust_network
    from pystamps.phase.arc_estimation import ArcSearchResult, search_arc_parameters
    from pystamps.runtime.resources import ResourceBudget

    @dataclass(frozen=True, slots=True)
    class ControlParameterResult:
        network: ControlNetwork
        arc_estimates: ArcSearchResult
        accepted_arcs: np.ndarray
        adjustment: NetworkSolution
        reference_point_id: int

    def estimate_gamma_control_parameters(project, radar_rows, radar_cols, xy_m, quality,
                                          design, candidates, *, cell_m,
                                          reference_point_id, min_coherence,
                                          per_cell=4, min_quality=0.0, neighbors=6,
                                          max_arc_m=np.inf, budget=None, scratch_dir=None):
        """Sample only control points; keep arc phase observations on scratch disk.

        Design rows must align exactly to project.network.pairs. Parameters
        correspond to signed source-phase differences; explicit conversion to
        LOS/vertical displacement belongs to the caller's design. All selected
        points must have finite nonzero complex samples; missing patterns are
        not yet supported. Adjusted node parameters are relative to the datum,
        using equal weights because coherence is not an absolute variance.
        """
        budget=budget or ResourceBudget.detect()
        rows=np.asarray(radar_rows); cols=np.asarray(radar_cols)
        n=len(xy_m)
        if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu':
            raise ValueError('zero-based integer radar coordinates must align with scatterers')
        if not 0<=min_coherence<=1: raise ValueError('min_coherence outside [0,1]')
        A=np.asarray(design,dtype=np.float64)
        t=len(project.network.pairs)
        if A.ndim!=2 or len(A)!=t or t<2: raise ValueError('design must align to GAMMA interferogram order')
        net=build_control_network(xy_m,quality,cell_m=cell_m,per_cell=per_cell,
             min_quality=min_quality,neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)
        if net.component_count!=1: raise ValueError('initial control network is disconnected')
        ids=net.point_ids; refs=np.flatnonzero(ids==reference_point_id)
        if len(refs)!=1: raise ValueError('reference point not in selected control network')
        m=len(net.edges); scratch=Path(scratch_dir) if scratch_dir is not None else None
        if scratch is not None and not scratch.is_dir(): raise ValueError('scratch_dir must exist')
        # Sort radar coordinates for locality, then restore network node order.
        order=np.lexsort((cols[ids],rows[ids])); radar_r=rows[ids][order]; radar_c=cols[ids][order]
        if np.unique(np.column_stack((radar_r,radar_c)),axis=0).shape[0]!=len(ids):
            raise ValueError('duplicate control radar coordinates')
        if 64*len(ids)>budget.work_bytes:
            raise MemoryError('control sample buffer exceeds working budget; reduce control density')
        u,v=net.edges.T
        with tempfile.TemporaryDirectory(prefix='pystamps-control-',dir=scratch) as tmp:
            if shutil.disk_usage(tmp).free < 4*m*t+1024**2: raise OSError('insufficient scratch space')
            arcs=np.memmap(Path(tmp)/'arc_phase.f32',mode='w+',dtype=np.float32,shape=(m,t))
            try:
                # Process one interferogram at a time; no full raster or PS history loaded.
                for j in range(t):
                    z_sorted=project.interferogram(j).sample(radar_r,radar_c)
                    if not np.iscomplexobj(z_sorted) or not np.isfinite(z_sorted).all() or np.any(np.abs(z_sorted)==0):
                        raise ValueError(f'nonfinite, zero or noncomplex control phase in IFG {j}')
                    z=np.empty(len(ids),dtype=np.complex64); z[order]=z_sorted
                    z/=np.abs(z)
                    block=budget.block_rows(total_rows=m,bytes_per_row=64)
                    for a in range(0,m,block):
                        b=min(a+block,m)
                        arcs[a:b,j]=np.angle(z[v[a:b]]*z[u[a:b]].conj())
                arcs.flush()
                estimates=search_arc_parameters(arcs,A,candidates,budget=budget)
            finally:
                del arcs
        accepted=estimates.coherence>=min_coherence
        if np.count_nonzero(accepted)<len(ids)-1: raise ValueError('too few accepted control arcs')
        solution=adjust_network(len(ids),net.edges[accepted],estimates.parameters[accepted],reference=int(refs[0]))
        return ControlParameterResult(net,estimates,accepted,solution,int(reference_point_id))
''')
put('tests/test_v2_gamma_control.py', '''
    import numpy as np
    import pytest
    from pystamps.io.gamma import GammaRasterReader
    from pystamps.runtime.resources import ResourceBudget
    from pystamps.workflows.control_parameters import estimate_gamma_control_parameters
    from types import SimpleNamespace

    def test_control_workflow_reads_raw_gamma(tmp_path):
        # Three control pixels, four independently oriented IFG observations.
        A=np.array([[.2,-.8],[.9,.7],[2.1,-.3],[3.6,1.2]])
        truth=np.array([[0,0],[1,-1],[2,1]],float)
        candidates=np.array([[a,b] for a in range(-2,3) for b in range(-2,3)],float)
        readers=[]
        for j in range(len(A)):
            z=np.ones((2,3),dtype=np.complex64)
            z[0,:]=np.exp(1j*(truth@A[j]))
            path=tmp_path/f'{j}.diff'; z.astype('>c8').tofile(path)
            readers.append(GammaRasterReader.open(path,width=3,length=2,dtype='fcomplex'))
        np.testing.assert_allclose(readers[0].sample(np.array([0,0]),np.array([2,0])),np.exp(1j*(truth[[2,0]]@A[0])),atol=1e-6)
        project=SimpleNamespace(network=SimpleNamespace(pairs=np.zeros((len(A),2),dtype=int)),interferogram=lambda j: readers[j])
        result=estimate_gamma_control_parameters(project,np.zeros(3,dtype=int),np.arange(3),
              np.column_stack((np.arange(3)*10,np.zeros(3))),np.ones(3),A,candidates,
              cell_m=5,reference_point_id=0,min_coherence=.99,neighbors=2,
              budget=ResourceBudget(1,16384),scratch_dir=tmp_path)
        np.testing.assert_allclose(result.adjustment.nodes,truth,atol=1e-10)
        assert result.adjustment.redundancy==1
        assert result.accepted_arcs.all()
''')

MOVES = {
    'pystamps/prep/gamma_binary.py':'pystamps/io/gamma/binary.py',
    'pystamps/prep/gamma_sbas.py':'pystamps/io/gamma/discovery.py',
    'pystamps/pipeline/ported.py':'pystamps/compat/stamps.py',
    'pystamps/pipeline/stages.py':'pystamps/workflows/stamps.py',
    'pystamps/pipeline/stage5_lowmem.py':'pystamps/scatterers/merge.py',
    'pystamps/pipeline/stage6_sbas.py':'pystamps/phase/sbas.py',
    'pystamps/pipeline/stage7_sbas.py':'pystamps/corrections/scla.py',
    'pystamps/pipeline/stage8_sbas.py':'pystamps/corrections/atmosphere/scn.py',
    'pystamps/pipeline/stage8_sbas_krig.py':'pystamps/corrections/atmosphere/kriging_workflow.py',
    'pystamps/pipeline/gacos_correction.py':'pystamps/corrections/atmosphere/gacos.py',
    'pystamps/pipeline/sbas_production.py':'pystamps/corrections/orbit.py',
}

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()

def module(path):
    return path.removesuffix('.py').replace('/','.')

def replace_once(src,old,new):
    if src.count(old)!=1:
        raise RuntimeError(f'expected unique anchor: {old[:100]!r}, found {src.count(old)}')
    return src.replace(old,new,1)

def extract(src, names, module_name, header):
    """Move exact top-level definitions, maintaining old symbol imports."""
    tree=ast.parse(src); lines=src.splitlines(keepends=True)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(nodes)!=len(names) or {n.name for n in nodes}!=set(names):
        raise RuntimeError(f'function extraction mismatch: {module_name}')
    parts=[header.rstrip()+'\n\n']
    for n in nodes:
        if n.decorator_list: raise RuntimeError('unexpected decorated function')
        parts.append(''.join(lines[n.lineno-1:n.end_lineno])+'\n\n')
    for i,n in reversed(list(enumerate(nodes))):
        lines[n.lineno-1:n.end_lineno]=([f'from {module_name} import (\n'+''.join(f'    {name},\n' for name in names)+')\n'] if i==0 else [])
    return ''.join(lines),''.join(parts)

def compatibility_shim(old,new,source):
    target=module(new); parent,leaf=target.rsplit('.',1)
    # Use a true module alias rather than star imports, preserving private
    # symbols, monkeypatch targets, and class identity.
    out=f'"""Compatibility alias for {target}."""\nimport sys as _sys\nfrom {parent} import {leaf} as _impl\n'
    if 'if __name__ == "__main__":' in source:
        # Preserve the actual CLI block, including any code around main().
        tree=ast.parse(source); lines=source.splitlines(keepends=True)
        blocks=[n for n in tree.body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'"]
        if len(blocks)!=1: raise RuntimeError(f'CLI guard mismatch: {old}')
        out+='if __name__ == "__main__":\n    import runpy as _runpy\n    _runpy.run_module('+repr(target)+', run_name="__main__")\nelse:\n    _sys.modules[__name__] = _impl\n'
        # Avoid pre-importing the target for python -m to prevent runpy warning.
        out=out.replace(f'from {parent} import {leaf} as _impl\n','').replace('else:\n    _sys','else:\n    from '+parent+' import '+leaf+' as _impl\n    _sys')
    else:
        out+='_sys.modules[__name__] = _impl\n'
    return out

def migrate(root):
    writes=dict(FILES)
    sources={old:(root/old).read_text(encoding='utf-8') for old in MOVES}
    # Stage-neutral mathematical submodules. Bodies are copied byte-for-byte.
    old='pystamps/pipeline/ported.py'; s=sources[old]
    s=replace_once(s,'class PortedStageError(RuntimeError):\n    """Raised when a ported stage cannot run due to missing inputs."""','from pystamps.core.errors import PortedStageError')
    names=['_weighted_affine_fit','_prefer_positive_pi_branch','_single_master_close_master_ix','_single_master_insert_master_ix','_estimate_la_error_single_master','_smooth_3d_full_single_master','_compute_active_single_master_uw_space_time','_build_single_master_ifg_geometry','_build_single_master_G']
    s,math_src=extract(s,names,'pystamps.phase.single_master','from __future__ import annotations\nimport math\nimport numpy as np\nfrom pystamps.core.errors import PortedStageError')
    writes['pystamps/phase/single_master.py']=math_src
    sources[old]=s
    old='pystamps/pipeline/stage8_sbas_krig.py'; s=sources[old]
    groups=[('pystamps.deformation.stamps_model',['_official_time_design','_ols_projector'],'from __future__ import annotations\nimport math\nimport numpy as np\nMATLAB_DATENUM_2000_01_01 = 730486.0\nTWO_PI = 2.0 * math.pi'),('pystamps.corrections.atmosphere.variogram',['_fit_exp_variogram','_empirical_variogram_from_pairs','_temporal_pair_geometry'],'from __future__ import annotations\nimport numpy as np\nfrom scipy import optimize'),('pystamps.corrections.atmosphere.kriging',['_ordinary_kriging_operator_1d','_ordinary_kriging_batch_full50','_ordinary_kriging_one'],'from __future__ import annotations\nimport numpy as np')]
    for mod,names,header in groups:
        s,body=extract(s,names,mod,header)
        writes[mod.replace('.','/')+'.py']=body
    sources[old]=s
    # Relocate implementation modules; keep all old module paths executable.
    for old,new in MOVES.items():
        src=sources[old]
        if old=='pystamps/prep/gamma_binary.py':
            src=replace_once(src,'from .gamma_sbas import (','from .discovery import (')
        # Repoint direct internal imports to new domain locations.
        for a,b in MOVES.items():
            src=src.replace('from '+module(a)+' import','from '+module(b)+' import')
        # Same-depth ported move preserves its __file__.parents[2] repository lookup.
        writes[new]=src
        writes[old]=compatibility_shim(old,new,src)
    # R01 adapter and production CLI now use domain modules directly.
    for path in ['pystamps/io/gamma/reader.py','pystamps/cli.py']:
        src=(root/path).read_text(encoding='utf-8')
        for a,b in MOVES.items():
            src=src.replace('from '+module(a)+' import','from '+module(b)+' import')
        if path.endswith('/reader.py'):
            src=replace_once(src, 'resolve_gamma_raster_layout, read_gamma_raster', 'resolve_gamma_raster_layout, read_gamma_raster, sample_gamma_raster')
            src=replace_once(src, '@dataclass(frozen=True, slots=True)\nclass GammaProject:', '''    def sample(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        rows=np.asarray(rows); cols=np.asarray(cols)
        if rows.shape != cols.shape or rows.ndim != 1 or rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu":
            raise ValueError("aligned one-dimensional integer row/column coordinates required")
        return sample_gamma_raster(self.layout.path, rows, cols, width=self.shape[1],
            length=self.shape[0], dtype=self.layout.dtype.name)

@dataclass(frozen=True, slots=True)
class GammaProject:''')
        if path.endswith('/cli.py'):
            src=replace_once(src,'    run_parser.add_argument("--start-step", type=int, default=1)\n    run_parser.add_argument("--end-step", type=int, default=8)', '''    run_parser.add_argument("--start-step", type=int, default=None)
    run_parser.add_argument("--end-step", type=int, default=None)
    run_parser.add_argument("--workflow", default="stamps-sbas", choices=["stamps-sbas"])
    run_parser.add_argument("--from-task", default=None)
    run_parser.add_argument("--to-task", default=None)
    plan_parser = subparsers.add_parser("plan", help="Show named workflow tasks")
    plan_parser.add_argument("--workflow", default="stamps-sbas", choices=["stamps-sbas"])
    plan_parser.add_argument("--from-task", default=None)
    plan_parser.add_argument("--to-task", default=None)''')
            src=replace_once(src,'    resolved_config = _resolve_config_path(\n        args.config\n    )','''    from pystamps.workflows.catalog import resolve_steps, select_tasks
    try:
        if args.command == "plan":
            from dataclasses import asdict
            tasks = select_tasks(args.workflow, args.from_task, args.to_task)
            print(json.dumps([asdict(task) for task in tasks], indent=2))
            return 0
        if args.command == "run":
            args.start_step, args.end_step = resolve_steps(
                args.start_step, args.end_step, args.from_task, args.to_task, args.workflow
            )
    except ValueError as exc:
        raise SystemExit(f"Workflow error: {exc}") from exc

    resolved_config = _resolve_config_path(
        args.config
    )''')
        writes[path]=src
    for folder in ['pystamps/workflows','pystamps/scatterers','pystamps/phase','pystamps/corrections','pystamps/corrections/atmosphere','pystamps/quality','pystamps/network','pystamps/estimation','pystamps/deformation']:
        path=folder+'/__init__.py'
        if not (root/path).exists(): writes[path]='"""pySTAMPS domain module."""\n'
    # Validate all before touching repository. No replacement of unanticipated files.
    allowed_existing=set(MOVES)|{'pystamps/cli.py','pystamps/io/gamma/reader.py'}
    for path,src in writes.items():
        if (root/path).exists() and path not in allowed_existing:
            raise RuntimeError(f'refusing to overwrite existing file: {path}')
        if path.endswith('.py'): ast.parse(src,filename=path)
    for path,src in writes.items():
        p=root/path; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(src,encoding='utf-8')
    print(f'[MIGRATED] {len(MOVES)} implementation modules; {len(writes)} files written',flush=True)
    return sorted(writes)

def run_logged(cmd,log,env):
    print('\n[RUN]', ' '.join(map(str,cmd)),flush=True)
    with log.open('w',encoding='utf-8') as out:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True); out.write(line)
            code=proc.wait()
    if code: raise RuntimeError(f'command failed ({code}); log: {log}')

def status_paths():
    raw=subprocess.check_output(['git','status','--porcelain=v1','-z','--untracked-files=all'])
    paths=[]
    for entry in raw.decode().split('\0'):
        if not entry: continue
        if entry[0] in 'RC' or entry[1] in 'RC': raise RuntimeError('unexpected rename in index; inspect git status')
        paths.append(entry[3:])
    return paths

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true',help='commit and push only after tests pass')
    ap.add_argument('--resume',action='store_true',help='retest changes left by a failed prior run')
    args=ap.parse_args()
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE):
        raise RuntimeError(f'expected {BRANCH} at {BASE}')
    dirty=set(status_paths())-{'pystamps/_version.py'}
    if git('diff','--cached','--name-only'):
        raise RuntimeError('staged changes present; inspect and unstage before migration')
    if not args.resume:
        if dirty: raise RuntimeError(f'clean working tree required (except generated version): {sorted(dirty)}')
        changed=migrate(root)
    else:
        if not (root/MARKER).is_file(): raise RuntimeError('migration marker absent; cannot resume')
        allowed=set(FILES)|set(MOVES)|set(MOVES.values())|{'pystamps/cli.py','pystamps/io/gamma/reader.py',
            'pystamps/phase/single_master.py','pystamps/deformation/stamps_model.py',
            'pystamps/corrections/atmosphere/variogram.py','pystamps/corrections/atmosphere/kriging.py'}
        allowed.update(str(Path(p).parent/'__init__.py') for p in allowed.copy() if p.startswith('pystamps/'))
        allowed.add('pystamps/corrections/__init__.py')
        if dirty-allowed: raise RuntimeError(f'unrelated changes present: {sorted(dirty-allowed)}')
        changed=sorted(dirty)
        if not changed: raise RuntimeError('no migration changes')
    env=os.environ.copy(); env['PYSTAMPS_TEST_PYTHON']=sys.executable
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    logs=root.parent/('pystamps-v2-bundle-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    run_logged(['git','diff','--check'],logs/'diff-check.log',env)
    # All tests use active editable install. Build CLI explicitly; Rust tests
    # may call it through the compatibility Python wrapper.
    run_logged(['cargo','build','--release','--workspace'],logs/'build.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-v'],logs/'python.log',env)
    run_logged([sys.executable,'-m','pystamps.cli','plan','--workflow','stamps-sbas'],logs/'plan.log',env)
    run_logged(['cargo','test','--release','--workspace','--','--test-threads=1'],logs/'rust.log',env)
    if env.get('PYSTAMPS_GOLDEN_ROOT'):
        run_logged(['cargo','test','--release','-p','pystamps-core','--lib','validation_stage1','--','--ignored','--test-threads=1'],logs/'golden.log',env)
    else:
        (logs/'golden.log').write_text('BLOCKED_MISSING_DATASET: external Golden tests not run\n')
        print('[BLOCKED] External Golden dataset not configured; no Golden certification',flush=True)
    run_logged(['git','diff','--check'],logs/'final-diff-check.log',env)
    actual=set(status_paths())-{'pystamps/_version.py'}
    if actual-set(changed): raise RuntimeError(f'unexpected changes: {sorted(actual-set(changed))}')
    print('[PASS] Available local tests; logs:',logs,flush=True)
    if args.push:
        subprocess.run(['git','add','--',*changed],check=True)
        subprocess.run(['git','diff','--cached','--check'],check=True)
        subprocess.run(['git','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','refactor: migrate production domains and add control-network estimation kernels'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
    else: print('[READY] No commit/push requested',flush=True)

if __name__=='__main__':
    main()
