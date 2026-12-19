#!/usr/bin/env python3
"""S09: guarded bounded parallelism and shared velocity grids from ccb66cb.
Runs numerical and repository regressions and synthetic benchmarks before commit.
No Rust source or production StaMPS algorithm changes.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

BASE='ccb66cb'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S09_PARALLEL.md'
VERSION='pystamps/_version.py'
EXTRA={'pystamps/data/production.yaml','pyproject.toml','README.md'}

EXPECTED={'pystamps/estimation/stochastic.py': '7e4efa84dc0e6073390069e96109b28411fb0faa0e62aa1e0b853f3d383f4759',
 'pystamps/phase/geodetic_arc.py': 'c4b4ecb0aa4c27998d27f77208315013c97a4bab8efa0632dbfb73c6f689c1eb',
 'pystamps/phase/geodetic_densify.py': 'd28b8ed613a7c5084ce4bb18d4c658883c38ff65bf8b2add0fd8b085f462952f',
 'pystamps/workflows/geodetic_arcs.py': 'd12e0870f1ab937649f47201f4f01365519fda8c249d08491ded9a4c4ff5b749',
 'pystamps/workflows/geodetic_support.py': '122a629ef9c75a78f35484960b634797f7aeea29b52f8da009f0adb71195f023',
 'pystamps/workflows/geodetic_densify.py': '9fea2a7e7b2709c4a946c1df9c322e457a20d94320b49a212986cd17d50dc66b',
 'pystamps/workflows/geodetic_cli.py': 'eb4ca311245e438231bfb99afccca85d378d9185430a6ce7430410631105077a',
 'pystamps/workflows/geodetic_densify_cli.py': '7c76423999299ed28fb632a1f16d3316d0057b033f41d811facca93f20a02070',
 'tests/test_v2_geodetic.py': '7867cbbd5a7f9144d1fe0af2a033d810207c757645c15b1581be2fbea777875b',
 'tests/test_v2_s04.py': 'b7b64209d6a664ba1b81fb283c8691dc0211808cf878dce437efa7e3ccdd0191'}

FILES={'pystamps/runtime/parallel.py': '"""Bounded outer-task threads, one owner of HDF5 and nested BLAS limits.\n'
                                 '\n'
                                 'This controls estimated algorithm workspace, not process RSS or OS page cache.\n'
                                 'Use one pool at a time in a workflow; threadpoolctl changes process-wide limits.\n'
                                 '"""\n'
                                 'from concurrent.futures import ThreadPoolExecutor\n'
                                 'from contextlib import ExitStack\n'
                                 'from dataclasses import dataclass\n'
                                 'from importlib.util import find_spec\n'
                                 'import os\n'
                                 '\n'
                                 '\n'
                                 '@dataclass(frozen=True, slots=True)\n'
                                 'class ParallelPlan:\n'
                                 '    requested: str\n'
                                 '    workers: int\n'
                                 '    remaining_bytes: int\n'
                                 '    blas_threads: int\n'
                                 '    reason: str\n'
                                 '\n'
                                 '\n'
                                 'def plan_parallel(budget, *, fixed_bytes, per_worker_bytes, min_shared_bytes,\n'
                                 "                  max_tasks, backend='auto'):\n"
                                 "    if backend not in ('auto', 'serial', 'threads'):\n"
                                 "        raise ValueError('parallel_backend must be auto, serial or threads')\n"
                                 '    if any(type(x) is not int or x < 0 for x in (fixed_bytes, min_shared_bytes)) or '
                                 'type(per_worker_bytes) is not int or per_worker_bytes < 1 or type(max_tasks) is not int or max_tasks < '
                                 '1:\n'
                                 "        raise ValueError('invalid parallel workspace estimate')\n"
                                 '    available=budget.work_bytes-fixed_bytes-min_shared_bytes\n'
                                 '    capacity=available//per_worker_bytes\n'
                                 '    if capacity < 1:\n'
                                 "        raise MemoryError('one kernel worker plus shared arrays exceeds work_mib')\n"
                                 "    affinity=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)\n"
                                 '    cap=min(budget.cpu_threads, affinity, capacity, max_tasks)\n'
                                 "    controlled=find_spec('threadpoolctl') is not None\n"
                                 "    if backend=='threads' and not controlled:\n"
                                 "        raise RuntimeError('threads backend requires threadpoolctl; install the parallel extra')\n"
                                 "    if backend=='serial': workers=1; reason='explicit_serial'\n"
                                 "    elif not controlled: workers=1; reason='threadpoolctl_unavailable'\n"
                                 "    else: workers=cap; reason='bounded_by_cpu_memory_and_tasks'\n"
                                 '    # One BLAS/OpenMP thread per outer task; no hidden inner thread multiplication.\n'
                                 '    # Zero means no limiter available, rather than a claimed actual thread count.\n'
                                 '    blas=1 if controlled else 0\n'
                                 '    return '
                                 'ParallelPlan(backend,workers,budget.work_bytes-fixed_bytes-workers*per_worker_bytes,blas,reason)\n'
                                 '\n'
                                 '\n'
                                 'class ParallelTasks:\n'
                                 '    """Ordered map; caller owns arrays and writes all HDF5 on the main thread.\n'
                                 '\n'
                                 "    Inputs/results must be bounded by the caller's row block or tile size.\n"
                                 '    Exceptions propagate before output publication. No nested process pool.\n'
                                 '    """\n'
                                 '    def __init__(self, plan):\n'
                                 '        self.plan=plan; self._stack=None; self._pool=None\n'
                                 '\n'
                                 '    def __enter__(self):\n'
                                 "        if self._stack is not None: raise RuntimeError('parallel context already active')\n"
                                 '        stack=ExitStack()\n'
                                 '        try:\n'
                                 '            if self.plan.blas_threads:\n'
                                 '                from threadpoolctl import threadpool_limits\n'
                                 '                stack.enter_context(threadpool_limits(limits=self.plan.blas_threads))\n'
                                 '            if self.plan.workers>1:\n'
                                 '                '
                                 "self._pool=stack.enter_context(ThreadPoolExecutor(max_workers=self.plan.workers,thread_name_prefix='pystamps-kernel'))\n"
                                 '            self._stack=stack\n'
                                 '            return self\n'
                                 '        except BaseException:\n'
                                 '            stack.close(); raise\n'
                                 '\n'
                                 '    def __exit__(self, *exc):\n'
                                 '        stack=self._stack; self._stack=None; self._pool=None\n'
                                 '        return stack.__exit__(*exc)\n'
                                 '\n'
                                 '    def map(self, fn, items):\n'
                                 "        if self._stack is None: raise RuntimeError('parallel context not active')\n"
                                 '        return map(fn,items) if self._pool is None else self._pool.map(fn,items)\n'
                                 '\n'
                                 '    def metadata(self):\n'
                                 '        return dict(parallel_backend=self.plan.requested,parallel_workers=self.plan.workers,\n'
                                 '                    parallel_blas_threads=self.plan.blas_threads,parallel_reason=self.plan.reason)\n',
 'pystamps/estimation/stochastic.py': '"""IFG covariance from explicit acquisition and independent IFG noise terms."""\n'
                                      'from __future__ import annotations\n'
                                      'from collections import OrderedDict\n'
                                      'from threading import RLock\n'
                                      'import numpy as np\n'
                                      'from scipy.linalg import cholesky, solve_triangular\n'
                                      '\n'
                                      '\n'
                                      'def _sigmas(values,n,name,allow_zero=False):\n'
                                      '    a=np.asarray(values,dtype=float)\n'
                                      '    if a.ndim==0: a=np.full(n,float(a))\n'
                                      '    if a.shape!=(n,) or not np.isfinite(a).all() or np.any(a<0 if allow_zero else a<=0):\n'
                                      "        raise ValueError(f'{name} must be a scalar or aligned finite sigma vector')\n"
                                      '    return a\n'
                                      '\n'
                                      '\n'
                                      'def ifg_covariance(n_epochs,pairs,epoch_sigma_rad,ifg_sigma_rad):\n'
                                      '    """Per-point Q = D diag(sigma_epoch^2) D^T + diag(sigma_ifg^2).\n'
                                      '\n'
                                      '    This is an assumed noise model, not an empirical estimate of APS. An\n'
                                      '    independent positive IFG component ensures positive definiteness on a\n'
                                      '    redundant temporal graph. Two equal independent endpoints yield 2*Q.\n'
                                      '    Arcs sharing endpoints remain correlated and S02 must account for that.\n'
                                      '    """\n'
                                      '    from pystamps.network.adjustment import incidence_matrix\n'
                                      '    D=incidence_matrix(n_epochs,pairs)\n'
                                      "    se=_sigmas(epoch_sigma_rad,n_epochs,'epoch sigma',True)\n"
                                      "    si=_sigmas(ifg_sigma_rad,D.shape[0],'IFG sigma')\n"
                                      '    q=(D.multiply(se[None,:]**2)@D.T).toarray()\n'
                                      '    q.flat[::len(q)+1]+=si**2\n'
                                      '    return q,se,si\n'
                                      '\n'
                                      '\n'
                                      'class MaskWhitening:\n'
                                      '    """Bounded LRU for observation-mask-specific covariance factors."""\n'
                                      '    def __init__(self,covariance,*,max_bytes=32*1024**2):\n'
                                      '        self.q=np.asarray(covariance,dtype=float)\n'
                                      '        if self.q.ndim!=2 or self.q.shape[0]!=self.q.shape[1] or not np.isfinite(self.q).all() or '
                                      'not np.allclose(self.q,self.q.T,rtol=1e-10,atol=1e-12):\n'
                                      "            raise ValueError('finite symmetric covariance required')\n"
                                      "        if max_bytes<8*self.q.size: raise MemoryError('whitening cache too small for one full "
                                      "factor')\n"
                                      '        self.max_bytes=int(max_bytes); self.cache=OrderedDict(); self.bytes=0; self._lock=RLock()\n'
                                      '\n'
                                      '    def factor(self,valid):\n'
                                      '        with self._lock:\n'
                                      '            return self._factor(valid)\n'
                                      '\n'
                                      '    def _factor(self,valid):\n'
                                      '        valid=np.asarray(valid,dtype=bool)\n'
                                      "        if valid.shape!=(len(self.q),) or not valid.any(): raise ValueError('invalid observation "
                                      "mask')\n"
                                      '        key=np.packbits(valid).tobytes()\n'
                                      '        if key in self.cache:\n'
                                      '            self.cache.move_to_end(key); return self.cache[key]\n'
                                      '        i=np.flatnonzero(valid); C=self.q[np.ix_(i,i)]\n'
                                      '        L=cholesky(C,lower=True,check_finite=False)\n'
                                      '        diag=1/np.diag(C); value=(L,diag/diag.sum())\n'
                                      '        size=L.nbytes+value[1].nbytes+len(key)+128\n'
                                      '        while self.cache and self.bytes+size>self.max_bytes:\n'
                                      '            k,(old,w)=self.cache.popitem(last=False); self.bytes-=old.nbytes+w.nbytes+len(k)+128\n'
                                      '        if size<=self.max_bytes:\n'
                                      '            self.cache[key]=value; self.bytes+=size\n'
                                      '        return value\n'
                                      '\n'
                                      '\n'
                                      'def whiten(L,A):\n'
                                      '    return solve_triangular(L,A,lower=True,check_finite=False)\n'
                                      '\n'
                                      '\n'
                                      'def point_variance_scales(values,n):\n'
                                      '    """Calibrated positive variance multipliers, aligned to the point axis."""\n'
                                      '    v=np.ones(n,dtype=float) if values is None else np.asarray(values,dtype=float)\n'
                                      "    if v.shape!=(n,) or not np.isfinite(v).all() or np.any(v<=0): raise ValueError('positive point "
                                      "variance scales required')\n"
                                      '    return v\n'
                                      '\n'
                                      '\n'
                                      'class ScaledWhitening:\n'
                                      '    """Reuse a base covariance factor for a positive scalar multiple."""\n'
                                      '    def __init__(self,base,variance_scale):\n'
                                      "        if not np.isfinite(variance_scale) or variance_scale<=0: raise ValueError('invalid variance "
                                      "scale')\n"
                                      '        self.base=base; self.scale=float(variance_scale)\n'
                                      '    def factor(self,valid):\n'
                                      '        L,w=self.base.factor(valid)\n'
                                      '        return (L if self.scale==1. else L*np.sqrt(self.scale)),w\n',
 'pystamps/phase/geodetic_arc.py': '"""Per-arc physical periodogram, multiple integer hypotheses and GLS refinement.\n'
                                   '\n'
                                   'Directed differential interferograms have a fixed zero phase model offset.\n'
                                   'Search a bounded height/LOS-velocity grid using a diagonal circular score,\n'
                                   'then compare distinct locally converged integer hypotheses using full GLS.\n'
                                   'This is not a globally certified integer least-squares or MHT solution.\n'
                                   '"""\n'
                                   'from __future__ import annotations\n'
                                   'from dataclasses import dataclass\n'
                                   'import numpy as np\n'
                                   'from scipy.ndimage import maximum_filter\n'
                                   'from scipy.optimize import lsq_linear\n'
                                   'from pystamps.estimation.stochastic import whiten\n'
                                   '\n'
                                   'MISSING_INTEGER=np.iinfo(np.int32).min\n'
                                   "STATUS={0:'accepted',1:'too few observations',2:'rank/condition failure',3:'geometry approximation "
                                   "exceeds limit',4:'no converged integer hypothesis',5:'low fixed-datum circular fit',6:'ambiguous "
                                   "tested hypotheses',7:'parameter at search bound',8:'incomplete local integer search'}\n"
                                   '\n'
                                   '@dataclass(frozen=True,slots=True)\n'
                                   'class ArcFitConfig:\n'
                                   '    height_bound_m: float\n'
                                   '    height_step_m: float\n'
                                   '    velocity_bound_mm_yr: float\n'
                                   '    velocity_step_mm_yr: float\n'
                                   '    max_abs_node_height_m: float\n'
                                   '    max_geometry_error_rad: float=0.3\n'
                                   '    min_coherence: float=0.75\n'
                                   '    min_objective_gap: float=9.0\n'
                                   '    min_observations: int=8\n'
                                   '    max_seeds: int=8\n'
                                   '    max_iterations: int=12\n'
                                   '    max_condition: float=1e4\n'
                                   '    max_grid_candidates: int=100_000\n'
                                   '    search_policy: str="local"\n'
                                   '\n'
                                   '    def __post_init__(self):\n'
                                   '        for v in '
                                   '(self.height_bound_m,self.height_step_m,self.velocity_bound_mm_yr,self.velocity_step_mm_yr,self.max_abs_node_height_m,self.max_geometry_error_rad,self.max_condition):\n'
                                   "            if not np.isfinite(v) or v<=0: raise ValueError('positive finite arc search bounds, steps "
                                   "and geometry limit required')\n"
                                   '        if not np.isfinite(self.min_objective_gap) or self.min_objective_gap<0 or not '
                                   '0<=self.min_coherence<=1:\n'
                                   "            raise ValueError('invalid arc quality limits')\n"
                                   '        if any(type(x) is not int for x in '
                                   '(self.min_observations,self.max_seeds,self.max_iterations,self.max_grid_candidates)) or '
                                   'self.min_observations<3 or self.max_seeds<2 or min(self.max_iterations,self.max_grid_candidates)<1:\n'
                                   "            raise ValueError('invalid integer search controls')\n"
                                   '        if self.search_policy not in ("local","strict"): raise ValueError("unsupported search '
                                   'policy")\n'
                                   '        self.grid_sizes()\n'
                                   '\n'
                                   '    def grid_sizes(self):\n'
                                   '        sizes=[]\n'
                                   '        for bound,step in '
                                   '((self.height_bound_m,self.height_step_m),(self.velocity_bound_mm_yr,self.velocity_step_mm_yr)):\n'
                                   '            ratio=bound/step\n'
                                   "            if not np.isfinite(ratio) or ratio>self.max_grid_candidates: raise ValueError('candidate "
                                   "grid exceeds cap')\n"
                                   '            sizes.append(2*max(1,int(np.ceil(ratio)))+1)\n'
                                   "        if sizes[0]*sizes[1]>self.max_grid_candidates: raise ValueError('candidate grid exceeds cap')\n"
                                   '        return tuple(sizes)\n'
                                   '\n'
                                   '    def axes(self):\n'
                                   '        h,v=self.grid_sizes()\n'
                                   '        return '
                                   'np.linspace(-self.height_bound_m,self.height_bound_m,h),np.linspace(-self.velocity_bound_mm_yr,self.velocity_bound_mm_yr,v)\n'
                                   '\n'
                                   '@dataclass(frozen=True,slots=True)\n'
                                   'class GeodeticArcFit:\n'
                                   '    parameters: np.ndarray\n'
                                   '    covariance: np.ndarray\n'
                                   '    integers: np.ndarray\n'
                                   '    unwrapped: np.ndarray\n'
                                   '    residual: np.ndarray\n'
                                   '    valid: np.ndarray\n'
                                   '    status: int\n'
                                   '    coherence: float\n'
                                   '    model_score: float\n'
                                   '    objective: float\n'
                                   '    objective_gap: float\n'
                                   '    tested_hypotheses: int\n'
                                   '    candidate_peaks: int\n'
                                   '    geometry_error_bound_rad: float\n'
                                   '    condition: float\n'
                                   '    dof: int\n'
                                   '\n'
                                   '\n'
                                   'class ArcVelocityGrid:\n'
                                   '    """Immutable velocity phase table shared by arcs on the same IFG axis.\n'
                                   '\n'
                                   '    This is exactly the original separable complex exponential evaluated once.\n'
                                   '    Caller reserves bytes separately from concurrent per-arc scratch.\n'
                                   '    """\n'
                                   '    @staticmethod\n'
                                   '    def estimate_bytes(n_ifgs,config):\n'
                                   '        nh,nv=config.grid_sizes()\n'
                                   '        return 64*n_ifgs*nv+16*(n_ifgs+nh+nv)\n'
                                   '\n'
                                   '    def __init__(self,velocity,config,*,work_bytes):\n'
                                   '        v=np.asarray(velocity,dtype=float)\n'
                                   "        if v.ndim!=1 or not np.isfinite(v).all(): raise ValueError('finite velocity coefficient vector "
                                   "required')\n"
                                   "        if self.estimate_bytes(len(v),config)>work_bytes: raise MemoryError('velocity grid exceeds "
                                   "reserved workspace')\n"
                                   '        self.config=config; self.velocity=v.copy(); self.h,self.vel=config.axes()\n'
                                   '        self.rhs=np.exp(-1j*self.velocity[:,None]*self.vel[None,:])\n'
                                   '        for a in (self.velocity,self.h,self.vel,self.rhs): a.setflags(write=False)\n'
                                   '\n'
                                   '    def values(self,velocity,config,valid):\n'
                                   '        if config!=self.config or not np.array_equal(velocity,self.velocity):\n'
                                   "            raise ValueError('velocity grid does not match arc config or IFG coefficients')\n"
                                   '        return self.h,self.vel,self.rhs if valid.all() else self.rhs[valid]\n'
                                   '\n'
                                   '\n'
                                   'def fit_geodetic_arc(wrapped, height_u, height_v, velocity, whitening, config, *, '
                                   'work_bytes=64*1024**2, velocity_grid=None):\n'
                                   '    y=np.asarray(wrapped,dtype=float); hu=np.asarray(height_u,dtype=float); '
                                   'hv=np.asarray(height_v,dtype=float); v=np.asarray(velocity,dtype=float)\n'
                                   '    if y.ndim!=1 or any(x.shape!=y.shape for x in (hu,hv,v)) or not np.isfinite(hu).all() or not '
                                   'np.isfinite(hv).all() or not np.isfinite(v).all():\n'
                                   "        raise ValueError('aligned phase and finite geometry vectors required')\n"
                                   '    valid=np.isfinite(y)\n'
                                   "    if np.any(np.abs(y[valid])>np.pi+1e-6): raise ValueError('wrapped phase outside [-pi,pi]')\n"
                                   '    n=int(valid.sum()); dof=n-2\n'
                                   '    k_out=np.full(len(y),MISSING_INTEGER,dtype=np.int32); unwrapped=np.full(len(y),np.nan); '
                                   'residual=unwrapped.copy()\n'
                                   '    nan_params=np.full(2,np.nan); nan_cov=np.full((2,2),np.nan)\n'
                                   '    bound=float(np.max(np.abs(hv[valid]-hu[valid]))*config.max_abs_node_height_m) if n else np.nan\n'
                                   '    condition=np.nan\n'
                                   '    def failed(code):\n'
                                   '        return '
                                   'GeodeticArcFit(nan_params,nan_cov,k_out,unwrapped,residual,valid,code,np.nan,np.nan,np.nan,np.nan,0,0,bound,condition,max(0,dof))\n'
                                   '    if n<config.min_observations: return failed(1)\n'
                                   '    if bound>config.max_geometry_error_rad: return failed(3)\n'
                                   '    # b_v h_v - b_u h_u = mean(b)*(h_v-h_u) + (b_v-b_u)*mean(h).\n'
                                   '    # Bound the neglected second term, and export both original node coefficients.\n'
                                   '    A=np.column_stack(((hu[valid]+hv[valid])*0.5,v[valid])); phi=y[valid]\n'
                                   '    L,w=whitening.factor(valid); Aw=whiten(L,A)\n'
                                   '    scale=np.linalg.norm(Aw,axis=0)\n'
                                   '    if np.any(scale<=np.finfo(float).tiny): return failed(2)\n'
                                   '    U,s,Vt=np.linalg.svd(Aw/scale,full_matrices=False)\n'
                                   '    condition=float(s[0]/s[-1]) if s[-1]>0 else np.inf\n'
                                   '    if not np.isfinite(condition) or condition>config.max_condition: return failed(2)\n'
                                   '    pinv=(Vt.T/s)@U.T/scale[:,None]\n'
                                   '    Q=(pinv@pinv.T)\n'
                                   '    nh,nv=config.grid_sizes()\n'
                                   '    # Separable exact per-arc grid: O(nh*nv*n), without a 3-D candidate tensor.\n'
                                   '    need=128*(nh*n+n*nv+nh*nv)+64*n*n\n'
                                   "    if need>work_bytes: raise MemoryError('per-arc grid/GLS scratch exceeds working budget')\n"
                                   '    if velocity_grid is None:\n'
                                   '        h,vel=config.axes(); rhs=np.exp(-1j*A[:,1,None]*vel[None,:])\n'
                                   '    else:\n'
                                   '        h,vel,rhs=velocity_grid.values(v,config,valid)\n'
                                   '    lhs=np.exp(-1j*h[:,None]*A[None,:,0])*(w*np.exp(1j*phi))[None,:]\n'
                                   '    score=(lhs@rhs).real\n'
                                   '    # Distinct local maxima, with stable tie-breaking. Keep the number of\n'
                                   '    # detected peaks so a capped search is visible in the product.\n'
                                   "    peaks=np.flatnonzero(score==maximum_filter(score,size=3,mode='nearest'))\n"
                                   "    order=peaks[np.argsort(-score.ravel()[peaks],kind='stable')]\n"
                                   '    del lhs,rhs,score\n'
                                   '    limits=np.array([config.height_bound_m,config.velocity_bound_mm_yr]); cycle=2*np.pi\n'
                                   '    solutions={}; converged=0\n'
                                   '    for flat in order[:config.max_seeds]:\n'
                                   '        i,j=np.unravel_index(flat,(nh,nv)); p=np.array([h[i],vel[j]])\n'
                                   '        seen=set()\n'
                                   '        for _ in range(config.max_iterations):\n'
                                   '            k_float=np.rint((A@p-phi)/cycle)\n'
                                   "            if np.any(np.abs(k_float)>=np.iinfo(np.int32).max): raise OverflowError('arc integers "
                                   "exceed int32')\n"
                                   '            k=k_float.astype(np.int32); key=k.tobytes()\n'
                                   '            if key in seen: break\n'
                                   '            seen.add(key)\n'
                                   '            obs=phi+cycle*k; yw=whiten(L,obs); pnew=pinv@yw\n'
                                   '            if np.any(np.abs(pnew)>limits):\n'
                                   '                fit=lsq_linear(Aw,yw,bounds=(-limits,limits),tol=1e-10)\n'
                                   '                if not fit.success: break\n'
                                   '                pnew=fit.x\n'
                                   '            if np.array_equal(np.rint((A@pnew-phi)/cycle),k):\n'
                                   '                rw=yw-Aw@pnew; obj=float(rw@rw)\n'
                                   '                r=obs-A@pnew\n'
                                   '                coh=float(np.abs(np.sum(w*np.exp(1j*r))))\n'
                                   '                # same integer hypothesis may be reached from several grid peaks\n'
                                   '                converged+=1\n'
                                   '                old=solutions.get(key)\n'
                                   '                if old is None or obj<old[0]: solutions[key]=(obj,pnew,k,obs,r,coh)\n'
                                   '                break\n'
                                   '            p=pnew\n'
                                   '    if not solutions:\n'
                                   '        return '
                                   'GeodeticArcFit(nan_params,nan_cov,k_out,unwrapped,residual,valid,4,np.nan,np.nan,np.nan,np.nan,0,len(peaks),bound,condition,dof)\n'
                                   '    ranked=sorted(solutions.values(),key=lambda z:z[0]); obj,p,k,obs,r,coh=ranked[0]\n'
                                   '    gap=float(ranked[1][0]-obj) if len(ranked)>1 else np.nan\n'
                                   '    at_bound=np.any(np.isclose(np.abs(p),limits,rtol=1e-8,atol=1e-10))\n'
                                   '    model_score=float(np.sum(w*np.cos(r)))\n'
                                   '    status=7 if at_bound else (5 if model_score<config.min_coherence else (6 if np.isfinite(gap) and '
                                   'gap<config.min_objective_gap else 0))\n'
                                   '    if status==0 and config.search_policy=="strict" and (len(order)>config.max_seeds or '
                                   'converged<len(order) or len(ranked)<2): status=8\n'
                                   '    # Covariance is conditional on fixed integers and unconstrained interior GLS.\n'
                                   '    # At a bound, the unconstrained covariance is not an uncertainty certificate.\n'
                                   '    if at_bound: Q=nan_cov\n'
                                   '    k_out[valid]=k; unwrapped[valid]=obs; residual[valid]=r\n'
                                   '    return '
                                   'GeodeticArcFit(p,Q,k_out,unwrapped,residual,valid,status,coh,model_score,obj,gap,len(ranked),len(peaks),bound,condition,dof)\n',
 'pystamps/phase/geodetic_densify.py': '"""DS-assisted fixed-integer densification from redundant PS controls.\n'
                                       '\n'
                                       'The default final observation is measured GAMMA DIFF; linked phase proposes\n'
                                       'integers. The S07 linked-observation mode passes the linked phase itself as\n'
                                       '``raw`` and supplies a compatible covariance and target geometry. In either\n'
                                       'case the result is an exact integer lift of the chosen observation, not an\n'
                                       'independent combination of both. Shared wrong integer shifts are possible.\n'
                                       '"""\n'
                                       'from dataclasses import dataclass\n'
                                       'import numpy as np\n'
                                       'from pystamps.phase.geodetic_arc import fit_geodetic_arc\n'
                                       'from pystamps.estimation.stochastic import whiten\n'
                                       '\n'
                                       'CYCLE=2*np.pi\n'
                                       '\n'
                                       '\n'
                                       'def wrap(x): return (np.asarray(x)+np.pi)%CYCLE-np.pi\n'
                                       '\n'
                                       '\n'
                                       '@dataclass(frozen=True,slots=True)\n'
                                       'class DensificationFit:\n'
                                       '    relative_ifg: np.ndarray\n'
                                       '    height_corrected_ifg: np.ndarray\n'
                                       '    parameters: np.ndarray\n'
                                       '    covariance: np.ndarray\n'
                                       '    status: int\n'
                                       '    anchor_count: int\n'
                                       '    consensus_count: int\n'
                                       '    conflict_count: int\n'
                                       '    residual_rms_rad: float\n'
                                       '\n'
                                       '\n'
                                       'def integer_consensus(proposals,raw_relative,*,min_anchors):\n'
                                       '    """Strict agreement among all available accepted anchors per IFG."""\n'
                                       '    p=np.asarray(proposals,dtype=float); raw=np.asarray(raw_relative,dtype=float)\n'
                                       "    if p.ndim!=2 or p.shape[1:]!=raw.shape or min_anchors<2: raise ValueError('invalid integer "
                                       "proposals')\n"
                                       '    good=np.isfinite(p); count=good.sum(axis=0)\n'
                                       '    lo=np.min(np.where(good,p,np.inf),axis=0); hi=np.max(np.where(good,p,-np.inf),axis=0)\n'
                                       '    conflict=(count>=2)&(lo!=hi)\n'
                                       '    accepted=(count>=min_anchors)&~conflict&np.isfinite(raw)\n'
                                       '    out=np.full_like(raw,np.nan); out[accepted]=raw[accepted]+CYCLE*lo[accepted]\n'
                                       '    return out,accepted,conflict\n'
                                       '\n'
                                       '\n'
                                       'def fit_target(raw,linked,matched,reference_raw,target_height_coeff,reference_height_coeff,\n'
                                       '               '
                                       'anchor_relative,anchor_height_coeff,anchor_abs_heights,velocity_coeff,whitening,config,*,\n'
                                       '               reference_height_m,min_anchors=2,min_consensus_fraction=0.75,max_mismatch_rad=0.5,\n'
                                       '               max_fit_rms_rad=2.,work_bytes=64*1024**2,velocity_grid=None):\n'
                                       '    raw=np.asarray(raw,dtype=float); linked=np.asarray(linked,dtype=float); '
                                       'match=np.asarray(matched,dtype=bool)\n'
                                       '    ref=np.asarray(reference_raw,dtype=float); h=np.asarray(target_height_coeff,dtype=float); '
                                       'hr=np.asarray(reference_height_coeff,dtype=float)\n'
                                       '    ar=np.asarray(anchor_relative,dtype=float); ah=np.asarray(anchor_height_coeff,dtype=float); '
                                       'ha=np.asarray(anchor_abs_heights,dtype=float); v=np.asarray(velocity_coeff,dtype=float)\n'
                                       '    t=len(raw)\n'
                                       '    if any(x.shape!=(t,) for x in (linked,match,ref,h,hr,v)) or ar.ndim!=2 or ar.shape[1]!=t or '
                                       "ah.shape!=ar.shape or ha.shape!=(len(ar),): raise ValueError('misaligned densification "
                                       "observations')\n"
                                       '    if min_anchors<2 or not 0<min_consensus_fraction<=1 or not 0<max_mismatch_rad<np.pi or not '
                                       "np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0: raise ValueError('invalid densification "
                                       "controls')\n"
                                       '    if not all(np.isfinite(x).all() for x in (h,hr,ah,ha,v)) or not '
                                       "np.isfinite(reference_height_m): raise ValueError('nonfinite geometry or anchor heights')\n"
                                       '    if np.any(np.abs(ha)>config.max_abs_node_height_m) or '
                                       "abs(reference_height_m)>config.max_abs_node_height_m: raise ValueError('anchor/reference height "
                                       "exceeds configured physical bound')\n"
                                       '    mask=match & '
                                       'np.isfinite(raw)&np.isfinite(linked)&np.isfinite(ref)&(np.abs(wrap(raw-linked))<=max_mismatch_rad+1e-8)\n'
                                       '    raw_rel=wrap(raw-ref); raw_rel[~mask]=np.nan\n'
                                       '    proposals=[]\n'
                                       '    nan=np.full(t,np.nan)\n'
                                       '    def failure(code,na=0,nc=0,nf=0): return '
                                       'DensificationFit(nan.copy(),nan.copy(),np.full(2,np.nan),np.full((2,2),np.nan),code,na,nc,nf,np.nan)\n'
                                       '    if mask.sum()<config.min_observations: return failure(2)\n'
                                       '    for i in range(len(ar)):\n'
                                       '        good=mask&np.isfinite(ar[i])\n'
                                       '        if good.sum()<config.min_observations: continue\n'
                                       '        # Exact identity b_t*h_t - b_a*h_a = b_t*(h_t-h_a)+(b_t-b_a)*h_a.\n'
                                       '        offset=(h-ah[i])*ha[i]\n'
                                       '        phase=wrap(linked-ref-ar[i]-offset); phase[~good]=np.nan\n'
                                       '        # Target-reference covariance is a search metric for target-anchor\n'
                                       '        # proposals; it is the supplied observation covariance for final GLS.\n'
                                       '        '
                                       'f=fit_geodetic_arc(phase,h,h,v,whitening,config,work_bytes=work_bytes,velocity_grid=velocity_grid)\n'
                                       '        if f.status!=0: continue\n'
                                       '        pred=ar[i]+f.unwrapped+offset\n'
                                       '        k=np.rint((pred-raw_rel)/CYCLE)\n'
                                       '        err=pred-(raw_rel+CYCLE*k)\n'
                                       '        valid=good&np.isfinite(k)&(np.abs(err)<=max_mismatch_rad+1e-6)&(np.abs(k)<2**31)\n'
                                       '        if valid.sum()<config.min_observations: continue\n'
                                       '        k[~valid]=np.nan; proposals.append(k)\n'
                                       '    na=len(proposals)\n'
                                       '    if na<min_anchors: return failure(1,na)\n'
                                       '    relative,good,conflict=integer_consensus(proposals,raw_rel,min_anchors=min_anchors)\n'
                                       '    nc=int(good.sum()); nf=int(conflict.sum())\n'
                                       '    if nc<config.min_observations or nc/mask.sum()<min_consensus_fraction: return '
                                       'failure(2,na,nc,nf)\n'
                                       '    A=np.column_stack((h[good],v[good])); y=relative[good]-(h[good]-hr[good])*reference_height_m\n'
                                       '    L,_=whitening.factor(good); Aw=whiten(L,A); yw=whiten(L,y)\n'
                                       '    scale=np.linalg.norm(Aw,axis=0)\n'
                                       '    if np.any(scale<=np.finfo(float).tiny): return failure(3,na,nc,nf)\n'
                                       '    U,s,Vt=np.linalg.svd(Aw/scale,full_matrices=False)\n'
                                       '    if s[-1]<=0 or s[0]/s[-1]>config.max_condition: return failure(3,na,nc,nf)\n'
                                       '    P=(Vt.T/s)@U.T/scale[:,None]; par=P@yw; cov=P@P.T\n'
                                       '    rms=float(np.sqrt(np.mean((y-A@par)**2)))\n'
                                       '    if abs(par[0]+reference_height_m)>config.max_abs_node_height_m or rms>max_fit_rms_rad:\n'
                                       '        return failure(4,na,nc,nf)\n'
                                       '    corrected=relative-(h*(par[0]+reference_height_m)-hr*reference_height_m)\n'
                                       '    return DensificationFit(relative,corrected,par,cov,0,na,nc,nf,rms)\n',
 'pystamps/workflows/geodetic_arcs.py': '"""S01: GAMMA-native control arc observation and estimation product.\n'
                                        '\n'
                                        'Produces a versioned arc table for the subsequent network-adjustment stage.\n'
                                        'The point and arc tables use the original multilook DIFF observation grid.\n'
                                        'No displacement or corrected time series is published by this step.\n'
                                        '"""\n'
                                        'from __future__ import annotations\n'
                                        'from dataclasses import asdict\n'
                                        'import os\n'
                                        'from pathlib import Path\n'
                                        'import shutil\n'
                                        'import tempfile\n'
                                        'import h5py\n'
                                        'import numpy as np\n'
                                        'from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                                        'from pystamps.estimation.stochastic import ifg_covariance, MaskWhitening, ScaledWhitening, '
                                        'point_variance_scales\n'
                                        'from pystamps.phase.geodetic_arc import ArcFitConfig, ArcVelocityGrid, fit_geodetic_arc, '
                                        'MISSING_INTEGER, STATUS\n'
                                        'from pystamps.network.control import build_control_network\n'
                                        'from pystamps.runtime.resources import ResourceBudget\n'
                                        'from pystamps.runtime.parallel import plan_parallel, ParallelTasks\n'
                                        '\n'
                                        '\n'
                                        'def estimate_gamma_geodetic_arcs(project, rows, cols, xy_m, quality, output, *,\n'
                                        '         config: ArcFitConfig, cell_m, reference_point_id, max_arc_m,\n'
                                        '         topo_sign, los_sign, phase_geometry_confirmed, epoch_sigma_rad, ifg_sigma_rad,\n'
                                        '         xy_crs, geometry_epoch=0, range_looks=None, azimuth_looks=None,\n'
                                        '         neighbors=6, per_cell=4, min_quality=0., budget=None, scratch_dir=None,\n'
                                        '         epoch_valid=None, amplitude_break_count=None, quality_source="external", '
                                        'point_variance_scale=None, parallel_backend="serial"):\n'
                                        '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                        '    rows=np.asarray(rows); cols=np.asarray(cols); xy=np.asarray(xy_m,dtype=float); '
                                        'quality=np.asarray(quality,dtype=float)\n'
                                        '    n=len(xy); variance_scales=point_variance_scales(point_variance_scale,n)\n'
                                        "    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in 'iu' or cols.dtype.kind not "
                                        "in 'iu':\n"
                                        "        raise ValueError('aligned integer multilook radar coordinates required')\n"
                                        "    if not isinstance(xy_crs,str) or not xy_crs.strip(): raise ValueError('explicit projected "
                                        "metric coordinate system required')\n"
                                        "    if not np.isfinite(max_arc_m) or max_arc_m<=0: raise ValueError('finite positive physical arc "
                                        "length limit required')\n"
                                        '    if type(reference_point_id) is not int or not 0<=reference_point_id<n: raise '
                                        "ValueError('explicit original point reference index required')\n"
                                        "    if phase_geometry_confirmed is not True: raise ValueError('phase geometry confirmation is "
                                        "required')\n"
                                        '    output=Path(output).expanduser().resolve()\n'
                                        '    if output.exists(): raise FileExistsError(output)\n'
                                        '    if not output.parent.is_dir(): raise FileNotFoundError(output.parent)\n'
                                        '    scratch=Path(scratch_dir).expanduser().resolve() if scratch_dir else None\n'
                                        '    if scratch is not None and not scratch.is_dir(): raise FileNotFoundError(scratch)\n'
                                        '    dates=project.network.acquisitions.dates; pairs=project.network.pairs; t=len(pairs)\n'
                                        '    if epoch_valid is not None:\n'
                                        '        epoch_valid=np.asarray(epoch_valid)\n'
                                        "        if epoch_valid.shape!=(n,len(dates)) or epoch_valid.dtype.kind!='b': raise "
                                        "ValueError('amplitude validity must align to point/epoch axes')\n"
                                        '    if amplitude_break_count is not None and np.shape(amplitude_break_count)!=(n,): raise '
                                        "ValueError('amplitude break counts must align to points')\n"
                                        "    if t<config.min_observations: raise ValueError('project has fewer IFGs than required "
                                        "observations per arc')\n"
                                        '    # Build sparse graph once; S02 owns rejection/reconnection and final datum.\n'
                                        '    '
                                        'net=build_control_network(xy,quality,cell_m=cell_m,per_cell=per_cell,min_quality=min_quality,\n'
                                        '          neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)\n'
                                        '    ids=net.point_ids; nr=len(ids); m=len(net.edges); vs=variance_scales[ids]\n'
                                        "    if not np.any(ids==reference_point_id): raise ValueError('reference point not selected; "
                                        "adjust quality/cell selection')\n"
                                        "    if m==0: raise ValueError('no arcs within declared radius')\n"
                                        '    if len(np.unique(np.column_stack((rows[ids],cols[ids])),axis=0))!=nr:\n'
                                        "        raise ValueError('duplicate control radar positions')\n"
                                        '    '
                                        'geometry=GammaArcGeometry.from_project(project,rows[ids],cols[ids],geometry_epoch=geometry_epoch,\n'
                                        '        '
                                        'range_looks=range_looks,azimuth_looks=azimuth_looks,topo_sign=topo_sign,los_sign=los_sign,\n'
                                        '        phase_geometry_confirmed=phase_geometry_confirmed)\n'
                                        '    nh,nv=config.grid_sizes()\n'
                                        '    # Reserve geometry, covariance, mask cache and estimated grid/GLS scratch.\n'
                                        '    reserve=192*n+256*nr+96*m+80*t*t+256*t+(epoch_valid.nbytes if epoch_valid is not None else '
                                        '0)\n'
                                        '    fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                        '    cache_bytes=max(8*t*t,min(32*1024**2,budget.work_bytes//8))\n'
                                        '    velocity_grid_bytes=ArcVelocityGrid.estimate_bytes(t,config)\n'
                                        '    '
                                        'plan=plan_parallel(budget,fixed_bytes=reserve+cache_bytes+velocity_grid_bytes,per_worker_bytes=fit_bytes+256*t+8*t*t,\n'
                                        '        min_shared_bytes=max(128*nr,128*t),max_tasks=min(m,512),backend=parallel_backend)\n'
                                        '    free=plan.remaining_bytes\n'
                                        '    Q,se,si=ifg_covariance(len(dates),pairs,epoch_sigma_rad,ifg_sigma_rad)\n'
                                        '    whitening=MaskWhitening(2*Q,max_bytes=cache_bytes)\n'
                                        '    '
                                        'velocity_grid=ArcVelocityGrid(geometry.velocity_rad_per_mm_yr,config,work_bytes=velocity_grid_bytes)\n'
                                        '    # Bound I/O row blocks and HDF5 chunks. Dense histories stay on disk.\n'
                                        '    block=min(m,512,max(1,free//max(1,128*t)))\n'
                                        '    order=np.lexsort((cols[ids],rows[ids])); rr=rows[ids][order]; cc=cols[ids][order]\n'
                                        "    fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); "
                                        'os.close(fd); tmpout=Path(name)\n'
                                        '    try:\n'
                                        "        with tempfile.TemporaryDirectory(prefix='pystamps-geodetic-',dir=scratch) as td:\n"
                                        "            if shutil.disk_usage(td).free < 16*nr*t+1024**2: raise OSError('insufficient geodetic "
                                        "scratch space')\n"
                                        "            node=np.memmap(Path(td)/'node_phase.f32',mode='w+',dtype=np.float32,shape=(nr,t))\n"
                                        "            hc=np.memmap(Path(td)/'height_coeff.f64',mode='w+',dtype=np.float64,shape=(nr,t))\n"
                                        '            try:\n'
                                        '                for j in range(t):\n'
                                        '                    reader=project.interferogram(j)\n'
                                        "                    if reader.shape!=geometry.grid.ifg_shape or np.dtype(reader.dtype).kind!='c': "
                                        "raise ValueError('unexpected GAMMA DIFF geometry or dtype')\n"
                                        '                    z=reader.sample(rr,cc); amp=np.abs(z)\n'
                                        '                    ok=np.isfinite(z)&np.isfinite(amp)&(amp>0)\n'
                                        '                    if epoch_valid is not None:\n'
                                        '                        i0,i1=pairs[j]; ordered_ids=ids[order]\n'
                                        '                        ok &= epoch_valid[ordered_ids,i0]&epoch_valid[ordered_ids,i1]\n'
                                        '                    p=np.full(nr,np.nan,dtype=np.float32); p[ok]=np.angle(z[ok])\n'
                                        '                    node[order,j]=p; hc[:,j]=geometry.height_column(j)\n'
                                        '                node.flush(); hc.flush()\n'
                                        "                with ParallelTasks(plan) as tasks, h5py.File(tmpout,'w') as f:\n"
                                        '                    f.attrs.update(tasks.metadata())\n'
                                        '                    '
                                        "f.attrs.update(schema='pystamps.geodetic_arcs.v1',status='arc_estimation_only',\n"
                                        "                        phase_orientation='directed GAMMA DIFF; arc=v-u; no free IFG offset',\n"
                                        '                        '
                                        "parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',\n"
                                        "                        los_positive='toward "
                                        "radar',topo_phase_sign=topo_sign,los_phase_sign=los_sign,\n"
                                        '                        '
                                        'wavelength_m=geometry.radar.wavelength,xy_crs=xy_crs,geometry_epoch=geometry_epoch,\n'
                                        '                        '
                                        'range_looks=geometry.grid.range_looks,azimuth_looks=geometry.grid.azimuth_looks,\n'
                                        '                        rslc_shape=geometry.grid.slc_shape,ifg_shape=geometry.grid.ifg_shape,\n'
                                        '                        '
                                        'reference_point_id=reference_point_id,initial_components=net.component_count,\n'
                                        "                        covariance_model='point i: scale_i * Q; Q=D diag(epoch_sigma_rad^2) D.T + "
                                        "diag(ifg_sigma_rad^2); arc marginal=(scale_u+scale_v)*Q; shared endpoints correlated',\n"
                                        "                        covariance_interpretation='conditional on fixed integers and assumed "
                                        "noise; geometry/APS/ambiguity uncertainty not included',\n"
                                        "                        geometry_model='production spherical look geometry; mean endpoint "
                                        "coefficient for differential height; discarded term bounded by max_abs_node_height_m',\n"
                                        "                        search_method='per-arc separable coarse grid, distinct local peaks, "
                                        "iterative integer GLS; not globally certified',\n"
                                        "                        fit_quality='arc_coherence=weighted magnitude; acceptance uses "
                                        "arc_model_score=weighted mean cosine at fixed datum',\n"
                                        "                        status_codes='; '.join(f'{k}: {v}' for k,v in STATUS.items()))\n"
                                        '                    for key,value in asdict(config).items(): f.attrs[key]=value\n'
                                        '                    for key,value in '
                                        "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'point_ids':ids,'xy_m':net.xy_m,\n"
                                        "                        'quality':quality[ids],'radar_rows':rows[ids],'radar_cols':cols[ids],\n"
                                        '                        '
                                        "'rslc_center_rows':geometry.points.azimuth_original,'rslc_center_cols':geometry.points.range_original,\n"
                                        '                        '
                                        "'slant_range_m':geometry.points.slant_range,'incidence_rad':geometry.points.incidence_angle,\n"
                                        '                        '
                                        "'look_angle_rad':geometry.points.look_angle,'edges':net.edges,'component_labels':net.component_labels,\n"
                                        "                        'velocity_coefficient_rad_per_mm_yr':geometry.velocity_rad_per_mm_yr,\n"
                                        '                        '
                                        "'point_ifg_covariance_rad2':Q,'point_variance_scale':vs,'epoch_sigma_rad':se,'ifg_sigma_rad':si}.items(): "
                                        'f.create_dataset(key,data=value)\n'
                                        "                    f.attrs['quality_source']=quality_source\n"
                                        '                    if amplitude_break_count is not None: '
                                        "f.create_dataset('amplitude_break_count',data=np.asarray(amplitude_break_count)[ids])\n"
                                        '                    if epoch_valid is not None: '
                                        "f.create_dataset('amplitude_epoch_valid',data=epoch_valid[ids],chunks=(min(nr,256),len(dates)))\n"
                                        '                    bn=min(nr,256)\n'
                                        '                    '
                                        "hp=f.create_dataset('height_coefficient_rad_per_m',shape=(nr,t),dtype='float64',chunks=(bn,t))\n"
                                        '                    '
                                        "npd=f.create_dataset('node_wrapped_phase_rad',shape=(nr,t),dtype='float32',chunks=(bn,t))\n"
                                        '                    for a in range(0,nr,bn): hp[a:a+bn]=hc[a:a+bn]; npd[a:a+bn]=node[a:a+bn]\n'
                                        '                    def dataset(key,shape,dtype,fill):\n'
                                        '                        return '
                                        'f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(m,block),*shape[1:]),fillvalue=fill)\n'
                                        "                    params=dataset('arc_parameters',(m,2),'float64',np.nan)\n"
                                        "                    pcov=dataset('arc_parameter_covariance',(m,2,2),'float64',np.nan)\n"
                                        "                    ints=dataset('arc_integers',(m,t),'int32',MISSING_INTEGER)\n"
                                        "                    valid=dataset('arc_valid',(m,t),'bool',False)\n"
                                        "                    unwrapped=dataset('arc_unwrapped_rad',(m,t),'float64',np.nan)\n"
                                        "                    residual=dataset('arc_model_residual_rad',(m,t),'float64',np.nan)\n"
                                        "                    status=dataset('arc_status',(m,),'uint8',255)\n"
                                        "                    metrics={k:dataset(k,(m,),'float64',np.nan) for k in "
                                        "('arc_coherence','arc_model_score','arc_objective','arc_objective_gap','arc_geometry_error_bound_rad','arc_condition')}\n"
                                        "                    counts={k:dataset(k,(m,),'int32',0) for k in "
                                        "('arc_tested_hypotheses','arc_candidate_peaks','arc_dof')}\n"
                                        '                    accepted=0\n'
                                        '                    for a in range(0,m,block):\n'
                                        '                        b=min(a+block,m); e=net.edges[a:b]; u,v=e.T\n'
                                        '                        diff=np.asarray(node[v],dtype=float)-np.asarray(node[u],dtype=float)\n'
                                        '                        diff=(diff+np.pi)%(2*np.pi)-np.pi\n'
                                        '                        hu=hc[u]; hv=hc[v]\n'
                                        '                        def fit_one(i):\n'
                                        '                            return '
                                        'fit_geodetic_arc(diff[i],hu[i],hv[i],geometry.velocity_rad_per_mm_yr,ScaledWhitening(whitening,(vs[u[i]]+vs[v[i]])/2),config,work_bytes=fit_bytes,velocity_grid=velocity_grid)\n'
                                        '                        fits=list(tasks.map(fit_one,range(len(e))))\n'
                                        '                        sl=slice(a,b); params[sl]=[x.parameters for x in fits]; '
                                        'pcov[sl]=[x.covariance for x in fits]\n'
                                        '                        ints[sl]=[x.integers for x in fits]; valid[sl]=[x.valid for x in fits]\n'
                                        '                        unwrapped[sl]=[x.unwrapped for x in fits]; residual[sl]=[x.residual for x '
                                        'in fits]\n'
                                        '                        codes=np.array([x.status for x in fits],dtype=np.uint8); '
                                        'status[sl]=codes; accepted+=int(np.sum(codes==0))\n'
                                        '                        for k,attr in '
                                        "[('arc_coherence','coherence'),('arc_model_score','model_score'),('arc_objective','objective'),('arc_objective_gap','objective_gap'),('arc_geometry_error_bound_rad','geometry_error_bound_rad'),('arc_condition','condition')]: "
                                        'metrics[k][sl]=[getattr(x,attr) for x in fits]\n'
                                        '                        for k,attr in '
                                        "[('arc_tested_hypotheses','tested_hypotheses'),('arc_candidate_peaks','candidate_peaks'),('arc_dof','dof')]: "
                                        'counts[k][sl]=[getattr(x,attr) for x in fits]\n'
                                        "                        if a==0 or b==m or (a//block)%20==0: print(f'[GEODETIC] {b}/{m} arcs, "
                                        "{accepted} locally accepted',flush=True)\n"
                                        "                    f.attrs['accepted_arc_count']=accepted\n"
                                        '            finally:\n'
                                        '                del node,hc\n'
                                        '        os.link(tmpout,output)\n'
                                        '    finally: tmpout.unlink(missing_ok=True)\n'
                                        '    return output\n',
 'pystamps/workflows/geodetic_support.py': '"""S04: bounded footprint DS linking and actual GAMMA DIFF compatibility test."""\n'
                                           'from pathlib import Path\n'
                                           'import os\n'
                                           'import tempfile\n'
                                           'import h5py\n'
                                           'import numpy as np\n'
                                           'from pystamps.core import RasterWindow\n'
                                           'from pystamps.io.gamma.geodetic_geometry import MultilookGrid\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.runtime.parallel import plan_parallel, ParallelTasks\n'
                                           'from pystamps.io.gamma.source_identity import gamma_metadata_signature\n'
                                           'from pystamps.estimation.stochastic import point_variance_scales\n'
                                           'from pystamps.scatterers.multilook_support import '
                                           'link_footprint,directed_linked_ifgs,support_agreement\n'
                                           '\n'
                                           '\n'
                                           'def prepare_ds_support(project,rows,cols,xy_m,output,*,xy_crs,range_looks,azimuth_looks,\n'
                                           '        '
                                           'reference_epoch,phase_aligned,phase_sign,max_ks,max_mismatch_rad,min_match_fraction=0.75,\n'
                                           "        min_samples=8,min_support_fraction=0.5,min_model_score=0.7,estimator='emi',\n"
                                           '        '
                                           'emi_regularization=0.1,backend=\'auto\',tile_size=32,amplitude_scale=None,budget=None,point_variance_scale=None,parallel_backend="auto"):\n'
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    rows=np.asarray(rows); cols=np.asarray(cols); xy=np.asarray(xy_m,dtype=float)\n'
                                           '    n=len(rows); variance_scales=point_variance_scales(point_variance_scale,n); '
                                           'dates=project.network.acquisitions.dates; pairs=project.network.pairs; t=len(dates); '
                                           'm=len(pairs)\n'
                                           '    if phase_aligned is not True or phase_sign not in (-1,1) or not isinstance(xy_crs,str) or '
                                           'not xy_crs.strip():\n'
                                           "        raise ValueError('explicit corrected RSLC, phase orientation and metric CRS "
                                           "required')\n"
                                           '    if rows.shape!=(n,) or cols.shape!=(n,) or xy.shape!=(n,2) or not n or not '
                                           'np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=n:\n'
                                           "        raise ValueError('unique finite target coordinates required')\n"
                                           '    if not 0<=reference_epoch<t or not 0<min_match_fraction<=1 or not 0<max_mismatch_rad<np.pi '
                                           'or not -1<=min_model_score<=1 or tile_size<1:\n'
                                           "        raise ValueError('invalid support reference or thresholds')\n"
                                           "    if estimator not in ('emi','evd') or backend not in ('auto','python','native') or not "
                                           '0<=emi_regularization<1 or not 0<=max_ks<=1 or not 0<min_support_fraction<=1 or min_samples<2 '
                                           'or min_samples>range_looks*azimuth_looks:\n'
                                           "        raise ValueError('invalid footprint estimator or SHP settings')\n"
                                           '    source_signature=gamma_metadata_signature(project)\n'
                                           '    readers=[project.rslc(i) for i in range(t)]; diffs=[project.interferogram(i) for i in '
                                           'range(m)]\n'
                                           '    grid=MultilookGrid(readers[0].shape,diffs[0].shape,range_looks,azimuth_looks)\n'
                                           "    if any(r.shape!=grid.slc_shape or np.dtype(r.dtype).kind!='c' for r in readers) or "
                                           "any(r.shape!=grid.ifg_shape or np.dtype(r.dtype).kind!='c' for r in diffs):\n"
                                           "        raise ValueError('incompatible source raster dimensions or dtype')\n"
                                           '    grid.centers(rows,cols)\n'
                                           "    if len(np.unique(np.column_stack((rows,cols)),axis=0))!=n: raise ValueError('duplicate "
                                           "multilook targets')\n"
                                           '    scales=np.ones(t) if amplitude_scale is None else np.asarray(amplitude_scale,dtype=float)\n'
                                           '    if scales.shape!=(t,) or not np.isfinite(scales).all() or np.any(scales<=0): raise '
                                           "ValueError('invalid acquisition amplitude scales')\n"
                                           '    # Include source tile, per-cell work arrays and both output histories.\n'
                                           '    footprint=range_looks*azimuth_looks\n'
                                           '    kernel_bytes=768*t*t+256*footprint*t+1024**2\n'
                                           '    per_cell=32*footprint*t+128*(m+t)+256\n'
                                           '    # Reserve enough tile cells to expose outer parallelism where memory permits.\n'
                                           '    min_tile_cells=min(tile_size,4)**2\n'
                                           '    min_shared=per_cell*min_tile_cells if '
                                           'budget.work_bytes-192*n-kernel_bytes>=per_cell*min_tile_cells else per_cell\n'
                                           '    plan=plan_parallel(budget,fixed_bytes=192*n,per_worker_bytes=kernel_bytes,\n'
                                           '        min_shared_bytes=min_shared,max_tasks=min(n,tile_size**2),backend=parallel_backend)\n'
                                           '    remaining=plan.remaining_bytes\n'
                                           '    tile=min(tile_size,int(np.sqrt(max(0,remaining)//per_cell)))\n'
                                           "    if tile<1: raise MemoryError('footprint DS working budget too small')\n"
                                           '    sub=ResourceBudget(1,kernel_bytes)\n'
                                           '    keys=np.column_stack((rows//tile,cols//tile)); '
                                           'order=np.lexsort((np.arange(n),keys[:,1],keys[:,0])); keys=keys[order]\n'
                                           '    starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,n]\n'
                                           '    out=Path(output).resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                           "    fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); os.close(fd); "
                                           'tmp=Path(name)\n'
                                           '    try:\n'
                                           "        with ParallelTasks(plan) as tasks, h5py.File(tmp,'w') as f:\n"
                                           '            f.attrs.update(tasks.metadata())\n'
                                           '            '
                                           "f.attrs.update(schema='pystamps.geodetic_support.v1',status='linked_phase_and_diff_screening_only',\n"
                                           '                '
                                           'xy_crs=xy_crs,reference_epoch=reference_epoch,phase_sign=phase_sign,phase_aligned=True,source_metadata_signature=source_signature,\n'
                                           '                '
                                           'rslc_shape=grid.slc_shape,ifg_shape=grid.ifg_shape,range_looks=range_looks,azimuth_looks=azimuth_looks,\n'
                                           '                '
                                           'estimator=estimator,emi_regularization=emi_regularization,shp_max_ks=max_ks,min_samples=min_samples,\n'
                                           '                '
                                           'min_support_fraction=min_support_fraction,min_model_score=min_model_score,max_mismatch_rad=max_mismatch_rad,\n'
                                           "                min_match_fraction=min_match_fraction,source_phase_orientation='sign * "
                                           "angle(S_slave conj(S_master))',\n"
                                           "                support_definition='complete multilook RSLC cell; central pixel is SHP "
                                           "amplitude reference only; no interpolation',\n"
                                           "                status_codes='0: accepted; 1: insufficient SHP; 2: degenerate linking; 3: low "
                                           "link model score; 4: DIFF mismatch or insufficient matched observations')\n"
                                           '            for k,v in '
                                           "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'radar_rows':rows,'radar_cols':cols,'xy_m':xy,'amplitude_scale':scales,'point_variance_scale':variance_scales}.items(): "
                                           'f.create_dataset(k,data=v)\n'
                                           '            def ds(k,shape,dtype,fill): return '
                                           'f.create_dataset(k,shape=shape,dtype=dtype,chunks=(min(n,128),*shape[1:]),fillvalue=fill)\n'
                                           "            ph=ds('linked_phasor',(n,t),'c8',np.complex64(np.nan+1j*np.nan)); "
                                           "raw=ds('diff_wrapped_rad',(n,m),'f8',np.nan)\n"
                                           "            linked=ds('linked_ifg_rad',(n,m),'f8',np.nan); "
                                           "matched=ds('matched_ifg',(n,m),'bool',False)\n"
                                           "            mismatch=ds('diff_link_mismatch_rad',(n,m),'f8',np.nan)\n"
                                           "            sc=ds('shp_count',(n,),'i4',0); model=ds('phase_model_score',(n,),'f8',np.nan)\n"
                                           "            frac=ds('dominant_fraction',(n,),'f8',np.nan); "
                                           "st=ds('support_status',(n,),'u1',255)\n"
                                           "            counts=ds('matched_ifg_count',(n,),'i4',0)\n"
                                           '            accepted=0\n'
                                           '            for a,b in zip(starts[:-1],starts[1:]):\n'
                                           '                ids=np.sort(order[a:b]); ty,tx=keys[a]; r0=int(ty)*tile; c0=int(tx)*tile\n'
                                           '                r1=min(grid.ifg_shape[0],r0+tile); c1=min(grid.ifg_shape[1],c0+tile)\n'
                                           '                '
                                           'win=RasterWindow(c0*range_looks,r0*azimuth_looks,(c1-c0)*range_looks,(r1-r0)*azimuth_looks)\n'
                                           '                stack=np.empty((win.height,win.width,t),dtype=np.complex64)\n'
                                           '                for j,reader in enumerate(readers): stack[:,:,j]=reader.read(win)/scales[j]\n'
                                           '                y=np.full((len(ids),m),np.nan); '
                                           'z=np.full((len(ids),t),np.nan+1j*np.nan,dtype=np.complex64)\n'
                                           "                cs=np.zeros(len(ids),'i4'); ms=np.full(len(ids),np.nan); fs=ms.copy(); "
                                           "codes=np.full(len(ids),255,'u1')\n"
                                           '                for j,reader in enumerate(diffs):\n'
                                           '                    sample=reader.sample(rows[ids],cols[ids]); '
                                           'good=np.isfinite(sample)&(np.abs(sample)>0)\n'
                                           '                    y[good,j]=np.angle(sample[good])\n'
                                           '                def link_one(i):\n'
                                           '                    rr=(int(rows[i])-r0)*azimuth_looks; cc=(int(cols[i])-c0)*range_looks\n'
                                           '                    return '
                                           'link_footprint(stack[rr:rr+azimuth_looks,cc:cc+range_looks],reference=reference_epoch,\n'
                                           '                        '
                                           'max_ks=max_ks,min_samples=min_samples,min_support_fraction=min_support_fraction,estimator=estimator,\n'
                                           '                        regularization=emi_regularization,backend=backend,budget=sub)\n'
                                           '                for k,result in enumerate(tasks.map(link_one,ids)):\n'
                                           '                    z[k]=result.phasor; cs[k]=result.shp_count; ms[k]=result.model_score; '
                                           'fs[k]=result.dominant_fraction; codes[k]=result.status\n'
                                           '                li=directed_linked_ifgs(z,pairs,sign=phase_sign); '
                                           'good,delta=support_agreement(y,li,max_mismatch_rad=max_mismatch_rad)\n'
                                           '                num=good.sum(axis=1); '
                                           'codes[(codes==0)&(~np.isfinite(ms)|(ms<min_model_score))]=3\n'
                                           '                codes[(codes==0)&(num/m<min_match_fraction)]=4; good[codes!=0]=False\n'
                                           '                ph[ids]=z; raw[ids]=y; linked[ids]=li; matched[ids]=good; mismatch[ids]=delta\n'
                                           '                sc[ids]=cs; model[ids]=ms; frac[ids]=fs; st[ids]=codes; counts[ids]=num\n'
                                           '                accepted+=int(np.sum(codes==0))\n'
                                           "                if a==0 or b==n: print(f'[DS_SUPPORT] {b}/{n} cells, {accepted} "
                                           "accepted',flush=True)\n"
                                           "            f.attrs['accepted_count']=accepted\n"
                                           "        if gamma_metadata_signature(project)!=source_signature: raise RuntimeError('GAMMA "
                                           "source metadata changed during support linking')\n"
                                           '        os.link(tmp,out)\n'
                                           '    finally: tmp.unlink(missing_ok=True)\n'
                                           '    return out\n',
 'pystamps/workflows/geodetic_densify.py': '"""S04: common-datum PS/DS-assisted densification, physical refit and APS."""\n'
                                           'from dataclasses import fields,replace\n'
                                           'import os\n'
                                           'from pathlib import Path\n'
                                           'import shutil\n'
                                           'import tempfile\n'
                                           'import h5py\n'
                                           'import numpy as np\n'
                                           'from scipy.spatial import cKDTree\n'
                                           'from pystamps.phase.geodetic_densify import fit_target,wrap\n'
                                           'from pystamps.phase.geodetic_arc import ArcVelocityGrid\n'
                                           'from pystamps.estimation.stochastic import MaskWhitening, ScaledWhitening, '
                                           'point_variance_scales\n'
                                           'from pystamps.estimation.correlated_network import TemporalProjector\n'
                                           'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, deformation_design, '
                                           'temporal_atmosphere_residual,differential_prediction,SpatialAPSProjector\n'
                                           'from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.runtime.parallel import plan_parallel, ParallelTasks\n'
                                           'from pystamps.io.gamma.source_identity import gamma_metadata_signature\n'
                                           'from pystamps.estimation.aps_temporal_cache import APSResidualProjector\n'
                                           'from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest\n'
                                           '\n'
                                           '\n'
                                           'def '
                                           'predict_new_targets(anchor_xy,residual,eligible,target_xy,observed,ref_xy,cfg,*,workers=1,block=512):\n'
                                           '    """Predict target-reference APS using S03\'s same conditional model, only PS anchors."""\n'
                                           '    return '
                                           'SpatialAPSProjector(anchor_xy,eligible,target_xy,ref_xy,cfg,workers=workers,block=block).predict(residual,observed)\n'
                                           '\n'
                                           '\n'
                                           'def checked_temporal_solution(projector, y, *, min_redundancy, max_rms_rad):\n'
                                           '    phase,residual,dof=projector.solve(y)\n'
                                           '    good=np.isfinite(residual)\n'
                                           '    rms=float(np.sqrt(np.mean(residual[good]**2))) if good.any() else np.nan\n'
                                           '    accepted=dof>=min_redundancy and np.isfinite(rms) and rms<=max_rms_rad\n'
                                           '    return phase,residual,dof,rms,accepted\n'
                                           '\n'
                                           '\n'
                                           'def densify_geodetic(project,network_path,aps_path,support_path,output,*,config,\n'
                                           '                      '
                                           'max_anchor_distance_m,neighbors=6,min_anchors=2,min_consensus_fraction=0.75,\n'
                                           '                      '
                                           "min_temporal_redundancy=1,max_temporal_rms_rad=.6,max_fit_rms_rad=2.,anchor_policy='unflagged',\n"
                                           '                      '
                                           'budget=None,scratch_dir=None,temporal_qc="diagnose",temporal_alpha=.01,temporal_max_cycles=2,temporal_min_gap=9.,temporal_max_errors=1,temporal_max_hypotheses=1000000,temporal_integer_kernel="auto",\n'
                                           '                      '
                                           "ds_observation='raw_diff',linked_epoch_sigma_rad=None,max_linked_geometry_error_rad=.3,parallel_backend='serial'):\n"
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    if not np.isfinite(max_anchor_distance_m) or max_anchor_distance_m<=0 or not '
                                           '2<=min_anchors<=neighbors<=64 or not 0<min_consensus_fraction<=1 or min_temporal_redundancy<1 '
                                           'or not np.isfinite(max_temporal_rms_rad) or max_temporal_rms_rad<=0 or not '
                                           'np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0 or anchor_policy not in '
                                           "('unflagged','all_estimable'):\n"
                                           "        raise ValueError('invalid densification controls')\n"
                                           '    if type(temporal_max_errors) is not int or temporal_max_errors not in (1,2) or '
                                           'type(temporal_max_hypotheses) is not int or temporal_max_hypotheses<1: raise '
                                           'ValueError("invalid temporal hypothesis bounds")\n'
                                           "    if temporal_integer_kernel not in ('auto','python','native') or temporal_qc not in "
                                           "('off','diagnose','reject') or not 0<temporal_alpha<1 or type(temporal_max_cycles) is not int "
                                           'or not 1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or temporal_min_gap<0: '
                                           "raise ValueError('invalid temporal hypothesis settings')\n"
                                           "    if ds_observation not in ('raw_diff','linked') or not "
                                           'np.isfinite(max_linked_geometry_error_rad) or max_linked_geometry_error_rad<=0:\n'
                                           "        raise ValueError('invalid DS observation or geometry tolerance')\n"
                                           "    if ds_observation=='linked' and (linked_epoch_sigma_rad is None or not "
                                           'np.isfinite(linked_epoch_sigma_rad) or linked_epoch_sigma_rad<=0):\n'
                                           "        raise ValueError('linked observation requires calibrated positive "
                                           "linked_epoch_sigma_rad')\n"
                                           "    if ds_observation=='raw_diff' and linked_epoch_sigma_rad is not None:\n"
                                           "        raise ValueError('linked_epoch_sigma_rad is only valid for linked observation')\n"
                                           '    out=Path(output).resolve(); src=Path(network_path).resolve(); ap=Path(aps_path).resolve(); '
                                           'sp=Path(support_path).resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                           '    dates=project.network.acquisitions.dates; pairs=project.network.pairs; ne=len(dates); '
                                           't=len(pairs)\n'
                                           "    with h5py.File(src,'r') as c,h5py.File(ap,'r') as a,h5py.File(sp,'r') as d:\n"
                                           "        if c.attrs.get('schema')!='pystamps.geodetic_network.v1' or "
                                           "a.attrs.get('schema')!='pystamps.geodetic_aps.v1' or "
                                           "d.attrs.get('schema')!='pystamps.geodetic_support.v1': raise ValueError('S02, S03 and S04 "
                                           "support schemas required')\n"
                                           "        if Path(a.attrs['source_network']).resolve()!=src: raise ValueError('APS must derive "
                                           "from supplied network')\n"
                                           '        for f in (c,a,d):\n'
                                           "            if not np.array_equal(f['dates'][:].astype('datetime64[D]'),dates): raise "
                                           "ValueError('acquisition axis mismatch')\n"
                                           '        for f in (c,d):\n'
                                           "            if not np.array_equal(f['ifg_pairs'][:],pairs): raise ValueError('directed IFG "
                                           "axis mismatch')\n"
                                           "        for key in ('reference_epoch','xy_crs'):\n"
                                           '            if c.attrs[key]!=a.attrs[key] or c.attrs[key]!=d.attrs[key]: raise '
                                           "ValueError(f'{key} mismatch')\n"
                                           '        for key in '
                                           "('reference_point_id','reference_height_m','wavelength_m','los_phase_sign'):\n"
                                           "            if c.attrs[key]!=a.attrs[key]: raise ValueError(f'network/APS {key} mismatch')\n"
                                           "        for key in ('range_looks','azimuth_looks','rslc_shape','ifg_shape'):\n"
                                           "            if not np.array_equal(c.attrs[key],d.attrs[key]): raise ValueError(f'{key} "
                                           "mismatch')\n"
                                           '        source_signature=gamma_metadata_signature(project)\n'
                                           "        if not bool(d.attrs.get('phase_aligned',False)) or "
                                           "d.attrs.get('source_metadata_signature')!=source_signature: raise ValueError('aligned support "
                                           "from the unchanged GAMMA source required')\n"
                                           "        nr=c['point_ids'].shape[0]; n=d['radar_rows'].shape[0]; "
                                           "ref_epoch=int(c.attrs['reference_epoch']); rh=float(c.attrs['reference_height_m'])\n"
                                           '        if nr<min_anchors+1 or n<1 or not 0<=ref_epoch<ne or not np.isfinite(rh) or '
                                           "abs(rh)>config.max_abs_node_height_m: raise ValueError('invalid point or reference axis/height "
                                           "bound')\n"
                                           '        reserve=512*n+1024*nr+256*t*t+256*t*ne+128*ne*ne\n'
                                           '        nh,nv=config.grid_sizes(); fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                           '        velocity_grid_bytes=ArcVelocityGrid.estimate_bytes(t,config)\n'
                                           '        '
                                           'plan=plan_parallel(budget,fixed_bytes=reserve+32*1024**2+velocity_grid_bytes,per_worker_bytes=fit_bytes+256*neighbors*t+8*t*t,\n'
                                           '            '
                                           'min_shared_bytes=max(1024**2,256*(t+ne)),max_tasks=min(n,256),backend=parallel_backend)\n'
                                           '        free=plan.remaining_bytes\n'
                                           "        rows=d['radar_rows'][:]; cols=d['radar_cols'][:]; xy=d['xy_m'][:]\n"
                                           "        pr=c['radar_rows'][:]; pc=c['radar_cols'][:]; pxy=c['xy_m'][:]; ids=c['point_ids'][:]; "
                                           "flag=c['node_model_flag'][:]; ppar=c['node_parameters'][:]\n"
                                           '        if xy.shape!=(n,2) or pxy.shape!=(nr,2) or not np.isfinite(xy).all() or not '
                                           "np.isfinite(pxy).all(): raise ValueError('invalid coordinates')\n"
                                           '        for key in '
                                           "('point_ids','radar_rows','radar_cols','xy_m','node_model_flag','node_parameters','node_parameter_covariance'):\n"
                                           '            if not np.array_equal(c[key][:],a[key][:],equal_nan=True): raise '
                                           "ValueError(f'network/APS {key} differs')\n"
                                           "        for key in ('diff_wrapped_rad','linked_ifg_rad','matched_ifg'):\n"
                                           "            if d[key].shape!=(n,t): raise ValueError('support IFG dimension differs')\n"
                                           "        if c['relative_ifg_phase_rad'].shape!=(nr,t) or "
                                           "c['height_coefficient_rad_per_m'].shape!=(nr,t) or c['acquisition_phase_rad'].shape!=(nr,ne): "
                                           "raise ValueError('control phase axis mismatch')\n"
                                           "        ref=np.flatnonzero(ids==c.attrs['reference_point_id']);\n"
                                           "        if len(ref)!=1: raise ValueError('missing spatial reference')\n"
                                           '        ref=int(ref[0]); cvs=point_variance_scales(c["point_variance_scale"][:] if '
                                           '"point_variance_scale" in c else None,nr); '
                                           'dvs=point_variance_scales(d["point_variance_scale"][:] if "point_variance_scale" in d else '
                                           "None,n); width=int(c.attrs['ifg_shape'][1]); height=int(c.attrs['ifg_shape'][0])\n"
                                           '        for rr,cc in ((rows,cols),(pr,pc)):\n'
                                           "            if rr.dtype.kind not in 'iu' or cc.dtype.kind not in 'iu' or np.any(rr<0) or "
                                           "np.any(cc<0) or np.any(rr>=height) or np.any(cc>=width): raise ValueError('invalid multilook "
                                           "coordinates')\n"
                                           "        if len(np.unique(rows.astype('i8')*width+cols))!=n or "
                                           "len(np.unique(pr.astype('i8')*width+pc))!=nr: raise ValueError('duplicate within source')\n"
                                           "        duplicate=np.isin(rows.astype('i8')*width+cols,pr.astype('i8')*width+pc)\n"
                                           '        # Construct baseline geometry once; recalculate target pixel coefficients in blocks.\n'
                                           '        '
                                           "geometry=GammaArcGeometry.from_project(project,rows[:1],cols[:1],geometry_epoch=int(c.attrs['geometry_epoch']),\n"
                                           '            '
                                           "range_looks=int(c.attrs['range_looks']),azimuth_looks=int(c.attrs['azimuth_looks']),\n"
                                           '            '
                                           "topo_sign=int(c.attrs['topo_phase_sign']),los_sign=int(c.attrs['los_phase_sign']),phase_geometry_confirmed=True)\n"
                                           "        if not np.isclose(geometry.radar.wavelength,c.attrs['wavelength_m'],rtol=1e-10,atol=0) "
                                           'or not '
                                           "np.allclose(geometry.velocity_rad_per_mm_yr,c['velocity_coefficient_rad_per_mm_yr'][:],rtol=1e-10,atol=1e-12): "
                                           "raise ValueError('physical geometry/velocity coefficients differ')\n"
                                           "        Q=2*c['point_ifg_covariance_rad2'][:]; vcoef=geometry.velocity_rad_per_mm_yr; "
                                           "href=c['height_coefficient_rad_per_m'][ref];\n"
                                           '        velocity_grid=ArcVelocityGrid(vcoef,config,work_bytes=velocity_grid_bytes)\n'
                                           '        linked_model=None\n'
                                           "        if ds_observation=='linked':\n"
                                           '            from pystamps.estimation.linked_observation import LinkedObservationModel\n'
                                           '            linked_model=LinkedObservationModel(pairs,ne,linked_epoch_sigma_rad,cvs[ref]*Q/2)\n'
                                           '            Q=linked_model.covariance\n'
                                           '        white=MaskWhitening(Q,max_bytes=max(8*t*t+256,32*1024**2)); '
                                           'temporal=TemporalProjector(pairs,Q,n_epochs=ne,reference=ref_epoch)\n'
                                           '        '
                                           'tester=TemporalHypothesisTest(pairs,Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//8,32*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses,integer_kernel=temporal_integer_kernel) '
                                           "if temporal_qc!='off' else None\n"
                                           "        eligible=(flag==0) if anchor_policy=='unflagged' else np.isin(flag,[0,1])\n"
                                           '        eligible &= '
                                           'np.isfinite(ppar).all(axis=1)&(np.abs(ppar[:,0]+rh)<=config.max_abs_node_height_m); '
                                           'eligible[ref]=False\n'
                                           '        anchor_ids=np.flatnonzero(eligible)\n'
                                           "        if len(anchor_ids)<min_anchors: raise ValueError('too few eligible nonreference PS "
                                           "anchors')\n"
                                           '        tree=cKDTree(pxy[anchor_ids]); k=min(neighbors,len(anchor_ids)); '
                                           'block=max(1,min(256,(free*3//4)//max(1,256*(t+ne)+128*k)))\n'
                                           "        apscfg=APSConfig(**{f.name:a.attrs.get(f.name,'separate' if f.name=='kriging_solver' "
                                           'else f.default) for f in fields(APSConfig)})\n'
                                           '        A,names=deformation_design(dates,ref_epoch,apscfg.deformation_model)\n'
                                           "        if not np.array_equal(a['model_names'][:],np.asarray(names,dtype='S40')) or not "
                                           "np.allclose(a['model_design'][:],A): raise ValueError('APS model design differs')\n"
                                           "        apseligible=a['aps_anchor_eligible'][:].astype(bool); apseligible[ref]=False\n"
                                           '        # Validate source raw anchor phase modulo 2pi against S02. Sample once per IFG.\n'
                                           '        reference_raw=np.full(t,np.nan)\n'
                                           '        order=np.lexsort((pc,pr));\n'
                                           '        for j in range(t):\n'
                                           '            z=project.interferogram(j).sample(pr[order],pc[order]); '
                                           'zz=np.empty(nr,dtype=np.complex64); zz[order]=z\n'
                                           '            if np.isfinite(zz[ref]) and abs(zz[ref])>0: reference_raw[j]=np.angle(zz[ref])\n'
                                           "            y=c['relative_ifg_phase_rad'][:,j]; good=np.isfinite(y)\n"
                                           '            if good.any():\n'
                                           '                if not np.isfinite(reference_raw[j]) or '
                                           'np.any(~np.isfinite(zz[good])|(np.abs(zz[good])==0)) or '
                                           'np.max(np.abs(wrap(y[good]-np.angle(zz[good])+reference_raw[j])))>1e-5:\n'
                                           "                    raise ValueError(f'S02 anchor phase inconsistent with GAMMA DIFF {j}')\n"
                                           "        with tempfile.TemporaryDirectory(prefix='pystamps-densify-',dir=scratch_dir) as td:\n"
                                           "            if shutil.disk_usage(td).free<8*nr*(2*t+ne)+1024**2: raise OSError('insufficient "
                                           "densification scratch')\n"
                                           "            rel=np.memmap(Path(td)/'relative',mode='w+',dtype='f8',shape=(nr,t)); "
                                           "hc=np.memmap(Path(td)/'height',mode='w+',dtype='f8',shape=(nr,t)); "
                                           "res=np.memmap(Path(td)/'aps_residual',mode='w+',dtype='f8',shape=(ne,nr)); res[:]=np.nan\n"
                                           '            '
                                           'projector=APSResidualProjector(dates,ref_epoch,A,apscfg,cache_bytes=min(32*1024**2,free//8))\n'
                                           '            for b0 in range(0,nr,block):\n'
                                           "                b1=min(nr,b0+block); rel[b0:b1]=c['relative_ifg_phase_rad'][b0:b1]; "
                                           "hc[b0:b1]=c['height_coefficient_rad_per_m'][b0:b1]\n"
                                           "                y=c['acquisition_phase_rad'][b0:b1]\n"
                                           "                reconstructed=a['aps_corrected_phase_rad'][b0:b1]+a['aps_rad'][b0:b1]\n"
                                           '                present=np.isfinite(reconstructed)\n'
                                           '                if np.any(~np.isfinite(y[present])) or not '
                                           "np.allclose(y[present],reconstructed[present],rtol=1e-10,atol=1e-8): raise ValueError('APS "
                                           "corrected phase does not correspond to current S02 input')\n"
                                           '                for i in range(b0,b1):\n'
                                           '                    if apseligible[i]: res[:,i]=projector.apply(y[i-b0])\n'
                                           '            rel.flush(); hc.flush(); res.flush()\n'
                                           "            fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                           'os.close(fd); tmp=Path(name)\n'
                                           '            try:\n'
                                           "                with ParallelTasks(plan) as tasks, h5py.File(tmp,'w') as f:\n"
                                           '                    f.attrs.update(tasks.metadata())\n'
                                           '                    for key in '
                                           "('reference_point_id','reference_epoch','reference_height_m','wavelength_m','los_phase_sign','xy_crs','range_looks','azimuth_looks','ifg_shape','rslc_shape'): "
                                           'f.attrs[key]=c.attrs[key]\n'
                                           '                    '
                                           "f.attrs.update(schema='pystamps.geodetic_psds.v1',status='research_height_and_aps_corrected',source_network=str(src),source_aps=str(ap),source_support=str(sp),source_metadata_signature=source_signature,\n"
                                           "                        phase_method=('DS linked phase for integer proposals and final linked "
                                           "observation GLS; raw DIFF used only for support screening' if linked_model is not None else "
                                           "'DS linked phase for integer proposals; consensus raw GAMMA DIFF lift; exact fixed-integer "
                                           "target GLS'),\n"
                                           "                        covariance_interpretation=('conditional linked target epoch noise plus "
                                           "raw reference IFG covariance; not total corrected displacement uncertainty' if linked_model is "
                                           "not None else 'conditional target parameter covariance from assumed "
                                           "(scale_target+scale_ref)*Q; not total corrected displacement uncertainty'),\n"
                                           "                        los_interpretation='residual height and modeled APS removed; residual "
                                           "orbit and integer/model errors remain; positive toward radar',\n"
                                           "                        status_codes='0: accepted; 1: duplicate control; 2: support rejected; "
                                           '3: insufficient anchors; 4: integer consensus failure; 5: rank/condition failure; 6: physical '
                                           'model failure; 7: temporal redundancy or residual failure; 8: insufficient APS/model support; '
                                           "9: control model unavailable; 10: linked geometry mismatch',\n"
                                           '                        '
                                           'anchor_policy=anchor_policy,max_anchor_distance_m=max_anchor_distance_m,neighbors=neighbors,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,min_temporal_redundancy=min_temporal_redundancy,max_temporal_rms_rad=max_temporal_rms_rad,max_fit_rms_rad=max_fit_rms_rad)\n'
                                           '                    from dataclasses import asdict\n'
                                           '                    for key,value in asdict(config).items(): f.attrs[key]=value\n'
                                           '                    for key,value in '
                                           "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'model_names':np.asarray(names,dtype='S40'),'model_design':A,'radar_rows':np.r_[pr,rows],'radar_cols':np.r_[pc,cols],'xy_m':np.vstack((pxy,xy)),'source_type':np.r_[np.zeros(nr,'u1'),np.ones(n,'u1')],'source_index':np.r_[ids,np.arange(n)],'point_variance_scale':np.r_[cvs,dvs],'control_model_flag':flag,'ds_support_status':d['support_status'][:]}.items(): "
                                           'f.create_dataset(key,data=value)\n'
                                           "                    f.attrs['ds_observation']=ds_observation\n"
                                           "                    f.attrs['max_linked_geometry_error_rad']=max_linked_geometry_error_rad\n"
                                           '                    if linked_model is not None:\n'
                                           "                        f.attrs['linked_epoch_sigma_rad']=linked_epoch_sigma_rad\n"
                                           "                        f.attrs['linked_geometry_model']='orthogonal projection of target "
                                           'baseline coefficient to directed temporal incidence space; reference coefficient unchanged; '
                                           "discarded target term bounded'\n"
                                           "                        f.attrs['linked_covariance_interpretation']='calibrated independent "
                                           'latent target epoch noise, differenced to IFGs, plus independent raw reference IFG noise; '
                                           "selection, overlapping support, atmosphere and integer uncertainty excluded'\n"
                                           "                        f.attrs['linked_temporal_qc_interpretation']='linked phases have "
                                           'built-in temporal closure; QC tests integer lifts and reference/geometry inconsistency, not '
                                           "independent linked-phase quality'\n"
                                           "                        f.attrs['point_variance_scale_interpretation']='raw DIFF variance "
                                           "scale only; DS values unused in linked mode'\n"
                                           "                        f.create_dataset('ds_linked_relative_ifg_covariance_rad2',data=Q)\n"
                                           '                    total=nr+n\n'
                                           '                    '
                                           "f.create_dataset('point_observation_type',data=np.r_[np.zeros(nr,'u1'),np.full(n,1 if "
                                           "linked_model is not None else 0,'u1')])\n"
                                           "                    f.attrs['point_observation_type_codes']='0: raw DIFF; 1: linked target "
                                           "minus raw reference'\n"
                                           "                    def ds(key,shape,dtype='f8',fill=np.nan): return "
                                           'f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(total,128),*tuple(min(x,32) for x in '
                                           'shape[1:])),fillvalue=fill)\n'
                                           "                    geometry_error=ds('linked_geometry_error_bound_rad',(total,))\n"
                                           "                    stat=ds('point_status',(total,),'u1',255); "
                                           "pars=ds('physical_parameters',(total,2)); cov=ds('physical_parameter_covariance',(total,2,2))\n"
                                           "                    phase=ds('height_corrected_acquisition_phase_rad',(total,ne)); "
                                           "aps=ds('aps_rad',(total,ne)); var=ds('aps_prediction_variance_rad2',(total,ne)); "
                                           "los=ds('aps_corrected_los_mm',(total,ne)); "
                                           "final=ds('deformation_model_parameters_mm',(total,A.shape[1])); "
                                           "rms=ds('deformation_residual_rms_mm',(total,)); cnt=ds('aps_anchor_count',(total,ne),'i4',0)\n"
                                           "                    pst=ds('height_corrected_los_std_mm',(total,ne)); "
                                           "ast=ds('aps_prediction_std_mm',(total,ne))\n"
                                           "                    f.attrs['uncertainty_interpretation']='conditional pre-APS BLUE "
                                           'measurement standard deviation and separate conditional APS prediction standard deviation; '
                                           "cross covariance not modeled; not total corrected LOS uncertainty'\n"
                                           "                    ac=ds('integer_anchor_count',(total,),'i4',0); "
                                           "nc=ds('consensus_ifg_count',(total,),'i4',0); fc=ds('conflicting_ifg_count',(total,),'i4',0); "
                                           "tdof=ds('temporal_redundancy',(total,),'i4',0); fitr=ds('physical_residual_rms_rad',(total,))\n"
                                           '                    '
                                           'f.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,temporal_integer_kernel=temporal_integer_kernel,\n'
                                           "                        temporal_qc_interpretation='conditional closure diagnostics; proposed "
                                           "integer changes not applied; reject mode excludes nonpassing DS targets',temporal_qc_codes='0: "
                                           'null passes; 1: unique tested bounded alternative; 2: failed or ambiguous; 3: no redundancy; '
                                           "4: hypothesis cap; 255: not tested')\n"
                                           "                    qs=ds('temporal_qc_status',(total,),'u1',255); "
                                           "qd=ds('temporal_qc_dof',(total,),'i4',0); qi=ds('temporal_qc_candidate_ifg',(total,),'i4',-1); "
                                           "qk=ds('temporal_qc_candidate_cycles',(total,),'i4',0)\n"
                                           "                    qix=ds('temporal_qc_candidate_ifgs',(total,2),'i4',-1); "
                                           "qvec=ds('temporal_qc_candidate_cycle_vector',(total,2),'i4',0); "
                                           "qhyp=ds('temporal_qc_hypotheses',(total,),'i8',0)\n"
                                           "                    qp=ds('temporal_qc_p_diagnostic',(total,)); "
                                           "qg=ds('temporal_qc_candidate_gap',(total,))\n"
                                           "                    ri=ds('relative_ifg_phase_rad',(total,t)); "
                                           "hi=ds('height_corrected_ifg_phase_rad',(total,t)); "
                                           "tr=ds('temporal_ifg_residual_rad',(total,t)); trms=ds('temporal_residual_rms_rad',(total,))\n"
                                           '                    '
                                           "factor=float(c.attrs['los_phase_sign'])*float(c.attrs['wavelength_m'])*1000/(4*np.pi)\n"
                                           '                    for b0 in range(0,nr,block):\n'
                                           '                        b1=min(nr,b0+block); sl=slice(b0,b1); '
                                           "pp=a['deformation_model_parameters_mm'][sl];\n"
                                           '                        ok=np.isfinite(pp).all(axis=1); stat[sl]=np.where(ok,0,9); '
                                           "pars[sl]=ppar[sl]; cov[sl]=c['node_parameter_covariance'][sl]; "
                                           "phase[sl]=c['acquisition_phase_rad'][sl]; aps[sl]=a['aps_rad'][sl]; "
                                           "var[sl]=a['aps_prediction_variance_rad2'][sl]; los[sl]=a['aps_corrected_los_mm'][sl]; "
                                           "final[sl]=pp; rms[sl]=a['deformation_residual_rms_mm'][sl]; cnt[sl]=a['aps_anchor_count'][sl]; "
                                           "ri[sl]=rel[sl]; hi[sl]=c['height_corrected_ifg_phase_rad'][sl]; "
                                           "tdof[sl]=c['temporal_redundancy'][sl]\n"
                                           '                        for key,ds_qc in '
                                           "[('temporal_qc_status',qs),('temporal_qc_dof',qd),('temporal_qc_candidate_ifg',qi),('temporal_qc_candidate_cycles',qk),('temporal_qc_candidate_ifgs',qix),('temporal_qc_candidate_cycle_vector',qvec),('temporal_qc_hypotheses',qhyp),('temporal_qc_p_diagnostic',qp),('temporal_qc_candidate_gap',qg)]:\n"
                                           '                            if key in c: ds_qc[sl]=c[key][sl]\n'
                                           "                        if 'height_corrected_los_std_mm' in a: "
                                           "pst[sl]=a['height_corrected_los_std_mm'][sl]\n"
                                           '                        ast[sl]=np.sqrt(var[sl])*abs(factor)\n'
                                           "                        if 'temporal_ifg_residual_rad' in c:\n"
                                           "                            r=c['temporal_ifg_residual_rad'][sl]; tr[sl]=r; "
                                           'count=np.isfinite(r).sum(axis=1); '
                                           'trms[sl]=np.sqrt(np.divide(np.nansum(r*r,axis=1),count,out=np.full(len(r),np.nan),where=count>0))\n'
                                           '                    from pystamps.prep.gamma_geometry import calculate_candidate_geometry\n'
                                           "                    max_mismatch=float(d.attrs['max_mismatch_rad'])\n"
                                           '                    for b0 in range(0,n,block):\n'
                                           '                        b1=min(n,b0+block); '
                                           'g=replace(geometry,points=calculate_candidate_geometry(rows[b0:b1],cols[b0:b1],geometry.radar)); '
                                           'H=np.column_stack([g.height_column(j) for j in range(t)])\n'
                                           '                        if linked_model is not None:\n'
                                           '                            '
                                           'H,error=linked_model.project_geometry(H,config.max_abs_node_height_m)\n'
                                           '                            geometry_error[nr+b0:nr+b1]=error\n'
                                           '                        '
                                           'distances,ix=tree.query(xy[b0:b1],k=k,distance_upper_bound=max_anchor_distance_m,workers=budget.cpu_threads)\n'
                                           "                        raw=d['diff_wrapped_rad'][b0:b1]; linked=d['linked_ifg_rad'][b0:b1]; "
                                           "matched=d['matched_ifg'][b0:b1]; support_status=d['support_status'][b0:b1]\n"
                                           '                        def fit_one(j):\n'
                                           '                            i=b0+j\n'
                                           '                            if duplicate[i]: return 1,None,None\n'
                                           '                            if support_status[j]!=0: return 2,None,None\n'
                                           '                            anchor=anchor_ids[ix[j,np.isfinite(distances[j])]]\n'
                                           '                            if len(anchor)<min_anchors: return 3,None,None\n'
                                           '                            if linked_model is not None and '
                                           'error[j]>max_linked_geometry_error_rad: return 10,None,None\n'
                                           '                            # Raw DIFF matching is retained as a gate, never as an independent '
                                           'extra observation.\n'
                                           '                            obs=linked[j] if linked_model is not None else raw[j]\n'
                                           '                            noise_scale=1. if linked_model is not None else '
                                           '(dvs[i]+cvs[ref])/2\n'
                                           '                            '
                                           'result=fit_target(obs,linked[j],matched[j],reference_raw,H[j],href,rel[anchor],hc[anchor],ppar[anchor,0]+rh,vcoef,ScaledWhitening(white,noise_scale),config,reference_height_m=rh,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,max_mismatch_rad=max_mismatch,max_fit_rms_rad=max_fit_rms_rad,work_bytes=fit_bytes,velocity_grid=velocity_grid)\n'
                                           '                            return 0,result,noise_scale\n'
                                           '                        for j,(early,result,noise_scale) in '
                                           'enumerate(list(tasks.map(fit_one,range(b1-b0)))):\n'
                                           '                            p=nr+b0+j\n'
                                           '                            if early: stat[p]=early; continue\n'
                                           '                            ac[p]=result.anchor_count; nc[p]=result.consensus_count; '
                                           'fc[p]=result.conflict_count\n'
                                           '                            if result.status: stat[p]=result.status+2; continue\n'
                                           '                            if tester is not None:\n'
                                           '                                '
                                           'q=tester.test(result.relative_ifg,H[j],href,rh,variance_scale=noise_scale)\n'
                                           '                                qs[p]=q.status; qd[p]=q.dof; qi[p]=q.candidate_ifg; '
                                           'qk[p]=q.candidate_cycles; qp[p]=q.p_value; qg[p]=q.gap\n'
                                           '                                if q.candidate_ifgs:\n'
                                           '                                    qix[p,:len(q.candidate_ifgs)]=q.candidate_ifgs; '
                                           'qvec[p,:len(q.candidate_cycle_vector)]=q.candidate_cycle_vector\n'
                                           '                                qhyp[p]=q.hypotheses\n'
                                           "                                if temporal_qc=='reject' and q.status!=0: stat[p]=7; continue\n"
                                           '                            '
                                           'z,r,degree,rr,ok=checked_temporal_solution(temporal,result.height_corrected_ifg,min_redundancy=min_temporal_redundancy,max_rms_rad=max_temporal_rms_rad); '
                                           'tdof[p]=degree; tr[p]=r; trms[p]=rr\n'
                                           '                            if not ok: stat[p]=7; continue\n'
                                           '                            '
                                           'pst[p]=np.sqrt(temporal.conditional_variance(result.height_corrected_ifg,H[j],vcoef,result.covariance,covariance_scale=noise_scale))*abs(factor)\n'
                                           '                            stat[p]=8; pars[p]=result.parameters; cov[p]=result.covariance; '
                                           'fitr[p]=result.residual_rms_rad; ri[p]=result.relative_ifg; hi[p]=result.height_corrected_ifg; '
                                           'phase[p]=z\n'
                                           "                        if b0==0 or b1==n or (b0//block)%20==0: print(f'[DENSIFY] {b1}/{n} DS "
                                           "targets',flush=True)\n"
                                           '                    # No target contributes to its own APS or to other DS targets.\n'
                                           '                    '
                                           'spatial=SpatialAPSProjector(pxy,apseligible,xy,pxy[ref],apscfg,cache_bytes=min(256*1024**2,free//8),workers=budget.cpu_threads,block=block)\n'
                                           '                    for j in range(ne):\n'
                                           '                        z=phase[nr:,j]; observed=np.isfinite(z)\n'
                                           "                        if not np.isfinite(c['acquisition_phase_rad'][ref,j]): "
                                           "p=np.full(n,np.nan); v=p.copy(); count=np.zeros(n,'i4')\n"
                                           '                        elif j==ref_epoch: p=np.where(observed,0.,np.nan); v=p.copy(); '
                                           "count=np.zeros(n,'i4')\n"
                                           '                        else: p,v,count=spatial.predict(np.asarray(res[j]),observed)\n'
                                           '                        aps[nr:,j]=p; var[nr:,j]=v; cnt[nr:,j]=count; los[nr:,j]=(z-p)*factor; '
                                           'ast[nr:,j]=np.sqrt(v)*abs(factor)\n'
                                           '                    '
                                           'f.attrs.update(spatial_cache_hits=spatial.hits,spatial_cache_misses=spatial.misses,spatial_cache_streamed=spatial.streamed)\n'
                                           '                    accepted=0\n'
                                           '                    for b0 in range(0,n,block):\n'
                                           '                        b1=min(n,b0+block); y=los[nr+b0:nr+b1]; codes=stat[nr+b0:nr+b1]\n'
                                           '                        for j,i in enumerate(range(b0,b1)):\n'
                                           '                            if codes[j]!=8: continue\n'
                                           '                            good=np.isfinite(y[j]); good[ref_epoch]=False\n'
                                           '                            if good.sum()<max(apscfg.min_observations,A.shape[1]+1) or '
                                           'np.linalg.matrix_rank(A[good])!=A.shape[1]: los[nr+i]=np.nan; continue\n'
                                           '                            p=np.linalg.lstsq(A[good],y[j,good],rcond=None)[0]; final[nr+i]=p; '
                                           'rms[nr+i]=np.sqrt(np.mean((y[j,good]-A[good]@p)**2)); stat[nr+i]=0; accepted+=1\n'
                                           "                    f.attrs['control_count']=nr; f.attrs['ds_target_count']=n; "
                                           "f.attrs['ds_accepted_count']=accepted\n"
                                           '                if gamma_metadata_signature(project)!=source_signature: raise '
                                           "RuntimeError('GAMMA source metadata changed during densification')\n"
                                           '                os.link(tmp,out)\n'
                                           '            finally: tmp.unlink(missing_ok=True)\n'
                                           '            del rel,hc,res\n'
                                           '    return out\n',
 'pystamps/workflows/geodetic_cli.py': '"""CLI options for the S01 physical arc estimator."""\n'
                                       'from __future__ import annotations\n'
                                       'from dataclasses import fields\n'
                                       'import numpy as np\n'
                                       'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                                       'from pystamps.runtime.resources import ResourceBudget\n'
                                       '\n'
                                       'FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig))\n'
                                       "OPTIONS=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','geometry_epoch','range_looks','azimuth_looks',\n"
                                       '         '
                                       "'cell_m','reference_point_id','max_arc_m','neighbors','per_cell','min_quality','epoch_sigma_rad','ifg_sigma_rad','scratch_dir',\n"
                                       '         '
                                       "'quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment','parallel_backend',*FIT_OPTIONS)\n"
                                       "REQUIRED=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','cell_m','reference_point_id','max_arc_m',\n"
                                       '          '
                                       "'epoch_sigma_rad','ifg_sigma_rad','height_bound_m','height_step_m','velocity_bound_mm_yr','velocity_step_mm_yr','max_abs_node_height_m')\n"
                                       '\n'
                                       '\n'
                                       'def register_geodetic_commands(subparsers):\n'
                                       "    p=subparsers.add_parser('geodetic-arcs',help='GAMMA physical arc estimation (S01, no "
                                       "displacement output)')\n"
                                       "    for key in ('gamma-root','input','output'): p.add_argument('--'+key,required=True)\n"
                                       "    p.add_argument('--phase-geometry-confirmed',action='store_true',required=True)\n"
                                       "    p.add_argument('--xy-crs',required=True)\n"
                                       "    for key in ('topo-sign','los-sign'): "
                                       "p.add_argument('--'+key,type=int,choices=(-1,1),required=True)\n"
                                       "    p.add_argument('--geometry-epoch',type=int,default=0)\n"
                                       "    p.add_argument('--range-looks',type=int); p.add_argument('--azimuth-looks',type=int)\n"
                                       "    p.add_argument('--reference-point-id',type=int,required=True)\n"
                                       "    for key in ('cell-m','max-arc-m','epoch-sigma-rad','ifg-sigma-rad'): "
                                       "p.add_argument('--'+key,type=float,required=True)\n"
                                       "    p.add_argument('--neighbors',type=int,default=6); "
                                       "p.add_argument('--per-cell',type=int,default=4)\n"
                                       "    p.add_argument('--min-quality',type=float,default=0.)\n"
                                       '    '
                                       "p.add_argument('--quality-method',choices=('external','segmented_amplitude'),default='external')\n"
                                       "    p.add_argument('--amplitude-window-epochs',type=int,default=8)\n"
                                       "    p.add_argument('--amplitude-log-shift',type=float,default=0.5)\n"
                                       "    p.add_argument('--amplitude-outlier-sigma',type=float,default=6.)\n"
                                       "    p.add_argument('--amplitude-min-segment',type=int,default=8)\n"
                                       "    p.add_argument('--parallel-backend',choices=('auto','serial','threads'),default='serial')\n"
                                       "    p.add_argument('--scratch-dir'); p.add_argument('--cpu-threads',type=int); "
                                       "p.add_argument('--work-mib',type=int,default=1024)\n"
                                       '    from dataclasses import MISSING\n'
                                       '    for f in fields(ArcFitConfig):\n'
                                       "        kw={'choices':('local','strict')} if f.name=='search_policy' else {'type':int if f.name in "
                                       "('min_observations','max_seeds','max_iterations','max_grid_candidates') else float}\n"
                                       "        if f.default is MISSING: kw['required']=True\n"
                                       "        else: kw['default']=f.default\n"
                                       "        p.add_argument('--'+f.name.replace('_','-'),**kw)\n"
                                       '\n'
                                       '\n'
                                       'def run_geodetic_command(args):\n'
                                       '    from pystamps.io.gamma import import_gamma_project\n'
                                       '    from pystamps.workflows.geodetic_arcs import estimate_gamma_geodetic_arcs\n'
                                       '    cfg=ArcFitConfig(**{k:getattr(args,k) for k in FIT_OPTIONS})\n'
                                       '    budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                       '    project=import_gamma_project(args.gamma_root)\n'
                                       '    with np.load(args.input,allow_pickle=False) as inp:\n'
                                       '        if not '
                                       "np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates): raise "
                                       "ValueError('input dates must match original GAMMA order')\n"
                                       "        if inp['ifg_pairs'].dtype.kind not in 'iu' or not "
                                       "np.array_equal(inp['ifg_pairs'],project.network.pairs): raise ValueError('input IFG pairs must "
                                       "match directed GAMMA network')\n"
                                       '        '
                                       "quality_keys=('quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment')\n"
                                       '        options={k:getattr(args,k) for k in OPTIONS if k not in FIT_OPTIONS and k not in '
                                       'quality_keys}\n'
                                       "        method=getattr(args,'quality_method','external'); quality=inp['quality'] if "
                                       "method=='external' else None\n"
                                       "        if method=='segmented_amplitude':\n"
                                       '            from pystamps.quality.segmented import segmented_amplitude_quality\n'
                                       '            '
                                       "q=segmented_amplitude_quality(inp['amplitude'],project.network.acquisitions.dates,window_epochs=args.amplitude_window_epochs,\n"
                                       '                '
                                       'log_shift=args.amplitude_log_shift,outlier_sigma=args.amplitude_outlier_sigma,min_segment=args.amplitude_min_segment,work_bytes=budget.work_bytes)\n'
                                       '            quality=q.quality; '
                                       'options.update(epoch_valid=q.valid,amplitude_break_count=q.break_count,quality_source=method)\n'
                                       '        # Optional calibrated vectors override the scalar settings; exact axes validated.\n'
                                       "        for k in ('epoch_sigma_rad','ifg_sigma_rad'):\n"
                                       '            if k in inp: options[k]=inp[k]\n'
                                       '        if "point_variance_scale" in inp: '
                                       'options["point_variance_scale"]=inp["point_variance_scale"]\n'
                                       '        '
                                       "output=estimate_gamma_geodetic_arcs(project,inp['rows'],inp['cols'],inp['xy_m'],quality,args.output,\n"
                                       '                 config=cfg,budget=budget,**options)\n'
                                       "    print(f'[ARC_ESTIMATION_ONLY] {output}')\n"
                                       '    return 0\n',
 'pystamps/workflows/geodetic_densify_cli.py': '"""S04 support-aligned DS and conditional geodetic densification commands."""\n'
                                               'from dataclasses import fields,MISSING\n'
                                               'import numpy as np\n'
                                               'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                                               'from pystamps.runtime.resources import ResourceBudget\n'
                                               '\n'
                                               "SUPPORT_OPTIONS=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad','min_match_fraction','min_samples','min_support_fraction','min_model_score','emi_regularization','backend','tile_size','parallel_backend')\n"
                                               "SUPPORT_REQUIRED=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad')\n"
                                               'FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig) if '
                                               "f.name!='max_geometry_error_rad')\n"
                                               "DENSIFY_OPTIONS=('max_anchor_distance_m','neighbors','min_anchors','min_consensus_fraction','min_temporal_redundancy','max_temporal_rms_rad','max_fit_rms_rad','anchor_policy','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap','temporal_max_errors','temporal_max_hypotheses','temporal_integer_kernel','ds_observation','linked_epoch_sigma_rad','max_linked_geometry_error_rad','parallel_backend',*FIT_OPTIONS)\n"
                                               "DENSIFY_REQUIRED=('max_anchor_distance_m',*(f.name for f in fields(ArcFitConfig) if "
                                               'f.default is MISSING))\n'
                                               '\n'
                                               '\n'
                                               'def register_densify_commands(subparsers):\n'
                                               "    p=subparsers.add_parser('geodetic-support',help='S04 DS linking on complete GAMMA "
                                               "multilook support')\n"
                                               "    for key in ('gamma-root','input','output','xy-crs'): "
                                               "p.add_argument('--'+key,required=True)\n"
                                               "    for key in ('range-looks','azimuth-looks','reference-epoch'): "
                                               "p.add_argument('--'+key,type=int,required=True)\n"
                                               "    p.add_argument('--phase-aligned',action='store_true',required=True)\n"
                                               "    p.add_argument('--phase-sign',type=int,choices=(-1,1),required=True)\n"
                                               "    for key in ('max-ks','max-mismatch-rad'): "
                                               "p.add_argument('--'+key,type=float,required=True)\n"
                                               "    p.add_argument('--min-match-fraction',type=float,default=.75); "
                                               "p.add_argument('--min-samples',type=int,default=8)\n"
                                               "    p.add_argument('--min-support-fraction',type=float,default=.5); "
                                               "p.add_argument('--min-model-score',type=float,default=.7)\n"
                                               "    p.add_argument('--estimator',choices=('emi','evd'),default='emi'); "
                                               "p.add_argument('--emi-regularization',type=float,default=.1)\n"
                                               "    p.add_argument('--backend',choices=('auto','python','native'),default='auto'); "
                                               "p.add_argument('--tile-size',type=int,default=32)\n"
                                               "    p=subparsers.add_parser('geodetic-densify',help='S04 DS-assisted physical "
                                               "densification and APS correction')\n"
                                               "    for key in ('gamma-root','network','aps','support','output'): "
                                               "p.add_argument('--'+key,required=True)\n"
                                               "    p.add_argument('--max-anchor-distance-m',type=float,required=True); "
                                               "p.add_argument('--neighbors',type=int,default=6); "
                                               "p.add_argument('--min-anchors',type=int,default=2)\n"
                                               "    p.add_argument('--min-consensus-fraction',type=float,default=.75); "
                                               "p.add_argument('--min-temporal-redundancy',type=int,default=1); "
                                               "p.add_argument('--max-temporal-rms-rad',type=float,default=.6); "
                                               "p.add_argument('--max-fit-rms-rad',type=float,default=2.)\n"
                                               '    '
                                               "p.add_argument('--anchor-policy',choices=('unflagged','all_estimable'),default='unflagged'); "
                                               "p.add_argument('--scratch-dir')\n"
                                               '    '
                                               "p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')\n"
                                               "    p.add_argument('--temporal-alpha',type=float,default=.01); "
                                               "p.add_argument('--temporal-max-cycles',type=int,default=2); "
                                               "p.add_argument('--temporal-min-gap',type=float,default=9.)\n"
                                               "    p.add_argument('--temporal-max-errors',type=int,choices=(1,2),default=1); "
                                               "p.add_argument('--temporal-max-hypotheses',type=int,default=1000000)\n"
                                               '    '
                                               "p.add_argument('--temporal-integer-kernel',choices=('auto','python','native'),default='auto')\n"
                                               "    p.add_argument('--ds-observation',choices=('raw_diff','linked'),default='raw_diff')\n"
                                               "    p.add_argument('--linked-epoch-sigma-rad',type=float)\n"
                                               "    p.add_argument('--max-linked-geometry-error-rad',type=float,default=.3)\n"
                                               '    for f in fields(ArcFitConfig):\n'
                                               '        if f.name not in FIT_OPTIONS: continue\n'
                                               "        kw={'choices':('local','strict')} if f.name=='search_policy' else {'type':int if "
                                               "f.name in ('min_observations','max_seeds','max_iterations','max_grid_candidates') else "
                                               'float}\n'
                                               "        if f.default is MISSING: kw['required']=True\n"
                                               "        else: kw['default']=f.default\n"
                                               "        p.add_argument('--'+f.name.replace('_','-'),**kw)\n"
                                               "    for key in ('geodetic-support','geodetic-densify'):\n"
                                               '        q=subparsers.choices[key]; '
                                               "q.add_argument('--parallel-backend',choices=('auto','serial','threads'),default='auto' if "
                                               "key=='geodetic-support' else 'serial'); q.add_argument('--cpu-threads',type=int); "
                                               "q.add_argument('--work-mib',type=int,default=1024)\n"
                                               '\n'
                                               '\n'
                                               'def run_densify_command(args):\n'
                                               '    from pystamps.io.gamma import import_gamma_project\n'
                                               '    project=import_gamma_project(args.gamma_root)\n'
                                               '    '
                                               'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                               "    if args.command=='geodetic-support':\n"
                                               '        from pystamps.workflows.geodetic_support import prepare_ds_support\n'
                                               '        with np.load(args.input,allow_pickle=False) as inp:\n'
                                               '            if not '
                                               "np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates) or "
                                               "inp['ifg_pairs'].dtype.kind not in 'iu' or not "
                                               "np.array_equal(inp['ifg_pairs'],project.network.pairs): raise ValueError('input "
                                               "acquisition and directed IFG order must match GAMMA')\n"
                                               '            '
                                               "out=prepare_ds_support(project,inp['rows'],inp['cols'],inp['xy_m'],args.output,\n"
                                               '                '
                                               "budget=budget,estimator=args.estimator,amplitude_scale=inp['amplitude_scale'] if "
                                               "'amplitude_scale' in inp else None,\n"
                                               "                point_variance_scale=inp['point_variance_scale'] if 'point_variance_scale' "
                                               'in inp else None,\n'
                                               '                **{k:getattr(args,k) for k in SUPPORT_OPTIONS})\n'
                                               "    elif args.command=='geodetic-densify':\n"
                                               '        from pystamps.workflows.geodetic_densify import densify_geodetic\n'
                                               '        cfg=ArcFitConfig(**{k:getattr(args,k) for k in FIT_OPTIONS})\n'
                                               '        '
                                               'out=densify_geodetic(project,args.network,args.aps,args.support,args.output,config=cfg,budget=budget,\n'
                                               '                **{k:getattr(args,k) for k in DENSIFY_OPTIONS if k not in FIT_OPTIONS})\n'
                                               "    else: raise ValueError('unknown S04 command')\n"
                                               "    print(f'[S04_RESEARCH] {out}',flush=True)\n"
                                               '    return 0\n',
 'tests/test_v2_geodetic.py': 'import numpy as np\n'
                              'import pytest\n'
                              'import h5py\n'
                              'from types import SimpleNamespace\n'
                              'from pystamps.io.gamma.geodetic_geometry import (MultilookGrid,height_phase_coefficient,\n'
                              '    velocity_phase_coefficient,GammaArcGeometry)\n'
                              'from pystamps.estimation.stochastic import ifg_covariance,MaskWhitening\n'
                              'from pystamps.phase.geodetic_arc import ArcFitConfig,fit_geodetic_arc,MISSING_INTEGER\n'
                              'from pystamps.runtime.resources import ResourceBudget\n'
                              '\n'
                              '\n'
                              'def test_multilook_and_signed_model():\n'
                              '    g=MultilookGrid((20,100),(10,10),10,2)\n'
                              '    rr,cc=g.centers(np.array([0,9]),np.array([0,9]))\n'
                              '    np.testing.assert_array_equal(rr,[.5,18.5]); np.testing.assert_array_equal(cc,[4.5,94.5])\n'
                              '    assert g.bounds(9,9)==(18,20,90,100)\n'
                              '    with pytest.raises(ValueError): MultilookGrid((21,101),(11,11),10,2)\n'
                              '    with pytest.raises(ValueError): g.centers(np.array([10]),np.array([0]))\n'
                              '    '
                              'np.testing.assert_allclose(height_phase_coefficient([100.,-100.],800000.,np.pi/6,.056,sign=-1),[-4*np.pi*100/(.056*400000),4*np.pi*100/(.056*400000)])\n'
                              "    d=np.array(['2020-01-01','2021-01-01'],dtype='datetime64[D]')\n"
                              '    out=velocity_phase_coefficient(d,np.array([[0,1],[1,0]]),.056,sign=-1)\n'
                              '    np.testing.assert_allclose(out,[-4*np.pi*366/(365.2425*56),4*np.pi*366/(365.2425*56)])\n'
                              '\n'
                              '\n'
                              'def test_correlated_ifg_covariance_and_missing_factor():\n'
                              '    p=np.array([[0,1],[1,2],[0,2]])\n'
                              '    Q,se,si=ifg_covariance(3,p,[.1,.2,.3],.05)\n'
                              '    D=np.array([[-1,1,0],[0,-1,1],[-1,0,1]])\n'
                              '    expected=(D*se**2)@D.T+np.diag(si**2)\n'
                              '    np.testing.assert_allclose(Q,expected); assert Q[0,1]<0 and Q[0,2]>0\n'
                              '    cache=MaskWhitening(2*Q); mask=np.array([True,False,True]); L,w=cache.factor(mask)\n'
                              '    np.testing.assert_allclose(L@L.T,2*Q[np.ix_(mask,mask)])\n'
                              '    assert cache.factor(mask)[0] is L\n'
                              '    with pytest.raises(ValueError): ifg_covariance(3,p,.1,0)\n'
                              '\n'
                              '\n'
                              'def _problem():\n'
                              '    rng=np.random.default_rng(42); t=22\n'
                              '    h=rng.uniform(-.45,.45,t); v=rng.uniform(-.8,.8,t)\n'
                              '    C=.012*np.eye(t)+.002*np.ones((t,t))\n'
                              '    cfg=ArcFitConfig(10,1,20,2,5,min_observations=8,min_coherence=.9,min_objective_gap=1,max_seeds=16)\n'
                              '    return h,v,C,cfg\n'
                              '\n'
                              '\n'
                              'def test_continuous_gls_and_missing_epochs():\n'
                              '    h,v,C,cfg=_problem(); A=np.column_stack((h,v)); truth=np.array([3.27,-7.41]); '
                              'phi=np.angle(np.exp(1j*(A@truth)))\n'
                              '    phi[[2,7]]=np.nan; fit=fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg)\n'
                              '    assert fit.status==0; np.testing.assert_allclose(fit.parameters,truth,atol=1e-10)\n'
                              '    keep=np.isfinite(phi); Ak=A[keep]; Ck=C[np.ix_(keep,keep)]\n'
                              '    np.testing.assert_allclose(fit.covariance,np.linalg.inv(Ak.T@np.linalg.solve(Ck,Ak)),atol=1e-12)\n'
                              '    np.testing.assert_allclose(fit.unwrapped[keep],(A@truth)[keep],atol=1e-10)\n'
                              '    assert fit.dof==keep.sum()-2 and np.all(fit.integers[~keep]==MISSING_INTEGER)\n'
                              '    assert np.isnan(fit.unwrapped[~keep]).all()\n'
                              '\n'
                              '\n'
                              'def test_correlated_noise_gls_matches_oracle():\n'
                              '    h,v,C,cfg=_problem(); A=np.column_stack((h,v)); rng=np.random.default_rng(1)\n'
                              '    obs=A@np.array([3.27,-7.41])+rng.multivariate_normal(np.zeros(len(h)),C)\n'
                              '    fit=fit_geodetic_arc(np.angle(np.exp(1j*obs)),h,h,v,MaskWhitening(C),cfg)\n'
                              '    assert fit.status==0\n'
                              '    x=np.linalg.solve(A.T@np.linalg.solve(C,A),A.T@np.linalg.solve(C,obs))\n'
                              '    np.testing.assert_allclose(fit.parameters,x,atol=1e-10)\n'
                              '    np.testing.assert_allclose(fit.objective,fit.residual@np.linalg.solve(C,fit.residual),atol=1e-9)\n'
                              '\n'
                              '\n'
                              'def test_ambiguity_alias_and_geometry_guard():\n'
                              '    rng=np.random.default_rng(0); h=rng.uniform(-.3,.3,12); v=np.arange(1,13)*2*np.pi/10\n'
                              '    C=np.eye(12)*.01; cfg=ArcFitConfig(5,.5,20,1,5,min_observations=6,max_seeds=40,min_objective_gap=1)\n'
                              '    phi=np.angle(np.exp(1j*(h*1.1+v*2)))\n'
                              '    fit=fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg)\n'
                              '    assert fit.status==6 and fit.tested_hypotheses>=2 and fit.objective_gap<1e-6\n'
                              '    assert fit_geodetic_arc(phi,h,h+.2,v,MaskWhitening(C),cfg).status==3\n'
                              '    assert fit_geodetic_arc(phi,h,h,h,MaskWhitening(C),cfg).status==2\n'
                              '    assert fit_geodetic_arc(np.full(12,np.nan),h,h,v,MaskWhitening(C),cfg).status==1\n'
                              '    with pytest.raises(MemoryError): fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg,work_bytes=1)\n'
                              '\n'
                              '\n'
                              'def _synthetic_project(tmp_path):\n'
                              '    from pystamps.io.gamma import GammaRasterReader\n'
                              '    # Actual legacy GAMMA geometry parser and binary reader are exercised here.\n'
                              "    p=tmp_path/'ref.rslc.par'; p.write_text('''range_samples: 40\n"
                              'azimuth_lines: 20\n'
                              'range_pixel_spacing: 2.3\n'
                              'near_range_slc: 800000\n'
                              'center_range_slc: 800045\n'
                              'sar_to_earth_center: 7071000\n'
                              'earth_radius_below_sensor: 6371000\n'
                              'prf: 1600\n'
                              'heading: -13\n'
                              'radar_frequency: 5400000000\n'
                              "''')\n"
                              "    ml=tmp_path/'ref.mli.par'; ml.write_text('range_looks: 10\\nazimuth_looks: 2\\n')\n"
                              "    dates=np.datetime64('2020-01-01')+np.array([0,17,43,86,149,239,371,506]).astype('timedelta64[D]')\n"
                              '    pairs=np.array([[0,1],[0,2],[1,3],[2,4],[3,5],[4,6],[5,7],[0,7],[1,6],[2,7],[0,4],[3,7]])\n'
                              '    acqs=tuple(SimpleNamespace(par=p,mli_par=ml) for _ in dates)\n'
                              '    rng=np.random.default_rng(321)\n'
                              '    ifgs=[]\n'
                              '    for i,b in enumerate(rng.uniform(-160,160,len(pairs))):\n'
                              "        base=tmp_path/f'{i}.base'; base.write_text(f'initial_baseline(TCN): 0 {b} "
                              "0\\ninitial_baseline_rate: 0 0 0\\n')\n"
                              "        ifgs.append(SimpleNamespace(base=base,diff=tmp_path/f'{i}.diff'))\n"
                              '    source=SimpleNamespace(width=4,length=10,acquisitions=acqs,interferograms=tuple(ifgs))\n'
                              '    '
                              'project=SimpleNamespace(source=source,network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs))\n'
                              "    project.interferogram=lambda i:GammaRasterReader.open(ifgs[i].diff,width=4,length=10,dtype='fcomplex')\n"
                              '    return project\n'
                              '\n'
                              '\n'
                              'def test_real_gamma_geometry_and_arc_product(tmp_path):\n'
                              '    from pystamps.workflows.geodetic_arcs import estimate_gamma_geodetic_arcs\n'
                              '    p=_synthetic_project(tmp_path); rows=np.array([1,4,7]); cols=np.ones(3,dtype=int)\n'
                              '    g=GammaArcGeometry.from_project(p,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)\n'
                              '    assert (g.grid.range_looks,g.grid.azimuth_looks)==(10,2)\n'
                              '    heights=np.array([0.,2.4,-1.7]); velocity=np.array([0.,-5.7,8.2])\n'
                              '    for j,f in enumerate(p.source.interferograms):\n'
                              '        z=np.ones((10,4),dtype=np.complex64)\n'
                              '        z[rows,cols]=np.exp(1j*(g.height_column(j)*heights+g.velocity_rad_per_mm_yr[j]*velocity))\n'
                              '        if j==3: z[rows[-1],cols[-1]]=0\n'
                              "        z.astype('>c8').tofile(f.diff)\n"
                              '    cfg=ArcFitConfig(8,.5,20,1,5,min_observations=8,max_seeds=24,min_objective_gap=.01)\n'
                              '    '
                              "out=estimate_gamma_geodetic_arcs(p,rows,cols,np.array([[0.,0.],[10.,0.],[20.,0.]]),np.ones(3),tmp_path/'arcs.h5',\n"
                              '        '
                              'config=cfg,cell_m=100,reference_point_id=0,max_arc_m=100,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True,\n'
                              '        '
                              "epoch_sigma_rad=.05,ifg_sigma_rad=.05,xy_crs='EPSG:32650',neighbors=2,budget=ResourceBudget(1,64*1024**2))\n"
                              '    # Compare complete datasets with the threaded path, including missing masks.\n'
                              '    from importlib.util import find_spec\n'
                              "    if find_spec('threadpoolctl') is not None:\n"
                              '        '
                              "other=estimate_gamma_geodetic_arcs(p,rows,cols,np.array([[0.,0.],[10.,0.],[20.,0.]]),np.ones(3),tmp_path/'arcs_threaded.h5',\n"
                              '            '
                              'config=cfg,cell_m=100,reference_point_id=0,max_arc_m=100,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True,\n'
                              '            '
                              "epoch_sigma_rad=.05,ifg_sigma_rad=.05,xy_crs='EPSG:32650',neighbors=2,budget=ResourceBudget(2,64*1024**2),parallel_backend='threads')\n"
                              '        with h5py.File(out) as serial,h5py.File(other) as parallel:\n'
                              '            assert set(serial)==set(parallel)\n'
                              '            for key in serial:\n'
                              '                x,y=serial[key][:],parallel[key][:]\n'
                              "                if x.dtype.kind in 'fc': "
                              'np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9,equal_nan=True,err_msg=key)\n'
                              '                else: np.testing.assert_array_equal(x,y,err_msg=key)\n'
                              '    with h5py.File(out) as f:\n'
                              "        u,v=f['edges'][:].T\n"
                              "        assert f.attrs['schema']=='pystamps.geodetic_arcs.v1' and f.attrs['accepted_arc_count']==3\n"
                              '        '
                              "np.testing.assert_allclose(f['arc_parameters'][:],np.column_stack((heights[v]-heights[u],velocity[v]-velocity[u])),atol=2e-5)\n"
                              "        np.testing.assert_array_equal(f['arc_valid'][:,3],(u!=2)&(v!=2))\n"
                              "        assert f['point_ifg_covariance_rad2'].shape==(12,12)\n"
                              "        assert 'acquisition_phase_rad' not in f\n"
                              '\n'
                              '\n'
                              'def test_geodetic_application_plan(tmp_path):\n'
                              '    from pystamps.workflows.application import '
                              '(load_project_config,select_steps,task_args,project_locations,\n'
                              '        _validate_research_argv,GEODETIC)\n'
                              "    path=tmp_path/'pystamps.yaml'; path.write_text('''application: {workflow: geodetic-psi}\n"
                              'paths: {work_dir: work, data_dir: ../gamma}\n'
                              'geodetic:\n'
                              '  input: points.npz\n'
                              '  parallel_backend: threads\n'
                              '  phase_geometry_confirmed: true\n'
                              '  xy_crs: EPSG:32650\n'
                              '  topo_sign: 1\n'
                              '  los_sign: -1\n'
                              '  cell_m: 1000\n'
                              '  reference_point_id: 0\n'
                              '  max_arc_m: 2000\n'
                              '  epoch_sigma_rad: 0.1\n'
                              '  ifg_sigma_rad: 0.1\n'
                              '  height_bound_m: 10\n'
                              '  height_step_m: 1\n'
                              '  velocity_bound_mm_yr: 30\n'
                              '  velocity_step_mm_yr: 2\n'
                              '  max_abs_node_height_m: 10\n'
                              "''')\n"
                              '    raw=load_project_config(path); assert '
                              "select_steps('geodetic-psi')==(GEODETIC,'network.adjust','corrections.aps')\n"
                              '    base,work,data=project_locations(raw,path); argv,inputs,out=task_args(raw,GEODETIC,base,work,data)\n'
                              "    assert argv[0]=='geodetic-arcs' and '--phase-geometry-confirmed' in argv and '--height-bound-m' in "
                              'argv\n'
                              "    assert out==work/'research/geodetic_arcs.h5'\n"
                              "    assert argv[argv.index('--parallel-backend')+1]=='threads'\n"
                              '    _validate_research_argv(argv)\n',
 'tests/test_v2_s04.py': 'import numpy as np\n'
                         'import h5py\n'
                         'import pytest\n'
                         'from types import SimpleNamespace\n'
                         'from pystamps.runtime.resources import ResourceBudget\n'
                         'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                         'from pystamps.estimation.stochastic import MaskWhitening\n'
                         'from pystamps.phase.geodetic_densify import fit_target,integer_consensus,wrap\n'
                         'from pystamps.scatterers.multilook_support import link_footprint,directed_linked_ifgs,support_agreement\n'
                         'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig\n'
                         'from pystamps.workflows.geodetic_densify import predict_new_targets\n'
                         '\n'
                         '\n'
                         'def test_footprint_and_signed_ifg():\n'
                         "    p=np.array([.3,-1.2,2.,4.,.7]); z=np.exp(1j*p); s=np.tile(z,(2,10,1)).astype('c8')\n"
                         "    for method in ('emi','evd'):\n"
                         '        '
                         "f=link_footprint(s,reference=2,max_ks=.2,min_samples=12,min_support_fraction=.6,estimator=method,backend='python')\n"
                         '        assert f.status==0 and f.shp_count==20 and f.model_score>.99999\n'
                         '        np.testing.assert_allclose(f.phasor,z*z[2].conj(),atol=1e-6)\n'
                         '        pairs=np.array([[0,1],[2,1],[3,4]])\n'
                         '        linked=directed_linked_ifgs(f.phasor,pairs,sign=-1)\n'
                         '        np.testing.assert_allclose(wrap(linked+p[pairs[:,1]]-p[pairs[:,0]]),0,atol=1e-6)\n'
                         '        raw=wrap(linked+np.array([.1,1.5,np.nan])); '
                         'keep,delta=support_agreement(raw,linked,max_mismatch_rad=.3)\n'
                         '        np.testing.assert_array_equal(keep,[True,False,False]); '
                         'np.testing.assert_allclose(delta[:2],[.1,1.5],atol=1e-6)\n'
                         '    s[:1,:4]=0\n'
                         '    assert '
                         "link_footprint(s,reference=0,max_ks=.2,min_samples=18,min_support_fraction=.9,backend='python').status==1\n"
                         '\n'
                         '\n'
                         'def test_integer_consensus_rejects_conflict_and_missing():\n'
                         '    raw=np.array([.2,-.3,1.,2.,np.nan]); '
                         'p=np.array([[1.,2.,1.,np.nan,1.],[1.,3.,1.,2.,1.],[1.,np.nan,1.,np.nan,1.]])\n'
                         '    y,ok,bad=integer_consensus(p,raw,min_anchors=2)\n'
                         '    np.testing.assert_array_equal(ok,[True,False,True,False,False]); '
                         'np.testing.assert_array_equal(bad,[False,True,False,False,False]); '
                         'np.testing.assert_allclose(y[ok],raw[ok]+2*np.pi)\n'
                         '\n'
                         '\n'
                         'def test_exact_endpoint_fit_uses_measured_diff_and_covariance():\n'
                         '    rng=np.random.default_rng(42); t=27; h=rng.uniform(-.45,.45,t); hr=h+.03*rng.normal(size=t); '
                         'ah=np.stack([h+.02*rng.normal(size=t),h+.04*rng.normal(size=t)])\n'
                         '    v=rng.uniform(-.8,.8,t); rh=2.; heights=np.array([4.1,-2.5]); target_height=5.3; target_velocity=-9.2\n'
                         '    ref=wrap(hr*rh+np.linspace(.1,2.,t)); ar=ah*heights[:,None]-hr*rh+np.array([-2.3,3.8])[:,None]*v\n'
                         '    relative=h*target_height-hr*rh+v*target_velocity\n'
                         '    raw=wrap(relative+ref); linked=wrap(raw+.02*np.sin(np.arange(t))); match=np.ones(t,bool); match[3]=False\n'
                         '    Q=.02*np.eye(t)+.003*np.ones((t,t)); '
                         'cfg=ArcFitConfig(12,.5,25.,1.,15.,min_observations=8,min_coherence=.9,min_objective_gap=.1,max_seeds=32)\n'
                         '    '
                         'r=fit_target(raw,linked,match,ref,h,hr,ar,ah,heights,v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)\n'
                         '    assert r.status==0 and r.anchor_count==2 and r.consensus_count==t-1\n'
                         '    np.testing.assert_allclose(r.parameters,[target_height-rh,target_velocity],atol=1e-8)\n'
                         '    np.testing.assert_allclose(r.relative_ifg[match],relative[match],atol=1e-8)\n'
                         '    np.testing.assert_allclose(r.height_corrected_ifg[match],v[match]*target_velocity,atol=1e-8)\n'
                         '    A=np.column_stack((h[match],v[match])); '
                         'np.testing.assert_allclose(r.covariance,np.linalg.inv(A.T@np.linalg.solve(Q[np.ix_(match,match)],A)),atol=1e-10)\n'
                         '    '
                         'r2=fit_target(raw,linked,match,ref,h,hr,ar[:1],ah[:1],heights[:1],v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)\n'
                         '    assert r2.status==1 and np.isnan(r2.relative_ifg).all()\n'
                         '\n'
                         '\n'
                         'def test_ps_only_aps_prediction_reference_invariance():\n'
                         '    xy=np.column_stack((np.arange(6)*100.,np.zeros(6))); target=np.array([[150.,200.],[400.,100.],[10000.,0.]])\n'
                         "    cfg=APSConfig(1000.,.3,.01,1000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear'); "
                         'y=np.arange(6)*.1\n'
                         '    eligible=np.ones(6,bool); eligible[0]=False; observed=np.ones(3,bool)\n'
                         '    p,v,c=predict_new_targets(xy,y,eligible,target,observed,xy[0],cfg)\n'
                         '    p2,v2,c2=predict_new_targets(xy,y+123,eligible,target,observed,xy[0],cfg)\n'
                         '    np.testing.assert_allclose(p,p2,atol=1e-10,equal_nan=True); np.testing.assert_allclose(v,v2,equal_nan=True); '
                         'np.testing.assert_array_equal(c,c2)\n'
                         '    assert np.isfinite(p[:2]).all() and (v[:2]>=0).all() and np.isnan(p[2])\n'
                         '\n'
                         '\n'
                         'def _project(tmp_path):\n'
                         '    from pystamps.io.gamma import GammaRasterReader\n'
                         '    from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                         "    par=tmp_path/'ref.rslc.par'; par.write_text('''range_samples: 40\n"
                         'azimuth_lines: 20\n'
                         'range_pixel_spacing: 2.3\n'
                         'near_range_slc: 800000\n'
                         'center_range_slc: 800045\n'
                         'sar_to_earth_center: 7071000\n'
                         'earth_radius_below_sensor: 6371000\n'
                         'prf: 1600\n'
                         'heading: -13\n'
                         'radar_frequency: 5400000000\n'
                         "''')\n"
                         "    ml=tmp_path/'ref.mli.par'; ml.write_text('range_looks: 10\\nazimuth_looks: 2\\n')\n"
                         '    days=np.array([0,17,43,86,149,239,371,506,600,712,810,925]); '
                         "dates=np.datetime64('2020-01-01')+days.astype('timedelta64[D]')\n"
                         '    pairs=np.array(sorted({(i,i+1) for i in range(len(days)-1)}|{(i,i+2) for i in range(len(days)-2)}|{(i,i+3) '
                         'for i in range(len(days)-3)}))\n'
                         "    acqs=tuple(SimpleNamespace(par=par,mli_par=ml,rslc=tmp_path/f'{j}.rslc',mli=None) for j in "
                         'range(len(dates)))\n'
                         '    rng=np.random.default_rng(321); baseline=rng.uniform(-150,150,len(dates)); ifgs=[]\n'
                         '    for j,(u,v) in enumerate(pairs):\n'
                         "        base=tmp_path/f'{j}.base'; base.write_text(f'initial_baseline(TCN): 0 {baseline[v]-baseline[u]} "
                         "0\\ninitial_baseline_rate: 0 0 0\\n')\n"
                         "        ifgs.append(SimpleNamespace(base=base,diff=tmp_path/f'{j}.diff',diff_par=None,off=None,coherence=None))\n"
                         "    tab=tmp_path/'RSLC_tab'; tab.write_text('synthetic source identity'); itab=tmp_path/'itab'; "
                         "np.savetxt(itab,pairs+1,fmt='%d')\n"
                         '    '
                         'source=SimpleNamespace(width=4,length=10,acquisitions=acqs,interferograms=tuple(ifgs),rslc_tab=tab,itab=itab)\n'
                         '    '
                         'project=SimpleNamespace(source=source,network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs))\n'
                         "    project.interferogram=lambda i:GammaRasterReader.open(ifgs[i].diff,width=4,length=10,dtype='fcomplex')\n"
                         "    project.rslc=lambda i:GammaRasterReader.open(acqs[i].rslc,width=40,length=20,dtype='fcomplex')\n"
                         '    rows=np.array([0,1,2,3,4,5,6,7,8]); cols=np.ones(len(rows),int); xy=np.column_stack((rows*100.,cols*100.))\n'
                         '    h=np.array([1.7,2.4,-1.7,4.2,1.,-2.,3.,5.3,-.4]); vel=np.array([2.3,-5.7,8.2,3.,-4.,1.,-1.,-9.2,4.])\n'
                         '    '
                         'geometry=GammaArcGeometry.from_project(project,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)\n'
                         '    H=np.column_stack([geometry.height_column(j) for j in range(len(pairs))]); '
                         'vcoef=geometry.velocity_rad_per_mm_yr\n'
                         '    D=np.eye(len(dates))[pairs[:,1]]-np.eye(len(dates))[pairs[:,0]]; phi=H*h[:,None]+vcoef*vel[:,None]\n'
                         '    epoch=np.linalg.lstsq(D[:,1:],phi.T,rcond=None)[0]; epoch=np.column_stack((np.zeros(len(rows)),epoch.T))\n'
                         '    for j,a in enumerate(acqs):\n'
                         "        z=np.ones((20,40),dtype='c8')\n"
                         '        for i,(r,c) in enumerate(zip(rows,cols)): z[2*r:2*r+2,10*c:10*c+10]=np.exp(1j*epoch[i,j])\n'
                         "        z.astype('>c8').tofile(a.rslc)\n"
                         '    for j,f in enumerate(ifgs):\n'
                         "        z=np.ones((10,4),dtype='c8'); z[rows,cols]=np.exp(1j*phi[:,j]); z[rows[-1],cols[-1]]*=np.exp(1.5j); "
                         "z.astype('>c8').tofile(f.diff)\n"
                         '    return project,geometry,rows,cols,xy,h,vel,H,vcoef,phi\n'
                         '\n'
                         '\n'
                         '@pytest.mark.parametrize("ds_observation",["raw_diff","linked"])\n'
                         'def test_real_gamma_support_and_densification(tmp_path,ds_observation):\n'
                         '    from pystamps.workflows.geodetic_support import prepare_ds_support\n'
                         '    from pystamps.workflows.geodetic_densify import densify_geodetic\n'
                         '    from pystamps.workflows.geodetic_aps import correct_geodetic_aps\n'
                         '    p,g,rows,cols,xy,h,vel,H,vcoef,phi=_project(tmp_path)\n'
                         '    dates=p.network.acquisitions.dates; pairs=p.network.pairs; n=7; ref=2; Q=.01*np.eye(len(pairs)); '
                         'relative=phi[:n]-phi[0]\n'
                         "    corrected=relative-(H[:n]*h[:n,None]-H[0]*h[0]); day=(dates-dates[ref]).astype('int64')/365.2425; "
                         'phase=-(4*np.pi/(1000*g.radar.wavelength))*(vel[:n]-vel[0])[:,None]*day\n'
                         "    src=tmp_path/'network.h5'; aps=tmp_path/'aps.h5'; support=tmp_path/'support.h5'; out=tmp_path/'psds.h5'; "
                         'budget=ResourceBudget(1,128*1024**2)\n'
                         "    with h5py.File(src,'w') as f:\n"
                         '        '
                         "f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=g.radar.wavelength,los_phase_sign=-1,topo_phase_sign=1,xy_crs='EPSG:32650',reference_height_m=h[0],geometry_epoch=0,range_looks=10,azimuth_looks=2,rslc_shape=(20,40),ifg_shape=(10,4))\n"
                         '        for k,z in '
                         "dict(dates=dates.astype('S10'),ifg_pairs=pairs,point_ids=np.arange(n),xy_m=xy[:n],radar_rows=rows[:n],radar_cols=cols[:n],node_model_flag=np.zeros(n,'u1'),node_parameters=np.column_stack((h[:n]-h[0],vel[:n]-vel[0])),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=phase,relative_ifg_phase_rad=relative,height_corrected_ifg_phase_rad=corrected,height_coefficient_rad_per_m=H[:n],velocity_coefficient_rad_per_mm_yr=vcoef,point_ifg_covariance_rad2=Q,temporal_redundancy=np.full(n,len(pairs)-len(dates)+1)).items(): "
                         'f.create_dataset(k,data=z)\n'
                         "    c=APSConfig(1000.,.3,.01,3000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear')\n"
                         '    correct_geodetic_aps(src,aps,config=c,budget=budget)\n'
                         '    # Add a coherent velocity bias to only the raw target DIFF, within the\n'
                         '    # support-agreement threshold. Linked mode must not inherit that bias.\n'
                         "    if ds_observation=='linked':\n"
                         '        for j,f in enumerate(p.source.interferograms):\n'
                         "            arr=np.fromfile(f.diff,dtype='>c8').reshape(10,4)\n"
                         '            arr[rows[n],cols[n]]*=np.exp(1j*.25*vcoef[j]); arr.tofile(f.diff)\n'
                         '    '
                         "prepare_ds_support(p,rows[n:],cols[n:],xy[n:],support,xy_crs='EPSG:32650',range_looks=10,azimuth_looks=2,reference_epoch=ref,phase_aligned=True,phase_sign=1,max_ks=.2,max_mismatch_rad=.2,min_samples=8,min_support_fraction=.5,backend='python',tile_size=2,budget=budget)\n"
                         "    with h5py.File(support) as f: np.testing.assert_array_equal(f['support_status'][:],[0,4]); assert "
                         "f['shp_count'][0]==20\n"
                         '    cfg=ArcFitConfig(12,.5,30.,1.,15.,min_observations=8,min_coherence=.85,min_objective_gap=.01,max_seeds=40)\n'
                         '    '
                         'densify_geodetic(p,src,aps,support,out,config=cfg,max_anchor_distance_m=3000.,neighbors=5,min_anchors=2,budget=budget,ds_observation=ds_observation,linked_epoch_sigma_rad=.05 '
                         "if ds_observation=='linked' else None)\n"
                         '    with h5py.File(out) as f:\n'
                         "        assert f.attrs['ds_accepted_count']==1 and f['point_status'][n]==0 and f['point_status'][n+1]==2\n"
                         "        assert f['temporal_qc_status'][n]==0\n"
                         "        assert f.attrs['ds_observation']==ds_observation\n"
                         "        assert f['point_observation_type'][n]==(1 if ds_observation=='linked' else 0)\n"
                         "        if ds_observation=='linked':\n"
                         '            from pystamps.estimation.linked_observation import LinkedObservationModel\n'
                         '            model=LinkedObservationModel(pairs,len(dates),.05,Q)\n'
                         '            Hlink,_=model.project_geometry(H[n:n+1],cfg.max_abs_node_height_m)\n'
                         '            X=np.column_stack((Hlink[0],vcoef)); C=model.covariance\n'
                         "            np.testing.assert_allclose(f['ds_linked_relative_ifg_covariance_rad2'][:],C)\n"
                         '            '
                         "np.testing.assert_allclose(f['physical_parameter_covariance'][n],np.linalg.inv(X.T@np.linalg.solve(C,X)),rtol=1e-8)\n"
                         '            # The stored observation must be an integer lift of the linked\n'
                         '            # phase, not an integer lift of biased raw target DIFF.\n'
                         '            with h5py.File(support) as sf:\n'
                         "                relative=f['relative_ifg_phase_rad'][n]; reference=wrap(phi[0])\n"
                         "                assert np.max(np.abs(wrap(relative-sf['linked_ifg_rad'][0]+reference)))<1e-6\n"
                         "                assert np.max(np.abs(wrap(relative-sf['diff_wrapped_rad'][0]+reference)))>.01\n"
                         "        assert np.isfinite(f['height_corrected_los_std_mm'][n]).all()\n"
                         "        assert f['height_corrected_los_std_mm'][n,ref]==0.\n"
                         "        assert np.isfinite(f['aps_prediction_std_mm'][n]).all()\n"
                         "        assert np.isnan(f['height_corrected_los_std_mm'][n+1]).all()\n"
                         "        np.testing.assert_allclose(f['physical_parameters'][n],[h[n]-h[0],vel[n]-vel[0]],atol=3e-5)\n"
                         "        np.testing.assert_allclose(f['aps_corrected_los_mm'][n],(vel[n]-vel[0])*day,atol=3e-5)\n"
                         "        np.testing.assert_allclose(f['deformation_model_parameters_mm'][n,0],vel[n]-vel[0],atol=3e-5)\n"
                         "        assert np.isnan(f['aps_corrected_los_mm'][n+1]).all() and f['integer_anchor_count'][n]>=2\n"
                         '    from importlib.util import find_spec\n'
                         "    if find_spec('threadpoolctl') is not None:\n"
                         "        support2=tmp_path/'support_threaded.h5'; out2=tmp_path/'psds_threaded.h5'\n"
                         '        parallel_budget=ResourceBudget(2,128*1024**2)\n'
                         '        # Put both targets in a single tile to exercise simultaneous footprint work.\n'
                         '        '
                         "prepare_ds_support(p,rows[n:],cols[n:],xy[n:],support2,xy_crs='EPSG:32650',range_looks=10,azimuth_looks=2,reference_epoch=ref,phase_aligned=True,phase_sign=1,max_ks=.2,max_mismatch_rad=.2,min_samples=8,min_support_fraction=.5,backend='python',tile_size=10,budget=parallel_budget,parallel_backend='threads')\n"
                         '        '
                         'densify_geodetic(p,src,aps,support2,out2,config=cfg,max_anchor_distance_m=3000.,neighbors=5,min_anchors=2,budget=parallel_budget,ds_observation=ds_observation,linked_epoch_sigma_rad=.05 '
                         "if ds_observation=='linked' else None,parallel_backend='threads')\n"
                         '        for original,updated in ((support,support2),(out,out2)):\n'
                         '            with h5py.File(original) as serial,h5py.File(updated) as parallel:\n'
                         '                assert set(serial)==set(parallel)\n'
                         '                for key in serial:\n'
                         '                    x,y=serial[key][:],parallel[key][:]\n'
                         "                    if x.dtype.kind in 'fc': "
                         'np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-8,equal_nan=True,err_msg=key)\n'
                         '                    else: np.testing.assert_array_equal(x,y,err_msg=key)\n'
                         '    # Metadata mismatch must block reuse, even though axes still agree.\n'
                         "    p.source.rslc_tab.write_text('changed')\n"
                         "    with pytest.raises(ValueError,match='unchanged GAMMA'):\n"
                         '        '
                         "densify_geodetic(p,src,aps,support,tmp_path/'stale.h5',config=cfg,max_anchor_distance_m=3000.,budget=budget)\n"
                         '\n'
                         '\n'
                         'def test_application_new_profile_and_dependencies(tmp_path):\n'
                         '    from pystamps.workflows.application import '
                         'select_steps,task_args,DEPS,NETWORK,APS,SUPPORT,DENSIFY,_validate_research_argv\n'
                         "    assert select_steps('geodetic-psi')[-1]==APS\n"
                         "    assert select_steps('geodetic-psds')[-2:]==(SUPPORT,DENSIFY) and DEPS[DENSIFY]==(NETWORK,APS,SUPPORT)\n"
                         '    '
                         "raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5'},'ds_support':{'input':'points.npz','output':'support.h5','method':'footprint_emi_ks','parallel_backend':'threads','xy_crs':'EPSG:32650','range_looks':10,'azimuth_looks':2,'reference_epoch':0,'phase_aligned':True,'phase_sign':1,'max_ks':.2,'max_mismatch_rad':.3},'geodetic_densification':{'method':'integer_consensus_gls','parallel_backend':'serial','output':'combined.h5','max_anchor_distance_m':3000.,'height_bound_m':12.,'height_step_m':.5,'velocity_bound_mm_yr':30.,'velocity_step_mm_yr':1.,'max_abs_node_height_m':15.},'adaptive_resources':{'work_mib':128}}\n"
                         "    argv,inputs,out=task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path/'gamma'); assert "
                         "argv[0]=='geodetic-support' and argv[argv.index('--estimator')+1]=='emi' and "
                         "argv[argv.index('--parallel-backend')+1]=='threads'; _validate_research_argv(argv)\n"
                         "    argv,inputs,out=task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path/'gamma'); assert "
                         "argv[0]=='geodetic-densify' and argv[argv.index('--parallel-backend')+1]=='serial' and inputs==[tmp_path/x for x "
                         "in ('net.h5','aps.h5','support.h5')]; _validate_research_argv(argv)\n"
                         '\n'
                         '\n'
                         'def test_temporal_integer_loop_gate():\n'
                         '    from pystamps.estimation.correlated_network import TemporalProjector\n'
                         '    from pystamps.workflows.geodetic_densify import checked_temporal_solution\n'
                         '    pairs=np.array([[0,1],[1,2],[0,2]])\n'
                         '    p=TemporalProjector(pairs,np.eye(3),n_epochs=3,reference=0)\n'
                         '    x,r,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.]),min_redundancy=1,max_rms_rad=.5)\n'
                         '    assert ok and dof==1 and rms<1e-12\n'
                         '    np.testing.assert_allclose(x,[0.,1.,3.])\n'
                         '    _,_,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.+2*np.pi]),min_redundancy=1,max_rms_rad=.5)\n'
                         '    assert not ok and rms>2.\n',
 'tests/test_v2_s09.py': '"""S09 parallel task planning, cache concurrency and numerical equivalence."""\n'
                         'from concurrent.futures import ThreadPoolExecutor\n'
                         'from threading import Barrier, get_ident\n'
                         'from importlib.util import find_spec\n'
                         'import numpy as np\n'
                         'import pytest\n'
                         'from pystamps.runtime.resources import ResourceBudget\n'
                         'from pystamps.runtime.parallel import ParallelTasks, plan_parallel\n'
                         'from pystamps.estimation.stochastic import MaskWhitening, ScaledWhitening\n'
                         'from pystamps.phase.geodetic_arc import ArcFitConfig, fit_geodetic_arc\n'
                         'from pystamps.scatterers.multilook_support import link_footprint\n'
                         '\n'
                         '\n'
                         'def test_memory_and_cpu_cap():\n'
                         '    '
                         'p=plan_parallel(ResourceBudget(32,1000),fixed_bytes=100,per_worker_bytes=200,min_shared_bytes=350,max_tasks=100)\n'
                         '    assert 1<=p.workers<=2 and p.remaining_bytes>=350\n'
                         '    '
                         "p=plan_parallel(ResourceBudget(32,1000),fixed_bytes=100,per_worker_bytes=200,min_shared_bytes=350,max_tasks=100,backend='serial')\n"
                         '    assert p.workers==1 and p.remaining_bytes==700\n'
                         '    with pytest.raises(MemoryError): '
                         'plan_parallel(ResourceBudget(1,100),fixed_bytes=10,per_worker_bytes=100,min_shared_bytes=1,max_tasks=1)\n'
                         '    with pytest.raises(ValueError): '
                         "plan_parallel(ResourceBudget(1,100),fixed_bytes=1,per_worker_bytes=10,min_shared_bytes=1,max_tasks=1,backend='invalid')\n"
                         '\n'
                         '\n'
                         'def test_ordered_threads_and_exception_cleanup():\n'
                         "    pytest.importorskip('threadpoolctl')\n"
                         '    '
                         "p=plan_parallel(ResourceBudget(2,1000),fixed_bytes=100,per_worker_bytes=200,min_shared_bytes=100,max_tasks=2,backend='threads')\n"
                         "    if p.workers<2: pytest.skip('two CPUs not available')\n"
                         '    gate=Barrier(2,timeout=10)\n'
                         '    def run(i):\n'
                         '        gate.wait(); return i,get_ident()\n'
                         '    with ParallelTasks(p) as q:\n'
                         '        result=list(q.map(run,[3,1])); assert [x[0] for x in result]==[3,1] and result[0][1]!=result[1][1]\n'
                         "        assert q.metadata()['parallel_blas_threads']==1\n"
                         "    with pytest.raises(RuntimeError,match='not active'): q.map(run,[])\n"
                         "    def fail(i): raise ValueError('worker failure')\n"
                         "    with pytest.raises(ValueError,match='worker failure'):\n"
                         '        with ParallelTasks(p) as q: list(q.map(fail,[0,1]))\n'
                         '    with ParallelTasks(p) as q: assert list(q.map(abs,[-2,-3]))==[2,3]\n'
                         '\n'
                         '\n'
                         'def test_whitening_concurrent_eviction():\n'
                         '    rng=np.random.default_rng(42); t=48; A=rng.normal(size=(t,6)); Q=A@A.T+np.eye(t)*.5\n'
                         '    masks=[rng.random(t)>.2 for _ in range(24)]; masks+=masks[::-1]\n'
                         '    cache=MaskWhitening(Q,max_bytes=8*t*t+1024)\n'
                         '    def factor(mask):\n'
                         '        L,w=cache.factor(mask); np.testing.assert_allclose(L@L.T,Q[np.ix_(mask,mask)],rtol=1e-12,atol=1e-12); '
                         'assert np.isclose(w.sum(),1.)\n'
                         '    with ThreadPoolExecutor(max_workers=4) as e: list(e.map(factor,masks))\n'
                         '    assert 0<cache.bytes<=cache.max_bytes\n'
                         '    assert cache.bytes==sum(L.nbytes+w.nbytes+len(k)+128 for k,(L,w) in cache.cache.items())\n'
                         '\n'
                         '\n'
                         'def test_parallel_arc_and_emi_numeric_equivalence():\n'
                         "    pytest.importorskip('threadpoolctl')\n"
                         '    rng=np.random.default_rng(12); t=36; n=16; h=rng.uniform(-.45,.45,(n,t)); v=rng.uniform(-.7,.7,t)\n'
                         '    params=rng.uniform([-4,-10],[4,10],(n,2)); y=np.angle(np.exp(1j*(h*params[:,0,None]+v*params[:,1,None])))\n'
                         '    y[::3,3]=np.nan; Q=.02*np.eye(t)+.003*np.ones((t,t)); '
                         'cfg=ArcFitConfig(8,.5,20,1,6,min_coherence=.8,min_objective_gap=.01,max_seeds=12)\n'
                         '    z=rng.normal(size=(n,2,10,1))+1j*rng.normal(size=(n,2,10,1)); '
                         'z=z*np.exp(1j*rng.uniform(-np.pi,np.pi,(n,1,1,t)))\n'
                         '    def run(backend):\n'
                         '        cache=MaskWhitening(Q,max_bytes=8*t*t+1024)\n'
                         '        '
                         'plan=plan_parallel(ResourceBudget(2,128*1024**2),fixed_bytes=1024**2,per_worker_bytes=8*1024**2,min_shared_bytes=1024**2,max_tasks=n,backend=backend)\n'
                         '        def arc(i): return fit_geodetic_arc(y[i],h[i],h[i],v,ScaledWhitening(cache,1+i/10),cfg)\n'
                         '        def ds(i): return '
                         "link_footprint(z[i],reference=0,max_ks=1.,min_samples=8,min_support_fraction=.4,backend='python')\n"
                         '        with ParallelTasks(plan) as tasks: return list(tasks.map(arc,range(n))),list(tasks.map(ds,range(n)))\n'
                         "    a,b=run('serial'),run('threads')\n"
                         '    for x,y0 in zip(a[0],b[0]):\n'
                         '        assert x.status==y0.status; np.testing.assert_array_equal(x.integers,y0.integers)\n'
                         '        np.testing.assert_allclose(x.parameters,y0.parameters,atol=1e-10,equal_nan=True)\n'
                         '        np.testing.assert_allclose(x.covariance,y0.covariance,atol=1e-10,equal_nan=True)\n'
                         '    for x,y0 in zip(a[1],b[1]):\n'
                         '        assert x.status==y0.status and x.shp_count==y0.shp_count\n'
                         '        np.testing.assert_allclose(x.phasor,y0.phasor,atol=1e-6,equal_nan=True)\n'
                         '        '
                         'np.testing.assert_allclose([x.model_score,x.dominant_fraction],[y0.model_score,y0.dominant_fraction],atol=1e-10,equal_nan=True)\n'
                         '\n'
                         '\n'
                         'def test_shared_velocity_grid_preserves_every_arc_output():\n'
                         '    from dataclasses import fields,replace\n'
                         '    from pystamps.phase.geodetic_arc import ArcVelocityGrid\n'
                         '    rng=np.random.default_rng(42); t=29; h=rng.uniform(-.45,.45,t); v=rng.uniform(-.7,.7,t)\n'
                         '    cfg=ArcFitConfig(10,.5,20,1,6,min_objective_gap=.01,max_seeds=16)\n'
                         '    need=ArcVelocityGrid.estimate_bytes(t,cfg)\n'
                         '    with pytest.raises(MemoryError): ArcVelocityGrid(v,cfg,work_bytes=need-1)\n'
                         '    grid=ArcVelocityGrid(v,cfg,work_bytes=need)\n'
                         '    assert not grid.rhs.flags.writeable\n'
                         '    white=MaskWhitening(.02*np.eye(t)+.003*np.ones((t,t)))\n'
                         '    for mask in (np.ones(t,bool),rng.random(t)>.2):\n'
                         '        y=np.angle(np.exp(1j*(3.25*h-8.3*v))); y[~mask]=np.nan\n'
                         '        a=fit_geodetic_arc(y,h,h,v,white,cfg); b=fit_geodetic_arc(y,h,h,v,white,cfg,velocity_grid=grid)\n'
                         '        for f in fields(a):\n'
                         '            x,z=np.asarray(getattr(a,f.name)),np.asarray(getattr(b,f.name))\n'
                         "            if x.dtype.kind in 'fc': np.testing.assert_allclose(x,z,rtol=1e-12,atol=1e-12,equal_nan=True)\n"
                         '            else: np.testing.assert_array_equal(x,z)\n'
                         "        with pytest.raises(ValueError,match='does not match'): "
                         'fit_geodetic_arc(y,h,h,v+.01,white,cfg,velocity_grid=grid)\n'
                         "        with pytest.raises(ValueError,match='does not match'): "
                         'fit_geodetic_arc(y,h,h,v,white,replace(cfg,velocity_step_mm_yr=.5),velocity_grid=grid)\n'
                         '\n'
                         '\n'
                         'def test_optional_limiter_fallback(monkeypatch):\n'
                         '    import pystamps.runtime.parallel as mod\n'
                         "    monkeypatch.setattr(mod,'find_spec',lambda name: None)\n"
                         '    opts=dict(fixed_bytes=100,per_worker_bytes=100,min_shared_bytes=100,max_tasks=4)\n'
                         '    plan=plan_parallel(ResourceBudget(4,1000),**opts)\n'
                         "    assert plan.workers==1 and plan.blas_threads==0 and plan.reason=='threadpoolctl_unavailable'\n"
                         '    with ParallelTasks(plan) as tasks: assert list(tasks.map(abs,[-1,-2]))==[1,2]\n'
                         "    with pytest.raises(RuntimeError,match='threadpoolctl'): "
                         "plan_parallel(ResourceBudget(4,1000),**opts,backend='threads')\n",
 'tools/benchmark_geodetic_parallel.py': '#!/usr/bin/env python3\n'
                                         '"""Reproducible S09 serial/outer-thread kernel benchmark, no external SAR data."""\n'
                                         'import argparse\n'
                                         'import json\n'
                                         'from pathlib import Path\n'
                                         'import time\n'
                                         'import numpy as np\n'
                                         'from pystamps.runtime.resources import ResourceBudget\n'
                                         'from pystamps.runtime.parallel import ParallelTasks, plan_parallel\n'
                                         'from pystamps.estimation.stochastic import MaskWhitening\n'
                                         'from pystamps.phase.geodetic_arc import ArcFitConfig, ArcVelocityGrid, fit_geodetic_arc\n'
                                         'from pystamps.phase.geodetic_densify import fit_target, wrap\n'
                                         'from pystamps.scatterers.multilook_support import link_footprint\n'
                                         '\n'
                                         '\n'
                                         'def compare(a,b):\n'
                                         '    """Check every output of numerical dataclasses, including discrete QC."""\n'
                                         '    from dataclasses import fields\n'
                                         '    max_diff=0.\n'
                                         '    for x,y in zip(a,b,strict=True):\n'
                                         '        for f in fields(x):\n'
                                         '            v,w=np.asarray(getattr(x,f.name)),np.asarray(getattr(y,f.name))\n'
                                         "            if v.dtype.kind in 'fc':\n"
                                         '                '
                                         'np.testing.assert_allclose(v,w,rtol=1e-8,atol=1e-7,equal_nan=True,err_msg=f.name)\n'
                                         '                ok=np.isfinite(v)&np.isfinite(w)\n'
                                         '                if ok.any(): max_diff=max(max_diff,float(np.max(np.abs(v[ok]-w[ok]))))\n'
                                         '            else: np.testing.assert_array_equal(v,w,err_msg=f.name)\n'
                                         '    return max_diff\n'
                                         '\n'
                                         '\n'
                                         'def main():\n'
                                         '    p=argparse.ArgumentParser(description=__doc__)\n'
                                         "    p.add_argument('--workers',default='1,2,4,8'); "
                                         "p.add_argument('--repeats',type=int,default=3)\n"
                                         "    p.add_argument('--epochs',type=int,default=245); "
                                         "p.add_argument('--arcs',type=int,default=64)\n"
                                         "    p.add_argument('--targets',type=int,default=24); "
                                         "p.add_argument('--work-mib',type=int,default=1024)\n"
                                         "    p.add_argument('--output'); a=p.parse_args()\n"
                                         "    requested=list(dict.fromkeys(int(x) for x in a.workers.split(',')))\n"
                                         '    if not requested or min(requested)<1 or min(a.repeats,a.arcs,a.targets,a.work_mib)<1 or '
                                         'a.epochs<12:\n'
                                         "        p.error('positive sizes/workers/repeats and at least 12 epochs required')\n"
                                         '    requested=[1]+[x for x in requested if x!=1]\n'
                                         '    rng=np.random.default_rng(20261215); t=a.epochs; n=a.arcs; nd=a.targets\n'
                                         '    h=rng.uniform(-.45,.45,(max(n,nd),t)); v=rng.uniform(-.7,.7,t)\n'
                                         '    truth=rng.uniform([-8.,-25.],[8.,25.],(max(n,nd),2)); Q=.02*np.eye(t)+.003*np.ones((t,t))\n'
                                         '    obs=wrap(h*truth[:,0,None]+v*truth[:,1,None]); obs[::3,3]=np.nan\n'
                                         '    cfg=ArcFitConfig(20.,.5,50.,1.,30.,min_coherence=.85,min_objective_gap=.01,max_seeds=8)\n'
                                         '    nh,nv=cfg.grid_sizes(); grid_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                         '    phases=np.exp(1j*rng.uniform(-np.pi,np.pi,(nd,1,1,t)))\n'
                                         '    amp=rng.uniform(.8,1.2,(nd,2,10,1)); '
                                         "z=(amp*phases+.05*(rng.normal(size=(nd,2,10,t))+1j*rng.normal(size=(nd,2,10,t)))).astype('c8')\n"
                                         '    hr=rng.uniform(-.3,.3,t); reference=wrap(rng.uniform(-.1,.1,t)); '
                                         'ah=np.stack([hr+.01*rng.normal(size=t) for _ in range(3)])\n'
                                         '    ha=np.array([-2.,1.,3.]); av=np.array([-4.,1.,5.]); ar=ah*ha[:,None]+av[:,None]*v\n'
                                         '    raw=wrap(h[:nd]*truth[:nd,0,None]+truth[:nd,1,None]*v+reference); '
                                         'linked=wrap(raw+.01*np.sin(np.arange(t)))\n'
                                         '    match=np.ones(t,bool); match[3]=False\n'
                                         '    cache_bytes=max(8*t*t+1024,16*1024**2)\n'
                                         '    '
                                         "cases=[('arc_fit',n,grid_bytes+256*t+8*t*t),('ds_emi',nd,768*t*t+256*20*t+1024**2),('densify_fit',nd,grid_bytes+256*3*t+8*t*t)]\n"
                                         '    results=[]\n'
                                         '    for kernel,count,worker_bytes in cases:\n'
                                         '        baseline=None; baseline_seconds=None\n'
                                         "        configurations=[(1,False)]+[(w,True) for w in requested] if kernel!='ds_emi' else "
                                         '[(w,False) for w in requested]\n'
                                         '        for workers,cached in configurations:\n'
                                         '            budget=ResourceBudget.detect(cpu_threads=workers,work_bytes=a.work_mib*1024**2)\n'
                                         '            '
                                         'plan=plan_parallel(budget,fixed_bytes=cache_bytes+32*1024**2+(ArcVelocityGrid.estimate_bytes(t,cfg) '
                                         'if cached else '
                                         "0),per_worker_bytes=worker_bytes,min_shared_bytes=1024**2,max_tasks=count,backend='threads')\n"
                                         '            elapsed=[]; last=None\n'
                                         '            for _ in range(a.repeats):\n'
                                         '                white=MaskWhitening(Q,max_bytes=cache_bytes)\n'
                                         '                start=time.perf_counter()\n'
                                         '                grid=ArcVelocityGrid(v,cfg,work_bytes=ArcVelocityGrid.estimate_bytes(t,cfg)) if '
                                         'cached else None\n'
                                         "                if kernel=='arc_fit':\n"
                                         '                    def run(i): return '
                                         'fit_geodetic_arc(obs[i],h[i],h[i],v,white,cfg,work_bytes=grid_bytes,velocity_grid=grid)\n'
                                         "                elif kernel=='ds_emi':\n"
                                         '                    def run(i): return '
                                         "link_footprint(z[i],reference=0,max_ks=1.,min_samples=8,min_support_fraction=.4,backend='python',budget=ResourceBudget(1,worker_bytes))\n"
                                         '                else:\n'
                                         '                    def run(i): return '
                                         'fit_target(raw[i],linked[i],match,reference,h[i],hr,ar,ah,ha,v,white,cfg,reference_height_m=0.,min_anchors=2,max_mismatch_rad=.2,work_bytes=grid_bytes,velocity_grid=grid)\n'
                                         '                with ParallelTasks(plan) as tasks: last=list(tasks.map(run,range(count)))\n'
                                         '                elapsed.append(time.perf_counter()-start)\n'
                                         '            sec=float(np.median(elapsed))\n'
                                         '            if baseline is None: baseline=last; baseline_seconds=sec\n'
                                         '            diff=compare(baseline,last)\n'
                                         '            '
                                         'record=dict(kernel=kernel,velocity_grid_cached=cached,requested_workers=workers,effective_workers=plan.workers,blas_threads=plan.blas_threads,\n'
                                         '                tasks=count,accepted=sum(x.status==0 for x in '
                                         'last),seconds=sec,speedup=baseline_seconds/sec,max_abs_difference=diff)\n'
                                         '            results.append(record); print(json.dumps(record),flush=True)\n'
                                         "    out=dict(epochs=t,repeats=a.repeats,work_mib=a.work_mib,results=results,scope='synthetic "
                                         "compute kernels only; no GAMMA IO or full workflow')\n"
                                         "    if a.output: Path(a.output).write_text(json.dumps(out,indent=2)+'\\n')\n"
                                         '    return 0\n'
                                         '\n'
                                         "if __name__=='__main__': raise SystemExit(main())\n",
 'docs/V2_S09_PARALLEL.md': '# S09: measured outer-task parallelism and shared velocity search tables\n'
                            '\n'
                            'Base: `ccb66cb` (S08). The geodetic-PSI/PSDS numerical model, integer search\n'
                            'bounds, status codes, observation covariance, temporal QC and HDF5 dataset axes\n'
                            'are unchanged. Legacy StaMPS and the native extension are unchanged.\n'
                            '\n'
                            '## Controls\n'
                            '\n'
                            '```yaml\n'
                            'geodetic:\n'
                            '  parallel_backend: serial\n'
                            'ds_support:\n'
                            '  parallel_backend: auto\n'
                            'geodetic_densification:\n'
                            '  parallel_backend: serial\n'
                            'adaptive_resources:\n'
                            '  cpu_threads: 32\n'
                            '  work_mib: 4096\n'
                            '```\n'
                            '\n'
                            '`serial` = one outer worker; `threads` = bounded outer-task thread pool;\n'
                            '`auto` = same pool if optional `threadpoolctl` is available, otherwise serial.\n'
                            'Install the optional dependency in the active environment with\n'
                            "`python -m pip install 'threadpoolctl>=3.2'` (or install package `[parallel]`\n"
                            'extra). Explicit `threads` fails without this dependency. Supported loaded\n'
                            'BLAS/OpenMP runtimes are limited to one inner thread during the compute scope;\n'
                            'HDF5 records `parallel_workers`, `parallel_blas_threads` (0 means uncontrolled),\n'
                            '`parallel_backend`, and `parallel_reason`.\n'
                            '\n'
                            'Concurrency is bounded by the CPU affinity, requested CPU budget, maximum\n'
                            'block/tile task count and conservative estimated kernel/shared workspace.\n'
                            '`work_mib` is not a hard RSS cap. HDF5, SAR reads, memmap creation and output\n'
                            'publication stay on the owner thread. Workers only read prepared NumPy/memmap\n'
                            'arrays, return results in original order, and share a locked whitening cache.\n'
                            'Densification temporal testing and covariance caches remain serial. Do not\n'
                            'run multiple independent `ParallelTasks` scopes concurrently in one Python\n'
                            'process because library thread limits are process-wide. The managed CLI runs\n'
                            'steps in separate processes.\n'
                            '\n'
                            'Both arc workflows reuse the fixed velocity coefficient exponential table\n'
                            'on the full IFG axis. The table has read-only arrays, exact configuration and\n'
                            'coefficient identity checks, and its own reserved workspace. Missing-observation\n'
                            'masks select the appropriate rows. The original standalone estimator remains\n'
                            'available without the table. The height grid remains point-specific.\n'
                            '\n'
                            '## Benchmark\n'
                            '\n'
                            '```bash\n'
                            'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\\n'
                            'python tools/benchmark_geodetic_parallel.py --workers 1,2,4,8,16,32 \\\n'
                            '  --repeats 3 --work-mib 4096 --output parallel-benchmark.json\n'
                            '```\n'
                            '\n'
                            'Checks every numerical and discrete field against the uncached single-worker\n'
                            'reference and reports actual worker count, time, speedup and maximum numeric\n'
                            'difference. Includes shared velocity table construction in timed runs. The\n'
                            'benchmark covers synthetic kernels, not SAR I/O, geometry, APS or full-workflow\n'
                            'throughput. No minimum speedup is required for correctness. Default outer\n'
                            'parallelism is enabled for DS support only: in the development benchmark,\n'
                            'EMI benefited from threads, whereas more threads did not reliably accelerate\n'
                            'arc/anchor search. Choose the fastest settings from real-workflow profiling,\n'
                            'not solely synthetic results. `tools/profile_geodetic.py` remains available.\n'
                            '\n'
                            '## Scope and tests\n'
                            '\n'
                            'Concurrent cache eviction, ordered outputs, exception cleanup, memory/CPU\n'
                            'caps, optional dependency fallback, velocity table identity, serial/threaded\n'
                            'arc and EMI comparisons, and full synthetic GAMMA HDF5 comparisons for both\n'
                            'raw-DIFF and linked-phase modes. Complete repository regression remains a\n'
                            'local check. No new Rust kernel is introduced; integer search and EMI use\n'
                            'the existing S08 implementation. Full DS covariance calibration, adaptive\n'
                            'large-neighborhood SHP, long-series compressed linking, joint APS/deformation\n'
                            'iteration and independent field validation remain separate scientific work.\n'}

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def dirty_paths():
    out=subprocess.check_output(['git','status','--porcelain=v1','-z','--untracked-files=all'],text=True)
    paths=set(); records=iter(out.split('\0'))
    for record in records:
        if not record: continue
        paths.add(record[3:])
        if 'R' in record[:2] or 'C' in record[:2]: paths.add(next(records))
    return paths


def normalized(path):
    return path.read_text(encoding='utf-8').rstrip()+'\n'


def check_fingerprint(path,length,value):
    s=normalized(path); h=2166136261
    for c in s: h=((h^ord(c))*16777619)&0xffffffff
    if len(s)!=length or h!=value: raise RuntimeError(f'base source differs: {path}')
    return s


def replace_checked(s,a,b,count=1):
    if s.count(a)!=count: raise RuntimeError(f'expected {count} occurrences: {a}')
    return s.replace(a,b)



def migrate(root):
    writes=dict(FILES)
    for path,sha in EXPECTED.items():
        if hashlib.sha256(normalized(root/path).encode()).hexdigest()!=sha:
            raise RuntimeError(f'base source differs: {path}')
    yp='pystamps/data/production.yaml'
    yaml=check_fingerprint(root/yp,20942,2422834540)
    for section,mode in [('geodetic','serial'),('ds_support','auto'),('geodetic_densification','serial')]:
        yaml=replace_checked(yaml,'\n'+section+':\n','\n'+section+':\n  parallel_backend: '+mode+'  # serial | threads | auto\n')
    writes[yp]=yaml
    p='pyproject.toml'; toml=check_fingerprint(root/p,2407,3333529088)
    writes[p]=replace_checked(toml,'kriging = ["pyamg>=5.2"]','kriging = ["pyamg>=5.2"]\nparallel = ["threadpoolctl>=3.2"]')
    writes['README.md']=normalized(root/'README.md')+'\n## S09: measured geodetic parallelism\n\nSee [S09 documentation](docs/V2_S09_PARALLEL.md) for bounded DS/arc workers, shared velocity tables, optional parallel dependency and numerical performance benchmarks.\n'
    for path,s in writes.items():
        if (root/path).exists() and path not in EXPECTED and path not in EXTRA:
            raise RuntimeError(f'refusing to overwrite {path}')
        if path.endswith('.py'): ast.parse(s,filename=path)
    import yaml as yaml_module
    raw=yaml_module.safe_load(writes[yp]); assert [raw[k]['parallel_backend'] for k in ('geodetic','ds_support','geodetic_densification')]==['serial','auto','serial']
    import tomllib
    assert tomllib.loads(writes['pyproject.toml'])['project']['optional-dependencies']['parallel']==['threadpoolctl>=3.2']
    for path,s in writes.items():
        p=root/path; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(s.rstrip()+'\n',encoding='utf-8')
    print(f'[MIGRATED] {len(writes)} files',flush=True)
    return set(writes)


def run_logged(cmd,log,env):
    print('\n[RUN]', ' '.join(map(str,cmd)),flush=True)
    with log.open('w',encoding='utf-8') as out:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) as proc:
            for line in proc.stdout: print(line,end='',flush=True); out.write(line)
            code=proc.wait()
    if code: raise RuntimeError(f'command failed ({code}); log: {log}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true',help='commit and push after tests and benchmarks pass')
    ap.add_argument('--resume',action='store_true',help='retest staged migration after a failure')
    ap.add_argument('--benchmark-workers',default='1,2,4,8',help='comma-separated requested outer worker counts')
    args=ap.parse_args()
    requested=[int(w) for w in args.benchmark_workers.split(',')]
    if not requested or min(requested)<1: ap.error('positive benchmark worker counts required')
    os.environ.update(GIT_PAGER='cat',PAGER='cat')
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE):
        raise RuntimeError(f'expected {BRANCH} at {BASE}')
    allowed=set(FILES)|EXTRA; dirty=dirty_paths()-{VERSION}
    if args.resume:
        if not (root/MARKER).is_file() or dirty-allowed or not allowed.issubset(dirty):
            raise RuntimeError(f'cannot resume: missing migration files or unrelated changes: {sorted(dirty-allowed)}')
    elif dirty or git('diff','--cached','--name-only'):
        raise RuntimeError(f'clean tree and index required (except unstaged generated version): {sorted(dirty)}')
    env=os.environ.copy(); env.update(PYSTAMPS_TEST_PYTHON=sys.executable,PYO3_PYTHON=sys.executable,
        PYSTAMPS_REQUIRE_NATIVE_KS='1',PYSTAMPS_REQUIRE_NATIVE_GEODETIC='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONPATH=str(root)+os.pathsep+env.get('PYTHONPATH',''))
    logs=root.parent/('pystamps-v2-s09-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    # Install only the small optional thread limiter if missing; no environment recreation.
    if subprocess.run([sys.executable,'-c','import threadpoolctl'],env=env).returncode:
        run_logged([sys.executable,'-m','pip','install','threadpoolctl>=3.2'],logs/'parallel-dependency.log',env)
    run_logged([sys.executable,'-c','import threadpoolctl; from pystamps.kernels import _stage2_native as n; assert callable(n.sparse_integer_top2_pairs); assert callable(n.ks_distance_sorted_rows); print(threadpoolctl.__version__,n.__file__)'],logs/'environment.log',env)
    changed=dirty if args.resume else migrate(root)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s09.py','-v'],logs/'parallel-tests.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s09-test-') as tmp:
        cfg=Path(tmp)/'pystamps.yaml'; run_logged([sys.executable,'-m','pystamps.cli','-g',str(cfg)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(cfg),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psds}\ngeodetic: {parallel_backend: threads}\nds_support: {parallel_backend: auto}\ngeodetic_densification: {parallel_backend: serial}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        for command in ('geodetic-arcs','geodetic-support','geodetic-densify'):
            run_logged([sys.executable,'-m','pystamps.cli',command,'--help'],logs/(command+'-help.log'),env)
    run_logged(['cargo','test','--release','--workspace','--','--test-threads=1'],logs/'rust.log',env)
    if env.get('PYSTAMPS_GOLDEN_ROOT'):
        run_logged(['cargo','test','--release','-p','pystamps-core','--lib','validation_stage1','--','--ignored','--test-threads=1'],logs/'golden.log',env)
    else: print('[BLOCKED] External Golden dataset not configured',flush=True)
    run_logged([sys.executable,'tools/benchmark_geodetic_parallel.py','--workers',args.benchmark_workers,'--repeats','3','--output',str(logs/'parallel-benchmark.json')],logs/'parallel-benchmark.log',env)
    bench=json.loads((logs/'parallel-benchmark.json').read_text(encoding='utf-8'))
    assert {x['kernel'] for x in bench['results']}=={'arc_fit','ds_emi','densify_fit'}
    for kernel in ('arc_fit','ds_emi','densify_fit'):
        best=min((x for x in bench['results'] if x['kernel']==kernel),key=lambda x:x['seconds'])
        print('[BENCHMARK_BEST]',json.dumps(best),flush=True)
    print('[BLOCKED] Real DePSI/GAMMA precision and full-workflow performance equivalence not measured',flush=True)
    unexpected=dirty_paths()-changed-{VERSION}
    if unexpected: raise RuntimeError(f'unexpected changes: {sorted(unexpected)}')
    if git('diff','--name-only','--',*sorted(changed)):
        raise RuntimeError('migration files changed after staging; inspect before resume')
    run_logged(['git','diff','--cached','--check'],logs/'final-diff-check.log',env)
    print('[PASS] Available tests and parallel kernel benchmark; logs:',logs,flush=True)
    if args.push:
        subprocess.run(['git','--no-pager','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','perf: bound geodetic task parallelism and reuse velocity phase grids'],check=True)
        commit=git('rev-parse','--short','HEAD'); print('[COMMITTED]',commit,flush=True)
        result=subprocess.run(['git','push','origin',BRANCH],check=False)
        if result.returncode:
            print(f'[PUSH_PENDING] Local commit {commit} is intact; retry: git push origin {BRANCH}',flush=True)
            raise SystemExit(result.returncode)
        print('[PUSHED]',commit,flush=True)
        print('[NEXT] real-data end-to-end profiling and independent validation; full DS covariance, larger-neighborhood SHP, compressed linking and coupled corrections remain; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__': main()
