#!/usr/bin/env python3
"""S05: correlated temporal screening, conditional phase covariance and APS caching.

Guarded migration from 024a998; preserve the StaMPS production numerical path.
Run inside the existing local repository. Tests gate commit/push.
"""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import time

BASE='024a998'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S05_QUALITY_PRECISION.md'
VERSION='pystamps/_version.py'

FILES = {'docs/V2_S05_QUALITY_PRECISION.md': '# S05: temporal hypothesis tests, conditional precision and performance '
                                     'profiling\n'
                                     '\n'
                                     'Base `024a998`. The established StaMPS-SBAS production and native kernels '
                                     'are\n'
                                     'unchanged. This migration adds scientific screening to the S02 and S04\n'
                                     'research workflows, propagates conditional precision through '
                                     'residual-height\n'
                                     'subtraction, and caches the S03 actual-date temporal residual operator.\n'
                                     '\n'
                                     '## Correlated integer-hypothesis diagnostics\n'
                                     '\n'
                                     'For one spatially referenced point, the null observation model is\n'
                                     '\n'
                                     '```\n'
                                     'y = D*x + h*delta_height + (h-h_ref)*reference_height + noise\n'
                                     'Cov(noise) = 2*Q_point\n'
                                     '```\n'
                                     '\n'
                                     '`D` is the directed temporal incidence matrix. `x` is an arbitrary '
                                     'acquisition\n'
                                     'phase history, not a linear deformation constraint. After subtracting the\n'
                                     'known reference-height contribution, the temporal closure basis is obtained\n'
                                     'by Cholesky whitening and SVD. The unknown residual-height column is '
                                     'projected\n'
                                     'out as a rank-one update. Missing IFGs are handled using the actual mask;\n'
                                     'the closure basis and column norms are cached within a byte budget.\n'
                                     '\n'
                                     'The global whitened residual sum of squares is compared with the chi-square\n'
                                     'null distribution using residual-space rank. For failed null models, the\n'
                                     'finite set of additive single-IFG integer alternatives is enumerated. The\n'
                                     'best alternative must pass a Bonferroni-adjusted one-coordinate improvement\n'
                                     'test, have sufficient objective separation from the runner-up, and leave an\n'
                                     'acceptable global residual. A triangle with equal alternatives is '
                                     'ambiguous.\n'
                                     'An epoch-consistent integer shift is unobservable by this test. Multi-error\n'
                                     'hypotheses and full spatial DePSI MHT adaptation are not implemented here.\n'
                                     'These are conditional diagnostics after data-dependent selection, not\n'
                                     'calibrated integer-fix probabilities. No integer alternative is applied.\n'
                                     '\n'
                                     'In `network_adjustment` and `geodetic_densification`:\n'
                                     '\n'
                                     '```yaml\n'
                                     'temporal_qc: diagnose          # off | diagnose | reject\n'
                                     'temporal_alpha: 0.01\n'
                                     'temporal_max_cycles: 2\n'
                                     'temporal_min_gap: 9.0\n'
                                     '```\n'
                                     '\n'
                                     '`diagnose` records the test and preserves the existing acceptance policy.\n'
                                     '`reject` excludes an entire nonpassing control point before joint physical\n'
                                     'GLS (S02), or excludes a nonpassing DS target before temporal inversion\n'
                                     '(S04). `off` disables the new tests. The spatial reference is not tested.\n'
                                     'S04 continues to use its original temporal RMS and redundancy gates as '
                                     'well.\n'
                                     'The output records status, residual degrees of freedom, candidate IFG '
                                     'index,\n'
                                     'additive candidate cycles, diagnostic p-value, and candidate separation.\n'
                                     'Use `reject` only after calibrating the covariance on representative data.\n'
                                     '\n'
                                     '## Conditional uncertainty\n'
                                     '\n'
                                     'For fixed integer and observation choices, known reference height, and the\n'
                                     'specified observation covariance, write `A=[h,v]`, `Cpar=Cov(beta_hat)`,\n'
                                     '`C=Cov(y)`, and `P` for the actual reference-connected temporal GLS '
                                     'operator.\n'
                                     'For BLUE, `Cov(y,beta_hat)=A*Cpar`; this also holds for a marginal point '
                                     'block\n'
                                     'of the joint shared-reference fit. The diagonal of the pre-APS temporal\n'
                                     'phase covariance is calculated as\n'
                                     '\n'
                                     '```\n'
                                     'diag(P C P.T) + (P h)^2 * Cpar[0,0]\n'
                                     '    - 2 * (P h) * (P A Cpar[:,0])\n'
                                     '```\n'
                                     '\n'
                                     'The cross term avoids treating an estimated height and the observations\n'
                                     'from which it was fitted as independent. The reference epoch and point\n'
                                     'are exact zero by definition. Unconnected epochs remain NaN.\n'
                                     '\n'
                                     'S02 adds `acquisition_phase_variance_rad2`. S03 and S04 add\n'
                                     '`height_corrected_los_std_mm` and `aps_prediction_std_mm`. Historical '
                                     'inputs\n'
                                     'without the new S02 variance carry NaN for the corresponding pre-APS\n'
                                     'standard deviations. No sum of these separate variances is reported as\n'
                                     'final corrected LOS precision. Their cross covariance, integer selection,\n'
                                     'APS parameter calibration, orbit and geometry uncertainty are not modeled.\n'
                                     'The existing physical parameter covariance remains conditional; the final\n'
                                     'APS-corrected deformation model is still a descriptive OLS fit.\n'
                                     '\n'
                                     '## Performance\n'
                                     '\n'
                                     '`APSResidualProjector` caches the local-linear temporal smoothing operator\n'
                                     'and deformation fit by exact observation mask. It uses the same dates,\n'
                                     'Gaussian bandwidth, rank and temporal support checks as S03. Both S03 and\n'
                                     'S04 use the cached implementation. This does not change the APS spatial\n'
                                     'model or accelerate its kriging loop. In a single-thread synthetic '
                                     'benchmark\n'
                                     'with 100 points and 245 acquisitions sharing a missing pattern, the\n'
                                     'uncached and cached outputs differed by less than 1e-14 radians. Runtime\n'
                                     'measurements are environment-specific and not whole-pipeline speedups.\n'
                                     '\n'
                                     'On an actual Linux/WSL project, run a new work directory or explicitly\n'
                                     'request `--rerun` for a controlled benchmark. For example:\n'
                                     '\n'
                                     '```bash\n'
                                     'python tools/profile_geodetic.py /path/to/pystamps.yaml \\\n'
                                     '  --step arcs.estimate --step network.adjust --step corrections.aps \\\n'
                                     '  --step ds.support --step points.densify \\\n'
                                     '  --log-dir /path/to/profile_s05 --rerun\n'
                                     '```\n'
                                     '\n'
                                     "GNU time records each step's elapsed time, user/system CPU time, maximum\n"
                                     'RSS, faults and filesystem I/O counters. The report records commit, config\n'
                                     'hash, output logs and whether a step was skipped. Maximum RSS is not the\n'
                                     'sum of simultaneously resident memory across all worker processes. A cached\n'
                                     'skip is not a valid performance benchmark. No profiling results from real\n'
                                     'GAMMA projects or independent geodetic accuracy data are claimed by this\n'
                                     'migration. Those are release acceptance gates.\n',
 'pystamps/estimation/aps_temporal_cache.py': '"""Reusable actual-date APS residual operator by observation mask.\n'
                                              '\n'
                                              'Algebraically equivalent to S03 OLS + Gaussian local-linear '
                                              'residual smoothing.\n'
                                              'Bound the mask cache explicitly. No change in temporal bandwidth or '
                                              'model.\n'
                                              '"""\n'
                                              'from collections import OrderedDict\n'
                                              'import numpy as np\n'
                                              '\n'
                                              '\n'
                                              'class APSResidualProjector:\n'
                                              '    def __init__(self, dates, reference, design, config, *, '
                                              'cache_bytes=32*1024**2):\n'
                                              '        '
                                              "self.day=(np.asarray(dates,dtype='datetime64[D]')-np.datetime64(dates[reference],'D')).astype('int64').astype(float)\n"
                                              '        self.A=np.asarray(design,dtype=float); self.ref=reference; '
                                              'self.cfg=config\n'
                                              '        if self.A.ndim!=2 or len(self.day)!=len(self.A) or not '
                                              'np.isfinite(self.A).all() or cache_bytes<0: raise '
                                              "ValueError('invalid temporal APS projector')\n"
                                              '        self.cache_bytes=cache_bytes; self.cache=OrderedDict(); '
                                              'self.bytes=0\n'
                                              '\n'
                                              '    def _operator(self, mask):\n'
                                              '        key=mask.tobytes()\n'
                                              '        if key in self.cache:\n'
                                              '            v=self.cache.pop(key); self.cache[key]=v; return v\n'
                                              '        ix=np.flatnonzero(mask); good=ix!=self.ref; '
                                              'X=self.A[ix][good]\n'
                                              '        if '
                                              'good.sum()<max(self.cfg.min_observations,self.A.shape[1]+1) or '
                                              'np.linalg.matrix_rank(X)!=X.shape[1]: return None\n'
                                              '        # Construct local-linear rows using the same weighted '
                                              'design as S03.\n'
                                              '        S=np.zeros((len(ix),len(ix))); '
                                              'supported=np.zeros(len(ix),bool)\n'
                                              '        day=self.day[ix]\n'
                                              '        for i in range(len(ix)):\n'
                                              '            dx=day-day[i]; use=np.abs(dx)<=3*self.cfg.smooth_days\n'
                                              '            if use.sum()<self.cfg.temporal_min_samples: continue\n'
                                              '            d=dx[use]/self.cfg.smooth_days; w=np.exp(-.5*d*d); '
                                              'B=np.column_stack((np.ones(len(d)),d)); BW=B*np.sqrt(w[:,None])\n'
                                              '            if np.linalg.matrix_rank(BW)<2: continue\n'
                                              '            S[i,use]=np.linalg.pinv(BW)[0]*np.sqrt(w); '
                                              'supported[i]=True\n'
                                              '        ref=int(np.flatnonzero(ix==self.ref)[0])\n'
                                              '        if not supported[ref]: return None\n'
                                              '        P=np.linalg.pinv(X); value=(ix,good,P,S,supported,ref)\n'
                                              '        size=sum(z.nbytes for z in value if '
                                              'isinstance(z,np.ndarray))\n'
                                              '        while self.cache and self.bytes+size>self.cache_bytes:\n'
                                              '            _,v=self.cache.popitem(last=False); '
                                              'self.bytes-=sum(z.nbytes for z in v if isinstance(z,np.ndarray))\n'
                                              '        if size<=self.cache_bytes: self.cache[key]=value; '
                                              'self.bytes+=size\n'
                                              '        return value\n'
                                              '\n'
                                              '    def apply(self,y):\n'
                                              '        y=np.asarray(y,dtype=float); out=np.full_like(y,np.nan)\n'
                                              "        if y.shape!=(len(self.day),): raise ValueError('invalid "
                                              "temporal APS observations')\n"
                                              '        if not np.isfinite(y[self.ref]) or abs(y[self.ref])>1e-6: '
                                              'return out\n'
                                              '        op=self._operator(np.isfinite(y))\n'
                                              '        if op is None: return out\n'
                                              '        ix,good,P,S,supported,ref=op\n'
                                              '        r=y[ix]-self.A[ix]@(P@y[ix][good]); high=r-S@r\n'
                                              '        out[ix[supported]]=high[supported]-high[ref]; '
                                              'out[self.ref]=0.\n'
                                              '        return out\n',
 'pystamps/estimation/phase_uncertainty.py': '"""Conditional covariance propagation through residual-height '
                                             'subtraction.\n'
                                             '\n'
                                             'For fixed integer/observation selection and known reference height, '
                                             'BLUE gives\n'
                                             'Cov(y_i, beta_i) = A_i Cov(beta_i) even when beta_i was estimated '
                                             'jointly with\n'
                                             'other points and shared reference noise. This cross term is '
                                             'essential when the\n'
                                             'estimated height is subtracted from the same observation vector.\n'
                                             '"""\n'
                                             'import numpy as np\n'
                                             '\n'
                                             '\n'
                                             'def propagated_phase_diagonal(P, base_variance, height, velocity, '
                                             'parameter_covariance):\n'
                                             '    """Diagonal of P Cov(y-h*h_hat) P.T without materializing dense '
                                             'covariance.\n'
                                             '\n'
                                             '    base_variance = diag(P Cov(y) P.T); A=[height,velocity]. The '
                                             'covariance of\n'
                                             '    the two-parameter BLUE must be for the same unselected linear '
                                             'model and\n'
                                             '    masks used in the solve. No APS, integer, orbit or geometry '
                                             'uncertainty.\n'
                                             '    """\n'
                                             '    P=np.asarray(P,dtype=float); '
                                             'base=np.asarray(base_variance,dtype=float)\n'
                                             '    h=np.asarray(height,dtype=float); '
                                             'v=np.asarray(velocity,dtype=float); '
                                             'C=np.asarray(parameter_covariance,dtype=float)\n'
                                             '    if P.ndim!=2 or base.shape!=(P.shape[0],) or '
                                             'h.shape!=(P.shape[1],) or v.shape!=h.shape or C.shape!=(2,2) or not '
                                             'all(np.isfinite(x).all() for x in (P,base,h,v,C)) or not '
                                             'np.allclose(C,C.T,rtol=1e-9,atol=1e-12) or np.any(base<0) or '
                                             'np.linalg.eigvalsh(C)[0]<-1e-10*max(1.,np.linalg.norm(C)):\n'
                                             "        raise ValueError('invalid conditional covariance propagation "
                                             "inputs')\n"
                                             '    ph=P@h; pv=P@v; cross=ph*C[0,0]+pv*C[1,0]\n'
                                             '    result=base+ph*ph*C[0,0]-2*ph*cross\n'
                                             '    '
                                             'tol=1e-9*max(1.,float(np.max(base+np.abs(ph*ph*C[0,0])+2*np.abs(ph*cross),initial=0)))\n'
                                             "    if np.any(result<-tol): raise ValueError('inconsistent "
                                             "conditional parameter/observation covariance')\n"
                                             '    return np.maximum(result,0.)\n',
 'pystamps/estimation/temporal_hypothesis.py': '"""Correlated temporal-network screening of single-IFG integer '
                                               'alternatives.\n'
                                               '\n'
                                               'The null model includes arbitrary acquisition phase and an unknown '
                                               'residual\n'
                                               'height. Thus non-linear deformation is not rejected merely for '
                                               'being non-linear.\n'
                                               'Epoch-consistent integer shifts are in the null space and cannot '
                                               'be detected.\n'
                                               'Probabilities are model diagnostics conditional on the supplied '
                                               'covariance and\n'
                                               'observation set, not certified after the spatial integer '
                                               'selection.\n'
                                               '"""\n'
                                               'from collections import OrderedDict\n'
                                               'from dataclasses import dataclass\n'
                                               'import numpy as np\n'
                                               'from scipy.linalg import cholesky, solve_triangular, svd\n'
                                               'from scipy.stats import chi2\n'
                                               '\n'
                                               '\n'
                                               '@dataclass(frozen=True, slots=True)\n'
                                               'class TemporalHypothesis:\n'
                                               '    status: int  # 0 null passes; 1 unique single-cycle '
                                               'alternative; 2 failed/ambiguous; 3 no redundancy\n'
                                               '    dof: int\n'
                                               '    objective: float\n'
                                               '    p_value: float\n'
                                               '    candidate_ifg: int\n'
                                               '    candidate_cycles: int  # additive correction, never applied '
                                               'here\n'
                                               '    improvement: float\n'
                                               '    gap: float\n'
                                               '    alternative_p: float\n'
                                               '\n'
                                               '\n'
                                               'class TemporalHypothesisTest:\n'
                                               '    def __init__(self, pairs, covariance, *, n_epochs, alpha=.01, '
                                               'max_cycles=2,\n'
                                               '                 min_gap=9., cache_bytes=64*1024**2):\n'
                                               '        e=np.asarray(pairs); Q=np.asarray(covariance,dtype=float)\n'
                                               "        if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' "
                                               'or not len(e) or n_epochs<2 or np.any(e<0) or np.any(e>=n_epochs) '
                                               'or np.any(e[:,0]==e[:,1]):\n'
                                               "            raise ValueError('invalid directed temporal network')\n"
                                               '        if Q.shape!=(len(e),len(e)) or not np.isfinite(Q).all() or '
                                               'not np.allclose(Q,Q.T,rtol=1e-10,atol=1e-12): raise '
                                               "ValueError('invalid covariance')\n"
                                               '        if not 0<alpha<1 or type(max_cycles) is not int or not '
                                               '1<=max_cycles<=16 or not np.isfinite(min_gap) or min_gap<0 or '
                                               "cache_bytes<0: raise ValueError('invalid hypothesis controls')\n"
                                               '        '
                                               'self.D=(e[:,1,None]==np.arange(n_epochs)).astype(float)-(e[:,0,None]==np.arange(n_epochs)).astype(float)\n'
                                               '        self.Q=Q; self.alpha=alpha; self.max_cycles=max_cycles; '
                                               'self.min_gap=min_gap\n'
                                               '        self.cache=OrderedDict(); self.cache_bytes=cache_bytes; '
                                               'self.bytes=0\n'
                                               '\n'
                                               '    def _basis(self, mask):\n'
                                               '        key=mask.tobytes()\n'
                                               '        if key in self.cache:\n'
                                               '            val=self.cache.pop(key); self.cache[key]=val; return '
                                               'val\n'
                                               '        ix=np.flatnonzero(mask); n=len(ix)\n'
                                               '        if n==0: return ix,np.empty((0,0)),np.empty(0),0.\n'
                                               '        L=cholesky(self.Q[np.ix_(ix,ix)],lower=True)\n'
                                               '        W=solve_triangular(L,np.eye(n),lower=True)\n'
                                               '        '
                                               'U,s,_=svd(W@self.D[ix],full_matrices=True,check_finite=False)\n'
                                               '        '
                                               'rank=int(np.count_nonzero(s>max(self.D.shape)*np.finfo(float).eps*s[0])) '
                                               'if len(s) and s[0]>0 else 0\n'
                                               '        B=U[:,rank:].T@W  # independent unit-variance closure '
                                               'coordinates\n'
                                               '        norm2=np.einsum("ij,ij->j",B,B); '
                                               'fnorm=float(np.sqrt(norm2.sum()))\n'
                                               '        val=(ix,B,norm2,fnorm); '
                                               'size=ix.nbytes+B.nbytes+norm2.nbytes\n'
                                               '        while self.cache and self.bytes+size>self.cache_bytes:\n'
                                               '            _,old=self.cache.popitem(last=False); '
                                               'self.bytes-=old[0].nbytes+old[1].nbytes+old[2].nbytes\n'
                                               '        if size<=self.cache_bytes: self.cache[key]=val; '
                                               'self.bytes+=size\n'
                                               '        return val\n'
                                               '\n'
                                               '    def test(self, relative, height, reference_height, '
                                               'reference_height_m):\n'
                                               '        y=np.asarray(relative,dtype=float); '
                                               'h=np.asarray(height,dtype=float); '
                                               'hr=np.asarray(reference_height,dtype=float)\n'
                                               '        if y.shape!=(len(self.Q),) or h.shape!=y.shape or '
                                               'hr.shape!=y.shape or not np.isfinite(h).all() or not '
                                               'np.isfinite(hr).all() or not np.isfinite(reference_height_m): '
                                               "raise ValueError('invalid phase/height model')\n"
                                               '        ix,B,norm2,fnorm=self._basis(np.isfinite(y)); dof=len(B)\n'
                                               '        if not dof: return '
                                               'TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)\n'
                                               "        # Project out the target's unknown differential height "
                                               'after removing\n'
                                               '        # the known reference-height contribution. No dense '
                                               'per-point QR/SVD.\n'
                                               '        z=y[ix]-(h[ix]-hr[ix])*reference_height_m\n'
                                               '        q=B@h[ix]; qnorm=np.linalg.norm(q); r=B@z\n'
                                               '        gradient=B.T@r\n'
                                               '        if qnorm>1e-10*max(1.,fnorm*np.linalg.norm(h[ix])):\n'
                                               '            a=q/qnorm; cross=B.T@a; ar=float(a@r)\n'
                                               '            r=r-a*ar; gradient-=cross*ar; '
                                               'norm2=np.maximum(0.,norm2-cross*cross); dof-=1\n'
                                               '        if dof<=0: return '
                                               'TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)\n'
                                               '        obj=float(r@r); p=float(chi2.sf(obj,dof))\n'
                                               '        if p>=self.alpha: return '
                                               'TemporalHypothesis(0,dof,obj,p,-1,0,0.,np.nan,np.nan)\n'
                                               '        # Single-error integer hypotheses; all detectable IFGs and '
                                               'all bounded\n'
                                               '        # signed cycles are compared. No changes to the observed '
                                               'phase are made.\n'
                                               '        '
                                               'detectable=norm2>1e-10*max(1.,float(norm2.max(initial=0)))\n'
                                               '        '
                                               'cycles=np.r_[np.arange(-self.max_cycles,0),np.arange(1,self.max_cycles+1)]\n'
                                               '        d=2*np.pi*cycles[:,None]; '
                                               'improvements=-2*d*gradient[None,:]-d*d*norm2[None,:]\n'
                                               '        improvements[:,~detectable]=-np.inf\n'
                                               '        flat=improvements.ravel(); j=int(np.argmax(flat)); '
                                               'best=float(flat[j])\n'
                                               '        if not np.isfinite(best) or best<=0: return '
                                               'TemporalHypothesis(2,dof,obj,p,-1,0,best,np.nan,np.nan)\n'
                                               '        row,col=np.unravel_index(j,improvements.shape); '
                                               'flat[j]=-np.inf\n'
                                               '        runner=float(flat.max()); gap=best-max(0.,runner); '
                                               'alt=float(chi2.sf(max(0.,obj-best),dof))\n'
                                               '        # The chi-square(1) bound comes from the unrestricted '
                                               'one-coordinate\n'
                                               '        # shift test. Bonferroni across tested IFGs, not across '
                                               'correlated cycles.\n'
                                               '        '
                                               'threshold=float(chi2.isf(self.alpha/max(1,int(detectable.sum())),1))\n'
                                               '        unique=best>=threshold and gap>=self.min_gap and '
                                               'alt>=self.alpha\n'
                                               '        return TemporalHypothesis(1 if unique else '
                                               '2,dof,obj,p,int(ix[col]),int(cycles[row]),best,gap,alt)\n',
 'tests/test_v2_s05.py': 'import itertools\n'
                         'import numpy as np\n'
                         'import pytest\n'
                         'from scipy.linalg import block_diag\n'
                         'from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest\n'
                         'from pystamps.estimation.correlated_network import TemporalProjector,joint_physical_gls\n'
                         'from pystamps.estimation.phase_uncertainty import propagated_phase_diagonal\n'
                         'from pystamps.estimation.aps_temporal_cache import APSResidualProjector\n'
                         'from pystamps.corrections.atmosphere.geodetic_aps import '
                         'APSConfig,deformation_design,temporal_atmosphere_residual\n'
                         '\n'
                         '\n'
                         'def test_temporal_hypotheses_correlated_missing_and_nonlinear():\n'
                         '    rng=np.random.default_rng(42); ne=7; '
                         'e=np.array(list(itertools.combinations(range(ne),2))); t=len(e)\n'
                         '    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T)\n'
                         '    h=rng.uniform(-.3,.3,t); hr=h+.03*rng.normal(size=t)\n'
                         '    x=np.array([0.,-3.,6.,20.,-3.,.1,2.3]); rh=2.; y=D@x+h*3.1+(h-hr)*rh\n'
                         '    y[3]=np.nan; test=TemporalHypothesisTest(e,Q,n_epochs=ne)\n'
                         '    assert test.test(y,h,hr,rh).status==0\n'
                         '    y[5]+=2*np.pi\n'
                         '    z=test.test(y,h,hr,rh)\n'
                         '    assert z.status==1 and z.candidate_ifg==5 and z.candidate_cycles==-1 and '
                         'z.alternative_p>.99\n'
                         '    assert z.dof==t-1-(ne-1)-1 and z.p_value<1e-8\n'
                         '    # A full epoch integer shift is unobservable by temporal closure.\n'
                         '    y[5]-=2*np.pi; y+=2*np.pi*D[:,2]\n'
                         '    assert test.test(y,h,hr,rh).status==0\n'
                         '    assert len(test.cache)==1\n'
                         '\n'
                         '\n'
                         'def test_triangle_ambiguous_and_tree_untestable():\n'
                         '    e=np.array([[0,1],[1,2],[0,2]]); y=np.array([0.,0.,2*np.pi]); h=np.zeros(3)\n'
                         '    z=TemporalHypothesisTest(e,.01*np.eye(3),n_epochs=3).test(y,h,h,0.)\n'
                         '    assert z.status==2 and z.gap<1e-8\n'
                         '    z=TemporalHypothesisTest(e[:2],.01*np.eye(2),n_epochs=3).test(y[:2],h[:2],h[:2],0.)\n'
                         '    assert z.status==3\n'
                         '\n'
                         '\n'
                         'def test_height_subtraction_covariance_matches_full_linear_propagation():\n'
                         '    rng=np.random.default_rng(14); ne=6; '
                         'e=np.array(list(itertools.combinations(range(ne),2))); t=len(e)\n'
                         '    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.01*np.eye(t)+.02*D@D.T\n'
                         '    h=rng.uniform(-.3,.3,t); v=D@np.arange(ne)*.3; good=np.ones(t,bool);good[2]=False\n'
                         '    h1=h[good]; v1=v[good]; A=np.column_stack((h1,v1)); C=Q[np.ix_(good,good)]; '
                         'W=np.linalg.inv(C); G=np.linalg.solve(A.T@W@A,A.T@W); Cpar=G@C@G.T\n'
                         '    B=D[good,1:]; P=np.linalg.solve(B.T@W@B,B.T@W); '
                         'T=P@(np.eye(good.sum())-np.outer(h1,G[0])); expected=np.diag(T@C@T.T)\n'
                         '    got=propagated_phase_diagonal(P,np.diag(P@C@P.T),h1,v1,Cpar)\n'
                         '    np.testing.assert_allclose(got,expected,rtol=1e-9,atol=1e-12)\n'
                         '    y=A@np.array([2.,-3.]); obs=np.full(t,np.nan);obs[good]=y\n'
                         '    projector=TemporalProjector(e,Q,n_epochs=ne,reference=0); projector.solve(obs)\n'
                         '    '
                         'np.testing.assert_allclose(projector.conditional_variance(obs,h,v,Cpar),np.r_[0.,expected],atol=1e-11)\n'
                         '    assert '
                         'np.all(projector.conditional_variance(obs,h,v,Cpar,spatial_reference=True)==0)\n'
                         '\n'
                         '\n'
                         'def test_joint_shared_reference_covariance_propagation():\n'
                         '    rng=np.random.default_rng(91); ne=5; '
                         'e=np.array(list(itertools.combinations(range(ne),2))); t=len(e); n=4\n'
                         '    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.01*np.eye(t)+.02*D@D.T; '
                         'H=rng.uniform(-.3,.3,(n,t)); v=D@np.arange(ne)*.3\n'
                         '    y=rng.normal(size=(n,t));y[0]=0.;y[1,2]=np.nan;y[2,4]=np.nan\n'
                         '    '
                         'fit=joint_physical_gls(y,H,v,Q,reference=0,reference_height_m=2.,min_observations=5)\n'
                         '    ix=[np.flatnonzero(np.isfinite(y[i])) for i in range(1,n)]\n'
                         '    X=block_diag(*[np.column_stack((H[i,a],v[a])) for i,a in enumerate(ix,1)])\n'
                         '    C=np.block([[Q[np.ix_(a,b)]*(1+(i==j)) for j,b in enumerate(ix)] for i,a in '
                         'enumerate(ix)]); W=np.linalg.inv(C); G=np.linalg.solve(X.T@W@X,X.T@W)\n'
                         '    offset=0\n'
                         '    for i,a in enumerate(ix,1):\n'
                         '        obs=np.zeros((len(a),len(C))); '
                         'obs[:,offset:offset+len(a)]=np.eye(len(a));offset+=len(a)\n'
                         '        W_i=np.linalg.inv(2*Q[np.ix_(a,a)]); B=D[a,1:]; '
                         'P=np.linalg.solve(B.T@W_i@B,B.T@W_i)\n'
                         '        R=P@(obs-np.outer(H[i,a],G[2*(i-1)])); expect=np.diag(R@C@R.T)\n'
                         '        pr=TemporalProjector(e,2*Q,n_epochs=ne,reference=0)\n'
                         '        '
                         'np.testing.assert_allclose(pr.conditional_variance(y[i],H[i],v,fit.covariance[i]),np.r_[0.,expect],atol=1e-10)\n'
                         '\n'
                         '\n'
                         'def test_cached_aps_operator_matches_original_with_missing_and_irregular_dates():\n'
                         '    rng=np.random.default_rng(17); '
                         "dates=np.datetime64('2019-01-01')+np.cumsum(rng.integers(10,31,45)).astype('timedelta64[D]'); "
                         'ref=8\n'
                         '    '
                         'cfg=APSConfig(1000,.4,.01,5000,smooth_days=95,min_observations=9,temporal_min_samples=4)\n'
                         "    A,_=deformation_design(dates,ref,'linear_annual'); "
                         'P=APSResidualProjector(dates,ref,A,cfg,cache_bytes=1024**2)\n'
                         '    for i in range(12):\n'
                         '        '
                         'y=rng.normal(size=len(dates))+A@np.array([.5,1.3,-.4]);y[ref]=0.;y[[1,4,27]]=np.nan\n'
                         '        '
                         'np.testing.assert_allclose(P.apply(y),temporal_atmosphere_residual(y,dates,ref,A,cfg),atol=1e-10,equal_nan=True)\n'
                         '    assert len(P.cache)==1 and P.bytes<=P.cache_bytes\n'
                         '    P0=APSResidualProjector(dates,ref,A,cfg,cache_bytes=0)\n'
                         '    np.testing.assert_allclose(P0.apply(y),P.apply(y),atol=1e-10,equal_nan=True)\n'
                         '    assert not P0.cache\n'
                         '\n'
                         '\n'
                         'def test_managed_temporal_qc_options(tmp_path):\n'
                         '    from pystamps.workflows.application import task_args, NETWORK, '
                         '_validate_research_argv\n'
                         '    '
                         "raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'net.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0,'temporal_qc':'reject','temporal_alpha':.005,'temporal_max_cycles':2,'temporal_min_gap':9.},'adaptive_resources':{'work_mib':128}}\n"
                         "    argv,inputs,out=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path/'gamma')\n"
                         "    assert argv[argv.index('--temporal-qc')+1]=='reject' and "
                         "argv[argv.index('--temporal-alpha')+1]=='0.005'\n"
                         '    _validate_research_argv(argv)\n'
                         '\n'
                         '\n'
                         'def test_spatially_consistent_wrong_ifg_diagnose_and_reject(tmp_path):\n'
                         '    import h5py\n'
                         '    from test_v2_geodetic_network import test_h5_network_exact_endpoint_recovery\n'
                         '    from pystamps.workflows.geodetic_network import adjust_geodetic_network\n'
                         '    from pystamps.runtime.resources import ResourceBudget\n'
                         '    test_h5_network_exact_endpoint_recovery(tmp_path)\n'
                         "    src=tmp_path/'arcs.h5'; budget=ResourceBudget(1,64*1024**2)\n"
                         "    with h5py.File(src,'r+') as f:\n"
                         "        e=f['edges'][:]; j=1; bad_node=2\n"
                         '        # All spatial arcs agree with the wrong node lift at one IFG.\n'
                         "        z=f['arc_unwrapped_rad'][:,j]; "
                         'z+=2*np.pi*((e[:,1]==bad_node).astype(int)-(e[:,0]==bad_node).astype(int)); '
                         "f['arc_unwrapped_rad'][:,j]=z\n"
                         "    for mode in ('diagnose','reject'):\n"
                         "        out=tmp_path/(mode+'.h5')\n"
                         '        '
                         'adjust_geodetic_network(src,out,reference_height_m=2.1,reference_epoch=0,min_observations=8,budget=budget,temporal_qc=mode)\n'
                         '        with h5py.File(out) as f:\n'
                         "            assert f['temporal_qc_status'][2]==1 and "
                         "f['temporal_qc_candidate_ifg'][2]==1 and f['temporal_qc_candidate_cycles'][2]==-1\n"
                         "            assert f['temporal_qc_status'][1]==0\n"
                         "            assert np.all(f['acquisition_phase_variance_rad2'][0]==0.)\n"
                         "            assert np.isfinite(f['acquisition_phase_variance_rad2'][1]).all()\n"
                         "            if mode=='reject': assert np.isnan(f['relative_ifg_phase_rad'][2]).all() and "
                         "f['node_model_flag'][2]==2\n"
                         "            else: assert np.isfinite(f['relative_ifg_phase_rad'][2]).all()\n",
 'tools/profile_geodetic.py': '#!/usr/bin/env python3\n'
                              '"""Measure actual named workflow tasks with GNU time; no automatic reruns."""\n'
                              'import argparse\n'
                              'import hashlib\n'
                              'import json\n'
                              'import os\n'
                              'from pathlib import Path\n'
                              'import platform\n'
                              'import shutil\n'
                              'import subprocess\n'
                              'import sys\n'
                              'import time\n'
                              '\n'
                              '\n'
                              'def main():\n'
                              '    p=argparse.ArgumentParser(description=__doc__)\n'
                              "    p.add_argument('config',type=Path); "
                              "p.add_argument('--step',action='append',required=True,help='Repeat in dependency "
                              "order')\n"
                              "    p.add_argument('--log-dir',type=Path,required=True); "
                              "p.add_argument('--rerun',action='store_true',help='Explicitly archive and recompute "
                              "research results')\n"
                              '    a=p.parse_args(); cfg=a.config.expanduser().resolve(); '
                              'out=a.log_dir.expanduser().resolve()\n'
                              '    if not cfg.is_file(): raise FileNotFoundError(cfg)\n'
                              '    if len(set(a.step))!=len(a.step) or any(not '
                              "s.replace('.','').replace('_','').isalnum() for s in a.step): raise "
                              "ValueError('unique named workflow steps required')\n"
                              "    timer=Path('/usr/bin/time')\n"
                              "    if not timer.is_file(): raise RuntimeError('GNU time required at "
                              "/usr/bin/time')\n"
                              '    out.mkdir(parents=True,exist_ok=False)\n'
                              "    env=os.environ.copy(); env.update(LC_ALL='C',GIT_PAGER='cat',PAGER='cat')\n"
                              '    repo=Path(__file__).resolve().parents[1]\n'
                              '    '
                              "sha=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()\n"
                              '    '
                              "report={'commit':sha,'python':sys.executable,'platform':platform.platform(),'cpu_count':os.cpu_count(),\n"
                              '        '
                              "'config':str(cfg),'config_sha256':hashlib.sha256(cfg.read_bytes()).hexdigest(),'rerun':a.rerun,\n"
                              "        'rss_interpretation':'GNU time maximum resident set size, not simultaneous "
                              "aggregate process-tree RSS',\n"
                              "        'steps':[]}\n"
                              "    prefix=[sys.executable,'-m','pystamps.cli','process',str(cfg)]\n"
                              "    with (out/'plan.log').open('w') as f: "
                              "subprocess.run([*prefix,'--plan'],stdout=f,stderr=subprocess.STDOUT,check=True,env=env)\n"
                              '    for i,step in enumerate(a.step,1):\n'
                              "        stem=f'{i:02d}-{step}'; metrics=out/(stem+'.time'); log=out/(stem+'.log')\n"
                              "        argv=[*prefix,'--dostep',step]+(['--rerun'] if a.rerun else [])\n"
                              '        '
                              "cmd=[str(timer),'-o',str(metrics),'-f','elapsed_sec=%e\\nuser_sec=%U\\nsystem_sec=%S\\nmax_rss_kib=%M\\nmajor_faults=%F\\nminor_faults=%R\\nfilesystem_inputs=%I\\nfilesystem_outputs=%O\\nexit_code=%x',*argv]\n"
                              "        print('[PROFILE]',step,flush=True); start=time.monotonic()\n"
                              '        skipped=False\n'
                              "        with log.open('w') as f:\n"
                              '            with '
                              "subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) "
                              'as proc:\n'
                              '                for line in proc.stdout:\n'
                              "                    print(line,end='',flush=True); f.write(line)\n"
                              "                    skipped|='[SKIP_CURRENT]' in line\n"
                              '                code=proc.wait()\n'
                              '        '
                              "result={'step':step,'returncode':code,'wall_clock_seconds':time.monotonic()-start,'skipped_current':skipped,'log':str(log),'metrics_file':str(metrics)}\n"
                              '        if metrics.exists():\n'
                              '            for line in metrics.read_text().splitlines():\n'
                              "                k,sep,v=line.partition('=')\n"
                              '                if sep:\n'
                              '                    try: result[k]=float(v)\n'
                              '                    except ValueError: pass\n'
                              "        result['usable_performance_measurement']=code==0 and not skipped\n"
                              "        report['steps'].append(result)\n"
                              "        tmp=out/'profile.json.tmp'; "
                              "tmp.write_text(json.dumps(report,indent=2)+'\\n'); tmp.replace(out/'profile.json')\n"
                              '        if code: raise SystemExit(code)\n'
                              "    print('[PROFILE_REPORT]',out/'profile.json',flush=True)\n"
                              '\n'
                              '\n'
                              "if __name__=='__main__': main()\n"}

def replace_once(src,old,new,path):
    if src.count(old)!=1: raise RuntimeError(f'{path}: anchor count={src.count(old)} {old[:120]!r}')
    return src.replace(old,new,1)


def patch_correlated(src):
    path='pystamps/estimation/correlated_network.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep('WA=W@A; P=cho_solve(_factor(A.T@WA),WA.T)\n                value=(use,keep,A,P)', 'WA=W@A; fac=_factor(A.T@WA); P=cho_solve(fac,WA.T)\n                base=np.diag(cho_solve(fac,np.eye(len(keep)))).copy()\n                value=(use,keep,A,P,base)')
    rep('use,keep,A,P=value; p=P@y[use]', 'use,keep,A,P,base=value; p=P@y[use]')
    rep('\n\ndef temporal_gls(', '''

    def conditional_variance(self,y,height,velocity,parameter_covariance,*,spatial_reference=False):
        """Use the same reference-connected GLS projection and fixed-integer BLUE covariance."""
        from pystamps.estimation.phase_uncertainty import propagated_phase_diagonal
        y=np.asarray(y,dtype=float); h=np.asarray(height,dtype=float); v=np.asarray(velocity,dtype=float)
        if y.shape!=(len(self.e),) or h.shape!=y.shape or v.shape!=y.shape:
            raise ValueError('invalid phase uncertainty axes')
        key=np.flatnonzero(np.isfinite(y)).tobytes()
        if key not in self.cache: self.solve(y)
        value=self.cache[key]
        out=np.full(self.n_epochs,np.nan)
        if value is None: return out
        use,keep,A,P,base=value
        if spatial_reference:
            out[keep]=0.
        else:
            out[keep]=propagated_phase_diagonal(P,base,h[use],v[use],parameter_covariance)
        out[self.reference]=0.
        return out


def temporal_gls(''')
    return src


def patch_network(src):
    path='pystamps/workflows/geodetic_network.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep('from pystamps.runtime.resources import ResourceBudget','from pystamps.runtime.resources import ResourceBudget\nfrom pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest')
    rep('min_consensus_gap=1, allow_bridge_nodes=False, alpha=0.01, budget=None, scratch_dir=None):','min_consensus_gap=1, allow_bridge_nodes=False, alpha=0.01, budget=None, scratch_dir=None,\n        temporal_qc="diagnose", temporal_alpha=.01, temporal_max_cycles=2, temporal_min_gap=9.):')
    rep('    src=Path(arcs_path)', '''    if temporal_qc not in ('off','diagnose','reject') or not 0<temporal_alpha<1 or type(temporal_max_cycles) is not int or not 1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or temporal_min_gap<0:
        raise ValueError('invalid temporal hypothesis settings')
    src=Path(arcs_path)''')
    rep('            fit=joint_physical_gls(rel,h,vcoef,Q,reference=ref,reference_height_m=reference_height_m,', '''            # Test temporal closure after projecting out exact height geometry and
            # arbitrary acquisition deformation. Never silently change integer lifts.
            qc_status=np.full(n,255,'u1'); qc_dof=np.zeros(n,'i4'); qc_ifg=np.full(n,-1,'i4'); qc_cycles=np.zeros(n,'i4')
            qc_values=np.full((n,5),np.nan)
            if temporal_qc!='off':
                tester=TemporalHypothesisTest(pairs,2*Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//4,64*1024**2))
                for i in range(n):
                    if i==ref: continue
                    q=tester.test(rel[i],h[i],h[ref],reference_height_m)
                    qc_status[i]=q.status; qc_dof[i]=q.dof; qc_ifg[i]=q.candidate_ifg; qc_cycles[i]=q.candidate_cycles
                    qc_values[i]=[q.objective,q.p_value,q.improvement,q.gap,q.alternative_p]
                    if temporal_qc=='reject' and q.status!=0: rel[i]=np.nan
                del tester
                rel.flush()
            fit=joint_physical_gls(rel,h,vcoef,Q,reference=ref,reference_height_m=reference_height_m,''')
    rep("                    shape=(n,t); chunks=(min(n,256),t)", '''                    o.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,
                        temporal_qc_codes='0: null passes; 1: unique tested single-IFG alternative; 2: failed or ambiguous; 3: no redundant residual space; 255: not tested',
                        temporal_qc_interpretation='diagnostic conditional on S01/S02 selection and assumed covariance; candidate additive cycles are never applied; reject mode excludes entire failed node history',
                        acquisition_variance_interpretation='conditional pre-APS marginal variance; includes BLUE height subtraction cross covariance; excludes geometry, orbit, APS and integer-selection uncertainty')
                    for key,value in {'temporal_qc_status':qc_status,'temporal_qc_dof':qc_dof,'temporal_qc_candidate_ifg':qc_ifg,'temporal_qc_candidate_cycles':qc_cycles,
                        'temporal_qc_objective':qc_values[:,0],'temporal_qc_p_diagnostic':qc_values[:,1],'temporal_qc_improvement':qc_values[:,2],'temporal_qc_candidate_gap':qc_values[:,3],'temporal_qc_alternative_p_diagnostic':qc_values[:,4]}.items(): o.create_dataset(key,data=value)
                    shape=(n,t); chunks=(min(n,256),t)''')
    rep("                    tr=o.create_dataset('temporal_ifg_residual_rad'", "                    pv=o.create_dataset('acquisition_phase_variance_rad2',shape=(n,ne),dtype='f8',chunks=(min(n,256),ne),fillvalue=np.nan)\n                    tr=o.create_dataset('temporal_ifg_residual_rad'")
    rep('                            ts[i]=x; tr[i]=r; tdof[i]=d','                            ts[i]=x; tr[i]=r; tdof[i]=d\n                            pv[i]=temporal.conditional_variance(y,h[i],vcoef,fit.covariance[i],spatial_reference=i==ref)')
    return src


def patch_network_cli(src):
    path='pystamps/workflows/geodetic_network_cli.py'
    src=replace_once(src,"'bridge_policy','alpha','scratch_dir')","'bridge_policy','alpha','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap')",path)
    return replace_once(src,"    p.add_argument('--cpu-threads'", "    p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')\n    p.add_argument('--temporal-alpha',type=float,default=.01); p.add_argument('--temporal-max-cycles',type=int,default=2); p.add_argument('--temporal-min-gap',type=float,default=9.)\n    p.add_argument('--cpu-threads'",path)


def patch_aps(src):
    path='pystamps/workflows/geodetic_aps.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep('from pystamps.runtime.resources import ResourceBudget','from pystamps.runtime.resources import ResourceBudget\nfrom pystamps.estimation.aps_temporal_cache import APSResidualProjector')
    rep('        block=max(1,min(512,free//(128*t)))','        cache_bytes=min(32*1024**2,free//4)\n        projector=APSResidualProjector(dates,ref_epoch,A,config,cache_bytes=cache_bytes)\n        block=max(1,min(512,(free-cache_bytes)//(128*t)))')
    rep('temporal_atmosphere_residual(y[i-a],dates,ref_epoch,A,config)','projector.apply(y[i-a])')
    rep("                    par=o.create_dataset('deformation_model_parameters_mm'",'''                    # Keep conditional pre-APS and spatial APS uncertainties separate.
                    o.attrs['uncertainty_interpretation']='pre-APS propagated BLUE noise and conditional APS prediction standard deviations are separate; no total corrected LOS uncertainty claimed'
                    ast=ds('aps_prediction_std_mm'); pst=ds('height_corrected_los_std_mm')
                    has_variance='acquisition_phase_variance_rad2' in f
                    o.attrs['pre_aps_uncertainty_available']=has_variance
                    for a in range(0,n,block):
                        b=min(n,a+block); ast[a:b]=np.sqrt(var[a:b])*abs(factor)
                        if has_variance: pst[a:b]=np.sqrt(f['acquisition_phase_variance_rad2'][a:b])*abs(factor)
                    par=o.create_dataset('''+"'deformation_model_parameters_mm'")
    return src


def patch_densify(src):
    path='pystamps/workflows/geodetic_densify.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep('from pystamps.io.gamma.source_identity import gamma_metadata_signature','from pystamps.io.gamma.source_identity import gamma_metadata_signature\nfrom pystamps.estimation.aps_temporal_cache import APSResidualProjector')
    rep("            for b0 in range(0,nr,block):\n                b1=min(nr,b0+block); rel", "            projector=APSResidualProjector(dates,ref_epoch,A,apscfg,cache_bytes=min(32*1024**2,free//8))\n            for b0 in range(0,nr,block):\n                b1=min(nr,b0+block); rel")
    rep('temporal_atmosphere_residual(y[i-b0],dates,ref_epoch,A,apscfg)','projector.apply(y[i-b0])')
    rep("                    ac=ds('integer_anchor_count'", "                    pst=ds('height_corrected_los_std_mm',(total,ne)); ast=ds('aps_prediction_std_mm',(total,ne))\n                    f.attrs['uncertainty_interpretation']='conditional pre-APS BLUE measurement standard deviation and separate conditional APS prediction standard deviation; cross covariance not modeled; not total corrected LOS uncertainty'\n                    ac=ds('integer_anchor_count'")
    rep("                        if 'temporal_ifg_residual_rad' in c:","                        if 'height_corrected_los_std_mm' in a: pst[sl]=a['height_corrected_los_std_mm'][sl]\n                        ast[sl]=np.sqrt(var[sl])*abs(factor)\n                        if 'temporal_ifg_residual_rad' in c:")
    rep('                            stat[p]=8; pars[p]=result.parameters;','                            pst[p]=np.sqrt(temporal.conditional_variance(result.height_corrected_ifg,H[j],vcoef,result.covariance))*abs(factor)\n                            stat[p]=8; pars[p]=result.parameters;')
    rep('                        aps[nr:,j]=p; var[nr:,j]=v; cnt[nr:,j]=count; los[nr:,j]=(z-p)*factor','                        aps[nr:,j]=p; var[nr:,j]=v; cnt[nr:,j]=count; los[nr:,j]=(z-p)*factor; ast[nr:,j]=np.sqrt(v)*abs(factor)')
    rep('from pystamps.estimation.aps_temporal_cache import APSResidualProjector','from pystamps.estimation.aps_temporal_cache import APSResidualProjector\nfrom pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest')
    rep('                      budget=None,scratch_dir=None):','                      budget=None,scratch_dir=None,temporal_qc="diagnose",temporal_alpha=.01,temporal_max_cycles=2,temporal_min_gap=9.):')
    rep('    out=Path(output).resolve(); src=', "    if temporal_qc not in ('off','diagnose','reject') or not 0<temporal_alpha<1 or type(temporal_max_cycles) is not int or not 1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or temporal_min_gap<0: raise ValueError('invalid temporal hypothesis settings')\n    out=Path(output).resolve(); src=")
    rep('        eligible=(flag==0)', "        tester=TemporalHypothesisTest(pairs,Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//8,32*1024**2)) if temporal_qc!='off' else None\n        eligible=(flag==0)")
    rep("                    ri=ds('relative_ifg_phase_rad'", "                    f.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,\n                        temporal_qc_interpretation='conditional closure diagnostics; proposed integer changes not applied; reject mode excludes nonpassing DS targets',temporal_qc_codes='0: null passes; 1: unique tested single-IFG alternative; 2: failed or ambiguous; 3: no redundancy; 255: not tested')\n                    qs=ds('temporal_qc_status',(total,),'u1',255); qd=ds('temporal_qc_dof',(total,),'i4',0); qi=ds('temporal_qc_candidate_ifg',(total,),'i4',-1); qk=ds('temporal_qc_candidate_cycles',(total,),'i4',0)\n                    qp=ds('temporal_qc_p_diagnostic',(total,)); qg=ds('temporal_qc_candidate_gap',(total,))\n                    ri=ds('relative_ifg_phase_rad'")
    rep("                        if 'height_corrected_los_std_mm' in a:", "                        for key,ds_qc in [('temporal_qc_status',qs),('temporal_qc_dof',qd),('temporal_qc_candidate_ifg',qi),('temporal_qc_candidate_cycles',qk),('temporal_qc_p_diagnostic',qp),('temporal_qc_candidate_gap',qg)]:\n                            if key in c: ds_qc[sl]=c[key][sl]\n                        if 'height_corrected_los_std_mm' in a:")
    rep('                            z,r,degree,rr,ok=checked_temporal_solution', "                            if tester is not None:\n                                q=tester.test(result.relative_ifg,H[j],href,rh)\n                                qs[p]=q.status; qd[p]=q.dof; qi[p]=q.candidate_ifg; qk[p]=q.candidate_cycles; qp[p]=q.p_value; qg[p]=q.gap\n                                if temporal_qc=='reject' and q.status!=0: stat[p]=7; continue\n                            z,r,degree,rr,ok=checked_temporal_solution")
    rep('block=max(1,min(256,free//max(1,256*(t+ne)+128*k)))','block=max(1,min(256,(free*3//4)//max(1,256*(t+ne)+128*k)))')
    return src


def patch_densify_cli(src):
    path='pystamps/workflows/geodetic_densify_cli.py'
    src=replace_once(src,"'anchor_policy','scratch_dir',*FIT_OPTIONS)","'anchor_policy','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap',*FIT_OPTIONS)",path)
    return replace_once(src,"    for f in fields(ArcFitConfig):", "    p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')\n    p.add_argument('--temporal-alpha',type=float,default=.01); p.add_argument('--temporal-max-cycles',type=int,default=2); p.add_argument('--temporal-min-gap',type=float,default=9.)\n    for f in fields(ArcFitConfig):",path)


def patch_yaml(src):
    controls="\n  # S05 correlated temporal closure tests (no automatic integer modification).\n  temporal_qc: diagnose          # off | diagnose | reject\n  temporal_alpha: 0.01\n  temporal_max_cycles: 2\n  temporal_min_gap: 9.0"
    for section in ('network_adjustment','geodetic_densification'):
        start=src.index('\n'+section+':\n'); end=src.find('\n\n',start+2)
        if end<0: end=len(src.rstrip())
        if 'temporal_qc:' in src[start:end]: raise RuntimeError('already patched')
        src=src[:end]+controls+src[end:]
    return src

PATCHERS={'pystamps/estimation/correlated_network.py':patch_correlated,'pystamps/workflows/geodetic_network.py':patch_network,'pystamps/workflows/geodetic_network_cli.py':patch_network_cli,'pystamps/workflows/geodetic_aps.py':patch_aps,'pystamps/workflows/geodetic_densify.py':patch_densify,'pystamps/workflows/geodetic_densify_cli.py':patch_densify_cli,'pystamps/data/production.yaml':patch_yaml}


def patch_test_s04(src):
    return replace_once(src,"        assert f.attrs['ds_accepted_count']==1 and f['point_status'][n]==0 and f['point_status'][n+1]==2", "        assert f.attrs['ds_accepted_count']==1 and f['point_status'][n]==0 and f['point_status'][n+1]==2\n        assert f['temporal_qc_status'][n]==0\n        assert np.isfinite(f['height_corrected_los_std_mm'][n]).all()\n        assert f['height_corrected_los_std_mm'][n,ref]==0.\n        assert np.isfinite(f['aps_prediction_std_mm'][n]).all()\n        assert np.isnan(f['height_corrected_los_std_mm'][n+1]).all()",'tests/test_v2_s04.py')

PATCHERS['tests/test_v2_s04.py']=patch_test_s04


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def dirty_paths():
    raw=subprocess.check_output(['git','status','--porcelain=v1','-z','--untracked-files=all'])
    paths=set()
    for entry in raw.decode().split('\0'):
        if not entry: continue
        if 'R' in entry[:2] or 'C' in entry[:2]: raise RuntimeError('unexpected staged rename/copy')
        paths.add(entry[3:])
    return paths


def migrate(root):
    writes=dict(FILES)
    for path,fn in PATCHERS.items(): writes[path]=fn((root/path).read_text(encoding='utf-8'))
    path='README.md'
    writes[path]=(root/path).read_text(encoding='utf-8').rstrip()+"\n\n## S05: temporal quality and conditional precision\n\nSee [S05 documentation](docs/V2_S05_QUALITY_PRECISION.md) for correlated temporal hypothesis diagnostics, pre-APS covariance propagation and task profiling.\n"
    allowed=set(PATCHERS)|{'pystamps/data/production.yaml','README.md'}
    for path,src in writes.items():
        if (root/path).exists() and path not in allowed: raise RuntimeError(f'refusing to overwrite {path}')
        if path.endswith('.py'): ast.parse(src,filename=path)
    # Preflight all replacements and syntax before writing any file.
    for path,src in writes.items():
        p=root/path; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(src.rstrip()+'\n',encoding='utf-8')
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
    import tempfile
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true',help='commit and push after available regression tests pass')
    ap.add_argument('--resume',action='store_true',help='retest changes left by this migration after failure')
    args=ap.parse_args()
    os.environ.update(GIT_PAGER='cat',PAGER='cat')
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE):
        raise RuntimeError(f'expected {BRANCH} at {BASE}')
    allowed=set(FILES)|set(PATCHERS)|{'pystamps/data/production.yaml','README.md'}
    dirty=dirty_paths()-{VERSION}
    if args.resume:
        if not (root/MARKER).is_file() or dirty-allowed or not allowed.issubset(dirty):
            raise RuntimeError(f'cannot resume: missing migration files or unrelated changes: {sorted(dirty-allowed)}')
        changed=dirty
    else:
        if dirty or git('diff','--cached','--name-only'):
            raise RuntimeError(f'clean tree and index required (except unstaged generated version): {sorted(dirty)}')
        changed=migrate(root)
    env=os.environ.copy(); env.update(PYSTAMPS_TEST_PYTHON=sys.executable,
        PYSTAMPS_REQUIRE_NATIVE_KS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    logs=root.parent/('pystamps-v2-s05-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s05.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s05-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psds}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-densify','--help'],logs/'geodetic-help.log',env)
    run_logged([sys.executable,'tools/profile_geodetic.py','--help'],logs/'profile-help.log',env)
    run_logged(['cargo','test','--release','--workspace','--','--test-threads=1'],logs/'rust.log',env)
    if env.get('PYSTAMPS_GOLDEN_ROOT'):
        run_logged(['cargo','test','--release','-p','pystamps-core','--lib','validation_stage1','--','--ignored','--test-threads=1'],logs/'golden.log',env)
    else: print('[BLOCKED] External Golden dataset not configured',flush=True)
    print('[BLOCKED] Real DePSI/GAMMA precision and performance equivalence not measured',flush=True)
    unexpected=dirty_paths()-changed-{VERSION}
    if unexpected: raise RuntimeError(f'unexpected changes: {sorted(unexpected)}')
    if git('diff','--name-only','--',*sorted(changed)):
        raise RuntimeError('migration files changed after staging; inspect before resume')
    run_logged(['git','diff','--cached','--check'],logs/'final-diff-check.log',env)
    print('[PASS] Available tests; logs:',logs,flush=True)
    if args.push:
        subprocess.run(['git','--no-pager','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','feat: add correlated temporal hypothesis screening and conditional phase precision'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] Real GAMMA and DePSI comparison, independent validation and measured performance; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
