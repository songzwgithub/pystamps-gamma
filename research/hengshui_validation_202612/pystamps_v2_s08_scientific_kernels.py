#!/usr/bin/env python3
"""S08: exact computational shortcuts and native bounded integer scanning.

Guarded migration from 5eb7e85. Compile and test native extension locally;
commit and push only after available regression and numerical benchmarks pass.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

BASE='5eb7e85'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S08_KERNELS.md'
VERSION='pystamps/_version.py'
EXTRA={'src/lib.rs','pystamps/data/production.yaml','README.md'}

EXPECTED={'pystamps/corrections/atmosphere/geodetic_aps.py': 'c1c1dcd9c7a3d7459c1e3c6dff7cccd26e48a5238b87779456f45cc0fd8e057d',
 'pystamps/estimation/correlated_network.py': '1b6b71959fa94d66b36c12b821208d24bb4ef0d2395c02f6ef5c99b0a95296d7',
 'pystamps/workflows/geodetic_aps.py': 'ca9618914665dd3a22ccdc32d01d6927466ab182b405a9236ae2160eb8d33e8d',
 'pystamps/workflows/geodetic_densify.py': '1f2aa438ccd49f64adbb712a86a4476459929778f8dd93d551d369a640d8ae05',
 'pystamps/scatterers/emi.py': '23ec23f00ecc2020376003ae6eea68e3fd12fe09a8ac947efb0c6a19c92b256e',
 'pystamps/scatterers/multilook_support.py': '948526a997b52233b8a5d6a79c5e5884fa64eba88da0255fc5711f1fc80ee5fe',
 'pystamps/workflows/ds_gamma.py': '013503078853a907c2f46fa9dca45df7afe657624064d559462e298e66985098',
 'pystamps/estimation/temporal_hypothesis.py': 'c1165f8987dcb07718a43ec384a96bf6c2d58659a49006669d1ef6a8a26b9289',
 'pystamps/estimation/sparse_integer.py': 'bf1452e19d5ef287df03e62a57391ab1fd5623dec0db71454507298592cf8278',
 'pystamps/workflows/geodetic_network.py': '4fd6c6b488a9eae242498061630bef7d69b31f3b1c3c9ca563fffb198cac8f06',
 'pystamps/workflows/geodetic_network_cli.py': '0405ff603d16170c3dc28fa3aa74e8cc28d22b7480df92593c210439359396bb',
 'pystamps/workflows/geodetic_densify_cli.py': 'b3e868e6f39d15591e5fdecc4242277960892519fbd223271c1032375998fba8'}

FILES={'pystamps/corrections/atmosphere/geodetic_aps.py': '"""Local differential ordinary kriging for a temporally '
                                                    'referenced APS field.\n'
                                                    '\n'
                                                    'Exponential covariance, fixed or pooled robust '
                                                    'calibration. Leave the target\n'
                                                    'and reference out of samples. Joint difference weights '
                                                    'sum to zero, so a\n'
                                                    'common reference error cancels. Variance is conditional '
                                                    'on the\n'
                                                    'spatial covariance model, not total time-series or '
                                                    'deformation uncertainty.\n'
                                                    '"""\n'
                                                    'from dataclasses import dataclass\n'
                                                    'import numpy as np\n'
                                                    'from scipy.linalg import cho_factor, cho_solve\n'
                                                    'from scipy.spatial import cKDTree, distance\n'
                                                    'from collections import OrderedDict\n'
                                                    'from scipy.sparse import csr_matrix\n'
                                                    '\n'
                                                    '@dataclass(frozen=True, slots=True)\n'
                                                    'class APSConfig:\n'
                                                    '    range_m: float\n'
                                                    '    sill_rad2: float\n'
                                                    '    nugget_rad2: float\n'
                                                    '    max_distance_m: float\n'
                                                    '    neighbors: int = 24\n'
                                                    '    min_neighbors: int = 4\n'
                                                    '    smooth_days: float = 180.0\n'
                                                    '    temporal_min_samples: int = 4\n'
                                                    "    deformation_model: str = 'linear_annual'\n"
                                                    '    min_observations: int = 12\n'
                                                    "    anchor_policy: str = 'all_estimable'\n"
                                                    "    kriging_solver: str = 'joint'\n"
                                                    "    covariance_method: str = 'fixed'\n"
                                                    '    variogram_max_points: int = 256\n'
                                                    '    variogram_max_epochs: int = 64\n'
                                                    '    variogram_bins: int = 12\n'
                                                    '\n'
                                                    '    def __post_init__(self):\n'
                                                    '        if any(not np.isfinite(x) or x <= 0 for x in '
                                                    '(self.range_m,self.sill_rad2,self.nugget_rad2,self.max_distance_m,self.smooth_days)):\n'
                                                    "            raise ValueError('positive finite APS "
                                                    'covariance, search radius and temporal bandwidth '
                                                    "required')\n"
                                                    '        if not (2 <= self.min_neighbors <= '
                                                    'self.neighbors <= 128 and self.temporal_min_samples >= '
                                                    '2 and self.min_observations >= 3):\n'
                                                    "            raise ValueError('invalid APS neighborhood "
                                                    "or temporal support')\n"
                                                    '        if self.deformation_model not in '
                                                    "('linear','linear_annual','quadratic_annual') or "
                                                    'self.anchor_policy not in '
                                                    "('all_estimable','unflagged'):\n"
                                                    "            raise ValueError('unsupported APS model or "
                                                    "anchor policy')\n"
                                                    '        if self.kriging_solver not in '
                                                    "('joint','separate') or self.covariance_method not in "
                                                    "('fixed','pooled_robust'):\n"
                                                    "            raise ValueError('unsupported APS "
                                                    "covariance or kriging solver')\n"
                                                    '        if any(not isinstance(x,(int,np.integer)) or '
                                                    'isinstance(x,(bool,np.bool_)) for x in '
                                                    '(self.variogram_max_points,self.variogram_max_epochs,self.variogram_bins)) '
                                                    'or not 16<=self.variogram_max_points<=1024 or not '
                                                    '4<=self.variogram_max_epochs<=256 or not '
                                                    '6<=self.variogram_bins<=32:\n'
                                                    "            raise ValueError('invalid variogram "
                                                    "sampling limits')\n"
                                                    '\n'
                                                    '\n'
                                                    'def deformation_design(dates, reference, model):\n'
                                                    '    from pystamps.deformation.models import '
                                                    'time_design\n'
                                                    '    '
                                                    'A,names=time_design(dates,reference_date=dates[reference],linear=True,\n'
                                                    '                         '
                                                    "quadratic=model=='quadratic_annual',annual=model!='linear',intercept=False)\n"
                                                    '    return A-A[reference],names\n'
                                                    '\n'
                                                    '\n'
                                                    'def temporal_atmosphere_residual(y, dates, reference, '
                                                    'A, config):\n'
                                                    '    """Protect chosen deformation basis plus slow '
                                                    'residual; no interpolation of missing data."""\n'
                                                    '    y=np.asarray(y,dtype=float); '
                                                    "dates=np.asarray(dates,dtype='datetime64[D]')\n"
                                                    '    good=np.isfinite(y); good[reference]=False\n'
                                                    '    out=np.full_like(y,np.nan)\n'
                                                    '    if not np.isfinite(y[reference]) or '
                                                    'abs(y[reference])>1e-6 or '
                                                    'good.sum()<max(config.min_observations,A.shape[1]+1):\n'
                                                    '        return out\n'
                                                    '    design=A[good]\n'
                                                    '    if np.linalg.matrix_rank(design)!=A.shape[1]: '
                                                    'return out\n'
                                                    '    p=np.linalg.lstsq(design,y[good],rcond=None)[0]\n'
                                                    '    residual=y-A@p\n'
                                                    '    # Evaluate Gaussian local-linear smoother on actual '
                                                    'dates, with no extrapolation.\n'
                                                    '    '
                                                    "day=(dates-dates[reference]).astype('int64').astype(float)\n"
                                                    '    ix=np.flatnonzero(np.isfinite(residual)); '
                                                    'smooth=np.full_like(y,np.nan)\n'
                                                    '    for i in ix:\n'
                                                    '        dx=day[ix]-day[i]; '
                                                    'use=np.abs(dx)<=3*config.smooth_days\n'
                                                    '        if use.sum()<config.temporal_min_samples: '
                                                    'continue\n'
                                                    '        d=dx[use]/config.smooth_days; '
                                                    'w=np.exp(-0.5*d*d); '
                                                    'B=np.column_stack((np.ones(len(d)),d))\n'
                                                    '        BW=B*np.sqrt(w[:,None]); '
                                                    'yy=residual[ix[use]]*np.sqrt(w)\n'
                                                    '        if np.linalg.matrix_rank(BW)<2: continue\n'
                                                    '        '
                                                    'smooth[i]=np.linalg.lstsq(BW,yy,rcond=None)[0][0]\n'
                                                    '    high=residual-smooth\n'
                                                    '    if np.isfinite(high[reference]):\n'
                                                    '        out=high-high[reference]; out[reference]=0.\n'
                                                    '    return out\n'
                                                    '\n'
                                                    '\n'
                                                    'def _weights(xy, target, cfg):\n'
                                                    '    '
                                                    'K=cfg.sill_rad2*np.exp(-distance.cdist(xy,xy)/cfg.range_m)\n'
                                                    '    K.flat[::len(xy)+1]+=cfg.nugget_rad2\n'
                                                    '    '
                                                    'k=cfg.sill_rad2*np.exp(-np.linalg.norm(xy-target,axis=1)/cfg.range_m)\n'
                                                    '    '
                                                    'u=cho_solve(cho_factor(K,lower=True),np.column_stack((k,np.ones(len(xy)))))\n'
                                                    '    return u[:,0]+u[:,1]*(1-u[:,0].sum())/u[:,1].sum()\n'
                                                    '\n'
                                                    '\n'
                                                    'def differential_weights(xy, target, reference, '
                                                    'target_ids, reference_ids, cfg):\n'
                                                    '    """Weights on the union of both neighborhoods, '
                                                    'independent of phase values."""\n'
                                                    '    it=np.asarray(target_ids,dtype=int); '
                                                    'ir=np.asarray(reference_ids,dtype=int)\n'
                                                    '    '
                                                    'ids,inv=np.unique(np.r_[it,ir],return_inverse=True)\n'
                                                    '    X=xy[ids]\n'
                                                    '    '
                                                    'K=cfg.sill_rad2*np.exp(-distance.cdist(X,X)/cfg.range_m); '
                                                    'K.flat[::len(ids)+1]+=cfg.nugget_rad2\n'
                                                    '    '
                                                    'c=cfg.sill_rad2*(np.exp(-np.linalg.norm(X-target,axis=1)/cfg.range_m)-np.exp(-np.linalg.norm(X-reference,axis=1)/cfg.range_m))\n'
                                                    "    if cfg.kriging_solver=='joint':\n"
                                                    '        # Minimize w.T K w - 2 w.T c subject to '
                                                    'sum(w)=0.\n'
                                                    '        # A joint union of both local neighborhoods '
                                                    'admits the separate\n'
                                                    '        # predictor as a feasible point, so its modeled '
                                                    'variance cannot increase.\n'
                                                    '        '
                                                    'u=cho_solve(cho_factor(K,lower=True),np.column_stack((c,np.ones(len(ids)))))\n'
                                                    '        w=u[:,0]-u[:,1]*(u[:,0].sum()/u[:,1].sum())\n'
                                                    '    else:\n'
                                                    '        wt=_weights(xy[it],target,cfg); '
                                                    'wr=_weights(xy[ir],reference,cfg)\n'
                                                    '        w=np.zeros(len(ids)); '
                                                    'np.add.at(w,inv,np.r_[wt,-wr])\n'
                                                    '    '
                                                    'prior=2*cfg.sill_rad2*(-np.expm1(-np.linalg.norm(target-reference)/cfg.range_m))\n'
                                                    '    variance=prior-2*w@c+w@K@w\n'
                                                    '    if variance < -1e-8*cfg.sill_rad2: raise '
                                                    "ArithmeticError('negative conditional kriging "
                                                    "variance')\n"
                                                    '    return ids,w,max(0.,float(variance))\n'
                                                    '\n'
                                                    '\n'
                                                    'def differential_prediction(xy, values, target, '
                                                    'reference, target_ids, reference_ids, cfg):\n'
                                                    '    '
                                                    'ids,w,var=differential_weights(xy,target,reference,target_ids,reference_ids,cfg)\n'
                                                    '    return float(w@values[ids]),var\n'
                                                    '\n'
                                                    '\n'
                                                    'class SpatialAPSProjector:\n'
                                                    '    """Exact local predictor, cached by complete '
                                                    'anchor/target observation masks.\n'
                                                    '\n'
                                                    '    Coordinates, eligibility and covariance are fixed '
                                                    'for the lifetime of this\n'
                                                    '    object. A different finite mask always triggers new '
                                                    'neighborhood selection.\n'
                                                    '    Sparse weights never exceed the declared cache '
                                                    'budget. Oversized patterns\n'
                                                    '    use the original streaming prediction instead. No '
                                                    'phase data are cached.\n'
                                                    '    """\n'
                                                    '    def '
                                                    '__init__(self,anchor_xy,eligible,target_xy,ref_xy,cfg,*,reference_index=None,\n'
                                                    '                 cache_bytes=0,workers=1,block=512):\n'
                                                    '        '
                                                    'self.xy=np.array(anchor_xy,dtype=float,copy=True)\n'
                                                    '        self.targets=self.xy if reference_index is not '
                                                    'None else np.array(target_xy,dtype=float,copy=True)\n'
                                                    '        '
                                                    'self.eligible=np.array(eligible,dtype=bool,copy=True)\n'
                                                    '        '
                                                    'self.ref=np.array(ref_xy,dtype=float,copy=True); '
                                                    'self.cfg=cfg; self.ri=reference_index\n'
                                                    '        if self.xy.ndim!=2 or self.xy.shape[1]!=2 or '
                                                    'self.targets.ndim!=2 or self.targets.shape[1]!=2 or '
                                                    'self.eligible.shape!=(len(self.xy),) or '
                                                    'self.ref.shape!=(2,) or not np.isfinite(self.xy).all() '
                                                    'or not np.isfinite(self.targets).all() or not '
                                                    'np.isfinite(self.ref).all():\n'
                                                    "            raise ValueError('invalid APS geometry or "
                                                    "eligibility')\n"
                                                    '        if reference_index is not None:\n'
                                                    '            if not 0<=reference_index<len(self.xy) or '
                                                    'not np.array_equal(self.ref,self.xy[reference_index]): '
                                                    "raise ValueError('invalid reference')\n"
                                                    '            self.eligible[reference_index]=False\n'
                                                    '        if type(cache_bytes) is not int or '
                                                    'cache_bytes<0 or workers<1 or block<1: raise '
                                                    "ValueError('invalid spatial APS resource limits')\n"
                                                    '        self.cache_bytes=cache_bytes; '
                                                    'self.workers=workers; self.block=block\n'
                                                    '        self.cache=OrderedDict(); self.bytes=0; '
                                                    'self.hits=0; self.misses=0; self.streamed=0\n'
                                                    '\n'
                                                    '    def _rows(self,ids,observed):\n'
                                                    '        cfg=self.cfg; ri=self.ri\n'
                                                    '        if ri is not None and observed[ri]: yield '
                                                    'ri,np.empty(0,dtype=int),np.empty(0),0.,0\n'
                                                    '        if (ri is not None and not observed[ri]) or '
                                                    'len(ids)<cfg.min_neighbors: return\n'
                                                    '        tree=cKDTree(self.xy[ids]); '
                                                    'k=min(len(ids),cfg.neighbors+(ri is not None))\n'
                                                    '        '
                                                    'd,j=tree.query(self.ref,k=k,distance_upper_bound=cfg.max_distance_m,workers=self.workers)\n'
                                                    '        ir=ids[np.asarray(j)[np.isfinite(d)]]\n'
                                                    '        if len(ir)<cfg.min_neighbors: return\n'
                                                    '        targets=np.flatnonzero(observed)\n'
                                                    '        if ri is not None: '
                                                    'targets=targets[targets!=ri]\n'
                                                    '        for a in range(0,len(targets),self.block):\n'
                                                    '            ii=targets[a:a+self.block]\n'
                                                    '            '
                                                    'd,j=tree.query(self.targets[ii],k=k,distance_upper_bound=cfg.max_distance_m,workers=self.workers)\n'
                                                    '            for p,dd,jj in zip(ii,d,j):\n'
                                                    '                it=ids[jj[np.isfinite(dd)]]\n'
                                                    '                if ri is not None:\n'
                                                    '                    it=it[it!=p][:cfg.neighbors]; '
                                                    'irp=ir[ir!=p][:cfg.neighbors]\n'
                                                    '                else: irp=ir\n'
                                                    '                if len(it)<cfg.min_neighbors or '
                                                    'len(irp)<cfg.min_neighbors: continue\n'
                                                    '                '
                                                    'ix,w,var=differential_weights(self.xy,self.targets[p],self.ref,it,irp,cfg)\n'
                                                    '                yield p,ix,w,var,min(len(it),len(irp))\n'
                                                    '\n'
                                                    '    def predict(self,residual,observed):\n'
                                                    '        y=np.asarray(residual,dtype=float); '
                                                    'observed=np.asarray(observed,dtype=bool)\n'
                                                    '        n=len(self.targets)\n'
                                                    '        if y.shape!=(len(self.xy),) or '
                                                    "observed.shape!=(n,): raise ValueError('invalid APS "
                                                    "data axes')\n"
                                                    '        good=self.eligible & np.isfinite(y)\n'
                                                    '        '
                                                    'key=(np.packbits(good).tobytes(),np.packbits(observed).tobytes())\n'
                                                    '        val=self.cache.get(key)\n'
                                                    '        if val is not None:\n'
                                                    '            self.hits+=1; self.cache.move_to_end(key)\n'
                                                    '            W,var,count,size=val\n'
                                                    '            p=W@np.where(good,y,0.); '
                                                    'p[~np.isfinite(var)]=np.nan\n'
                                                    '            return p,var.copy(),count.copy()\n'
                                                    '        self.misses+=1\n'
                                                    '        ids=np.flatnonzero(good); p=np.full(n,np.nan); '
                                                    "var=p.copy(); count=np.zeros(n,'i4')\n"
                                                    '        # Worst-case allocation, including temporary '
                                                    'CSR construction buffers.\n'
                                                    '        # Cache only when it fits without evicting '
                                                    'during row construction.\n'
                                                    '        cap=int(observed.sum())*2*self.cfg.neighbors\n'
                                                    '        estimated=48*cap+64*n+sum(map(len,key))+1024\n'
                                                    '        use_cache=estimated<=self.cache_bytes\n'
                                                    '        if use_cache:\n'
                                                    '            while self.cache and '
                                                    'self.bytes+estimated>self.cache_bytes:\n'
                                                    '                _,old=self.cache.popitem(last=False); '
                                                    'self.bytes-=old[-1]\n'
                                                    "            col=np.empty(cap,'i8'); "
                                                    "data=np.empty(cap,'f8'); row=np.empty(cap,'i8'); pos=0\n"
                                                    '        else: self.streamed+=1\n'
                                                    '        for i,ix,w,v,c in self._rows(ids,observed):\n'
                                                    '            p[i]=w@y[ix]; var[i]=v; count[i]=c\n'
                                                    '            if use_cache:\n'
                                                    '                end=pos+len(ix); col[pos:end]=ix; '
                                                    'data[pos:end]=w; row[pos:end]=i; pos=end\n'
                                                    '        if use_cache:\n'
                                                    '            '
                                                    'W=csr_matrix((data[:pos],(row[:pos],col[:pos])),shape=(n,len(y)))\n'
                                                    '            # CSR owns only actual nonzeros; cache '
                                                    'immutable metadata, return copies.\n'
                                                    '            '
                                                    'size=W.data.nbytes+W.indices.nbytes+W.indptr.nbytes+var.nbytes+count.nbytes+sum(map(len,key))+512\n'
                                                    '            if self.bytes+size<=self.cache_bytes:\n'
                                                    '                '
                                                    'self.cache[key]=(W,var.copy(),count.copy(),size); '
                                                    'self.bytes+=size\n'
                                                    '        return p,var,count\n'
                                                    '\n'
                                                    '\n'
                                                    'def predict_epoch(xy, residual, eligible, observed, '
                                                    'reference, cfg, *, workers=1, block=512):\n'
                                                    '    xy=np.asarray(xy,dtype=float)\n'
                                                    '    return '
                                                    'SpatialAPSProjector(xy,eligible,xy,xy[reference],cfg,reference_index=reference,workers=workers,block=block).predict(residual,observed)\n',
 'pystamps/estimation/correlated_network.py': '"""Exact endpoint physical GLS with shared spatial-reference '
                                              'noise.\n'
                                              '\n'
                                              'For fixed integers and independent point noises with '
                                              'covariance s_i Q,\n'
                                              'relative observations have covariance delta_ij s_i Q + s_ref '
                                              'Q, with missing masks.\n'
                                              "Eliminate each point's two parameters, solve a small "
                                              'epoch-domain Schur\n'
                                              'system for the common reference noise, and back-substitute. '
                                              'No dense\n'
                                              '(point*IFG)^2 matrix or independent-arc covariance fiction.\n'
                                              '"""\n'
                                              'from dataclasses import dataclass\n'
                                              'from collections import OrderedDict\n'
                                              'import numpy as np\n'
                                              'from scipy.linalg import cho_factor, cho_solve\n'
                                              'from scipy.stats import chi2\n'
                                              '\n'
                                              '@dataclass(frozen=True, slots=True)\n'
                                              'class PhysicalNetworkFit:\n'
                                              '    parameters: np.ndarray\n'
                                              '    covariance: np.ndarray\n'
                                              '    marginal_objective: np.ndarray\n'
                                              '    marginal_p: np.ndarray\n'
                                              '    dof: np.ndarray\n'
                                              '    reference_noise: np.ndarray\n'
                                              '    objective: float\n'
                                              '    degrees_of_freedom: int\n'
                                              '    p_value: float\n'
                                              '\n'
                                              '\n'
                                              'def _factor(Q):\n'
                                              '    return cho_factor(Q,lower=True,check_finite=True)\n'
                                              '\n'
                                              '\n'
                                              'def joint_physical_gls(relative, height, velocity, Q, *, '
                                              'reference, reference_height_m,\n'
                                              '                       min_observations=8, max_condition=1e4, '
                                              'cache_masks=4, point_variance_scale=None, block_rows=128):\n'
                                              '    n,t=relative.shape; Q=np.asarray(Q,dtype=float); '
                                              'v=np.asarray(velocity,dtype=float)\n'
                                              '    if height.shape!=(n,t) or Q.shape!=(t,t) or v.shape!=(t,) '
                                              'or not np.isfinite(Q).all() or not np.allclose(Q,Q.T) or not '
                                              'np.isfinite(v).all() or not 0<=reference<n or not '
                                              'np.isfinite(reference_height_m):\n'
                                              "        raise ValueError('invalid physical network arrays or "
                                              "datum')\n"
                                              '    if min_observations<3 or max_condition<=1 or '
                                              'cache_masks<1 or type(block_rows) is not int or block_rows<1: '
                                              "raise ValueError('invalid fit controls')\n"
                                              '    hr=np.asarray(height[reference],dtype=float)\n'
                                              "    if not np.isfinite(hr).all(): raise ValueError('reference "
                                              "height coefficients missing')\n"
                                              '    from pystamps.estimation.stochastic import '
                                              'point_variance_scales\n'
                                              '    vs=point_variance_scales(point_variance_scale,n); '
                                              'sr=vs[reference]\n'
                                              '    invQ=cho_solve(_factor(Q),np.eye(t))/sr; S=invQ.copy(); '
                                              'rhs=np.zeros(t)\n'
                                              '    cache=OrderedDict(); params=np.full((n,2),np.nan); '
                                              'cov=np.full((n,2,2),np.nan)\n'
                                              '    marginal=np.full(n,np.nan); pval=marginal.copy(); '
                                              'dof=np.zeros(n,dtype=np.int32)\n'
                                              '    # Block-local grouping preserves missing masks while '
                                              'avoiding an N*T^2\n'
                                              '    # intermediate. The two-column normal equation is solved '
                                              'in batches.\n'
                                              '    def groups():\n'
                                              '        for start in range(0,n,block_rows):\n'
                                              '            end=min(n,start+block_rows); '
                                              'obs=np.asarray(relative[start:end],dtype=float); '
                                              'hh=np.asarray(height[start:end],dtype=float)\n'
                                              '            if not np.isfinite(hh).all(): raise '
                                              "ValueError('nonfinite endpoint geometry')\n"
                                              '            masks=np.isfinite(obs); mask_groups={}\n'
                                              '            for i,mask in enumerate(masks):\n'
                                              '                if start+i!=reference and '
                                              'mask.sum()>=min_observations:\n'
                                              '                    '
                                              'mask_groups.setdefault(np.packbits(mask).tobytes(),[]).append(i)\n'
                                              '            for key,local in mask_groups.items():\n'
                                              '                local=np.asarray(local); '
                                              'ix=np.flatnonzero(masks[local[0]])\n'
                                              '                if key in cache:\n'
                                              '                    W=cache.pop(key); cache[key]=W\n'
                                              '                else:\n'
                                              '                    '
                                              'W=cho_solve(_factor(Q[np.ix_(ix,ix)]),np.eye(len(ix)))\n'
                                              '                    cache[key]=W\n'
                                              '                    if len(cache)>cache_masks: '
                                              'cache.popitem(last=False)\n'
                                              '                H=hh[np.ix_(local,ix)]; '
                                              'Y=obs[np.ix_(local,ix)]-(H-hr[ix])*reference_height_m\n'
                                              '                '
                                              'A=np.stack((H,np.broadcast_to(v[ix],H.shape)),axis=-1)\n'
                                              '                WA=W@A; N=A.swapaxes(1,2)@WA\n'
                                              '                '
                                              'scale=np.sqrt(np.maximum(np.diagonal(N,axis1=1,axis2=2),0))\n'
                                              '                '
                                              'good=np.all(scale>np.finfo(float).tiny,axis=1)\n'
                                              '                denom=np.where(good[:,None],scale,1.)\n'
                                              '                Ns=N/denom[:,:,None]/denom[:,None,:]\n'
                                              '                # Explicit symmetrization avoids last-bit '
                                              'asymmetric products.\n'
                                              '                Ns=(Ns+Ns.swapaxes(1,2))*.5\n'
                                              '                lam=np.linalg.eigvalsh(Ns)\n'
                                              '                good &= '
                                              '(lam[:,0]>0)&(lam[:,1]<=max_condition**2*np.maximum(lam[:,0],0.))\n'
                                              '                if not good.any(): continue\n'
                                              '                jj=local[good]+start; A=A[good]; WA=WA[good]; '
                                              'Y=Y[good]; scale=scale[good]; Ns=Ns[good]\n'
                                              '                '
                                              'C=np.linalg.solve(Ns,np.broadcast_to(np.eye(2),Ns.shape))/scale[:,:,None]/scale[:,None,:]\n'
                                              '                G=C@WA.swapaxes(1,2)\n'
                                              '                yield jj,ix,A,Y,W,WA,C,G\n'
                                              '    total_dof=0\n'
                                              '    for jj,ix,A,Y,W,WA,C,G in groups():\n'
                                              '        invs=1/vs[jj]\n'
                                              '        # W_i - W_i A_i C_i A_i.T W_i, summed as a rank-2k '
                                              'update.\n'
                                              '        # C here is for base Q, so multiply by each point '
                                              'precision 1/s_i.\n'
                                              '        left=WA.transpose(1,0,2).reshape(len(ix),-1)\n'
                                              '        right=(G*invs[:,None,None]).reshape(-1,len(ix))\n'
                                              '        update=W*invs.sum()-left@right\n'
                                              '        S[np.ix_(ix,ix)]+=(update+update.T)*.5\n'
                                              '        pred=(G@Y[:,:,None])[:,:,0]; '
                                              'r=Y-(A@pred[:,:,None])[:,:,0]\n'
                                              '        wr=r@W.T; rhs[ix]-=np.sum(wr*invs[:,None],axis=0)\n'
                                              '        marginal[jj]=np.sum(r*wr,axis=1)/(vs[jj]+sr)\n'
                                              '        dof[jj]=len(ix)-2; '
                                              'pval[jj]=chi2.sf(marginal[jj],dof[jj]); '
                                              'total_dof+=int(dof[jj].sum())\n'
                                              "    if total_dof==0: raise ValueError('no estimable "
                                              "nonreference points after integer synchronization')\n"
                                              '    fac=_factor((S+S.T)/2); ref_noise=cho_solve(fac,rhs); '
                                              'Sinv=cho_solve(fac,np.eye(t))\n'
                                              '    objective=float(ref_noise@invQ@ref_noise)\n'
                                              '    params[reference]=0; cov[reference]=0\n'
                                              '    for jj,ix,A,Y,W,WA,C,G in groups():\n'
                                              '        corrected=Y+ref_noise[ix]; '
                                              'beta=(G@corrected[:,:,None])[:,:,0]\n'
                                              '        params[jj]=beta; '
                                              'cov[jj]=C*vs[jj,None,None]+G@Sinv[np.ix_(ix,ix)]@G.swapaxes(1,2)\n'
                                              '        r=corrected-(A@beta[:,:,None])[:,:,0]; '
                                              'objective+=float(np.sum(r*(r@W.T)/vs[jj,None]))\n'
                                              '    return '
                                              'PhysicalNetworkFit(params,cov,marginal,pval,dof,ref_noise,objective,int(total_dof),float(chi2.sf(objective,total_dof)))\n'
                                              '\n'
                                              '\n'
                                              'class TemporalProjector:\n'
                                              '    """Reuse a bounded temporal GLS projector by actual '
                                              'valid-IFG pattern."""\n'
                                              '    def '
                                              '__init__(self,pairs,Q,*,n_epochs,reference,cache_masks=4):\n'
                                              '        self.e=np.asarray(pairs); '
                                              'self.Q=np.asarray(Q,dtype=float)\n'
                                              '        self.n_epochs=n_epochs; self.reference=reference; '
                                              'self.cache_masks=cache_masks\n'
                                              '        if self.e.ndim!=2 or self.e.shape[1]!=2 or '
                                              "self.e.dtype.kind not in 'iu' or np.any(self.e<0) or "
                                              'np.any(self.e>=n_epochs) or '
                                              'self.Q.shape!=(len(self.e),len(self.e)) or not '
                                              '0<=reference<n_epochs or cache_masks<1:\n'
                                              "            raise ValueError('invalid temporal graph or "
                                              "covariance')\n"
                                              '        self.cache=OrderedDict()\n'
                                              '\n'
                                              '    def solve(self,y):\n'
                                              '        from scipy.sparse import coo_matrix\n'
                                              '        from scipy.sparse.csgraph import '
                                              'connected_components\n'
                                              '        e=self.e; y=np.asarray(y,dtype=float)\n'
                                              "        if y.shape!=(len(e),): raise ValueError('invalid "
                                              "temporal observations')\n"
                                              '        ix=np.flatnonzero(np.isfinite(y)); key=ix.tobytes()\n'
                                              '        out=np.full(self.n_epochs,np.nan); '
                                              'residual=np.full(len(e),np.nan)\n'
                                              '        if key in self.cache:\n'
                                              '            value=self.cache.pop(key); self.cache[key]=value\n'
                                              '        else:\n'
                                              '            a,b=e[ix].T\n'
                                              '            '
                                              '_,labels=connected_components(coo_matrix((np.ones(len(ix)*2),(np.r_[a,b],np.r_[b,a])),shape=(self.n_epochs,self.n_epochs)).tocsr(),directed=False)\n'
                                              '            '
                                              'nodes=np.flatnonzero(labels==labels[self.reference]); '
                                              'value=None\n'
                                              '            if len(nodes)>=2:\n'
                                              '                '
                                              'use=ix[(labels[a]==labels[self.reference])&(labels[b]==labels[self.reference])]; '
                                              'keep=nodes[nodes!=self.reference]\n'
                                              '                '
                                              'A=(e[use,1,None]==keep).astype(float)-(e[use,0,None]==keep).astype(float)\n'
                                              '                '
                                              'W=cho_solve(_factor(self.Q[np.ix_(use,use)]),np.eye(len(use)))\n'
                                              '                WA=W@A; fac=_factor(A.T@WA); '
                                              'P=cho_solve(fac,WA.T)\n'
                                              '                '
                                              'base=np.diag(cho_solve(fac,np.eye(len(keep)))).copy()\n'
                                              '                value=(use,keep,A,P,base)\n'
                                              '            self.cache[key]=value\n'
                                              '            if len(self.cache)>self.cache_masks: '
                                              'self.cache.popitem(last=False)\n'
                                              '        if value is None: return out,residual,0\n'
                                              '        use,keep,A,P,base=value; p=P@y[use]; '
                                              'out[self.reference]=0; out[keep]=p\n'
                                              '        residual[use]=y[use]-A@p\n'
                                              '        return out,residual,len(use)-len(keep)\n'
                                              '\n'
                                              '\n'
                                              '    def '
                                              'conditional_variance(self,y,height,velocity,parameter_covariance,*,spatial_reference=False,covariance_scale=1.):\n'
                                              '        """Use the same reference-connected GLS projection '
                                              'and fixed-integer BLUE covariance."""\n'
                                              '        from pystamps.estimation.phase_uncertainty import '
                                              'propagated_phase_diagonal\n'
                                              '        y=np.asarray(y,dtype=float); '
                                              'h=np.asarray(height,dtype=float); '
                                              'v=np.asarray(velocity,dtype=float)\n'
                                              '        if y.shape!=(len(self.e),) or h.shape!=y.shape or '
                                              'v.shape!=y.shape:\n'
                                              "            raise ValueError('invalid phase uncertainty "
                                              "axes')\n"
                                              '        if not np.isfinite(covariance_scale) or '
                                              'covariance_scale<=0: raise ValueError("invalid temporal '
                                              'covariance scale")\n'
                                              '        key=np.flatnonzero(np.isfinite(y)).tobytes()\n'
                                              '        if key not in self.cache: self.solve(y)\n'
                                              '        value=self.cache[key]\n'
                                              '        out=np.full(self.n_epochs,np.nan)\n'
                                              '        if value is None: return out\n'
                                              '        use,keep,A,P,base=value\n'
                                              '        if spatial_reference:\n'
                                              '            out[keep]=0.\n'
                                              '        else:\n'
                                              '            '
                                              'out[keep]=propagated_phase_diagonal(P,base*covariance_scale,h[use],v[use],parameter_covariance)\n'
                                              '        out[self.reference]=0.\n'
                                              '        return out\n'
                                              '\n'
                                              '\n'
                                              'def temporal_gls(y,pairs,Q,*,n_epochs,reference):\n'
                                              '    """Invert reference-connected temporal component; return '
                                              'NaN elsewhere."""\n'
                                              '    return '
                                              'TemporalProjector(pairs,Q,n_epochs=n_epochs,reference=reference).solve(y)\n',
 'pystamps/workflows/geodetic_aps.py': '"""S03: local APS prediction and deformation-model refit on S02 '
                                       'control points."""\n'
                                       'from dataclasses import asdict,replace\n'
                                       'import os\n'
                                       'from pathlib import Path\n'
                                       'import tempfile\n'
                                       'import shutil\n'
                                       'import h5py\n'
                                       'import numpy as np\n'
                                       'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, '
                                       'deformation_design, temporal_atmosphere_residual, predict_epoch, '
                                       'SpatialAPSProjector\n'
                                       'from pystamps.runtime.resources import ResourceBudget\n'
                                       'from pystamps.estimation.aps_temporal_cache import '
                                       'APSResidualProjector\n'
                                       '\n'
                                       '\n'
                                       'def '
                                       'correct_geodetic_aps(network_path,output,*,config,budget=None,scratch_dir=None):\n'
                                       '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                       '    src=Path(network_path).resolve(); out=Path(output).resolve()\n'
                                       '    if out.exists(): raise FileExistsError(out)\n'
                                       '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                       "    with h5py.File(src,'r') as f:\n"
                                       "        if f.attrs.get('schema')!='pystamps.geodetic_network.v1': "
                                       "raise ValueError('S02 network schema required')\n"
                                       "        n,t=f['acquisition_phase_rad'].shape\n"
                                       "        ref_epoch=int(f.attrs['reference_epoch']); "
                                       "dates=f['dates'][:].astype('datetime64[D]')\n"
                                       "        ids=f['point_ids'][:]; xy=f['xy_m'][:]; "
                                       "flag=f['node_model_flag'][:]\n"
                                       "        ref=np.flatnonzero(ids==f.attrs['reference_point_id'])\n"
                                       '        if len(ref)!=1 or not 0<=ref_epoch<t or dates.shape!=(t,) or '
                                       'np.isnat(dates).any() or len(np.unique(dates))!=t or xy.shape!=(n,2) '
                                       'or not np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=n or '
                                       'flag.shape!=(n,):\n'
                                       "            raise ValueError('invalid network identity, date or "
                                       "coordinate axis')\n"
                                       "        ref=int(ref[0]); wavelength=float(f.attrs['wavelength_m']); "
                                       "sign=int(f.attrs['los_phase_sign'])\n"
                                       '        if not np.isfinite(wavelength) or wavelength<=0 or sign not '
                                       "in (-1,1): raise ValueError('invalid LOS conversion')\n"
                                       '        factor=sign*wavelength*1000/(4*np.pi)\n'
                                       "        eligible=(flag==0) if config.anchor_policy=='unflagged' else "
                                       'np.isin(flag,[0,1]); eligible[ref]=False\n'
                                       '        if eligible.sum()<config.min_neighbors: raise '
                                       "ValueError('too few eligible APS anchors')\n"
                                       '        '
                                       'A,names=deformation_design(dates,ref_epoch,config.deformation_model)\n'
                                       '        # Histories are disk-backed. Bound metadata and spatial '
                                       'solve workspace.\n'
                                       '        '
                                       'free=budget.work_bytes-512*n-512*t*t-512*(2*config.neighbors)**2\n'
                                       "        if free<max(1024**2,128*t): raise MemoryError('APS "
                                       "metadata/workspace exceeds budget')\n"
                                       '        cache_bytes=min(32*1024**2,free//4)\n'
                                       '        '
                                       'projector=APSResidualProjector(dates,ref_epoch,A,config,cache_bytes=cache_bytes)\n'
                                       '        spatial_cache_bytes=min(256*1024**2,free//4)\n'
                                       '        '
                                       'block=max(1,min(512,(free-cache_bytes-spatial_cache_bytes)//(128*t)))\n'
                                       '        with '
                                       "tempfile.TemporaryDirectory(prefix='pystamps-aps-',dir=scratch_dir) "
                                       'as td:\n'
                                       '            if shutil.disk_usage(td).free<24*n*t+1024**2: raise '
                                       "OSError('insufficient APS scratch')\n"
                                       '            '
                                       "residual=np.memmap(Path(td)/'residual',mode='w+',dtype='f8',shape=(t,n))\n"
                                       '            '
                                       "phase=np.memmap(Path(td)/'phase',mode='w+',dtype='f8',shape=(t,n))\n"
                                       '            for a in range(0,n,block):\n'
                                       "                b=min(n,a+block); y=f['acquisition_phase_rad'][a:b]; "
                                       'phase[:,a:b]=y.T\n'
                                       '                for i in range(a,b):\n'
                                       '                    residual[:,i]=projector.apply(y[i-a]) if '
                                       'eligible[i] else np.nan\n'
                                       '            if np.any(np.isfinite(phase[:,ref]) & '
                                       "(np.abs(phase[:,ref])>1e-6)): raise ValueError('spatial reference "
                                       "phase must be zero')\n"
                                       '            if np.any(np.isfinite(phase[ref_epoch]) & '
                                       "(np.abs(phase[ref_epoch])>1e-6)): raise ValueError('temporal "
                                       "reference phase must be zero')\n"
                                       '            phase.flush(); residual.flush()\n'
                                       '            '
                                       'requested_covariance=(config.range_m,config.sill_rad2,config.nugget_rad2)\n'
                                       '            calibration=None\n'
                                       "            if config.covariance_method=='pooled_robust':\n"
                                       '                from '
                                       'pystamps.corrections.atmosphere.geodetic_variogram import '
                                       'fit_pooled_variogram\n'
                                       '                '
                                       'calibration=fit_pooled_variogram(xy,residual,eligible,ref_epoch,config,work_bytes=free-cache_bytes)\n'
                                       '                '
                                       'config=replace(config,range_m=calibration.range_m,sill_rad2=calibration.sill_rad2,nugget_rad2=calibration.nugget_rad2)\n'
                                       "                print(f'[APS_VARIOGRAM] range={config.range_m:.3f} "
                                       'm; sill={config.sill_rad2:.6g}; '
                                       "nugget={config.nugget_rad2:.6g}',flush=True)\n"
                                       '            '
                                       'spatial=SpatialAPSProjector(xy,eligible,xy,xy[ref],config,reference_index=ref,cache_bytes=spatial_cache_bytes,workers=budget.cpu_threads,block=block)\n'
                                       '            '
                                       "fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                       'os.close(fd); tmp=Path(name)\n'
                                       '            try:\n'
                                       "                with h5py.File(tmp,'w') as o:\n"
                                       '                    for key in '
                                       "('dates','point_ids','xy_m','radar_rows','radar_cols','node_model_flag','node_parameters','node_parameter_covariance'):\n"
                                       '                        f.copy(key,o)\n'
                                       '                    for k in '
                                       "('reference_point_id','reference_epoch','wavelength_m','los_phase_sign','xy_crs','reference_height_m'):\n"
                                       '                        o.attrs[k]=f.attrs[k]\n'
                                       '                    '
                                       "o.attrs.update(schema='pystamps.geodetic_aps.v1',status='aps_corrected_source_phase',source_network=str(src),\n"
                                       "                        aps_model=f'{config.kriging_solver} local "
                                       'differential kriging; leave target and reference out; '
                                       "{config.covariance_method} exponential covariance',\n"
                                       "                        variance_interpretation='conditional spatial "
                                       'prediction error under specified covariance; no temporal, geometry, '
                                       "ambiguity, or orbit uncertainty',\n"
                                       "                        los_interpretation='residual-height and "
                                       'modeled APS removed; residual orbit and model errors remain; '
                                       "positive toward radar',\n"
                                       "                        parameter_fit='OLS descriptive fit on "
                                       "corrected observed acquisition phases; no formal covariance',\n"
                                       "                        model_parameter_units='velocity: mm/year; "
                                       "acceleration: mm/year^2; harmonic coefficients: mm')\n"
                                       '                    for k,v in asdict(config).items(): o.attrs[k]=v\n'
                                       '                    '
                                       "o.attrs['requested_covariance_range_sill_nugget']=requested_covariance\n"
                                       '                    if calibration is not None:\n'
                                       '                        '
                                       "o.attrs['variogram_fit_interpretation']='pooled robust residual "
                                       'semivariogram; conditional empirical spatial model, not '
                                       "independently calibrated atmosphere variance'\n"
                                       '                        '
                                       "o.attrs['variogram_fit_condition']=calibration.condition\n"
                                       '                        '
                                       "o.attrs['variogram_sample_point_count']=calibration.sample_points\n"
                                       '                        '
                                       "o.attrs['variogram_sample_epoch_count']=calibration.sample_epochs\n"
                                       '                        '
                                       "o.create_dataset('variogram_distance_m',data=calibration.distance_m)\n"
                                       '                        '
                                       "o.create_dataset('variogram_semivariance_rad2',data=calibration.semivariance_rad2)\n"
                                       '                        '
                                       "o.create_dataset('variogram_pair_epoch_count',data=calibration.count)\n"
                                       '                    '
                                       "o.create_dataset('model_names',data=np.asarray(names,dtype='S40')); "
                                       "o.create_dataset('model_design',data=A)\n"
                                       '                    '
                                       "o.create_dataset('aps_anchor_eligible',data=eligible)\n"
                                       '                    chunk=(min(n,256),min(t,32))\n'
                                       "                    def ds(key,dtype='f8',fill=np.nan): return "
                                       'o.create_dataset(key,shape=(n,t),dtype=dtype,chunks=chunk,fillvalue=fill)\n'
                                       "                    aps=ds('aps_rad'); "
                                       "var=ds('aps_prediction_variance_rad2'); "
                                       "cnt=ds('aps_anchor_count','i4',0)\n"
                                       "                    corr=ds('aps_corrected_phase_rad'); "
                                       "los=ds('aps_corrected_los_mm'); "
                                       "valid=ds('aps_applied','bool',False)\n"
                                       '                    # epoch-major computation, batched writes by '
                                       'column; use bounded disk buffers for final row fits.\n'
                                       '                    for j in range(t):\n'
                                       '                        y=np.asarray(phase[j]); '
                                       'observed=np.isfinite(y)\n'
                                       '                        if j==ref_epoch:\n'
                                       '                            p=np.where(observed,0.,np.nan); '
                                       "v=p.copy(); c=np.zeros(n,'i4')\n"
                                       '                        else:\n'
                                       '                            '
                                       'p,v,c=spatial.predict(np.asarray(residual[j]),observed)\n'
                                       '                        z=y-p; aps[:,j]=p; var[:,j]=v; cnt[:,j]=c; '
                                       'corr[:,j]=z; los[:,j]=z*factor; valid[:,j]=np.isfinite(z)\n'
                                       '                        if j==0 or j+1==t or (j+1)%20==0: '
                                       "print(f'[APS] {j+1}/{t} epochs',flush=True)\n"
                                       '                    '
                                       'o.attrs.update(spatial_cache_hits=spatial.hits,spatial_cache_misses=spatial.misses,spatial_cache_streamed=spatial.streamed)\n'
                                       '                    # Keep conditional pre-APS and spatial APS '
                                       'uncertainties separate.\n'
                                       "                    o.attrs['uncertainty_interpretation']='pre-APS "
                                       'propagated BLUE noise and conditional APS prediction standard '
                                       'deviations are separate; no total corrected LOS uncertainty '
                                       "claimed'\n"
                                       "                    ast=ds('aps_prediction_std_mm'); "
                                       "pst=ds('height_corrected_los_std_mm')\n"
                                       "                    has_variance='acquisition_phase_variance_rad2' "
                                       'in f\n'
                                       '                    '
                                       "o.attrs['pre_aps_uncertainty_available']=has_variance\n"
                                       '                    for a in range(0,n,block):\n'
                                       '                        b=min(n,a+block); '
                                       'ast[a:b]=np.sqrt(var[a:b])*abs(factor)\n'
                                       '                        if has_variance: '
                                       "pst[a:b]=np.sqrt(f['acquisition_phase_variance_rad2'][a:b])*abs(factor)\n"
                                       '                    '
                                       "par=o.create_dataset('deformation_model_parameters_mm',shape=(n,A.shape[1]),dtype='f8',fillvalue=np.nan)\n"
                                       '                    '
                                       "rms=o.create_dataset('deformation_residual_rms_mm',shape=(n,),dtype='f8',fillvalue=np.nan)\n"
                                       '                    '
                                       "counts=o.create_dataset('deformation_valid_count',shape=(n,),dtype='i4')\n"
                                       '                    for a in range(0,n,block):\n'
                                       '                        b=min(n,a+block); Z=los[a:b]\n'
                                       '                        for i,y in enumerate(Z,a):\n'
                                       '                            good=np.isfinite(y); '
                                       'good[ref_epoch]=False; counts[i]=good.sum()\n'
                                       '                            if '
                                       'good.sum()<max(config.min_observations,A.shape[1]+1) or '
                                       'np.linalg.matrix_rank(A[good])!=A.shape[1]: continue\n'
                                       '                            '
                                       'p=np.linalg.lstsq(A[good],y[good],rcond=None)[0]; par[i]=p; '
                                       'rms[i]=np.sqrt(np.mean((y[good]-A[good]@p)**2))\n'
                                       '                os.link(tmp,out)\n'
                                       '            finally: tmp.unlink(missing_ok=True)\n'
                                       '            del phase,residual\n'
                                       '    return out\n',
 'pystamps/workflows/geodetic_densify.py': '"""S04: common-datum PS/DS-assisted densification, physical '
                                           'refit and APS."""\n'
                                           'from dataclasses import fields,replace\n'
                                           'import os\n'
                                           'from pathlib import Path\n'
                                           'import shutil\n'
                                           'import tempfile\n'
                                           'import h5py\n'
                                           'import numpy as np\n'
                                           'from scipy.spatial import cKDTree\n'
                                           'from pystamps.phase.geodetic_densify import fit_target,wrap\n'
                                           'from pystamps.estimation.stochastic import MaskWhitening, '
                                           'ScaledWhitening, point_variance_scales\n'
                                           'from pystamps.estimation.correlated_network import '
                                           'TemporalProjector\n'
                                           'from pystamps.corrections.atmosphere.geodetic_aps import '
                                           'APSConfig, deformation_design, '
                                           'temporal_atmosphere_residual,differential_prediction,SpatialAPSProjector\n'
                                           'from pystamps.io.gamma.geodetic_geometry import '
                                           'GammaArcGeometry\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.io.gamma.source_identity import '
                                           'gamma_metadata_signature\n'
                                           'from pystamps.estimation.aps_temporal_cache import '
                                           'APSResidualProjector\n'
                                           'from pystamps.estimation.temporal_hypothesis import '
                                           'TemporalHypothesisTest\n'
                                           '\n'
                                           '\n'
                                           'def '
                                           'predict_new_targets(anchor_xy,residual,eligible,target_xy,observed,ref_xy,cfg,*,workers=1,block=512):\n'
                                           '    """Predict target-reference APS using S03\'s same '
                                           'conditional model, only PS anchors."""\n'
                                           '    return '
                                           'SpatialAPSProjector(anchor_xy,eligible,target_xy,ref_xy,cfg,workers=workers,block=block).predict(residual,observed)\n'
                                           '\n'
                                           '\n'
                                           'def checked_temporal_solution(projector, y, *, min_redundancy, '
                                           'max_rms_rad):\n'
                                           '    phase,residual,dof=projector.solve(y)\n'
                                           '    good=np.isfinite(residual)\n'
                                           '    rms=float(np.sqrt(np.mean(residual[good]**2))) if good.any() '
                                           'else np.nan\n'
                                           '    accepted=dof>=min_redundancy and np.isfinite(rms) and '
                                           'rms<=max_rms_rad\n'
                                           '    return phase,residual,dof,rms,accepted\n'
                                           '\n'
                                           '\n'
                                           'def '
                                           'densify_geodetic(project,network_path,aps_path,support_path,output,*,config,\n'
                                           '                      '
                                           'max_anchor_distance_m,neighbors=6,min_anchors=2,min_consensus_fraction=0.75,\n'
                                           '                      '
                                           "min_temporal_redundancy=1,max_temporal_rms_rad=.6,max_fit_rms_rad=2.,anchor_policy='unflagged',\n"
                                           '                      '
                                           'budget=None,scratch_dir=None,temporal_qc="diagnose",temporal_alpha=.01,temporal_max_cycles=2,temporal_min_gap=9.,temporal_max_errors=1,temporal_max_hypotheses=1000000,temporal_integer_kernel="auto",\n'
                                           '                      '
                                           "ds_observation='raw_diff',linked_epoch_sigma_rad=None,max_linked_geometry_error_rad=.3):\n"
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    if not np.isfinite(max_anchor_distance_m) or '
                                           'max_anchor_distance_m<=0 or not 2<=min_anchors<=neighbors<=64 or '
                                           'not 0<min_consensus_fraction<=1 or min_temporal_redundancy<1 or '
                                           'not np.isfinite(max_temporal_rms_rad) or max_temporal_rms_rad<=0 '
                                           'or not np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0 or '
                                           "anchor_policy not in ('unflagged','all_estimable'):\n"
                                           "        raise ValueError('invalid densification controls')\n"
                                           '    if type(temporal_max_errors) is not int or '
                                           'temporal_max_errors not in (1,2) or '
                                           'type(temporal_max_hypotheses) is not int or '
                                           'temporal_max_hypotheses<1: raise ValueError("invalid temporal '
                                           'hypothesis bounds")\n'
                                           "    if temporal_integer_kernel not in ('auto','python','native') "
                                           "or temporal_qc not in ('off','diagnose','reject') or not "
                                           '0<temporal_alpha<1 or type(temporal_max_cycles) is not int or '
                                           'not 1<=temporal_max_cycles<=16 or not '
                                           'np.isfinite(temporal_min_gap) or temporal_min_gap<0: raise '
                                           "ValueError('invalid temporal hypothesis settings')\n"
                                           "    if ds_observation not in ('raw_diff','linked') or not "
                                           'np.isfinite(max_linked_geometry_error_rad) or '
                                           'max_linked_geometry_error_rad<=0:\n'
                                           "        raise ValueError('invalid DS observation or geometry "
                                           "tolerance')\n"
                                           "    if ds_observation=='linked' and (linked_epoch_sigma_rad is "
                                           'None or not np.isfinite(linked_epoch_sigma_rad) or '
                                           'linked_epoch_sigma_rad<=0):\n'
                                           "        raise ValueError('linked observation requires calibrated "
                                           "positive linked_epoch_sigma_rad')\n"
                                           "    if ds_observation=='raw_diff' and linked_epoch_sigma_rad is "
                                           'not None:\n'
                                           "        raise ValueError('linked_epoch_sigma_rad is only valid "
                                           "for linked observation')\n"
                                           '    out=Path(output).resolve(); '
                                           'src=Path(network_path).resolve(); ap=Path(aps_path).resolve(); '
                                           'sp=Path(support_path).resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise '
                                           'FileNotFoundError(out.parent)\n'
                                           '    dates=project.network.acquisitions.dates; '
                                           'pairs=project.network.pairs; ne=len(dates); t=len(pairs)\n'
                                           "    with h5py.File(src,'r') as c,h5py.File(ap,'r') as "
                                           "a,h5py.File(sp,'r') as d:\n"
                                           "        if c.attrs.get('schema')!='pystamps.geodetic_network.v1' "
                                           "or a.attrs.get('schema')!='pystamps.geodetic_aps.v1' or "
                                           "d.attrs.get('schema')!='pystamps.geodetic_support.v1': raise "
                                           "ValueError('S02, S03 and S04 support schemas required')\n"
                                           "        if Path(a.attrs['source_network']).resolve()!=src: raise "
                                           "ValueError('APS must derive from supplied network')\n"
                                           '        for f in (c,a,d):\n'
                                           '            if not '
                                           "np.array_equal(f['dates'][:].astype('datetime64[D]'),dates): "
                                           "raise ValueError('acquisition axis mismatch')\n"
                                           '        for f in (c,d):\n'
                                           "            if not np.array_equal(f['ifg_pairs'][:],pairs): "
                                           "raise ValueError('directed IFG axis mismatch')\n"
                                           "        for key in ('reference_epoch','xy_crs'):\n"
                                           '            if c.attrs[key]!=a.attrs[key] or '
                                           "c.attrs[key]!=d.attrs[key]: raise ValueError(f'{key} mismatch')\n"
                                           '        for key in '
                                           "('reference_point_id','reference_height_m','wavelength_m','los_phase_sign'):\n"
                                           '            if c.attrs[key]!=a.attrs[key]: raise '
                                           "ValueError(f'network/APS {key} mismatch')\n"
                                           '        for key in '
                                           "('range_looks','azimuth_looks','rslc_shape','ifg_shape'):\n"
                                           '            if not np.array_equal(c.attrs[key],d.attrs[key]): '
                                           "raise ValueError(f'{key} mismatch')\n"
                                           '        source_signature=gamma_metadata_signature(project)\n'
                                           "        if not bool(d.attrs.get('phase_aligned',False)) or "
                                           "d.attrs.get('source_metadata_signature')!=source_signature: "
                                           "raise ValueError('aligned support from the unchanged GAMMA "
                                           "source required')\n"
                                           "        nr=c['point_ids'].shape[0]; n=d['radar_rows'].shape[0]; "
                                           "ref_epoch=int(c.attrs['reference_epoch']); "
                                           "rh=float(c.attrs['reference_height_m'])\n"
                                           '        if nr<min_anchors+1 or n<1 or not 0<=ref_epoch<ne or not '
                                           'np.isfinite(rh) or abs(rh)>config.max_abs_node_height_m: raise '
                                           "ValueError('invalid point or reference axis/height bound')\n"
                                           '        reserve=512*n+1024*nr+256*t*t+256*t*ne+128*ne*ne\n'
                                           '        nh,nv=config.grid_sizes(); '
                                           'fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                           '        free=budget.work_bytes-reserve-fit_bytes-32*1024**2\n'
                                           '        if free<max(1024**2,256*(t+ne)): raise '
                                           "MemoryError('densification working budget too small')\n"
                                           "        rows=d['radar_rows'][:]; cols=d['radar_cols'][:]; "
                                           "xy=d['xy_m'][:]\n"
                                           "        pr=c['radar_rows'][:]; pc=c['radar_cols'][:]; "
                                           "pxy=c['xy_m'][:]; ids=c['point_ids'][:]; "
                                           "flag=c['node_model_flag'][:]; ppar=c['node_parameters'][:]\n"
                                           '        if xy.shape!=(n,2) or pxy.shape!=(nr,2) or not '
                                           'np.isfinite(xy).all() or not np.isfinite(pxy).all(): raise '
                                           "ValueError('invalid coordinates')\n"
                                           '        for key in '
                                           "('point_ids','radar_rows','radar_cols','xy_m','node_model_flag','node_parameters','node_parameter_covariance'):\n"
                                           '            if not '
                                           'np.array_equal(c[key][:],a[key][:],equal_nan=True): raise '
                                           "ValueError(f'network/APS {key} differs')\n"
                                           '        for key in '
                                           "('diff_wrapped_rad','linked_ifg_rad','matched_ifg'):\n"
                                           "            if d[key].shape!=(n,t): raise ValueError('support "
                                           "IFG dimension differs')\n"
                                           "        if c['relative_ifg_phase_rad'].shape!=(nr,t) or "
                                           "c['height_coefficient_rad_per_m'].shape!=(nr,t) or "
                                           "c['acquisition_phase_rad'].shape!=(nr,ne): raise "
                                           "ValueError('control phase axis mismatch')\n"
                                           "        ref=np.flatnonzero(ids==c.attrs['reference_point_id']);\n"
                                           "        if len(ref)!=1: raise ValueError('missing spatial "
                                           "reference')\n"
                                           '        ref=int(ref[0]); '
                                           'cvs=point_variance_scales(c["point_variance_scale"][:] if '
                                           '"point_variance_scale" in c else None,nr); '
                                           'dvs=point_variance_scales(d["point_variance_scale"][:] if '
                                           '"point_variance_scale" in d else None,n); '
                                           "width=int(c.attrs['ifg_shape'][1]); "
                                           "height=int(c.attrs['ifg_shape'][0])\n"
                                           '        for rr,cc in ((rows,cols),(pr,pc)):\n'
                                           "            if rr.dtype.kind not in 'iu' or cc.dtype.kind not in "
                                           "'iu' or np.any(rr<0) or np.any(cc<0) or np.any(rr>=height) or "
                                           "np.any(cc>=width): raise ValueError('invalid multilook "
                                           "coordinates')\n"
                                           "        if len(np.unique(rows.astype('i8')*width+cols))!=n or "
                                           "len(np.unique(pr.astype('i8')*width+pc))!=nr: raise "
                                           "ValueError('duplicate within source')\n"
                                           '        '
                                           "duplicate=np.isin(rows.astype('i8')*width+cols,pr.astype('i8')*width+pc)\n"
                                           '        # Construct baseline geometry once; recalculate target '
                                           'pixel coefficients in blocks.\n'
                                           '        '
                                           "geometry=GammaArcGeometry.from_project(project,rows[:1],cols[:1],geometry_epoch=int(c.attrs['geometry_epoch']),\n"
                                           '            '
                                           "range_looks=int(c.attrs['range_looks']),azimuth_looks=int(c.attrs['azimuth_looks']),\n"
                                           '            '
                                           "topo_sign=int(c.attrs['topo_phase_sign']),los_sign=int(c.attrs['los_phase_sign']),phase_geometry_confirmed=True)\n"
                                           '        if not '
                                           "np.isclose(geometry.radar.wavelength,c.attrs['wavelength_m'],rtol=1e-10,atol=0) "
                                           'or not '
                                           "np.allclose(geometry.velocity_rad_per_mm_yr,c['velocity_coefficient_rad_per_mm_yr'][:],rtol=1e-10,atol=1e-12): "
                                           "raise ValueError('physical geometry/velocity coefficients "
                                           "differ')\n"
                                           "        Q=2*c['point_ifg_covariance_rad2'][:]; "
                                           'vcoef=geometry.velocity_rad_per_mm_yr; '
                                           "href=c['height_coefficient_rad_per_m'][ref];\n"
                                           '        linked_model=None\n'
                                           "        if ds_observation=='linked':\n"
                                           '            from pystamps.estimation.linked_observation import '
                                           'LinkedObservationModel\n'
                                           '            '
                                           'linked_model=LinkedObservationModel(pairs,ne,linked_epoch_sigma_rad,cvs[ref]*Q/2)\n'
                                           '            Q=linked_model.covariance\n'
                                           '        '
                                           'white=MaskWhitening(Q,max_bytes=max(8*t*t+256,32*1024**2)); '
                                           'temporal=TemporalProjector(pairs,Q,n_epochs=ne,reference=ref_epoch)\n'
                                           '        '
                                           'tester=TemporalHypothesisTest(pairs,Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//8,32*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses,integer_kernel=temporal_integer_kernel) '
                                           "if temporal_qc!='off' else None\n"
                                           "        eligible=(flag==0) if anchor_policy=='unflagged' else "
                                           'np.isin(flag,[0,1])\n'
                                           '        eligible &= '
                                           'np.isfinite(ppar).all(axis=1)&(np.abs(ppar[:,0]+rh)<=config.max_abs_node_height_m); '
                                           'eligible[ref]=False\n'
                                           '        anchor_ids=np.flatnonzero(eligible)\n'
                                           "        if len(anchor_ids)<min_anchors: raise ValueError('too "
                                           "few eligible nonreference PS anchors')\n"
                                           '        tree=cKDTree(pxy[anchor_ids]); '
                                           'k=min(neighbors,len(anchor_ids)); '
                                           'block=max(1,min(256,(free*3//4)//max(1,256*(t+ne)+128*k)))\n'
                                           "        apscfg=APSConfig(**{f.name:a.attrs.get(f.name,'separate' "
                                           "if f.name=='kriging_solver' else f.default) for f in "
                                           'fields(APSConfig)})\n'
                                           '        '
                                           'A,names=deformation_design(dates,ref_epoch,apscfg.deformation_model)\n'
                                           '        if not '
                                           "np.array_equal(a['model_names'][:],np.asarray(names,dtype='S40')) "
                                           "or not np.allclose(a['model_design'][:],A): raise "
                                           "ValueError('APS model design differs')\n"
                                           "        apseligible=a['aps_anchor_eligible'][:].astype(bool); "
                                           'apseligible[ref]=False\n'
                                           '        # Validate source raw anchor phase modulo 2pi against '
                                           'S02. Sample once per IFG.\n'
                                           '        reference_raw=np.full(t,np.nan)\n'
                                           '        order=np.lexsort((pc,pr));\n'
                                           '        for j in range(t):\n'
                                           '            '
                                           'z=project.interferogram(j).sample(pr[order],pc[order]); '
                                           'zz=np.empty(nr,dtype=np.complex64); zz[order]=z\n'
                                           '            if np.isfinite(zz[ref]) and abs(zz[ref])>0: '
                                           'reference_raw[j]=np.angle(zz[ref])\n'
                                           "            y=c['relative_ifg_phase_rad'][:,j]; "
                                           'good=np.isfinite(y)\n'
                                           '            if good.any():\n'
                                           '                if not np.isfinite(reference_raw[j]) or '
                                           'np.any(~np.isfinite(zz[good])|(np.abs(zz[good])==0)) or '
                                           'np.max(np.abs(wrap(y[good]-np.angle(zz[good])+reference_raw[j])))>1e-5:\n'
                                           "                    raise ValueError(f'S02 anchor phase "
                                           "inconsistent with GAMMA DIFF {j}')\n"
                                           '        with '
                                           "tempfile.TemporaryDirectory(prefix='pystamps-densify-',dir=scratch_dir) "
                                           'as td:\n'
                                           '            if shutil.disk_usage(td).free<8*nr*(2*t+ne)+1024**2: '
                                           "raise OSError('insufficient densification scratch')\n"
                                           '            '
                                           "rel=np.memmap(Path(td)/'relative',mode='w+',dtype='f8',shape=(nr,t)); "
                                           "hc=np.memmap(Path(td)/'height',mode='w+',dtype='f8',shape=(nr,t)); "
                                           "res=np.memmap(Path(td)/'aps_residual',mode='w+',dtype='f8',shape=(ne,nr)); "
                                           'res[:]=np.nan\n'
                                           '            '
                                           'projector=APSResidualProjector(dates,ref_epoch,A,apscfg,cache_bytes=min(32*1024**2,free//8))\n'
                                           '            for b0 in range(0,nr,block):\n'
                                           '                b1=min(nr,b0+block); '
                                           "rel[b0:b1]=c['relative_ifg_phase_rad'][b0:b1]; "
                                           "hc[b0:b1]=c['height_coefficient_rad_per_m'][b0:b1]\n"
                                           "                y=c['acquisition_phase_rad'][b0:b1]\n"
                                           '                '
                                           "reconstructed=a['aps_corrected_phase_rad'][b0:b1]+a['aps_rad'][b0:b1]\n"
                                           '                present=np.isfinite(reconstructed)\n'
                                           '                if np.any(~np.isfinite(y[present])) or not '
                                           'np.allclose(y[present],reconstructed[present],rtol=1e-10,atol=1e-8): '
                                           "raise ValueError('APS corrected phase does not correspond to "
                                           "current S02 input')\n"
                                           '                for i in range(b0,b1):\n'
                                           '                    if apseligible[i]: '
                                           'res[:,i]=projector.apply(y[i-b0])\n'
                                           '            rel.flush(); hc.flush(); res.flush()\n'
                                           '            '
                                           "fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                           'os.close(fd); tmp=Path(name)\n'
                                           '            try:\n'
                                           "                with h5py.File(tmp,'w') as f:\n"
                                           '                    for key in '
                                           "('reference_point_id','reference_epoch','reference_height_m','wavelength_m','los_phase_sign','xy_crs','range_looks','azimuth_looks','ifg_shape','rslc_shape'): "
                                           'f.attrs[key]=c.attrs[key]\n'
                                           '                    '
                                           "f.attrs.update(schema='pystamps.geodetic_psds.v1',status='research_height_and_aps_corrected',source_network=str(src),source_aps=str(ap),source_support=str(sp),source_metadata_signature=source_signature,\n"
                                           "                        phase_method=('DS linked phase for "
                                           'integer proposals and final linked observation GLS; raw DIFF '
                                           "used only for support screening' if linked_model is not None "
                                           "else 'DS linked phase for integer proposals; consensus raw GAMMA "
                                           "DIFF lift; exact fixed-integer target GLS'),\n"
                                           "                        covariance_interpretation=('conditional "
                                           'linked target epoch noise plus raw reference IFG covariance; not '
                                           "total corrected displacement uncertainty' if linked_model is not "
                                           "None else 'conditional target parameter covariance from assumed "
                                           '(scale_target+scale_ref)*Q; not total corrected displacement '
                                           "uncertainty'),\n"
                                           "                        los_interpretation='residual height and "
                                           'modeled APS removed; residual orbit and integer/model errors '
                                           "remain; positive toward radar',\n"
                                           "                        status_codes='0: accepted; 1: duplicate "
                                           'control; 2: support rejected; 3: insufficient anchors; 4: '
                                           'integer consensus failure; 5: rank/condition failure; 6: '
                                           'physical model failure; 7: temporal redundancy or residual '
                                           'failure; 8: insufficient APS/model support; 9: control model '
                                           "unavailable; 10: linked geometry mismatch',\n"
                                           '                        '
                                           'anchor_policy=anchor_policy,max_anchor_distance_m=max_anchor_distance_m,neighbors=neighbors,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,min_temporal_redundancy=min_temporal_redundancy,max_temporal_rms_rad=max_temporal_rms_rad,max_fit_rms_rad=max_fit_rms_rad)\n'
                                           '                    from dataclasses import asdict\n'
                                           '                    for key,value in asdict(config).items(): '
                                           'f.attrs[key]=value\n'
                                           '                    for key,value in '
                                           "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'model_names':np.asarray(names,dtype='S40'),'model_design':A,'radar_rows':np.r_[pr,rows],'radar_cols':np.r_[pc,cols],'xy_m':np.vstack((pxy,xy)),'source_type':np.r_[np.zeros(nr,'u1'),np.ones(n,'u1')],'source_index':np.r_[ids,np.arange(n)],'point_variance_scale':np.r_[cvs,dvs],'control_model_flag':flag,'ds_support_status':d['support_status'][:]}.items(): "
                                           'f.create_dataset(key,data=value)\n'
                                           "                    f.attrs['ds_observation']=ds_observation\n"
                                           '                    '
                                           "f.attrs['max_linked_geometry_error_rad']=max_linked_geometry_error_rad\n"
                                           '                    if linked_model is not None:\n'
                                           '                        '
                                           "f.attrs['linked_epoch_sigma_rad']=linked_epoch_sigma_rad\n"
                                           '                        '
                                           "f.attrs['linked_geometry_model']='orthogonal projection of "
                                           'target baseline coefficient to directed temporal incidence '
                                           'space; reference coefficient unchanged; discarded target term '
                                           "bounded'\n"
                                           '                        '
                                           "f.attrs['linked_covariance_interpretation']='calibrated "
                                           'independent latent target epoch noise, differenced to IFGs, plus '
                                           'independent raw reference IFG noise; selection, overlapping '
                                           "support, atmosphere and integer uncertainty excluded'\n"
                                           '                        '
                                           "f.attrs['linked_temporal_qc_interpretation']='linked phases have "
                                           'built-in temporal closure; QC tests integer lifts and '
                                           'reference/geometry inconsistency, not independent linked-phase '
                                           "quality'\n"
                                           '                        '
                                           "f.attrs['point_variance_scale_interpretation']='raw DIFF "
                                           "variance scale only; DS values unused in linked mode'\n"
                                           '                        '
                                           "f.create_dataset('ds_linked_relative_ifg_covariance_rad2',data=Q)\n"
                                           '                    total=nr+n\n'
                                           '                    '
                                           "f.create_dataset('point_observation_type',data=np.r_[np.zeros(nr,'u1'),np.full(n,1 "
                                           "if linked_model is not None else 0,'u1')])\n"
                                           "                    f.attrs['point_observation_type_codes']='0: "
                                           "raw DIFF; 1: linked target minus raw reference'\n"
                                           "                    def ds(key,shape,dtype='f8',fill=np.nan): "
                                           'return '
                                           'f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(total,128),*tuple(min(x,32) '
                                           'for x in shape[1:])),fillvalue=fill)\n'
                                           '                    '
                                           "geometry_error=ds('linked_geometry_error_bound_rad',(total,))\n"
                                           "                    stat=ds('point_status',(total,),'u1',255); "
                                           "pars=ds('physical_parameters',(total,2)); "
                                           "cov=ds('physical_parameter_covariance',(total,2,2))\n"
                                           '                    '
                                           "phase=ds('height_corrected_acquisition_phase_rad',(total,ne)); "
                                           "aps=ds('aps_rad',(total,ne)); "
                                           "var=ds('aps_prediction_variance_rad2',(total,ne)); "
                                           "los=ds('aps_corrected_los_mm',(total,ne)); "
                                           "final=ds('deformation_model_parameters_mm',(total,A.shape[1])); "
                                           "rms=ds('deformation_residual_rms_mm',(total,)); "
                                           "cnt=ds('aps_anchor_count',(total,ne),'i4',0)\n"
                                           '                    '
                                           "pst=ds('height_corrected_los_std_mm',(total,ne)); "
                                           "ast=ds('aps_prediction_std_mm',(total,ne))\n"
                                           '                    '
                                           "f.attrs['uncertainty_interpretation']='conditional pre-APS BLUE "
                                           'measurement standard deviation and separate conditional APS '
                                           'prediction standard deviation; cross covariance not modeled; not '
                                           "total corrected LOS uncertainty'\n"
                                           '                    '
                                           "ac=ds('integer_anchor_count',(total,),'i4',0); "
                                           "nc=ds('consensus_ifg_count',(total,),'i4',0); "
                                           "fc=ds('conflicting_ifg_count',(total,),'i4',0); "
                                           "tdof=ds('temporal_redundancy',(total,),'i4',0); "
                                           "fitr=ds('physical_residual_rms_rad',(total,))\n"
                                           '                    '
                                           'f.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,temporal_integer_kernel=temporal_integer_kernel,\n'
                                           "                        temporal_qc_interpretation='conditional "
                                           'closure diagnostics; proposed integer changes not applied; '
                                           'reject mode excludes nonpassing DS '
                                           "targets',temporal_qc_codes='0: null passes; 1: unique tested "
                                           'bounded alternative; 2: failed or ambiguous; 3: no redundancy; '
                                           "4: hypothesis cap; 255: not tested')\n"
                                           '                    '
                                           "qs=ds('temporal_qc_status',(total,),'u1',255); "
                                           "qd=ds('temporal_qc_dof',(total,),'i4',0); "
                                           "qi=ds('temporal_qc_candidate_ifg',(total,),'i4',-1); "
                                           "qk=ds('temporal_qc_candidate_cycles',(total,),'i4',0)\n"
                                           '                    '
                                           "qix=ds('temporal_qc_candidate_ifgs',(total,2),'i4',-1); "
                                           "qvec=ds('temporal_qc_candidate_cycle_vector',(total,2),'i4',0); "
                                           "qhyp=ds('temporal_qc_hypotheses',(total,),'i8',0)\n"
                                           "                    qp=ds('temporal_qc_p_diagnostic',(total,)); "
                                           "qg=ds('temporal_qc_candidate_gap',(total,))\n"
                                           "                    ri=ds('relative_ifg_phase_rad',(total,t)); "
                                           "hi=ds('height_corrected_ifg_phase_rad',(total,t)); "
                                           "tr=ds('temporal_ifg_residual_rad',(total,t)); "
                                           "trms=ds('temporal_residual_rms_rad',(total,))\n"
                                           '                    '
                                           "factor=float(c.attrs['los_phase_sign'])*float(c.attrs['wavelength_m'])*1000/(4*np.pi)\n"
                                           '                    for b0 in range(0,nr,block):\n'
                                           '                        b1=min(nr,b0+block); sl=slice(b0,b1); '
                                           "pp=a['deformation_model_parameters_mm'][sl];\n"
                                           '                        ok=np.isfinite(pp).all(axis=1); '
                                           'stat[sl]=np.where(ok,0,9); pars[sl]=ppar[sl]; '
                                           "cov[sl]=c['node_parameter_covariance'][sl]; "
                                           "phase[sl]=c['acquisition_phase_rad'][sl]; "
                                           "aps[sl]=a['aps_rad'][sl]; "
                                           "var[sl]=a['aps_prediction_variance_rad2'][sl]; "
                                           "los[sl]=a['aps_corrected_los_mm'][sl]; final[sl]=pp; "
                                           "rms[sl]=a['deformation_residual_rms_mm'][sl]; "
                                           "cnt[sl]=a['aps_anchor_count'][sl]; ri[sl]=rel[sl]; "
                                           "hi[sl]=c['height_corrected_ifg_phase_rad'][sl]; "
                                           "tdof[sl]=c['temporal_redundancy'][sl]\n"
                                           '                        for key,ds_qc in '
                                           "[('temporal_qc_status',qs),('temporal_qc_dof',qd),('temporal_qc_candidate_ifg',qi),('temporal_qc_candidate_cycles',qk),('temporal_qc_candidate_ifgs',qix),('temporal_qc_candidate_cycle_vector',qvec),('temporal_qc_hypotheses',qhyp),('temporal_qc_p_diagnostic',qp),('temporal_qc_candidate_gap',qg)]:\n"
                                           '                            if key in c: ds_qc[sl]=c[key][sl]\n'
                                           "                        if 'height_corrected_los_std_mm' in a: "
                                           "pst[sl]=a['height_corrected_los_std_mm'][sl]\n"
                                           '                        ast[sl]=np.sqrt(var[sl])*abs(factor)\n'
                                           "                        if 'temporal_ifg_residual_rad' in c:\n"
                                           '                            '
                                           "r=c['temporal_ifg_residual_rad'][sl]; tr[sl]=r; "
                                           'count=np.isfinite(r).sum(axis=1); '
                                           'trms[sl]=np.sqrt(np.divide(np.nansum(r*r,axis=1),count,out=np.full(len(r),np.nan),where=count>0))\n'
                                           '                    from pystamps.prep.gamma_geometry import '
                                           'calculate_candidate_geometry\n'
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
                                           "                        raw=d['diff_wrapped_rad'][b0:b1]; "
                                           "linked=d['linked_ifg_rad'][b0:b1]; "
                                           "matched=d['matched_ifg'][b0:b1]; "
                                           "support_status=d['support_status'][b0:b1]\n"
                                           '                        for j,i in enumerate(range(b0,b1)):\n'
                                           '                            p=nr+i\n'
                                           '                            if duplicate[i]: stat[p]=1; '
                                           'continue\n'
                                           '                            if support_status[j]!=0: stat[p]=2; '
                                           'continue\n'
                                           '                            '
                                           'anchor=anchor_ids[ix[j,np.isfinite(distances[j])]]\n'
                                           '                            if len(anchor)<min_anchors: '
                                           'stat[p]=3; continue\n'
                                           '                            if linked_model is not None and '
                                           'error[j]>max_linked_geometry_error_rad: stat[p]=10; continue\n'
                                           '                            # Raw DIFF matching is retained as a '
                                           'gate, never as an independent extra observation.\n'
                                           '                            obs=linked[j] if linked_model is not '
                                           'None else raw[j]\n'
                                           '                            noise_scale=1. if linked_model is '
                                           'not None else (dvs[i]+cvs[ref])/2\n'
                                           '                            '
                                           "result=fit_target(obs,linked[j],matched[j],reference_raw,H[j],href,rel[anchor],hc[anchor],ppar[anchor,0]+rh,vcoef,ScaledWhitening(white,noise_scale),config,reference_height_m=rh,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,max_mismatch_rad=float(d.attrs['max_mismatch_rad']),max_fit_rms_rad=max_fit_rms_rad,work_bytes=fit_bytes)\n"
                                           '                            ac[p]=result.anchor_count; '
                                           'nc[p]=result.consensus_count; fc[p]=result.conflict_count\n'
                                           '                            if result.status: '
                                           'stat[p]=result.status+2; continue\n'
                                           '                            if tester is not None:\n'
                                           '                                '
                                           'q=tester.test(result.relative_ifg,H[j],href,rh,variance_scale=noise_scale)\n'
                                           '                                qs[p]=q.status; qd[p]=q.dof; '
                                           'qi[p]=q.candidate_ifg; qk[p]=q.candidate_cycles; '
                                           'qp[p]=q.p_value; qg[p]=q.gap\n'
                                           '                                if q.candidate_ifgs:\n'
                                           '                                    '
                                           'qix[p,:len(q.candidate_ifgs)]=q.candidate_ifgs; '
                                           'qvec[p,:len(q.candidate_cycle_vector)]=q.candidate_cycle_vector\n'
                                           '                                qhyp[p]=q.hypotheses\n'
                                           "                                if temporal_qc=='reject' and "
                                           'q.status!=0: stat[p]=7; continue\n'
                                           '                            '
                                           'z,r,degree,rr,ok=checked_temporal_solution(temporal,result.height_corrected_ifg,min_redundancy=min_temporal_redundancy,max_rms_rad=max_temporal_rms_rad); '
                                           'tdof[p]=degree; tr[p]=r; trms[p]=rr\n'
                                           '                            if not ok: stat[p]=7; continue\n'
                                           '                            '
                                           'pst[p]=np.sqrt(temporal.conditional_variance(result.height_corrected_ifg,H[j],vcoef,result.covariance,covariance_scale=noise_scale))*abs(factor)\n'
                                           '                            stat[p]=8; '
                                           'pars[p]=result.parameters; cov[p]=result.covariance; '
                                           'fitr[p]=result.residual_rms_rad; ri[p]=result.relative_ifg; '
                                           'hi[p]=result.height_corrected_ifg; phase[p]=z\n'
                                           '                        if b0==0 or b1==n or (b0//block)%20==0: '
                                           "print(f'[DENSIFY] {b1}/{n} DS targets',flush=True)\n"
                                           '                    # No target contributes to its own APS or to '
                                           'other DS targets.\n'
                                           '                    '
                                           'spatial=SpatialAPSProjector(pxy,apseligible,xy,pxy[ref],apscfg,cache_bytes=min(256*1024**2,free//8),workers=budget.cpu_threads,block=block)\n'
                                           '                    for j in range(ne):\n'
                                           '                        z=phase[nr:,j]; observed=np.isfinite(z)\n'
                                           '                        if not '
                                           "np.isfinite(c['acquisition_phase_rad'][ref,j]): "
                                           "p=np.full(n,np.nan); v=p.copy(); count=np.zeros(n,'i4')\n"
                                           '                        elif j==ref_epoch: '
                                           'p=np.where(observed,0.,np.nan); v=p.copy(); '
                                           "count=np.zeros(n,'i4')\n"
                                           '                        else: '
                                           'p,v,count=spatial.predict(np.asarray(res[j]),observed)\n'
                                           '                        aps[nr:,j]=p; var[nr:,j]=v; '
                                           'cnt[nr:,j]=count; los[nr:,j]=(z-p)*factor; '
                                           'ast[nr:,j]=np.sqrt(v)*abs(factor)\n'
                                           '                    '
                                           'f.attrs.update(spatial_cache_hits=spatial.hits,spatial_cache_misses=spatial.misses,spatial_cache_streamed=spatial.streamed)\n'
                                           '                    accepted=0\n'
                                           '                    for b0 in range(0,n,block):\n'
                                           '                        b1=min(n,b0+block); y=los[nr+b0:nr+b1]; '
                                           'codes=stat[nr+b0:nr+b1]\n'
                                           '                        for j,i in enumerate(range(b0,b1)):\n'
                                           '                            if codes[j]!=8: continue\n'
                                           '                            good=np.isfinite(y[j]); '
                                           'good[ref_epoch]=False\n'
                                           '                            if '
                                           'good.sum()<max(apscfg.min_observations,A.shape[1]+1) or '
                                           'np.linalg.matrix_rank(A[good])!=A.shape[1]: los[nr+i]=np.nan; '
                                           'continue\n'
                                           '                            '
                                           'p=np.linalg.lstsq(A[good],y[j,good],rcond=None)[0]; '
                                           'final[nr+i]=p; '
                                           'rms[nr+i]=np.sqrt(np.mean((y[j,good]-A[good]@p)**2)); '
                                           'stat[nr+i]=0; accepted+=1\n'
                                           "                    f.attrs['control_count']=nr; "
                                           "f.attrs['ds_target_count']=n; "
                                           "f.attrs['ds_accepted_count']=accepted\n"
                                           '                if '
                                           'gamma_metadata_signature(project)!=source_signature: raise '
                                           "RuntimeError('GAMMA source metadata changed during "
                                           "densification')\n"
                                           '                os.link(tmp,out)\n'
                                           '            finally: tmp.unlink(missing_ok=True)\n'
                                           '            del rel,hc,res\n'
                                           '    return out\n',
 'pystamps/scatterers/emi.py': '"""Regularized EMI phase linking on normalized complex coherence.\n'
                               '\n'
                               'The Hermitian inverse-magnitude Hadamard matrix is solved at its smallest\n'
                               'algebraic eigenvalue. Shrinkage is explicit; non-positive-definite '
                               'magnitude\n'
                               'matrices and degenerate solutions are rejected, not silently switched to '
                               'EVD.\n'
                               '"""\n'
                               'from dataclasses import dataclass\n'
                               'import numpy as np\n'
                               'from scipy.linalg import cho_factor, cho_solve\n'
                               '\n'
                               '@dataclass(frozen=True,slots=True)\n'
                               'class EMIResult:\n'
                               '    phasor: np.ndarray\n'
                               '    dominant_fraction: float\n'
                               '    eigen_gap: float\n'
                               '    model_score: float\n'
                               '    status: int\n'
                               '\n'
                               '\n'
                               'def phase_model_score(C,z):\n'
                               '    ix=np.triu_indices(len(z),1); weight=np.abs(C[ix]); total=weight.sum()\n'
                               '    if not np.isfinite(z).all() or total<=0: return np.nan\n'
                               '    return '
                               'float(np.clip(np.sum((C[ix]*np.conj(z[ix[0]])*z[ix[1]]).real)/total,-1,1))\n'
                               '\n'
                               '\n'
                               'def link_emi(covariance,*,reference=0,regularization=0.1):\n'
                               '    C=np.asarray(covariance,dtype=np.complex128)\n'
                               '    if C.ndim!=2 or C.shape[0]!=C.shape[1] or len(C)<2 or not '
                               '0<=reference<len(C) or not np.isfinite(regularization) or not '
                               '0<=regularization<1:\n'
                               "        raise ValueError('invalid EMI covariance, reference or shrinkage')\n"
                               '    if not np.isfinite(C).all() or not '
                               "np.allclose(C,C.conj().T,rtol=1e-8,atol=1e-10): raise ValueError('finite "
                               "Hermitian covariance required')\n"
                               '    diag=C.diagonal().real\n'
                               "    if np.any(diag<=0): raise ValueError('positive covariance diagonal "
                               "required')\n"
                               '    C=C/np.sqrt(diag[:,None]*diag[None,:]); lam=np.linalg.eigvalsh(C)\n'
                               "    if lam[0]<-1e-8*max(1.,lam[-1]): raise ValueError('covariance is not "
                               "PSD')\n"
                               '    return _solve_emi(C,float(lam[-1]/lam.sum()),reference,regularization)\n'
                               '\n'
                               '\n'
                               'def link_emi_samples(samples,*,reference=0,regularization=0.1,budget=None):\n'
                               '    """Use the exact sample Gram spectrum for the coherence quality metric.\n'
                               '\n'
                               '    If L<T, nonzero eigenvalues of normalized sample coherence (T x T)\n'
                               '    equal those of its L x L Gram matrix. Positive semidefiniteness follows\n'
                               '    from the sample factorization. The actual EMI matrix and its eigensolve\n'
                               '    are unchanged, including degeneracy and magnitude-matrix checks.\n'
                               '    """\n'
                               '    from pystamps.scatterers.homogeneity import sample_covariance\n'
                               '    z=np.asarray(samples)\n'
                               '    C=sample_covariance(z,budget=budget)\n'
                               '    n,t=z.shape\n'
                               '    if not 0<=reference<t or not np.isfinite(regularization) or not '
                               '0<=regularization<1:\n'
                               "        raise ValueError('invalid EMI reference or shrinkage')\n"
                               '    if n>=t:\n'
                               '        return '
                               'link_emi(C,reference=reference,regularization=regularization)\n'
                               '    diag=C.diagonal().real\n'
                               "    if not np.isfinite(C).all() or np.any(diag<=0): raise ValueError('finite "
                               "positive covariance diagonal required')\n"
                               '    C=C/np.sqrt(diag[:,None]*diag[None,:])\n'
                               '    B=z.astype(np.complex128,copy=False)/np.sqrt(n*diag)[None,:]\n'
                               '    gram=B@B.conj().T\n'
                               '    fraction=float(np.linalg.eigvalsh(gram)[-1]/np.trace(C).real)\n'
                               '    return _solve_emi(C,fraction,reference,regularization)\n'
                               '\n'
                               '\n'
                               'def _solve_emi(C,fraction,reference,regularization):\n'
                               '    nan=np.full(len(C),np.nan+1j*np.nan,dtype=np.complex64)\n'
                               '    R=(1-regularization)*C+regularization*np.eye(len(C)); mag=np.abs(R)\n'
                               '    try:\n'
                               '        inv=cho_solve(cho_factor(mag,lower=True),np.eye(len(C)))\n'
                               '    except np.linalg.LinAlgError: return '
                               'EMIResult(nan,fraction,np.nan,np.nan,1)\n'
                               '    M=inv*R; M=(M+M.conj().T)/2\n'
                               '    eig,V=np.linalg.eigh(M); gap=float(eig[1]-eig[0]); v=V[:,0]; '
                               'amp=np.abs(v)\n'
                               '    if gap<=1e-8*max(1.,np.max(np.abs(eig))) or np.any(amp<=1e-10): return '
                               'EMIResult(nan,fraction,gap,np.nan,2)\n'
                               '    z=v/amp; z=(z*z[reference].conj()).astype(np.complex64)\n'
                               '    return EMIResult(z,fraction,gap,phase_model_score(C,z),0)\n',
 'pystamps/scatterers/multilook_support.py': '"""DS phase linking on the complete spatial footprint of a '
                                             'GAMMA DIFF pixel.\n'
                                             '\n'
                                             'Linking is a model of the selected complex looks, not the '
                                             'observed DIFF.\n'
                                             'Comparison against the real DIFF is mandatory before using a '
                                             'linked phase\n'
                                             'as an integer-initialization aid. No SLC phase interpolation '
                                             'is performed.\n'
                                             '"""\n'
                                             'from dataclasses import dataclass\n'
                                             'import numpy as np\n'
                                             'from pystamps.scatterers.homogeneity import '
                                             'select_homogeneous_samples, sample_covariance\n'
                                             'from pystamps.scatterers.phase_linking import link_covariance\n'
                                             'from pystamps.scatterers.emi import link_emi, '
                                             'link_emi_samples, phase_model_score\n'
                                             '\n'
                                             '\n'
                                             '@dataclass(frozen=True, slots=True)\n'
                                             'class SupportLink:\n'
                                             '    phasor: np.ndarray\n'
                                             '    shp_count: int\n'
                                             '    model_score: float\n'
                                             '    dominant_fraction: float\n'
                                             '    status: int\n'
                                             '\n'
                                             '\n'
                                             'def link_footprint(slc, *, reference, max_ks, min_samples, '
                                             'min_support_fraction,\n'
                                             "                   estimator='emi', regularization=0.1, "
                                             "backend='auto', budget=None):\n"
                                             '    z=np.asarray(slc)\n'
                                             '    if z.ndim!=3 or not np.iscomplexobj(z) or z.shape[2]<2 or '
                                             'not 0<=reference<z.shape[2]:\n'
                                             "        raise ValueError('complex footprint (azimuth, range, "
                                             "epoch) required')\n"
                                             '    if not 0<min_support_fraction<=1 or not 0<=max_ks<=1 or '
                                             "min_samples<2 or estimator not in ('emi','evd'):\n"
                                             "        raise ValueError('invalid support settings')\n"
                                             '    h,w,t=z.shape; samples=z.reshape(-1,t)\n'
                                             '    # Deterministic central sample; even-look cells use the '
                                             'upper/left central pixel.\n'
                                             '    # This is only the SHP amplitude reference, NOT a phase '
                                             'observation for the cell.\n'
                                             '    center=((h-1)//2)*w+(w-1)//2\n'
                                             '    nan=np.full(t,np.nan+1j*np.nan,dtype=np.complex64)\n'
                                             '    if min_samples>h*w: return '
                                             'SupportLink(nan,0,np.nan,np.nan,1)\n'
                                             '    '
                                             'keep=select_homogeneous_samples(samples,center,max_ks=max_ks,min_samples=2,backend=backend,threads=1)\n'
                                             '    count=int(keep.sum())\n'
                                             '    if count<min_samples or count/(h*w)<min_support_fraction:\n'
                                             '        return SupportLink(nan,count,np.nan,np.nan,1)\n'
                                             "    if estimator=='emi':\n"
                                             '        '
                                             'r=link_emi_samples(samples[keep],reference=reference,regularization=regularization,budget=budget)\n'
                                             '        return '
                                             'SupportLink(r.phasor,count,r.model_score,r.dominant_fraction,0 '
                                             'if r.status==0 else 2)\n'
                                             '    C=sample_covariance(samples[keep],budget=budget)\n'
                                             '    '
                                             'r=link_covariance(C[None],reference=reference,budget=budget)\n'
                                             '    z=r.phasor[0]; d=C.diagonal().real\n'
                                             '    score=phase_model_score(C/np.sqrt(d[:,None]*d[None,:]),z)\n'
                                             '    return '
                                             'SupportLink(z,count,score,float(r.dominant_fraction[0]),0 if '
                                             'np.isfinite(z).all() else 2)\n'
                                             '\n'
                                             '\n'
                                             'def directed_linked_ifgs(phasor,pairs,*,sign):\n'
                                             '    z=np.asarray(phasor); p=np.asarray(pairs)\n'
                                             '    if z.ndim<1 or p.ndim!=2 or p.shape[1]!=2 or p.dtype.kind '
                                             "not in 'iu' or np.any(p<0) or np.any(p>=z.shape[-1]) or "
                                             'np.any(p[:,0]==p[:,1]) or sign not in (-1,1):\n'
                                             "        raise ValueError('invalid directed IFG mapping or "
                                             "phase sign')\n"
                                             '    return sign*np.angle(z[...,p[:,1]]*z[...,p[:,0]].conj())\n'
                                             '\n'
                                             '\n'
                                             'def support_agreement(raw,linked,*,max_mismatch_rad):\n'
                                             '    raw=np.asarray(raw,dtype=float); '
                                             'linked=np.asarray(linked,dtype=float)\n'
                                             '    if raw.shape!=linked.shape or not '
                                             '0<max_mismatch_rad<np.pi:\n'
                                             "        raise ValueError('invalid support mismatch "
                                             "threshold')\n"
                                             '    delta=(raw-linked+np.pi)%(2*np.pi)-np.pi\n'
                                             '    '
                                             'match=np.isfinite(delta)&(np.abs(delta)<=max_mismatch_rad)\n'
                                             '    return match,delta\n',
 'pystamps/workflows/ds_gamma.py': '"""Bounded GAMMA RSLC neighborhood SHP + EVD phase-linking workflow.\n'
                                   '\n'
                                   'Writes a target-indexed HDF5 product, not an InSAR displacement '
                                   'solution.\n'
                                   'The caller must supply phase-aligned, radiometrically comparable RSLCs '
                                   'on\n'
                                   'one radar grid. This does not perform topographic/flat-earth '
                                   'correction.\n'
                                   '"""\n'
                                   'from __future__ import annotations\n'
                                   'from pathlib import Path\n'
                                   'import os\n'
                                   'import tempfile\n'
                                   'import h5py\n'
                                   'import numpy as np\n'
                                   'from pystamps.core import RasterWindow\n'
                                   'from pystamps.runtime.resources import ResourceBudget\n'
                                   'from pystamps.scatterers.homogeneity import select_homogeneous_samples, '
                                   'sample_covariance\n'
                                   'from pystamps.scatterers.phase_linking import link_covariance\n'
                                   'from pystamps.scatterers.emi import '
                                   'link_emi,link_emi_samples,phase_model_score\n'
                                   '\n'
                                   '\n'
                                   'def link_gamma_targets(project, rows, cols, output, *, phase_aligned, '
                                   'max_ks,\n'
                                   '                       radius=3, min_samples=8, reference=0, '
                                   'tile_size=128,\n'
                                   "                       backend='auto', budget=None, "
                                   "amplitude_scale=None, estimator='evd', emi_regularization=0.1):\n"
                                   '    if phase_aligned is not True:\n'
                                   "        raise ValueError('explicit confirmation of phase-aligned RSLCs "
                                   "is required')\n"
                                   "    if estimator not in ('evd','emi') or not "
                                   'np.isfinite(emi_regularization) or not 0<=emi_regularization<1:\n'
                                   "        raise ValueError('invalid phase-linking estimator or EMI "
                                   "regularization')\n"
                                   '    budget = budget or ResourceBudget.detect()\n'
                                   '    rows=np.asarray(rows); cols=np.asarray(cols)\n'
                                   '    if rows.ndim!=1 or rows.shape!=cols.shape or not len(rows) or '
                                   "rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu':\n"
                                   "        raise ValueError('nonempty aligned zero-based radar indices "
                                   "required')\n"
                                   '    t=len(project.network.acquisitions.dates)\n'
                                   '    if t<2 or not 0<=reference<t or radius<1 or tile_size<1 or not '
                                   '0<=max_ks<=1 or not 2<=min_samples<=(2*radius+1)**2:\n'
                                   "        raise ValueError('invalid DS settings')\n"
                                   '    readers=[project.rslc(i) for i in range(t)]\n'
                                   '    height,width=readers[0].shape\n'
                                   "    if any(r.shape!=(height,width) or np.dtype(r.dtype).kind!='c' for r "
                                   'in readers):\n'
                                   "        raise ValueError('RSLCs must share complex radar geometry')\n"
                                   '    if np.any(rows<0) or np.any(cols<0) or np.any(rows>=height) or '
                                   'np.any(cols>=width):\n'
                                   "        raise ValueError('radar target outside RSLC bounds')\n"
                                   '    scales=np.ones(t) if amplitude_scale is None else '
                                   'np.asarray(amplitude_scale,dtype=np.float64)\n'
                                   '    if scales.shape!=(t,) or not np.isfinite(scales).all() or '
                                   'np.any(scales<=0):\n'
                                   "        raise ValueError('positive amplitude scale per acquisition "
                                   "required')\n"
                                   '    # Reserve eigensolver, covariance, and neighborhood scratch before '
                                   'tile allocation.\n'
                                   '    reserve=512*t*t+160*(2*radius+1)**2*t+80*len(rows)\n'
                                   '    available=budget.work_bytes-reserve\n'
                                   '    '
                                   'tile=min(tile_size,int(np.sqrt(max(0,available)//max(1,32*t)))-2*radius)\n'
                                   "    if tile<1: raise MemoryError('increase DS budget or reduce "
                                   "neighborhood/target count')\n"
                                   '    sub=ResourceBudget(budget.cpu_threads,reserve)\n'
                                   '    # Pre-group targets by tile. Stable order preserved within each '
                                   'tile.\n'
                                   '    tiles=np.column_stack((rows//tile,cols//tile))\n'
                                   '    order=np.lexsort((np.arange(len(rows)),tiles[:,1],tiles[:,0]))\n'
                                   '    keys=tiles[order]; '
                                   'starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,len(order)]\n'
                                   '    output=Path(output).expanduser().resolve()\n'
                                   '    if output.exists(): raise FileExistsError(output)\n'
                                   '    if not output.parent.is_dir(): raise '
                                   'FileNotFoundError(output.parent)\n'
                                   '    '
                                   "fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); "
                                   'os.close(fd)\n'
                                   '    tmp=Path(name)\n'
                                   '    try:\n'
                                   "        with h5py.File(tmp,'w') as f:\n"
                                   '            '
                                   "f.attrs.update(schema='pystamps.ds_linked_phase.v1',phase_convention='S_epoch "
                                   "* conj(S_reference)',\n"
                                   '                '
                                   'reference_epoch=reference,phase_aligned=True,shp_max_ks=max_ks,radius=radius,min_samples=min_samples,\n'
                                   "                estimator=f'coherence {estimator.upper()}; KS "
                                   "effect-size selection',tile_size=tile,\n"
                                   '                emi_regularization=emi_regularization if '
                                   "estimator=='emi' else 0.,\n"
                                   "                gap_definition='smallest EMI eigenvalue gap' if "
                                   "estimator=='emi' else 'largest coherence eigenvalue gap',\n"
                                   "                status_codes='0: accepted; 1: non-PD magnitude matrix; "
                                   "2: degenerate phase estimate; 3: insufficient SHP')\n"
                                   '            '
                                   "f.create_dataset('dates',data=project.network.acquisitions.dates.astype('S10'))\n"
                                   "            f.create_dataset('radar_rows',data=rows); "
                                   "f.create_dataset('radar_cols',data=cols)\n"
                                   "            f.create_dataset('amplitude_scale',data=scales)\n"
                                   '            '
                                   "ph=f.create_dataset('phasor',shape=(len(rows),t),dtype='complex64',chunks=(min(len(rows),256),t),fillvalue=np.complex64(np.nan+1j*np.nan))\n"
                                   '            '
                                   "count=f.create_dataset('shp_count',shape=(len(rows),),dtype='int32')\n"
                                   '            '
                                   "frac=f.create_dataset('dominant_fraction',shape=(len(rows),),dtype='float64',fillvalue=np.nan)\n"
                                   '            '
                                   "gap=f.create_dataset('eigen_gap',shape=(len(rows),),dtype='float64',fillvalue=np.nan)\n"
                                   '            '
                                   "model_score=f.create_dataset('phase_model_score',shape=(len(rows),),dtype='float64',fillvalue=np.nan)\n"
                                   '            '
                                   "status=f.create_dataset('link_status',shape=(len(rows),),dtype='u1',fillvalue=3)\n"
                                   '            for a,b in zip(starts[:-1],starts[1:]):\n'
                                   '                ids=order[a:b]; ty,tx=keys[a]\n'
                                   '                y0=max(0,int(ty)*tile-radius); '
                                   'x0=max(0,int(tx)*tile-radius)\n'
                                   '                y1=min(height,(int(ty)+1)*tile+radius); '
                                   'x1=min(width,(int(tx)+1)*tile+radius)\n'
                                   '                win=RasterWindow(x0,y0,x1-x0,y1-y0)\n'
                                   '                stack=np.empty((y1-y0,x1-x0,t),dtype=np.complex64)\n'
                                   '                for j,reader in enumerate(readers):\n'
                                   '                    stack[:,:,j]=reader.read(win)/scales[j]\n'
                                   '                # HDF5 fancy indices must be sorted; write once per '
                                   'tile.\n'
                                   '                ids=np.sort(ids); '
                                   'z_out=np.full((len(ids),t),np.nan+1j*np.nan,dtype=np.complex64)\n'
                                   '                c_out=np.zeros(len(ids),dtype=np.int32); '
                                   'f_out=np.full(len(ids),np.nan); g_out=f_out.copy(); '
                                   'score_out=f_out.copy(); status_out=np.full(len(ids),3,dtype=np.uint8)\n'
                                   '                for q,k in enumerate(ids):\n'
                                   '                    rr=int(rows[k])-y0; cc=int(cols[k])-x0\n'
                                   '                    ra=max(0,rr-radius); '
                                   'rb=min(stack.shape[0],rr+radius+1)\n'
                                   '                    ca=max(0,cc-radius); '
                                   'cb=min(stack.shape[1],cc+radius+1)\n'
                                   '                    z=stack[ra:rb,ca:cb,:].reshape(-1,t)\n'
                                   '                    center=(rr-ra)*(cb-ca)+cc-ca\n'
                                   '                    '
                                   'selected=select_homogeneous_samples(z,center,max_ks=max_ks,min_samples=min_samples,backend=backend,threads=1)\n'
                                   '                    c_out[q]=selected.sum()\n'
                                   '                    if c_out[q]==0: continue\n'
                                   "                    if estimator=='emi':\n"
                                   '                        '
                                   'result=link_emi_samples(z[selected],reference=reference,regularization=emi_regularization,budget=sub)\n'
                                   '                        z_out[q]=result.phasor; '
                                   'f_out[q]=result.dominant_fraction; g_out[q]=result.eigen_gap\n'
                                   '                        score_out[q]=result.model_score; '
                                   'status_out[q]=result.status\n'
                                   '                    else:\n'
                                   '                        cov=sample_covariance(z[selected],budget=sub)\n'
                                   '                        '
                                   'result=link_covariance(cov[None,:,:],reference=reference,budget=sub)\n'
                                   '                        z_out[q]=result.phasor[0]; '
                                   'f_out[q]=result.dominant_fraction[0]; g_out[q]=result.eigen_gap[0]\n'
                                   '                        diag=cov.diagonal().real\n'
                                   '                        '
                                   'score_out[q]=phase_model_score(cov/np.sqrt(diag[:,None]*diag[None,:]),z_out[q])\n'
                                   '                        status_out[q]=0 if np.isfinite(z_out[q]).all() '
                                   'else 2\n'
                                   '                ph[ids]=z_out; count[ids]=c_out; frac[ids]=f_out; '
                                   'gap[ids]=g_out\n'
                                   '                model_score[ids]=score_out; status[ids]=status_out\n'
                                   '        # No overwrite if another process published a file while '
                                   'computing.\n'
                                   '        os.link(tmp,output)\n'
                                   '    finally:\n'
                                   '        tmp.unlink(missing_ok=True)\n'
                                   '    return output\n',
 'pystamps/estimation/temporal_hypothesis.py': '"""Correlated temporal-network screening of bounded '
                                               'one/two-IFG integer alternatives.\n'
                                               '\n'
                                               'The null model includes arbitrary acquisition phase and an '
                                               'unknown residual\n'
                                               'height. Thus non-linear deformation is not rejected merely '
                                               'for being non-linear.\n'
                                               'Epoch-consistent integer shifts are in the null space and '
                                               'cannot be detected.\n'
                                               'Probabilities are model diagnostics conditional on the '
                                               'supplied covariance and\n'
                                               'observation set, not certified after the spatial integer '
                                               'selection.\n'
                                               '"""\n'
                                               'from collections import OrderedDict\n'
                                               'from dataclasses import dataclass\n'
                                               'import numpy as np\n'
                                               'from scipy.linalg import cholesky, solve_triangular, svd\n'
                                               'from scipy.stats import chi2\n'
                                               'from pystamps.estimation.sparse_integer import '
                                               'sparse_integer_search\n'
                                               '\n'
                                               '\n'
                                               '@dataclass(frozen=True, slots=True)\n'
                                               'class TemporalHypothesis:\n'
                                               '    status: int  # 0 null passes; 1 unique tested '
                                               'alternative; 2 failed/ambiguous; 3 no redundancy; 4 capped\n'
                                               '    dof: int\n'
                                               '    objective: float\n'
                                               '    p_value: float\n'
                                               '    candidate_ifg: int\n'
                                               '    candidate_cycles: int  # additive correction, never '
                                               'applied here\n'
                                               '    improvement: float\n'
                                               '    gap: float\n'
                                               '    alternative_p: float\n'
                                               '    candidate_ifgs: tuple = ()\n'
                                               '    candidate_cycle_vector: tuple = ()\n'
                                               '    hypotheses: int = 0\n'
                                               '\n'
                                               '\n'
                                               'def _basis_bytes(value):\n'
                                               '    return sum(a.nbytes for a in value if '
                                               'isinstance(a,np.ndarray))\n'
                                               '\n'
                                               '\n'
                                               'class TemporalHypothesisTest:\n'
                                               '    def __init__(self, pairs, covariance, *, n_epochs, '
                                               'alpha=.01, max_cycles=2,\n'
                                               '                 min_gap=9., cache_bytes=64*1024**2, '
                                               'max_errors=1, max_hypotheses=1000000, '
                                               'integer_kernel="auto"):\n'
                                               '        e=np.asarray(pairs); '
                                               'Q=np.asarray(covariance,dtype=float)\n'
                                               '        if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in '
                                               "'iu' or not len(e) or n_epochs<2 or np.any(e<0) or "
                                               'np.any(e>=n_epochs) or np.any(e[:,0]==e[:,1]):\n'
                                               "            raise ValueError('invalid directed temporal "
                                               "network')\n"
                                               '        if Q.shape!=(len(e),len(e)) or not '
                                               'np.isfinite(Q).all() or not '
                                               'np.allclose(Q,Q.T,rtol=1e-10,atol=1e-12): raise '
                                               "ValueError('invalid covariance')\n"
                                               '        if not 0<alpha<1 or type(max_cycles) is not int or '
                                               'not 1<=max_cycles<=16 or not np.isfinite(min_gap) or '
                                               "min_gap<0 or cache_bytes<0: raise ValueError('invalid "
                                               "hypothesis controls')\n"
                                               '        '
                                               'self.D=(e[:,1,None]==np.arange(n_epochs)).astype(float)-(e[:,0,None]==np.arange(n_epochs)).astype(float)\n'
                                               '        if type(max_errors) is not int or max_errors not in '
                                               '(1,2) or type(max_hypotheses) is not int or '
                                               'max_hypotheses<1: raise ValueError("invalid sparse '
                                               'hypothesis bounds")\n'
                                               "        if integer_kernel not in ('auto','python','native'): "
                                               "raise ValueError('invalid integer kernel')\n"
                                               '        self.integer_kernel=integer_kernel; '
                                               'self.pair_scan=None\n'
                                               "        if integer_kernel!='python':\n"
                                               '            try:\n'
                                               '                from pystamps.kernels import _stage2_native\n'
                                               '                '
                                               'self.pair_scan=_stage2_native.sparse_integer_top2_pairs\n'
                                               '            except (ImportError,AttributeError):\n'
                                               "                if integer_kernel=='native': raise "
                                               "RuntimeError('native geodetic integer kernel not "
                                               "installed')\n"
                                               '        self.max_errors=max_errors; '
                                               'self.max_hypotheses=max_hypotheses\n'
                                               '        self.Q=Q; self.alpha=alpha; '
                                               'self.max_cycles=max_cycles; self.min_gap=min_gap\n'
                                               '        self.cache=OrderedDict(); '
                                               'self.cache_bytes=cache_bytes; self.bytes=0\n'
                                               '\n'
                                               '    def _basis(self, mask):\n'
                                               '        key=mask.tobytes()\n'
                                               '        if key in self.cache:\n'
                                               '            val=self.cache.pop(key); self.cache[key]=val; '
                                               'return val\n'
                                               '        ix=np.flatnonzero(mask); n=len(ix)\n'
                                               '        if n==0: return '
                                               'ix,np.empty((0,0)),np.empty(0),0.,None\n'
                                               '        L=cholesky(self.Q[np.ix_(ix,ix)],lower=True)\n'
                                               '        W=solve_triangular(L,np.eye(n),lower=True)\n'
                                               '        '
                                               'U,s,_=svd(W@self.D[ix],full_matrices=True,check_finite=False)\n'
                                               '        '
                                               'rank=int(np.count_nonzero(s>max(self.D.shape)*np.finfo(float).eps*s[0])) '
                                               'if len(s) and s[0]>0 else 0\n'
                                               '        B=U[:,rank:].T@W  # independent unit-variance '
                                               'closure coordinates\n'
                                               '        norm2=np.einsum("ij,ij->j",B,B); '
                                               'fnorm=float(np.sqrt(norm2.sum()))\n'
                                               '        val=(ix,B,norm2,fnorm,None); size=_basis_bytes(val)\n'
                                               '        while self.cache and '
                                               'self.bytes+size>self.cache_bytes:\n'
                                               '            _,old=self.cache.popitem(last=False); '
                                               'self.bytes-=_basis_bytes(old)\n'
                                               '        if size<=self.cache_bytes: self.cache[key]=val; '
                                               'self.bytes+=size\n'
                                               '        return val\n'
                                               '\n'
                                               '    def _gram(self,mask,basis):\n'
                                               '        """Lazy exact Gram cache shared across failed '
                                               'closure tests of one mask."""\n'
                                               '        ix,B,norm2,fnorm,gram=basis\n'
                                               '        if gram is not None: return gram\n'
                                               '        key=mask.tobytes(); extra=8*B.shape[1]**2\n'
                                               '        if key not in self.cache or '
                                               '_basis_bytes(basis)+extra>self.cache_bytes: return None\n'
                                               '        self.cache.move_to_end(key)\n'
                                               '        while self.bytes+extra>self.cache_bytes:\n'
                                               '            _,old=self.cache.popitem(last=False); '
                                               'self.bytes-=_basis_bytes(old)\n'
                                               '        gram=B.T@B\n'
                                               '        self.cache[key]=(ix,B,norm2,fnorm,gram); '
                                               'self.bytes+=gram.nbytes\n'
                                               '        return gram\n'
                                               '\n'
                                               '    def test(self, relative, height, reference_height, '
                                               'reference_height_m, *, variance_scale=1.):\n'
                                               '        y=np.asarray(relative,dtype=float); '
                                               'h=np.asarray(height,dtype=float); '
                                               'hr=np.asarray(reference_height,dtype=float)\n'
                                               '        if y.shape!=(len(self.Q),) or h.shape!=y.shape or '
                                               'hr.shape!=y.shape or not np.isfinite(h).all() or not '
                                               'np.isfinite(hr).all() or not '
                                               "np.isfinite(reference_height_m): raise ValueError('invalid "
                                               "phase/height model')\n"
                                               '        if not np.isfinite(variance_scale) or '
                                               'variance_scale<=0: raise ValueError("invalid temporal '
                                               'variance scale")\n'
                                               '        mask=np.isfinite(y); basis=self._basis(mask); '
                                               'ix,B,norm2,fnorm,_=basis; dof=len(B)\n'
                                               '        if not dof: return '
                                               'TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)\n'
                                               "        # Project out the target's unknown differential "
                                               'height after removing\n'
                                               '        # the known reference-height contribution. No dense '
                                               'per-point QR/SVD.\n'
                                               '        z=y[ix]-(h[ix]-hr[ix])*reference_height_m\n'
                                               '        q=B@h[ix]; qnorm=np.linalg.norm(q); r=B@z\n'
                                               '        gradient=B.T@r; cross=None\n'
                                               '        if qnorm>1e-10*max(1.,fnorm*np.linalg.norm(h[ix])):\n'
                                               '            a=q/qnorm; cross=B.T@a; ar=float(a@r)\n'
                                               '            r=r-a*ar; gradient-=cross*ar; '
                                               'norm2=np.maximum(0.,norm2-cross*cross); dof-=1\n'
                                               '        if dof<=0: return '
                                               'TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)\n'
                                               '        obj=float(r@r)/variance_scale; '
                                               'p=float(chi2.sf(obj,dof))\n'
                                               '        if p>=self.alpha: return '
                                               'TemporalHypothesis(0,dof,obj,p,-1,0,0.,np.nan,np.nan)\n'
                                               '        # Exact enumeration of the declared one/two-error '
                                               'support. Neither\n'
                                               '        # an invisible epoch integer shift nor larger '
                                               'supports are certified.\n'
                                               '        norms=norm2/variance_scale\n'
                                               '        '
                                               'detectable=int(np.count_nonzero(norms>1e-10*max(1.,float(norms.max(initial=0)))))\n'
                                               '        nc=2*self.max_cycles; '
                                               'total=detectable*nc+(detectable*(detectable-1)//2*nc*nc if '
                                               'self.max_errors==2 else 0)\n'
                                               '        gram=self._gram(mask,basis) if self.max_errors==2 '
                                               'and 2<=detectable and total<=self.max_hypotheses else None\n'
                                               '        def gram_column(i):\n'
                                               '            c=B.T@B[:,i] if gram is None else gram[:,i]\n'
                                               '            return (c if cross is None else '
                                               'c-cross*cross[i])/variance_scale\n'
                                               "        if self.integer_kernel=='native' and "
                                               'self.max_errors==2 and 2<=detectable and '
                                               'total<=self.max_hypotheses and gram is None:\n'
                                               '            raise MemoryError("native integer scan requires '
                                               'closure Gram within cache budget; increase work_mib or use '
                                               'auto")\n'
                                               '        native_scan=None\n'
                                               '        if gram is not None and self.pair_scan is not None:\n'
                                               '            correction=np.zeros(len(ix)) if cross is None '
                                               'else np.ascontiguousarray(cross)\n'
                                               '            def native_scan(indices,single,cycles):\n'
                                               '                return '
                                               'self.pair_scan(gram,correction,np.ascontiguousarray(indices,dtype=np.int64),\n'
                                               '                    '
                                               'np.ascontiguousarray(single),np.ascontiguousarray(cycles),variance_scale)\n'
                                               '        '
                                               'search=sparse_integer_search(gradient/variance_scale,norms,gram_column,max_cycles=self.max_cycles,\n'
                                               '                                     '
                                               'max_errors=self.max_errors,max_hypotheses=self.max_hypotheses,pair_scan=native_scan)\n'
                                               '        if search.capped: return '
                                               'TemporalHypothesis(4,dof,obj,p,-1,0,np.nan,np.nan,np.nan,hypotheses=search.count)\n'
                                               '        if not search.indices: return '
                                               'TemporalHypothesis(2,dof,obj,p,-1,0,search.improvement,search.gap,np.nan,hypotheses=search.count)\n'
                                               '        # Conservative familywise bound over each tested '
                                               'coordinate support;\n'
                                               '        # the unconstrained real shift improvement has '
                                               'chi-square rank <=2.\n'
                                               '        '
                                               'm=int(np.count_nonzero(norm2/variance_scale>1e-10*max(1.,float((norm2/variance_scale).max(initial=0)))))\n'
                                               '        families=m+(m*(m-1)//2 if self.max_errors==2 else '
                                               '0)\n'
                                               '        '
                                               'threshold=float(chi2.isf(self.alpha/max(1,families),self.max_errors))\n'
                                               '        '
                                               'alt=float(chi2.sf(max(0.,obj-search.improvement),dof))\n'
                                               '        unique=search.improvement>=threshold and '
                                               'search.gap>=self.min_gap and alt>=self.alpha\n'
                                               '        indices=tuple(int(ix[j]) for j in search.indices); '
                                               'cycles=search.cycles\n'
                                               '        return TemporalHypothesis(1 if unique else '
                                               '2,dof,obj,p,indices[0] if len(indices)==1 else -1,cycles[0] '
                                               'if len(indices)==1 else '
                                               '0,search.improvement,search.gap,alt,indices,cycles,search.count)\n',
 'pystamps/estimation/sparse_integer.py': '"""Exhaustive bounded one/two-coordinate integer alternatives in '
                                          'whitened closure space."""\n'
                                          'from dataclasses import dataclass\n'
                                          'import math\n'
                                          'import numpy as np\n'
                                          '\n'
                                          '@dataclass(frozen=True,slots=True)\n'
                                          'class SparseIntegerSearch:\n'
                                          '    indices: tuple\n'
                                          '    cycles: tuple\n'
                                          '    improvement: float\n'
                                          '    gap: float\n'
                                          '    count: int\n'
                                          '    capped: bool\n'
                                          '\n'
                                          '\n'
                                          'def sparse_integer_search(gradient, norms, gram_column, *, '
                                          'max_cycles=2, max_errors=2, max_hypotheses=1000000, '
                                          'pair_scan=None):\n'
                                          '    """Maximize -2 d\'g-d\'Gd over 1/2 nonzero integer cycle '
                                          'corrections.\n'
                                          '\n'
                                          '    gram_column(i) returns the ith column of the *projected* Gram '
                                          'matrix.\n'
                                          '    No full Gram is needed. All detectable coordinates and signed '
                                          'cycles\n'
                                          '    within the configured support are searched. Null included as '
                                          'competitor.\n'
                                          '    """\n'
                                          '    g=np.asarray(gradient,dtype=float); '
                                          'n=np.asarray(norms,dtype=float)\n'
                                          '    if g.ndim!=1 or n.shape!=g.shape or not np.isfinite(g).all() '
                                          'or not np.isfinite(n).all() or np.any(n<0) or type(max_cycles) is '
                                          'not int or not 1<=max_cycles<=16 or max_errors not in (1,2) or '
                                          'type(max_hypotheses) is not int or max_hypotheses<1:\n'
                                          "        raise ValueError('invalid sparse integer search')\n"
                                          '    ix=np.flatnonzero(n>1e-10*max(1.,float(n.max(initial=0))))\n'
                                          '    c=np.r_[np.arange(-max_cycles,0),np.arange(1,max_cycles+1)]; '
                                          'd=2*np.pi*c\n'
                                          '    total=len(ix)*len(c)+(math.comb(len(ix),2)*len(c)**2 if '
                                          'max_errors==2 and len(ix)>=2 else 0)\n'
                                          '    if total>max_hypotheses: return '
                                          'SparseIntegerSearch((),(),np.nan,np.nan,total,True)\n'
                                          '    best=0.; runner=-np.inf; bi=(); bc=()\n'
                                          '    def offer(vals,decode):\n'
                                          '        nonlocal best,runner,bi,bc\n'
                                          '        flat=vals.ravel()\n'
                                          '        if not len(flat): return\n'
                                          '        j=int(np.argmax(flat)); val=float(flat[j])\n'
                                          '        second=float(np.max(np.delete(flat,j),initial=-np.inf))\n'
                                          '        if val>best:\n'
                                          '            runner=max(best,second,runner); best=val; '
                                          'bi,bc=decode(np.unravel_index(j,vals.shape))\n'
                                          '        else: runner=max(runner,val)\n'
                                          '    single=-2*g[ix,None]*d-d*d*n[ix,None]\n'
                                          '    offer(single,lambda rc:((int(ix[rc[0]]),),(int(c[rc[1]]),)))\n'
                                          '    if max_errors==2 and len(ix)>=2 and pair_scan is not None:\n'
                                          '        val,second,a,b,ci,cj=pair_scan(ix,single,d)\n'
                                          '        if val>best:\n'
                                          '            runner=max(best,second,runner); best=val\n'
                                          '            bi=(int(ix[a]),int(ix[b])); '
                                          'bc=(int(c[ci]),int(c[cj]))\n'
                                          '        else: runner=max(runner,val)\n'
                                          '    elif max_errors==2:\n'
                                          '        for a,i in enumerate(ix[:-1]):\n'
                                          '            others=ix[a+1:]; '
                                          'cross=np.asarray(gram_column(int(i)),dtype=float)[others]\n'
                                          '            '
                                          'vals=single[a,None,:,None]+single[a+1:,:,None].transpose(0,2,1)-2*cross[:,None,None]*d[None,:,None]*d[None,None,:]\n'
                                          '            offer(vals,lambda '
                                          'rc:((int(i),int(others[rc[0]])),(int(c[rc[1]]),int(c[rc[2]]))))\n'
                                          '    return '
                                          'SparseIntegerSearch(bi,bc,best,best-max(0.,runner),total,False)\n',
 'pystamps/workflows/geodetic_network.py': '"""S02 spatial integer consistency and exact-endpoint physical '
                                           'network GLS."""\n'
                                           'from __future__ import annotations\n'
                                           'import os\n'
                                           'import shutil\n'
                                           'import tempfile\n'
                                           'from pathlib import Path\n'
                                           'import h5py\n'
                                           'import numpy as np\n'
                                           'from pystamps.network.integer_sync import synchronize_integers, '
                                           'MISSING, CYCLE\n'
                                           'from pystamps.network.conflict_branch import '
                                           'synchronize_conflicts\n'
                                           'from pystamps.estimation.stochastic import '
                                           'point_variance_scales\n'
                                           'from pystamps.estimation.correlated_network import '
                                           'joint_physical_gls, TemporalProjector\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.estimation.temporal_hypothesis import '
                                           'TemporalHypothesisTest\n'
                                           '\n'
                                           '\n'
                                           'def adjust_geodetic_network(arcs_path, output, *, '
                                           'reference_height_m, reference_epoch,\n'
                                           '        min_observations=8, max_condition=1e4, min_redundancy=1, '
                                           'max_tree_trials=128,\n'
                                           '        min_consensus_gap=1, allow_bridge_nodes=False, '
                                           'alpha=0.01, budget=None, scratch_dir=None,\n'
                                           '        temporal_qc="diagnose", temporal_alpha=.01, '
                                           'temporal_max_cycles=2, temporal_min_gap=9.,\n'
                                           '        integer_solver="tree_exchange", spatial_max_errors=2, '
                                           'spatial_max_states=4096,\n'
                                           '        temporal_max_errors=1, '
                                           'temporal_max_hypotheses=1000000,temporal_integer_kernel="auto"):\n'
                                           '    """Use S01\'s locally accepted arcs only. Source phase '
                                           'remains APS/orbit contaminated.\n'
                                           '\n'
                                           '    All formal parameter uncertainties are conditional on fixed '
                                           'integers,\n'
                                           '    exact specified geometry/reference height, and the S01 noise '
                                           'covariance.\n'
                                           '    Marginal/global chi-square probabilities are screening '
                                           'diagnostics after\n'
                                           '    data-dependent selection, not calibrated integer-fix '
                                           'probabilities.\n'
                                           '    """\n'
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    if not np.isfinite(reference_height_m) or not 0<alpha<1 or '
                                           'type(allow_bridge_nodes) is not bool:\n'
                                           "        raise ValueError('explicit finite reference height, "
                                           "alpha in (0,1), and bridge switch required')\n"
                                           '    if min_observations<3 or not np.isfinite(max_condition) or '
                                           'max_condition<=1 or min_redundancy<1 or max_tree_trials<1 or '
                                           'min_consensus_gap<1:\n'
                                           "        raise ValueError('invalid network controls')\n"
                                           "    if temporal_integer_kernel not in ('auto','python','native') "
                                           "or temporal_qc not in ('off','diagnose','reject') or not "
                                           '0<temporal_alpha<1 or type(temporal_max_cycles) is not int or '
                                           'not 1<=temporal_max_cycles<=16 or not '
                                           'np.isfinite(temporal_min_gap) or temporal_min_gap<0:\n'
                                           "        raise ValueError('invalid temporal hypothesis "
                                           "settings')\n"
                                           '    if integer_solver not in ("tree_exchange","conflict_branch") '
                                           'or type(spatial_max_errors) is not int or not '
                                           '0<=spatial_max_errors<=16 or type(spatial_max_states) is not int '
                                           'or spatial_max_states<1 or type(temporal_max_errors) is not int '
                                           'or temporal_max_errors not in (1,2) or '
                                           'type(temporal_max_hypotheses) is not int or '
                                           'temporal_max_hypotheses<1:\n'
                                           '        raise ValueError("invalid bounded integer search '
                                           'controls")\n'
                                           '    src=Path(arcs_path).expanduser().resolve(); '
                                           'out=Path(output).expanduser().resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise '
                                           'FileNotFoundError(out.parent)\n'
                                           '    scratch=Path(scratch_dir).expanduser().resolve() if '
                                           'scratch_dir else None\n'
                                           '    if scratch is not None and not scratch.is_dir(): raise '
                                           'FileNotFoundError(scratch)\n'
                                           "    with h5py.File(src,'r') as f:\n"
                                           "        if f.attrs.get('schema')!='pystamps.geodetic_arcs.v1': "
                                           "raise ValueError('S01 geodetic arc schema required')\n"
                                           "        if f.attrs.get('phase_orientation')!='directed GAMMA "
                                           "DIFF; arc=v-u; no free IFG offset': raise "
                                           "ValueError('unsupported source phase orientation')\n"
                                           '        if '
                                           "abs(reference_height_m)>float(f.attrs['max_abs_node_height_m']): "
                                           "raise ValueError('reference height exceeds S01 geometry bound')\n"
                                           "        n,t=f['node_wrapped_phase_rad'].shape; "
                                           "m=f['edges'].shape[0]; ne=len(f['dates'])\n"
                                           '        if n<2 or t<min_observations or not '
                                           "0<=reference_epoch<ne: raise ValueError('invalid network "
                                           "dimensions or temporal datum')\n"
                                           '        # Bound in-memory graph, covariance, mask cache and one '
                                           'column/block.\n'
                                           '        # Large histories are transposed to disk for sequential '
                                           'per-IFG access.\n'
                                           '        reserve=1024*(n+m)+192*t*t+128*t*ne+64*ne*ne\n'
                                           '        free=budget.work_bytes-reserve\n'
                                           "        if free<max(1024**2,64*t): raise MemoryError('network "
                                           'metadata and covariance exceed working budget; increase work_mib '
                                           "or reduce control density')\n"
                                           "        e=f['edges'][:]; ids=f['point_ids'][:]; "
                                           "pairs=f['ifg_pairs'][:]; Q=f['point_ifg_covariance_rad2'][:]; "
                                           "vcoef=f['velocity_coefficient_rad_per_mm_yr'][:]\n"
                                           "        if e.shape!=(m,2) or e.dtype.kind not in 'iu' or "
                                           'np.any(e<0) or np.any(e>=n) or np.any(e[:,0]==e[:,1]) or '
                                           'len(np.unique(np.sort(e,axis=1),axis=0))!=m:\n'
                                           "            raise ValueError('invalid or duplicate spatial "
                                           "arcs')\n"
                                           '        if ids.shape!=(n,) or len(np.unique(ids))!=n or '
                                           "pairs.shape!=(t,2) or pairs.dtype.kind not in 'iu' or "
                                           'np.any(pairs<0) or np.any(pairs>=ne) or '
                                           'np.any(pairs[:,0]==pairs[:,1]):\n'
                                           "            raise ValueError('invalid spatial or temporal "
                                           "identities')\n"
                                           "        dates=f['dates'][:].astype('datetime64[D]')\n"
                                           '        if np.isnat(dates).any() or len(np.unique(dates))!=ne: '
                                           "raise ValueError('invalid date axis')\n"
                                           "        ref=np.flatnonzero(ids==f.attrs['reference_point_id'])\n"
                                           "        if len(ref)!=1: raise ValueError('spatial reference "
                                           "missing')\n"
                                           '        ref=int(ref[0]); '
                                           'vs=point_variance_scales(f["point_variance_scale"][:] if '
                                           '"point_variance_scale" in f else None,n); '
                                           "local=f['arc_status'][:]==0; quality=f['arc_model_score'][:]\n"
                                           '        if quality.shape!=(m,) or local.shape!=(m,) or not '
                                           "np.isfinite(quality[local]).all(): raise ValueError('invalid "
                                           "locally accepted arcs')\n"
                                           "        if f['height_coefficient_rad_per_m'].shape!=(n,t) or "
                                           "f['arc_unwrapped_rad'].shape!=(m,t) or "
                                           "f['arc_valid'].shape!=(m,t): raise ValueError('inconsistent S01 "
                                           "history axes')\n"
                                           '        with '
                                           "tempfile.TemporaryDirectory(prefix='pystamps-network-',dir=scratch) "
                                           'as td:\n'
                                           '            disk=8*t*(3*n+m)+n*t+1024**2\n'
                                           '            if shutil.disk_usage(td).free<disk: raise '
                                           "OSError('insufficient network scratch space')\n"
                                           '            # Keep raw phase and arc observations IFG-major; '
                                           'physical fit node-major.\n'
                                           '            '
                                           "node=np.memmap(Path(td)/'node.f64',mode='w+',dtype='f8',shape=(t,n))\n"
                                           '            '
                                           "arc=np.memmap(Path(td)/'arc.f64',mode='w+',dtype='f8',shape=(t,m))\n"
                                           '            '
                                           "h=np.memmap(Path(td)/'height.f64',mode='w+',dtype='f8',shape=(n,t))\n"
                                           '            '
                                           "rel=np.memmap(Path(td)/'relative.f64',mode='w+',dtype='f8',shape=(n,t)); "
                                           'rel[:]=np.nan\n'
                                           '            '
                                           "bridge=np.memmap(Path(td)/'bridge.u8',mode='w+',dtype='u1',shape=(n,t)); "
                                           'bridge[:]=0\n'
                                           '            block=max(1,min(1024,free//(64*t)))\n'
                                           '            for a in range(0,n,block):\n'
                                           '                b=min(n,a+block); '
                                           "node[:,a:b]=f['node_wrapped_phase_rad'][a:b].T; "
                                           "h[a:b]=f['height_coefficient_rad_per_m'][a:b]\n"
                                           '            for a in range(0,m,block):\n'
                                           "                b=min(m,a+block); z=f['arc_unwrapped_rad'][a:b]; "
                                           "mask=f['arc_valid'][a:b]\n"
                                           '                if np.any(~np.isfinite(z[mask & '
                                           "local[a:b,None]])): raise ValueError('accepted arc missing valid "
                                           "phase')\n"
                                           '                z[~mask|~local[a:b,None]]=np.nan; '
                                           'arc[:,a:b]=z.T\n'
                                           '            node.flush(); arc.flush(); h.flush()\n'
                                           '            status=np.full(t,1,dtype=np.uint8); '
                                           'redundancy=np.zeros(t,dtype=np.int32); '
                                           'conflicts=redundancy.copy(); trials=redundancy.copy()\n'
                                           '            tested=np.zeros(m,dtype=np.int32); '
                                           'bad=tested.copy(); support_count=tested.copy()\n'
                                           '            for j in range(t):\n'
                                           '                y=node[j]; u,w=e.T; '
                                           'good=np.isfinite(arc[j])&np.isfinite(y[u])&np.isfinite(y[w])\n'
                                           '                ix=np.flatnonzero(good)\n'
                                           '                if not len(ix) or not np.isfinite(y[ref]): '
                                           'continue\n'
                                           '                raw=y[w[ix]]-y[u[ix]]; '
                                           'delta=(arc[j,ix]-raw)/CYCLE; k=np.rint(delta)\n'
                                           '                if not np.isfinite(k).all() or '
                                           'np.max(np.abs(k))>=2**31 or np.max(np.abs(delta-k))>1e-5:\n'
                                           "                    raise ValueError(f'arc unwrapped phase is "
                                           "not an integer lift of raw node phase at IFG {j}')\n"
                                           '                if integer_solver=="conflict_branch":\n'
                                           '                    '
                                           's=synchronize_conflicts(n,e[ix],k.astype(np.int64),quality[ix],reference=ref,max_errors=spatial_max_errors,\n'
                                           '                        '
                                           'max_states=spatial_max_states,min_consensus_gap=min_consensus_gap,min_redundancy=min_redundancy)\n'
                                           '                else:\n'
                                           '                    '
                                           's=synchronize_integers(n,e[ix],k.astype(np.int64),quality[ix],reference=ref,\n'
                                           '                        '
                                           'max_tree_trials=max_tree_trials,min_consensus_gap=min_consensus_gap,min_redundancy=min_redundancy)\n'
                                           '                status[j]=s.status; redundancy[j]=s.redundancy; '
                                           'conflicts[j]=s.disagreements; trials[j]=s.trials\n'
                                           '                if s.status!=0: continue\n'
                                           '                tested[ix]+=s.tested; '
                                           'bad[ix]+=s.tested&~s.supported; support_count[ix]+=s.supported\n'
                                           '                valid=s.integers!=MISSING\n'
                                           '                bridge[valid&~s.redundant_nodes,j]=1\n'
                                           '                if not allow_bridge_nodes: valid &= '
                                           's.redundant_nodes\n'
                                           '                '
                                           'rel[valid,j]=y[valid]-y[ref]+CYCLE*s.integers[valid]\n'
                                           '                rel[ref,j]=0\n'
                                           '            rel.flush(); bridge.flush()\n'
                                           '            # Test temporal closure after projecting out exact '
                                           'height geometry and\n'
                                           '            # arbitrary acquisition deformation. Never silently '
                                           'change integer lifts.\n'
                                           "            qc_status=np.full(n,255,'u1'); "
                                           "qc_dof=np.zeros(n,'i4'); qc_ifg=np.full(n,-1,'i4'); "
                                           "qc_cycles=np.zeros(n,'i4')\n"
                                           '            qc_values=np.full((n,5),np.nan)\n'
                                           '            qc_indices=np.full((n,2),-1,"i4"); '
                                           'qc_vector=np.zeros((n,2),"i4"); qc_hypotheses=np.zeros(n,"i8")\n'
                                           "            if temporal_qc!='off':\n"
                                           '                '
                                           'tester=TemporalHypothesisTest(pairs,2*Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//4,64*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses,integer_kernel=temporal_integer_kernel)\n'
                                           '                for i in range(n):\n'
                                           '                    if i==ref: continue\n'
                                           '                    '
                                           'q=tester.test(rel[i],h[i],h[ref],reference_height_m,variance_scale=(vs[i]+vs[ref])/2)\n'
                                           '                    qc_status[i]=q.status; qc_dof[i]=q.dof; '
                                           'qc_ifg[i]=q.candidate_ifg; qc_cycles[i]=q.candidate_cycles\n'
                                           '                    '
                                           'qc_values[i]=[q.objective,q.p_value,q.improvement,q.gap,q.alternative_p]\n'
                                           '                    '
                                           'qc_indices[i,:len(q.candidate_ifgs)]=q.candidate_ifgs; '
                                           'qc_vector[i,:len(q.candidate_cycle_vector)]=q.candidate_cycle_vector; '
                                           'qc_hypotheses[i]=q.hypotheses\n'
                                           "                    if temporal_qc=='reject' and q.status!=0: "
                                           'rel[i]=np.nan\n'
                                           '                del tester\n'
                                           '                rel.flush()\n'
                                           '            '
                                           'fit=joint_physical_gls(rel,h,vcoef,Q,reference=ref,reference_height_m=reference_height_m,\n'
                                           '                      '
                                           'min_observations=min_observations,max_condition=max_condition,point_variance_scale=vs,block_rows=max(1,min(128,free//max(1,256*t))))\n'
                                           '            # Conservative Bonferroni screening on marginal '
                                           'residuals; do not\n'
                                           '            # claim calibrated significance after selection or '
                                           'automatically remove\n'
                                           '            # large physical residuals (APS/nonlinear '
                                           'deformation may cause them).\n'
                                           '            nfit=int(np.count_nonzero(fit.dof)); '
                                           'flag=np.full(n,2,dtype=np.uint8)\n'
                                           '            valid=np.isfinite(fit.marginal_p); '
                                           'flag[valid]=(fit.marginal_p[valid]<alpha/max(1,nfit)).astype(np.uint8); '
                                           'flag[ref]=0\n'
                                           '            outside=np.isfinite(fit.parameters[:,0]) & '
                                           "(np.abs(fit.parameters[:,0]+reference_height_m)>float(f.attrs['max_abs_node_height_m']))\n"
                                           '            flag[outside]=3\n'
                                           '            '
                                           "fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                           'os.close(fd); tmp=Path(name)\n'
                                           '            try:\n'
                                           "                with h5py.File(tmp,'w') as o:\n"
                                           '                    for key in '
                                           "('dates','ifg_pairs','point_ids','xy_m','radar_rows','radar_cols','rslc_center_rows','rslc_center_cols','slant_range_m','incidence_rad','look_angle_rad','edges','point_ifg_covariance_rad2','velocity_coefficient_rad_per_mm_yr'):\n"
                                           '                        f.copy(key,o)\n'
                                           '                    for key in '
                                           "('wavelength_m','los_positive','los_phase_sign','topo_phase_sign','xy_crs','geometry_epoch','range_looks','azimuth_looks','rslc_shape','ifg_shape','reference_point_id','phase_orientation'):\n"
                                           '                        o.attrs[key]=f.attrs[key]\n'
                                           '                    '
                                           "o.create_dataset('point_variance_scale',data=vs)\n"
                                           '                    '
                                           "o.attrs.update(schema='pystamps.geodetic_network.v1',status='network_estimation_only',source_arcs=str(src),\n"
                                           '                        '
                                           'reference_height_m=reference_height_m,reference_epoch=reference_epoch,\n'
                                           '                        '
                                           "parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',\n"
                                           "                        parameter_covariance='conditional "
                                           'marginal 2x2 blocks of joint exact-endpoint GLS; '
                                           'Cov(y_i,y_j)=delta_ij*s_i*Q+s_ref*Q; APS/geometry/integer '
                                           "uncertainty excluded',\n"
                                           '                        '
                                           'integer_method=integer_solver,spatial_max_errors=spatial_max_errors,spatial_max_states=spatial_max_states,\n'
                                           "                        integer_interpretation='bounded "
                                           'connected maximum consensus; quality orders search; not '
                                           "stochastic fix probability',\n"
                                           "                        ifg_status_codes='0: accepted; 1: "
                                           'insufficient redundant reference component; 2: competing '
                                           'consensus; 3: search capped; 4: no feasible solution within '
                                           "error bound',\n"
                                           "                        node_model_flag_codes='0: not flagged; "
                                           '1: marginal chi-square screening flag; 2: not estimable; 3: '
                                           "inferred absolute height exceeds S01 bound',\n"
                                           '                        '
                                           'global_objective=fit.objective,global_dof=fit.degrees_of_freedom,global_p_diagnostic=fit.p_value,\n'
                                           '                        '
                                           'screening_alpha=alpha,allow_bridge_nodes=allow_bridge_nodes,min_observations=min_observations,\n'
                                           '                        '
                                           'max_condition=max_condition,min_redundancy=min_redundancy,max_tree_trials=max_tree_trials,min_consensus_gap=min_consensus_gap,\n'
                                           "                        temporal_interpretation='source relative "
                                           'phase after modeled residual height subtraction only; APS and '
                                           'orbit not removed; conditional temporal marginal variance '
                                           "only')\n"
                                           '                    for key,value in '
                                           "{'node_parameters':fit.parameters,'node_parameter_covariance':fit.covariance,\n"
                                           '                        '
                                           "'node_marginal_objective':fit.marginal_objective,'node_marginal_p_diagnostic':fit.marginal_p,'node_model_dof':fit.dof,\n"
                                           '                        '
                                           "'node_model_flag':flag,'reference_noise_estimate_rad':fit.reference_noise,\n"
                                           '                        '
                                           "'ifg_integer_status':status,'ifg_spatial_redundancy':redundancy,'ifg_arc_disagreements':conflicts,'ifg_tree_trials':trials,\n"
                                           '                        '
                                           "'arc_test_count':tested,'arc_inconsistent_count':bad,'arc_support_count':support_count,'arc_locally_accepted':local}.items(): "
                                           'o.create_dataset(key,data=value)\n'
                                           '                    '
                                           'o.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,temporal_integer_kernel=temporal_integer_kernel,\n'
                                           "                        temporal_qc_codes='0: null passes; 1: "
                                           'unique tested bounded alternative; 2: failed or ambiguous; 3: no '
                                           "redundant residual space; 4: hypothesis cap; 255: not tested',\n"
                                           "                        temporal_qc_interpretation='diagnostic "
                                           'conditional on S01/S02 selection and assumed covariance; '
                                           'candidate additive cycles are never applied; reject mode '
                                           "excludes entire failed node history',\n"
                                           '                        '
                                           "acquisition_variance_interpretation='conditional pre-APS "
                                           'marginal variance; includes BLUE height subtraction cross '
                                           'covariance; excludes geometry, orbit, APS and integer-selection '
                                           "uncertainty')\n"
                                           '                    for key,value in '
                                           "{'temporal_qc_status':qc_status,'temporal_qc_dof':qc_dof,'temporal_qc_candidate_ifg':qc_ifg,'temporal_qc_candidate_cycles':qc_cycles,\n"
                                           '                        '
                                           "'temporal_qc_candidate_ifgs':qc_indices,'temporal_qc_candidate_cycle_vector':qc_vector,'temporal_qc_hypotheses':qc_hypotheses,\n"
                                           '                        '
                                           "'temporal_qc_objective':qc_values[:,0],'temporal_qc_p_diagnostic':qc_values[:,1],'temporal_qc_improvement':qc_values[:,2],'temporal_qc_candidate_gap':qc_values[:,3],'temporal_qc_alternative_p_diagnostic':qc_values[:,4]}.items(): "
                                           'o.create_dataset(key,data=value)\n'
                                           '                    shape=(n,t); chunks=(min(n,256),t)\n'
                                           '                    '
                                           "hd=o.create_dataset('height_coefficient_rad_per_m',shape=shape,dtype='f8',chunks=chunks)\n"
                                           '                    '
                                           "rd=o.create_dataset('relative_ifg_phase_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)\n"
                                           '                    '
                                           "bd=o.create_dataset('bridge_node_observation',shape=shape,dtype='u1',chunks=chunks)\n"
                                           '                    '
                                           "corrected=o.create_dataset('height_corrected_ifg_phase_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)\n"
                                           '                    '
                                           "ts=o.create_dataset('acquisition_phase_rad',shape=(n,ne),dtype='f8',chunks=(min(n,256),ne),fillvalue=np.nan)\n"
                                           '                    '
                                           "pv=o.create_dataset('acquisition_phase_variance_rad2',shape=(n,ne),dtype='f8',chunks=(min(n,256),ne),fillvalue=np.nan)\n"
                                           '                    '
                                           "tr=o.create_dataset('temporal_ifg_residual_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)\n"
                                           '                    '
                                           "tdof=o.create_dataset('temporal_redundancy',shape=(n,),dtype='i4')\n"
                                           '                    hr=np.asarray(h[ref]); '
                                           'temporal=TemporalProjector(pairs,2*Q,n_epochs=ne,reference=reference_epoch)\n'
                                           '                    for a in range(0,n,block):\n'
                                           '                        b=min(n,a+block); hd[a:b]=h[a:b]; '
                                           'rd[a:b]=rel[a:b]; bd[a:b]=bridge[a:b]\n'
                                           '                        for i in range(a,b):\n'
                                           '                            if flag[i] in (2,3) or not '
                                           'np.isfinite(fit.parameters[i]).all(): continue\n'
                                           '                            '
                                           'y=np.asarray(rel[i])-(np.asarray(h[i])*(fit.parameters[i,0]+reference_height_m)-hr*reference_height_m)\n'
                                           '                            corrected[i]=y\n'
                                           '                            x,r,d=temporal.solve(y)\n'
                                           '                            ts[i]=x; tr[i]=r; tdof[i]=d\n'
                                           '                            '
                                           'pv[i]=temporal.conditional_variance(y,h[i],vcoef,fit.covariance[i],spatial_reference=i==ref,covariance_scale=(vs[i]+vs[ref])/2)\n'
                                           '                    '
                                           "o.attrs['accepted_ifg_count']=int(np.sum(status==0)); "
                                           "o.attrs['estimable_point_count']=int(np.sum((flag!=2)&(flag!=3)))\n"
                                           '                os.link(tmp,out)\n'
                                           '            finally: tmp.unlink(missing_ok=True)\n'
                                           '            del node,arc,h,rel,bridge\n'
                                           "    print(f'[NETWORK_ESTIMATION_ONLY] {out}',flush=True)\n"
                                           '    return out\n',
 'pystamps/workflows/geodetic_network_cli.py': '"""S02 command; the managed application consumes S01\'s HDF5 '
                                               'output."""\n'
                                               'from pystamps.runtime.resources import ResourceBudget\n'
                                               '\n'
                                               "OPTIONS=('reference_height_m','reference_epoch','min_observations','max_condition','min_redundancy','max_tree_trials','min_consensus_gap','bridge_policy','alpha','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap','temporal_max_errors','temporal_max_hypotheses','temporal_integer_kernel','integer_solver','spatial_max_errors','spatial_max_states')\n"
                                               "REQUIRED=('reference_height_m','reference_epoch')\n"
                                               '\n'
                                               'def register_network_commands(subparsers):\n'
                                               "    p=subparsers.add_parser('geodetic-network',help='S02 "
                                               "integer consistency and shared-reference physical GLS')\n"
                                               "    p.add_argument('--arcs',required=True); "
                                               "p.add_argument('--output',required=True)\n"
                                               '    '
                                               "p.add_argument('--reference-height-m',required=True,type=float); "
                                               "p.add_argument('--reference-epoch',required=True,type=int)\n"
                                               "    p.add_argument('--min-observations',type=int,default=8); "
                                               "p.add_argument('--max-condition',type=float,default=1e4)\n"
                                               "    p.add_argument('--min-redundancy',type=int,default=1); "
                                               "p.add_argument('--max-tree-trials',type=int,default=128)\n"
                                               '    '
                                               "p.add_argument('--min-consensus-gap',type=int,default=1); "
                                               "p.add_argument('--bridge-policy',choices=('reject','allow'),default='reject')\n"
                                               "    p.add_argument('--alpha',type=float,default=0.01); "
                                               "p.add_argument('--scratch-dir')\n"
                                               '    '
                                               "p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')\n"
                                               '    '
                                               "p.add_argument('--temporal-alpha',type=float,default=.01); "
                                               "p.add_argument('--temporal-max-cycles',type=int,default=2); "
                                               "p.add_argument('--temporal-min-gap',type=float,default=9.)\n"
                                               '    '
                                               "p.add_argument('--temporal-max-errors',type=int,choices=(1,2),default=1); "
                                               "p.add_argument('--temporal-max-hypotheses',type=int,default=1000000)\n"
                                               '    '
                                               "p.add_argument('--temporal-integer-kernel',choices=('auto','python','native'),default='auto')\n"
                                               '    '
                                               "p.add_argument('--integer-solver',choices=('tree_exchange','conflict_branch'),default='tree_exchange')\n"
                                               '    '
                                               "p.add_argument('--spatial-max-errors',type=int,default=2); "
                                               "p.add_argument('--spatial-max-states',type=int,default=4096)\n"
                                               "    p.add_argument('--cpu-threads',type=int); "
                                               "p.add_argument('--work-mib',type=int,default=1024)\n"
                                               '\n'
                                               'def run_network_command(args):\n'
                                               '    from pystamps.workflows.geodetic_network import '
                                               'adjust_geodetic_network\n'
                                               '    '
                                               'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                               '    opts={k:getattr(args,k) for k in OPTIONS if '
                                               "k!='bridge_policy'}\n"
                                               '    '
                                               "adjust_geodetic_network(args.arcs,args.output,budget=budget,allow_bridge_nodes=args.bridge_policy=='allow',**opts)\n"
                                               '    return 0\n',
 'pystamps/workflows/geodetic_densify_cli.py': '"""S04 support-aligned DS and conditional geodetic '
                                               'densification commands."""\n'
                                               'from dataclasses import fields,MISSING\n'
                                               'import numpy as np\n'
                                               'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                                               'from pystamps.runtime.resources import ResourceBudget\n'
                                               '\n'
                                               "SUPPORT_OPTIONS=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad','min_match_fraction','min_samples','min_support_fraction','min_model_score','emi_regularization','backend','tile_size')\n"
                                               "SUPPORT_REQUIRED=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad')\n"
                                               'FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig) if '
                                               "f.name!='max_geometry_error_rad')\n"
                                               "DENSIFY_OPTIONS=('max_anchor_distance_m','neighbors','min_anchors','min_consensus_fraction','min_temporal_redundancy','max_temporal_rms_rad','max_fit_rms_rad','anchor_policy','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap','temporal_max_errors','temporal_max_hypotheses','temporal_integer_kernel','ds_observation','linked_epoch_sigma_rad','max_linked_geometry_error_rad',*FIT_OPTIONS)\n"
                                               "DENSIFY_REQUIRED=('max_anchor_distance_m',*(f.name for f in "
                                               'fields(ArcFitConfig) if f.default is MISSING))\n'
                                               '\n'
                                               '\n'
                                               'def register_densify_commands(subparsers):\n'
                                               "    p=subparsers.add_parser('geodetic-support',help='S04 DS "
                                               "linking on complete GAMMA multilook support')\n"
                                               "    for key in ('gamma-root','input','output','xy-crs'): "
                                               "p.add_argument('--'+key,required=True)\n"
                                               '    for key in '
                                               "('range-looks','azimuth-looks','reference-epoch'): "
                                               "p.add_argument('--'+key,type=int,required=True)\n"
                                               '    '
                                               "p.add_argument('--phase-aligned',action='store_true',required=True)\n"
                                               '    '
                                               "p.add_argument('--phase-sign',type=int,choices=(-1,1),required=True)\n"
                                               "    for key in ('max-ks','max-mismatch-rad'): "
                                               "p.add_argument('--'+key,type=float,required=True)\n"
                                               '    '
                                               "p.add_argument('--min-match-fraction',type=float,default=.75); "
                                               "p.add_argument('--min-samples',type=int,default=8)\n"
                                               '    '
                                               "p.add_argument('--min-support-fraction',type=float,default=.5); "
                                               "p.add_argument('--min-model-score',type=float,default=.7)\n"
                                               '    '
                                               "p.add_argument('--estimator',choices=('emi','evd'),default='emi'); "
                                               "p.add_argument('--emi-regularization',type=float,default=.1)\n"
                                               '    '
                                               "p.add_argument('--backend',choices=('auto','python','native'),default='auto'); "
                                               "p.add_argument('--tile-size',type=int,default=32)\n"
                                               "    p=subparsers.add_parser('geodetic-densify',help='S04 "
                                               "DS-assisted physical densification and APS correction')\n"
                                               '    for key in '
                                               "('gamma-root','network','aps','support','output'): "
                                               "p.add_argument('--'+key,required=True)\n"
                                               '    '
                                               "p.add_argument('--max-anchor-distance-m',type=float,required=True); "
                                               "p.add_argument('--neighbors',type=int,default=6); "
                                               "p.add_argument('--min-anchors',type=int,default=2)\n"
                                               '    '
                                               "p.add_argument('--min-consensus-fraction',type=float,default=.75); "
                                               "p.add_argument('--min-temporal-redundancy',type=int,default=1); "
                                               "p.add_argument('--max-temporal-rms-rad',type=float,default=.6); "
                                               "p.add_argument('--max-fit-rms-rad',type=float,default=2.)\n"
                                               '    '
                                               "p.add_argument('--anchor-policy',choices=('unflagged','all_estimable'),default='unflagged'); "
                                               "p.add_argument('--scratch-dir')\n"
                                               '    '
                                               "p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')\n"
                                               '    '
                                               "p.add_argument('--temporal-alpha',type=float,default=.01); "
                                               "p.add_argument('--temporal-max-cycles',type=int,default=2); "
                                               "p.add_argument('--temporal-min-gap',type=float,default=9.)\n"
                                               '    '
                                               "p.add_argument('--temporal-max-errors',type=int,choices=(1,2),default=1); "
                                               "p.add_argument('--temporal-max-hypotheses',type=int,default=1000000)\n"
                                               '    '
                                               "p.add_argument('--temporal-integer-kernel',choices=('auto','python','native'),default='auto')\n"
                                               '    '
                                               "p.add_argument('--ds-observation',choices=('raw_diff','linked'),default='raw_diff')\n"
                                               "    p.add_argument('--linked-epoch-sigma-rad',type=float)\n"
                                               '    '
                                               "p.add_argument('--max-linked-geometry-error-rad',type=float,default=.3)\n"
                                               '    for f in fields(ArcFitConfig):\n'
                                               '        if f.name not in FIT_OPTIONS: continue\n'
                                               "        kw={'choices':('local','strict')} if "
                                               "f.name=='search_policy' else {'type':int if f.name in "
                                               "('min_observations','max_seeds','max_iterations','max_grid_candidates') "
                                               'else float}\n'
                                               "        if f.default is MISSING: kw['required']=True\n"
                                               "        else: kw['default']=f.default\n"
                                               "        p.add_argument('--'+f.name.replace('_','-'),**kw)\n"
                                               "    for key in ('geodetic-support','geodetic-densify'):\n"
                                               '        q=subparsers.choices[key]; '
                                               "q.add_argument('--cpu-threads',type=int); "
                                               "q.add_argument('--work-mib',type=int,default=1024)\n"
                                               '\n'
                                               '\n'
                                               'def run_densify_command(args):\n'
                                               '    from pystamps.io.gamma import import_gamma_project\n'
                                               '    project=import_gamma_project(args.gamma_root)\n'
                                               '    '
                                               'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                               "    if args.command=='geodetic-support':\n"
                                               '        from pystamps.workflows.geodetic_support import '
                                               'prepare_ds_support\n'
                                               '        with np.load(args.input,allow_pickle=False) as inp:\n'
                                               '            if not '
                                               "np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates) "
                                               "or inp['ifg_pairs'].dtype.kind not in 'iu' or not "
                                               "np.array_equal(inp['ifg_pairs'],project.network.pairs): "
                                               "raise ValueError('input acquisition and directed IFG order "
                                               "must match GAMMA')\n"
                                               '            '
                                               "out=prepare_ds_support(project,inp['rows'],inp['cols'],inp['xy_m'],args.output,\n"
                                               '                '
                                               "budget=budget,estimator=args.estimator,amplitude_scale=inp['amplitude_scale'] "
                                               "if 'amplitude_scale' in inp else None,\n"
                                               '                '
                                               "point_variance_scale=inp['point_variance_scale'] if "
                                               "'point_variance_scale' in inp else None,\n"
                                               '                **{k:getattr(args,k) for k in '
                                               'SUPPORT_OPTIONS})\n'
                                               "    elif args.command=='geodetic-densify':\n"
                                               '        from pystamps.workflows.geodetic_densify import '
                                               'densify_geodetic\n'
                                               '        cfg=ArcFitConfig(**{k:getattr(args,k) for k in '
                                               'FIT_OPTIONS})\n'
                                               '        '
                                               'out=densify_geodetic(project,args.network,args.aps,args.support,args.output,config=cfg,budget=budget,\n'
                                               '                **{k:getattr(args,k) for k in '
                                               'DENSIFY_OPTIONS if k not in FIT_OPTIONS})\n'
                                               "    else: raise ValueError('unknown S04 command')\n"
                                               "    print(f'[S04_RESEARCH] {out}',flush=True)\n"
                                               '    return 0\n',
 'src/geodetic.rs': '//! Exact top-two bounded double-coordinate integer hypotheses, no Python callbacks.\n'
                    'use numpy::{PyReadonlyArray1, PyReadonlyArray2};\n'
                    'use pyo3::exceptions::PyValueError;\n'
                    'use pyo3::prelude::*;\n'
                    'use pyo3::types::PyModule;\n'
                    '\n'
                    'type PairResult = (f64, f64, usize, usize, usize, usize);\n'
                    '\n'
                    'fn scan(gram: &[f64], cross: &[f64], indices: &[i64], single: &[f64], cycles: &[f64], '
                    'scale: f64) -> PairResult {\n'
                    '    let t = cross.len();\n'
                    '    let nc = cycles.len();\n'
                    '    let (mut best, mut second) = (f64::NEG_INFINITY, f64::NEG_INFINITY);\n'
                    '    let (mut ba, mut bb, mut bi, mut bj) = (0, 1, 0, 0);\n'
                    '    // Same enumeration and arithmetic order as the NumPy reference. Stable\n'
                    '    // first maximum, and ties counted separately as competing hypotheses.\n'
                    '    for a in 0..indices.len() - 1 {\n'
                    '        let u = indices[a] as usize;\n'
                    '        for b in a + 1..indices.len() {\n'
                    '            let v = indices[b] as usize;\n'
                    '            let cov = (gram[v * t + u] - cross[v] * cross[u]) / scale;\n'
                    '            for i in 0..nc {\n'
                    '                for j in 0..nc {\n'
                    '                    let val = single[a * nc + i] + single[b * nc + j]\n'
                    '                        - ((2.0 * cov) * cycles[i]) * cycles[j];\n'
                    '                    if val > best {\n'
                    '                        second = best;\n'
                    '                        best = val;\n'
                    '                        (ba, bb, bi, bj) = (a, b, i, j);\n'
                    '                    } else if val > second {\n'
                    '                        second = val;\n'
                    '                    }\n'
                    '                }\n'
                    '            }\n'
                    '        }\n'
                    '    }\n'
                    '    (best, second, ba, bb, bi, bj)\n'
                    '}\n'
                    '\n'
                    '#[pyfunction]\n'
                    'pub fn sparse_integer_top2_pairs(\n'
                    "    py: Python<'_>,\n"
                    '    gram: PyReadonlyArray2<f64>,\n'
                    '    cross: PyReadonlyArray1<f64>,\n'
                    '    indices: PyReadonlyArray1<i64>,\n'
                    '    single: PyReadonlyArray2<f64>,\n'
                    '    cycles: PyReadonlyArray1<f64>,\n'
                    '    scale: f64,\n'
                    ') -> PyResult<PairResult> {\n'
                    '    let g = gram.as_array();\n'
                    '    let c = cross.as_array();\n'
                    '    let ix = indices.as_array();\n'
                    '    let s = single.as_array();\n'
                    '    let d = cycles.as_array();\n'
                    '    let t = c.len();\n'
                    '    let n = ix.len();\n'
                    '    let nc = d.len();\n'
                    '    if n < 2 || nc < 2 || nc > 32 || g.shape() != [t, t] || s.shape() != [n, nc]\n'
                    '        || !scale.is_finite() || scale <= 0.0\n'
                    '        || ix.iter().any(|&i| i < 0 || i as usize >= t)\n'
                    '        || !ix.iter().zip(ix.iter().skip(1)).all(|(a, b)| a < b)\n'
                    '        || !g.iter().chain(c.iter()).chain(s.iter()).chain(d.iter()).all(|x| '
                    'x.is_finite())\n'
                    '    {\n'
                    '        return Err(PyValueError::new_err("invalid finite integer hypothesis arrays"));\n'
                    '    }\n'
                    '    let g = g.as_slice().ok_or_else(|| PyValueError::new_err("C-contiguous Gram '
                    'required"))?;\n'
                    '    let c = c.as_slice().ok_or_else(|| PyValueError::new_err("contiguous correction '
                    'required"))?;\n'
                    '    let ix = ix.as_slice().ok_or_else(|| PyValueError::new_err("contiguous indices '
                    'required"))?;\n'
                    '    let s = s.as_slice().ok_or_else(|| PyValueError::new_err("C-contiguous singles '
                    'required"))?;\n'
                    '    let d = d.as_slice().ok_or_else(|| PyValueError::new_err("contiguous cycles '
                    'required"))?;\n'
                    '    // Existing Python entry point checks max_hypotheses before dispatch.\n'
                    '    let result = py.detach(move || scan(g, c, ix, s, d, scale));\n'
                    '    if !result.0.is_finite() || !result.1.is_finite() {\n'
                    '        return Err(PyValueError::new_err("nonfinite integer hypothesis score"));\n'
                    '    }\n'
                    '    Ok(result)\n'
                    '}\n'
                    '\n'
                    "pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {\n"
                    '    m.add_function(wrap_pyfunction!(sparse_integer_top2_pairs, m)?)?;\n'
                    '    Ok(())\n'
                    '}\n'
                    '\n'
                    '#[cfg(test)]\n'
                    'mod tests {\n'
                    '    use super::*;\n'
                    '    #[test]\n'
                    '    fn stable_top_two_and_tie() {\n'
                    '        let g = [1., 0., 0., 1.];\n'
                    '        let result = scan(&g, &[0., 0.], &[0, 1], &[1., 3., 2., 4.], &[-1., 1.], 1.);\n'
                    '        assert_eq!(result, (7., 5., 0, 1, 1, 1));\n'
                    '        let tied = scan(&g, &[0., 0.], &[0, 1], &[1., 1., 2., 2.], &[-1., 1.], 1.);\n'
                    '        assert_eq!(tied, (3., 3., 0, 1, 0, 0));\n'
                    '    }\n'
                    '}\n',
 'tests/test_v2_s08.py': '"""S08 exact computational shortcuts and optional native integer scanning."""\n'
                         'from dataclasses import replace\n'
                         'import itertools\n'
                         'import os\n'
                         'import numpy as np\n'
                         'import pytest\n'
                         'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, '
                         'SpatialAPSProjector, predict_epoch, differential_prediction\n'
                         'from pystamps.estimation.correlated_network import joint_physical_gls\n'
                         'from pystamps.estimation.sparse_integer import sparse_integer_search\n'
                         'from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest\n'
                         'from pystamps.scatterers.emi import link_emi,link_emi_samples\n'
                         'from pystamps.scatterers.homogeneity import sample_covariance\n'
                         '\n'
                         '\n'
                         'def test_spatial_cache_reuse_and_mask_invalidation():\n'
                         '    rng=np.random.default_rng(42); xy=rng.uniform(0,2000,(64,2)); '
                         'y=rng.normal(size=len(xy)); eligible=np.ones(len(xy),bool); '
                         'observed=eligible.copy(); '
                         'cfg=APSConfig(600.,.8,.05,4000.,neighbors=6,min_neighbors=3)\n'
                         "    for solver in ('joint','separate'):\n"
                         '        c=replace(cfg,kriging_solver=solver)\n'
                         '        '
                         'project=SpatialAPSProjector(xy,eligible,xy,xy[0],c,reference_index=0,cache_bytes=2**20,block=8)\n'
                         '        for k in range(5):\n'
                         '            yy=y+2*k; oo=observed.copy()\n'
                         '            if k in (2,3): yy[8]=np.nan; oo[7]=False\n'
                         '            if k==4: oo[0]=False\n'
                         '            got=project.predict(yy,oo); '
                         'direct=predict_epoch(xy,yy,eligible,oo,0,c,block=8)\n'
                         '            for a,b in zip(got,direct): '
                         'np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True)\n'
                         '        assert project.hits==2 and project.misses==3 and '
                         'project.bytes<=project.cache_bytes\n'
                         '        '
                         'tiny=SpatialAPSProjector(xy,eligible,xy,xy[0],c,reference_index=0,cache_bytes=10)\n'
                         '        for a,b in '
                         'zip(tiny.predict(y,observed),predict_epoch(xy,y,eligible,observed,0,c)):\n'
                         '            np.testing.assert_allclose(a,b,equal_nan=True)\n'
                         '        assert tiny.streamed==1 and not tiny.cache\n'
                         '\n'
                         '\n'
                         'def test_spatial_external_target_exact_union_and_missing():\n'
                         '    rng=np.random.default_rng(73); xy=rng.uniform(0,2000,(30,2)); '
                         'targets=rng.uniform(0,2000,(11,2)); y=rng.normal(size=len(xy)); '
                         'elig=np.ones(len(xy),bool); elig[0]=False; y[4]=np.nan\n'
                         '    cfg=APSConfig(600.,.8,.05,4000.,neighbors=5,min_neighbors=3); '
                         'observed=np.ones(len(targets),bool); observed[-1]=False\n'
                         '    proj=SpatialAPSProjector(xy,elig,targets,xy[0],cfg,cache_bytes=2**20)\n'
                         '    ids=np.flatnonzero(elig&np.isfinite(y)); '
                         'ir=ids[np.argsort(np.linalg.norm(xy[ids]-xy[0],axis=1))[:cfg.neighbors]]\n'
                         '    for epoch in range(2):\n'
                         '        vals=y+epoch; got,var,count=proj.predict(vals,observed)\n'
                         '        for j in range(len(targets)-1):\n'
                         '            '
                         'it=ids[np.argsort(np.linalg.norm(xy[ids]-targets[j],axis=1))[:cfg.neighbors]]\n'
                         '            p,v=differential_prediction(xy,vals,targets[j],xy[0],it,ir,cfg)\n'
                         '            assert got[j]==pytest.approx(p,abs=1e-12) and '
                         'var[j]==pytest.approx(v,abs=1e-12) and count[j]==5\n'
                         '        assert np.isnan(got[-1]) and count[-1]==0\n'
                         '    assert proj.hits==1\n'
                         '\n'
                         '\n'
                         'def test_grouped_gls_many_blocks_and_masks():\n'
                         '    # Compare against a separately constructed Schur normal equation with\n'
                         '    # scalar point loops. Includes heterogeneous variances and degenerate points.\n'
                         '    rng=np.random.default_rng(500); n,t=271,18; R=rng.normal(size=(t,t)); '
                         'Q=(R@R.T+np.eye(t))*.003\n'
                         '    h=rng.uniform(-.2,.2,(n,t)); v=rng.uniform(-.1,.1,t); h[9]=v; h[15]=0\n'
                         '    y=rng.normal(size=(n,t)); ref=7; y[ref]=0; y[::3,2:4]=np.nan; y[::5,5]=np.nan; '
                         'scales=rng.uniform(.25,4,n); rh=2.1\n'
                         '    S=np.linalg.inv(Q)/scales[ref]; rhs=np.zeros(t); terms={}\n'
                         '    for i in range(n):\n'
                         '        if i==ref or i in (9,15): continue\n'
                         '        ix=np.flatnonzero(np.isfinite(y[i])); A=np.column_stack((h[i,ix],v[ix])); '
                         'z=y[i,ix]-(h[i,ix]-h[ref,ix])*rh\n'
                         '        W=np.linalg.inv(Q[np.ix_(ix,ix)])/scales[i]; C=np.linalg.inv(A.T@W@A); '
                         'G=C@A.T@W; P=W-W@A@G\n'
                         '        S[np.ix_(ix,ix)]+=P; rhs[ix]-=P@z; terms[i]=(ix,A,z,W,C,G)\n'
                         '    common=np.linalg.solve(S,rhs); Sinv=np.linalg.inv(S)\n'
                         '    '
                         'got=joint_physical_gls(y,h,v,Q,reference=ref,reference_height_m=rh,min_observations=5,point_variance_scale=scales,cache_masks=2)\n'
                         '    np.testing.assert_allclose(got.reference_noise,common,rtol=1e-10,atol=1e-10)\n'
                         '    obj=common@np.linalg.solve(Q,common)/scales[ref]\n'
                         '    for i,(ix,A,z,W,C,G) in terms.items():\n'
                         '        beta=G@(z+common[ix]); cov=C+G@Sinv[np.ix_(ix,ix)]@G.T\n'
                         '        np.testing.assert_allclose(got.parameters[i],beta,atol=1e-10); '
                         'np.testing.assert_allclose(got.covariance[i],cov,atol=1e-10)\n'
                         '        r=z+common[ix]-A@beta; obj+=r@W@r\n'
                         '    assert np.isnan(got.parameters[[9,15]]).all() and '
                         'got.objective==pytest.approx(obj,rel=1e-11)\n'
                         '\n'
                         '\n'
                         'def test_sample_gram_emi_matches_dense():\n'
                         '    rng=np.random.default_rng(22)\n'
                         '    for n,t in ((9,48),(20,245),(18,9)):\n'
                         '        z=rng.normal(size=(n,t))+1j*rng.normal(size=(n,t)); '
                         'phase=np.exp(1j*rng.normal(size=t)); z+=3*phase[None,:]\n'
                         '        for reg in (.1,.8):\n'
                         '            a=link_emi(sample_covariance(z),reference=3,regularization=reg); '
                         'b=link_emi_samples(z,reference=3,regularization=reg)\n'
                         '            assert a.status==b.status\n'
                         '            '
                         'np.testing.assert_allclose(a.phasor,b.phasor,atol=1e-7,equal_nan=True)\n'
                         '            '
                         'np.testing.assert_allclose([a.dominant_fraction,a.eigen_gap,a.model_score],[b.dominant_fraction,b.eigen_gap,b.model_score],atol=1e-12,equal_nan=True)\n'
                         '    z=np.ones((4,12),complex); assert '
                         'link_emi_samples(z,regularization=0.).status==link_emi(sample_covariance(z),regularization=0.).status\n'
                         '\n'
                         '\n'
                         'def test_lazy_gram_matches_streamed_and_budget():\n'
                         '    rng=np.random.default_rng(91); ne=9; '
                         'e=np.array(list(itertools.combinations(range(ne),2))); t=len(e); '
                         'D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T)\n'
                         '    h=rng.uniform(-.3,.3,t); y=D@rng.normal(size=ne)+h*2; '
                         'y[[5,18]]+=2*np.pi*np.array([1,-2]); '
                         "a=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,cache_bytes=2**20,integer_kernel='python'); "
                         "b=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,cache_bytes=0,integer_kernel='python')\n"
                         '    for i in range(4):\n'
                         '        yy=y.copy(); yy[0 if i%2 else 1]=np.nan\n'
                         '        aa=a.test(yy,h,h,0.); bb=b.test(yy,h,h,0.)\n'
                         '        assert aa.status==bb.status and aa.candidate_ifgs==bb.candidate_ifgs and '
                         'aa.candidate_cycle_vector==bb.candidate_cycle_vector\n'
                         '        '
                         'np.testing.assert_allclose([aa.objective,aa.improvement,aa.gap],[bb.objective,bb.improvement,bb.gap],atol=1e-8,rtol=1e-12,equal_nan=True)\n'
                         '    assert len(a.cache)==2 and all(v[-1] is not None for v in a.cache.values()) '
                         'and a.bytes<=a.cache_bytes\n'
                         '    assert b.bytes==0\n'
                         '\n'
                         '\n'
                         'def test_native_pair_scan_matches_numpy_and_ties():\n'
                         '    try:\n'
                         '        from pystamps.kernels import _stage2_native as native\n'
                         '        kernel=native.sparse_integer_top2_pairs\n'
                         '    except (ImportError,AttributeError):\n'
                         "        if os.environ.get('PYSTAMPS_REQUIRE_NATIVE_GEODETIC')=='1': "
                         "pytest.fail('S08 native kernel required')\n"
                         "        pytest.skip('native extension unavailable in isolated harness')\n"
                         '    rng=np.random.default_rng(14)\n'
                         '    for i in range(12):\n'
                         '        B=rng.normal(size=(12,15)); G=np.ascontiguousarray(B.T@B); '
                         'cross=np.ascontiguousarray(B.T@rng.normal(size=len(B))*.05); scale=1.7\n'
                         '        grad=rng.normal(size=15)*40; gram=(G-np.outer(cross,cross))/scale\n'
                         '        if i==0: G=np.eye(15); cross[:]=0; gram=G/scale; grad[:]=10\n'
                         '        def scan(ix,single,d): return '
                         'kernel(G,cross,np.ascontiguousarray(ix,dtype=np.int64),np.ascontiguousarray(single),np.ascontiguousarray(d),scale)\n'
                         '        a=sparse_integer_search(grad,np.diag(gram),lambda '
                         'j:gram[:,j],max_cycles=3,max_errors=2)\n'
                         '        b=sparse_integer_search(grad,np.diag(gram),lambda '
                         'j:gram[:,j],max_cycles=3,max_errors=2,pair_scan=scan)\n'
                         '        assert a.indices==b.indices and a.cycles==b.cycles and a.count==b.count\n'
                         '        assert a.improvement==pytest.approx(b.improvement,abs=1e-10) and '
                         'a.gap==pytest.approx(b.gap,abs=1e-10)\n'
                         '\n'
                         '\n'
                         'def test_native_closure_dispatch_and_explicit_budget():\n'
                         '    try:\n'
                         '        from pystamps.kernels import _stage2_native\n'
                         '        _stage2_native.sparse_integer_top2_pairs\n'
                         '    except (ImportError,AttributeError):\n'
                         "        if os.environ.get('PYSTAMPS_REQUIRE_NATIVE_GEODETIC')=='1': "
                         "pytest.fail('S08 native kernel required')\n"
                         "        pytest.skip('native extension unavailable in isolated harness')\n"
                         '    rng=np.random.default_rng(42); ne=8; '
                         'e=np.array(list(itertools.combinations(range(ne),2))); t=len(e); '
                         'D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T); '
                         'h=rng.uniform(-.3,.3,t); y=D@rng.normal(size=ne)+2*h; '
                         'y[[5,18]]+=2*np.pi*np.array([1,-2]); y[0]=np.nan\n'
                         '    '
                         "py=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,integer_kernel='python'); "
                         "native=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,integer_kernel='native')\n"
                         '    a=py.test(y,h,h,0.); b=native.test(y,h,h,0.)\n'
                         '    assert a.status==b.status==1 and a.candidate_ifgs==b.candidate_ifgs==(5,18) '
                         'and a.candidate_cycle_vector==b.candidate_cycle_vector==(-1,2)\n'
                         '    '
                         'np.testing.assert_allclose([a.objective,a.improvement,a.gap],[b.objective,b.improvement,b.gap],atol=1e-8,rtol=1e-12)\n'
                         '    with pytest.raises(MemoryError): '
                         "TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,integer_kernel='native',cache_bytes=0).test(y,h,h,0.)\n"
                         '\n'
                         '\n'
                         'def test_s08_cli_kernel_option(tmp_path):\n'
                         '    import argparse\n'
                         '    from pystamps.workflows.geodetic_network_cli import register_network_commands\n'
                         '    from pystamps.workflows.geodetic_densify_cli import register_densify_commands\n'
                         '    p=argparse.ArgumentParser(); '
                         "subs=p.add_subparsers(dest='command',required=True); "
                         'register_network_commands(subs); register_densify_commands(subs)\n'
                         '    '
                         "a=p.parse_args(['geodetic-network','--arcs','a.h5','--output','b.h5','--reference-height-m','0','--reference-epoch','0','--temporal-integer-kernel','native']); "
                         "assert a.temporal_integer_kernel=='native'\n"
                         '    from pystamps.workflows.application import '
                         'task_args,NETWORK,_validate_research_argv\n'
                         '    '
                         "raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'net.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0,'temporal_integer_kernel':'native'},'adaptive_resources':{'work_mib':128}}\n"
                         '    argv,_,_=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path); '
                         '_validate_research_argv(argv); assert '
                         "argv[argv.index('--temporal-integer-kernel')+1]=='native'\n",
 'tools/benchmark_geodetic_kernels.py': '#!/usr/bin/env python3\n'
                                        '"""Reproducible S08 synthetic kernel benchmarks (not whole-pipeline '
                                        'speedup).\n'
                                        '\n'
                                        'Run from the repository root with OPENBLAS_NUM_THREADS=1 '
                                        'OMP_NUM_THREADS=1.\n'
                                        'The baseline GLS implementation is read from the trusted local S07 '
                                        'revision.\n'
                                        '"""\n'
                                        'import argparse\n'
                                        'import json\n'
                                        'from pathlib import Path\n'
                                        'import subprocess\n'
                                        'import time\n'
                                        'import types\n'
                                        'import numpy as np\n'
                                        'from pystamps.corrections.atmosphere.geodetic_aps import '
                                        'APSConfig,SpatialAPSProjector,predict_epoch\n'
                                        'from pystamps.estimation.correlated_network import '
                                        'joint_physical_gls\n'
                                        'from pystamps.scatterers.emi import link_emi,link_emi_samples\n'
                                        'from pystamps.scatterers.homogeneity import sample_covariance\n'
                                        'from pystamps.estimation.sparse_integer import '
                                        'sparse_integer_search\n'
                                        '\n'
                                        '\n'
                                        'def measure(fn,repeats):\n'
                                        '    times=[]\n'
                                        '    for _ in range(repeats):\n'
                                        '        start=time.perf_counter(); result=fn(); '
                                        'times.append(time.perf_counter()-start)\n'
                                        '    return float(np.median(times)),result\n'
                                        '\n'
                                        '\n'
                                        'def main():\n'
                                        '    p=argparse.ArgumentParser(description=__doc__)\n'
                                        "    p.add_argument('--baseline-ref',default='5eb7e85'); "
                                        "p.add_argument('--baseline-file',type=Path,help='trusted local S07 "
                                        "GLS source for an isolated benchmark'); "
                                        "p.add_argument('--repeats',type=int,default=3); "
                                        "p.add_argument('--output',type=Path)\n"
                                        '    args=p.parse_args()\n'
                                        "    if args.repeats<1: raise ValueError('positive repetitions "
                                        "required')\n"
                                        '    rng=np.random.default_rng(5508); rows=[]\n'
                                        '    def record(name,a,b,error,dimensions):\n'
                                        '        '
                                        'rows.append(dict(kernel=name,baseline_seconds=a,optimized_seconds=b,speedup=a/b,max_abs_difference=error,dimensions=dimensions))\n'
                                        '    # Full cached/uncached prediction including initial weight '
                                        'generation.\n'
                                        '    n,nt=500,20; xy=rng.uniform(0,2000,(n,2)); '
                                        'y=rng.normal(size=(nt,n)); good=np.ones(n,bool); '
                                        'cfg=APSConfig(600.,.8,.05,4000.,neighbors=12,min_neighbors=4)\n'
                                        '    def aps(cache):\n'
                                        '        '
                                        'projector=SpatialAPSProjector(xy,good,xy,xy[0],cfg,reference_index=0,cache_bytes=cache)\n'
                                        '        return np.stack([projector.predict(z,good)[0] for z in y])\n'
                                        '    a,x=measure(lambda:aps(0),args.repeats); '
                                        'b,z=measure(lambda:aps(64*1024**2),args.repeats)\n'
                                        '    np.testing.assert_allclose(x,z,rtol=1e-10,atol=1e-10); '
                                        "record('spatial_aps',a,b,float(np.max(np.abs(x-z))),dict(points=n,epochs=nt,neighbors=12))\n"
                                        "    # Load original source from the repository's exact committed "
                                        'baseline.\n'
                                        '    source=args.baseline_file.read_text() if args.baseline_file '
                                        'else '
                                        "subprocess.check_output(['git','show',args.baseline_ref+':pystamps/estimation/correlated_network.py'],text=True)\n"
                                        '    import sys\n'
                                        "    module=types.ModuleType('_s08_benchmark_baseline'); "
                                        "sys.modules[module.__name__]=module; exec(compile(source,'<trusted "
                                        "S07 GLS baseline>','exec'),module.__dict__)\n"
                                        '    n,t=1024,245; h=rng.uniform(-.3,.3,(n,t)); '
                                        'v=rng.uniform(-.1,.1,t); R=rng.normal(size=(t,12)); '
                                        'Q=.03*np.eye(t)+.0001*(R@R.T); y=rng.normal(size=(n,t)); y[0]=0.; '
                                        'y[::3,3:9]=np.nan; scales=rng.uniform(.25,4,n)\n'
                                        '    def gls(fn): return '
                                        'fn(y,h,v,Q,reference=0,reference_height_m=2.,point_variance_scale=scales)\n'
                                        '    '
                                        'a,x=measure(lambda:gls(module.joint_physical_gls),args.repeats); '
                                        'b,z=measure(lambda:gls(joint_physical_gls),args.repeats)\n'
                                        '    for name in '
                                        "('parameters','covariance','reference_noise','marginal_objective'): "
                                        'np.testing.assert_allclose(getattr(x,name),getattr(z,name),rtol=1e-9,atol=1e-9,equal_nan=True)\n'
                                        '    '
                                        'np.testing.assert_allclose(x.objective,z.objective,rtol=1e-9,atol=1e-9)\n'
                                        '    '
                                        "record('joint_gls',a,b,float(np.nanmax(np.abs(x.parameters-z.parameters))),dict(points=n,ifgs=t,mask_patterns=2))\n"
                                        '    n,t,nt=20,245,8; samples=[]\n'
                                        '    for _ in range(nt):\n'
                                        '        phase=np.exp(1j*rng.normal(size=t)); '
                                        'samples.append(rng.normal(size=(n,t))+1j*rng.normal(size=(n,t))+3*phase[None,:])\n'
                                        '    '
                                        'a,x=measure(lambda:[link_emi(sample_covariance(s),regularization=.3) '
                                        'for s in samples],args.repeats)\n'
                                        '    b,z=measure(lambda:[link_emi_samples(s,regularization=.3) for s '
                                        'in samples],args.repeats)\n'
                                        '    for u,w in zip(x,z):\n'
                                        '        assert u.status==w.status; '
                                        'np.testing.assert_allclose(u.phasor,w.phasor,atol=1e-7,equal_nan=True)\n'
                                        '        '
                                        'np.testing.assert_allclose(u.dominant_fraction,w.dominant_fraction,atol=1e-12,equal_nan=True)\n'
                                        '    error=max(abs(u.dominant_fraction-w.dominant_fraction) for u,w '
                                        'in zip(x,z)); '
                                        "record('emi_sample_gram',a,b,float(error),dict(looks=n,epochs=t,targets=nt))\n"
                                        '    try:\n'
                                        '        from pystamps.kernels import _stage2_native as native\n'
                                        '        kernel=native.sparse_integer_top2_pairs\n'
                                        '    except (ImportError,AttributeError):\n'
                                        "        print('[SKIP] native integer benchmark: extension not "
                                        "available',flush=True)\n"
                                        '    else:\n'
                                        '        t=632; R=rng.normal(size=(300,t)); '
                                        'G=np.ascontiguousarray(R.T@R); cross=np.zeros(t); '
                                        'grad=rng.normal(size=t)*4000\n'
                                        '        def scan(ix,single,d): return '
                                        'kernel(G,cross,np.ascontiguousarray(ix,dtype=np.int64),np.ascontiguousarray(single),np.ascontiguousarray(d),1.)\n'
                                        '        def search(pair_scan=None): return '
                                        'sparse_integer_search(grad,np.diag(G),lambda '
                                        'i:G[:,i],max_cycles=2,max_errors=2,max_hypotheses=4000000,pair_scan=pair_scan)\n'
                                        '        a,x=measure(search,args.repeats); '
                                        'b,z=measure(lambda:search(scan),args.repeats)\n'
                                        '        assert x.indices==z.indices and x.cycles==z.cycles and '
                                        'x.count==z.count and not x.capped\n'
                                        '        '
                                        'np.testing.assert_allclose([x.improvement,x.gap],[z.improvement,z.gap],rtol=1e-10,atol=1e-9)\n'
                                        '        '
                                        "record('native_double_integer_scan',a,b,max(abs(x.improvement-z.improvement),abs(x.gap-z.gap)),dict(ifgs=t,hypotheses=x.count))\n"
                                        "    result=json.dumps({'scope':'synthetic kernel timing; median "
                                        'wall seconds; no end-to-end equivalence '
                                        "claim','repeats':args.repeats,'results':rows},indent=2)\n"
                                        '    print(result)\n'
                                        '    if args.output: '
                                        "args.output.write_text(result+'\\n',encoding='utf-8')\n"
                                        '\n'
                                        "if __name__=='__main__': main()\n",
 'docs/V2_S08_KERNELS.md': '# S08: exact computational shortcuts and native bounded integer scanning\n'
                           '\n'
                           'Baseline: `5eb7e85`. The existing scientific models, observation selection,\n'
                           'spatial consensus objective, deformation models, and uncertainty conventions\n'
                           'remain unchanged. This batch accelerates selected kernels rather than changing\n'
                           'observation physics or claiming end-to-end DePSI precision/performance parity.\n'
                           '\n'
                           '## Shared-reference physical GLS\n'
                           '\n'
                           'Group points by finite observation mask within bounded row blocks. For each\n'
                           'point let `W = Q^-1`, `C_i=(A_i.T W A_i)^-1`, `G_i=C_i A_i.T W` and `s_i`\n'
                           'be the variance multiplier. Accumulate the Schur system with\n'
                           '\n'
                           '```\n'
                           'S += (sum_i 1/s_i) W - sum_i (W A_i) (G_i/s_i)\n'
                           '```\n'
                           '\n'
                           'as a rank-2k matrix product per mask group. No per-point full residual '
                           'projector\n'
                           'is formed. The right-hand side, parameters, marginal covariances and objective\n'
                           'use the same base covariance and shared-reference terms as S07. The network\n'
                           'workflow bounds the block size using the working-array budget. Ill-conditioned\n'
                           'models remain rejected. The independent full matrix and scalar Schur tests\n'
                           'cover heterogeneous noise, missing masks, rank failure and nonzero reference.\n'
                           '\n'
                           '## Spatial APS\n'
                           '\n'
                           'Cache complete sparse differential kriging weight matrices using the exact\n'
                           'anchor and target finite masks. Geometry, covariance parameters and eligibility\n'
                           'are fixed within a projector. Missingness changes invalidate the matching cache\n'
                           'entry, and target/reference exclusions remain exactly as in the direct solver.\n'
                           'The cache counts its sparse-array bytes, includes construction headroom and\n'
                           'streams without caching when the pattern cannot fit. Both joint and separate\n'
                           'kriging modes are supported. Output attributes record cache hits, misses and\n'
                           'streamed epochs. `adaptive_resources.work_mib` controls the cache allocation.\n'
                           '\n'
                           '## EMI\n'
                           '\n'
                           'When the number of selected looks L is less than the number of acquisitions T,\n'
                           'compute the dominant coherence eigenvalue from the L-by-L normalized sample\n'
                           'Gram matrix. It has the same nonzero spectrum as the T-by-T coherence matrix.\n'
                           'PSD follows from the sample factorization. The actual regularized EMI matrix,\n'
                           'minimum-eigenvector solve and degeneracy checks are unchanged. The general\n'
                           'covariance-based function remains available for external covariance inputs.\n'
                           '\n'
                           '## Temporal integer hypotheses\n'
                           '\n'
                           'Cache the base closure Gram matrix lazily for observation patterns that need\n'
                           'bounded double-error searches and fit the existing byte budget. The target\n'
                           'height projection is still applied as an exact rank-one correction. Native\n'
                           'Rust scans the same candidate set and returns its top two scores with stable\n'
                           'first-maximum tie ordering, releasing the GIL. The original Python algorithm\n'
                           'remains selectable. No integer corrections are automatically applied.\n'
                           '\n'
                           '```yaml\n'
                           'network_adjustment:\n'
                           '  temporal_integer_kernel: auto  # auto | python | native\n'
                           'geodetic_densification:\n'
                           '  temporal_integer_kernel: auto\n'
                           '```\n'
                           '\n'
                           '`auto` uses native double-error scanning when the extension and the cached\n'
                           'Gram are available; otherwise the Python path is used. `native` requires the\n'
                           'extension and sufficient cache space when double-error scanning is needed.\n'
                           'One-error tests and hypothesis caps are unchanged.\n'
                           '\n'
                           '## Reproducible benchmarks\n'
                           '\n'
                           '```bash\n'
                           'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\\n'
                           '  python tools/benchmark_geodetic_kernels.py --repeats 3\n'
                           '```\n'
                           '\n'
                           'The local Git S07 revision provides the original GLS implementation. The APS\n'
                           'benchmark includes initial weight generation. All comparisons assert numerical\n'
                           'parity, report median elapsed times and preserve the original acceptance\n'
                           'criteria. These are synthetic kernel measurements, not end-to-end throughput.\n'
                           '\n'
                           'Remaining work: independent data validation, measured full-project profiling,\n'
                           'parallel arc-search and DS tile execution, long-stack linking, full DS noise\n'
                           'calibration, joint iterative corrections, and complete final covariance.\n'}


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
    lib=check_fingerprint(root/'src/lib.rs',89056,3155643356)
    lib=replace_checked(lib,'mod quality;','mod quality;\nmod geodetic;')
    writes['src/lib.rs']=replace_checked(lib,'    quality::register(m)?;','    quality::register(m)?;\n    geodetic::register(m)?;')
    yp='pystamps/data/production.yaml'
    yaml=check_fingerprint(root/yp,20784,3058420008)
    writes[yp]=replace_checked(yaml,'  temporal_max_hypotheses: 4000000 # reject/flag search cap','  temporal_max_hypotheses: 4000000 # reject/flag search cap\n  temporal_integer_kernel: auto   # auto | python | native (double-error scan)',2)
    writes['README.md']=normalized(root/'README.md')+'\n## S08: optimized geodetic kernels\n\nSee [S08 documentation](docs/V2_S08_KERNELS.md) for exact GLS, spatial APS, EMI and native integer optimizations and reproducible kernel benchmarks.\n'
    # Validate every path before writing any file; never overwrite a new-name collision.
    for path,s in writes.items():
        if (root/path).exists() and path not in EXPECTED and path not in EXTRA:
            raise RuntimeError(f'refusing to overwrite {path}')
        if path.endswith('.py'): ast.parse(s,filename=path)
    import yaml as yaml_module
    raw=yaml_module.safe_load(writes[yp]); assert raw['network_adjustment']['temporal_integer_kernel']=='auto' and raw['geodetic_densification']['temporal_integer_kernel']=='auto'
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


def rebuild_native(root,logs,env):
    # Use the existing WSL editable installation and cargo target; no new
    # environment or pip dependency installation. Copy only the extension
    # within this checkout, never a site-packages installation elsewhere.
    if not sys.platform.startswith('linux'):
        raise RuntimeError('S08 in-place extension deployment is designed for the existing Linux/WSL checkout')
    cmd=[sys.executable,'-c','from pathlib import Path; from pystamps.kernels import _stage2_native as n; print(Path(n.__file__).resolve())']
    target=Path(subprocess.check_output(cmd,text=True,env=env).strip())
    if not target.is_file() or not target.is_relative_to(root/'pystamps'/'kernels') or not target.name.startswith('_stage2_native') or target.suffix!='.so':
        raise RuntimeError(f'expected existing editable native extension inside repository: {target}')
    rel=str(target.relative_to(root))
    if subprocess.run(['git','ls-files','--error-unmatch',rel],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
        raise RuntimeError('native extension unexpectedly tracked by Git; refusing to overwrite')
    if subprocess.run(['git','check-ignore','-q',rel]).returncode!=0:
        raise RuntimeError('native extension is not ignored by Git; inspect editable installation')
    metadata=json.loads(subprocess.check_output(['cargo','metadata','--no-deps','--format-version','1'],text=True,env=env))
    artifact=Path(metadata['target_directory'])/'release'/'lib_stage2_native.so'
    run_logged(['cargo','build','--release','-p','pystamps_stage2_native','--lib'],logs/'native-build.log',env)
    if not artifact.is_file(): raise FileNotFoundError(artifact)
    backup=logs/('previous-'+target.name); shutil.copy2(target,backup)
    fd,tmp=tempfile.mkstemp(prefix='.s08-native-',suffix='.so',dir=target.parent); os.close(fd)
    try:
        shutil.copy2(artifact,tmp); os.replace(tmp,target)
        run_logged([sys.executable,'-c','from pystamps.kernels import _stage2_native as n; assert callable(n.sparse_integer_top2_pairs); assert callable(n.ks_distance_sorted_rows); print(n.__file__)'],logs/'native-import.log',env)
    except BaseException:
        # Restore the previous binary if import validation failed.
        shutil.copy2(backup,target)
        raise
    finally: Path(tmp).unlink(missing_ok=True)
    print('[NATIVE_REBUILT]',target,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true',help='commit and push after tests and benchmarks pass')
    ap.add_argument('--resume',action='store_true',help='retest changes left by this migration after failure')
    args=ap.parse_args()
    os.environ.update(GIT_PAGER='cat',PAGER='cat')
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE):
        raise RuntimeError(f'expected {BRANCH} at {BASE}')
    allowed=set(FILES)|EXTRA; dirty=dirty_paths()-{VERSION}
    if args.resume:
        if not (root/MARKER).is_file() or dirty-allowed or not allowed.issubset(dirty):
            raise RuntimeError(f'cannot resume: missing migration files or unrelated changes: {sorted(dirty-allowed)}')
        changed=dirty
    else:
        if dirty or git('diff','--cached','--name-only'):
            raise RuntimeError(f'clean tree and index required (except unstaged generated version): {sorted(dirty)}')
        changed=migrate(root)
    env=os.environ.copy(); env.update(PYSTAMPS_TEST_PYTHON=sys.executable,PYO3_PYTHON=sys.executable,
        PYSTAMPS_REQUIRE_NATIVE_KS='1',PYSTAMPS_REQUIRE_NATIVE_GEODETIC='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONPATH=str(root)+os.pathsep+env.get('PYTHONPATH',''))
    logs=root.parent/('pystamps-v2-s08-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    rebuild_native(root,logs,env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s08.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s08-test-') as tmp:
        cfg=Path(tmp)/'pystamps.yaml'; run_logged([sys.executable,'-m','pystamps.cli','-g',str(cfg)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(cfg),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psds}\nnetwork_adjustment: {temporal_integer_kernel: native}\ngeodetic_densification: {temporal_integer_kernel: native}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-network','--help'],logs/'network-help.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-densify','--help'],logs/'densify-help.log',env)
    run_logged(['cargo','test','--release','--workspace','--','--test-threads=1'],logs/'rust.log',env)
    if env.get('PYSTAMPS_GOLDEN_ROOT'):
        run_logged(['cargo','test','--release','-p','pystamps-core','--lib','validation_stage1','--','--ignored','--test-threads=1'],logs/'golden.log',env)
    else: print('[BLOCKED] External Golden dataset not configured',flush=True)
    run_logged([sys.executable,'tools/benchmark_geodetic_kernels.py','--baseline-ref',BASE,'--repeats','3','--output',str(logs/'kernel-benchmark.json')],logs/'kernel-benchmark.log',env)
    benchmark=json.loads((logs/'kernel-benchmark.json').read_text(encoding='utf-8'))
    assert {r['kernel'] for r in benchmark['results']}=={'spatial_aps','joint_gls','emi_sample_gram','native_double_integer_scan'}
    print('[BLOCKED] Real DePSI/GAMMA precision and full-workflow performance equivalence not measured',flush=True)
    unexpected=dirty_paths()-changed-{VERSION}
    if unexpected: raise RuntimeError(f'unexpected changes: {sorted(unexpected)}')
    if git('diff','--name-only','--',*sorted(changed)):
        raise RuntimeError('migration files changed after staging; inspect before resume')
    run_logged(['git','diff','--cached','--check'],logs/'final-diff-check.log',env)
    print('[PASS] Available tests and kernel benchmarks; logs:',logs,flush=True)
    if args.push:
        subprocess.run(['git','--no-pager','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','perf: accelerate geodetic GLS APS EMI and bounded integer scanning'],check=True)
        commit=git('rev-parse','--short','HEAD'); print('[COMMITTED]',commit,flush=True)
        result=subprocess.run(['git','push','origin',BRANCH],check=False)
        if result.returncode:
            print(f'[PUSH_PENDING] Local commit {commit} is intact; retry: git push origin {BRANCH}',flush=True)
            raise SystemExit(result.returncode)
        print('[PUSHED]',commit,flush=True)
        print('[NEXT] measured real-workflow profiling and independent validation; arc/tile parallelism and full DS covariance remain; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__': main()
