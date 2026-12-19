#!/usr/bin/env python3
"""S07: minimum-variance differential APS and optional linked DS inversion.

Guarded migration from local 135d28b. Tests gate commit/push.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

BASE='135d28b'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S07_JOINT_PSDS_APS.md'
VERSION='pystamps/_version.py'

FILES = {'docs/V2_S07_JOINT_PSDS_APS.md': '# S07: minimum-variance differential APS and optional linked DS inversion\n'
                                  '\n'
                                  'S07 extends S06 without altering the compatibility StaMPS numerical path.\n'
                                  '\n'
                                  '## Differential APS\n'
                                  '\n'
                                  'The default `geodetic_aps.kriging_solver: joint` predicts the latent field\n'
                                  'difference on the union of target and reference neighborhoods. Let K be the\n'
                                  'exponential covariance with observation nugget, c the vector of covariance\n'
                                  'differences between each anchor and the target/reference, and v0 the prior\n'
                                  'variance of the difference. Solve K w + 1 mu = c with 1^T w = 0 by Cholesky.\n'
                                  'The predicted difference is w^T z, and conditional error variance is\n'
                                  'v0 - 2 w^T c + w^T K w. Common spatial-reference observation errors cancel\n'
                                  'because the weights sum to zero. On the same union, the former separate\n'
                                  "ordinary predictors' difference is feasible, so its modeled variance cannot\n"
                                  "be lower than the joint solution's. `separate` reproduces the previous\n"
                                  'predictor. Both control and densification use the selected solver. For old '
                                  'APS\n'
                                  'files with no solver attribute, densification uses `separate`.\n'
                                  '\n'
                                  "`covariance_method: fixed` retains the user's calibrated range, sill, nugget.\n"
                                  '`pooled_robust` fits the exponential residual semivariogram after the '
                                  'existing\n'
                                  'actual-date deformation-protecting temporal filter. Sample eligible controls\n'
                                  'and nonreference epochs deterministically; use logarithmic distance bins and\n'
                                  'Gaussian-consistent median squared pair differences, with equal weighting of\n'
                                  'per-epoch bin medians. Robust log-semivariance least squares fits positive\n'
                                  'range/sill/nugget. The three configured covariance parameters are initial\n'
                                  'values, not additional observations. Poorly supported, zero-variance, or\n'
                                  'poorly identifiable fits fail explicitly. The HDF5 output records the initial\n'
                                  'values, fitted covariance parameters, sampled lag-bin counts, and fit\n'
                                  'condition. Densification uses these exact fitted parameters. The empirical\n'
                                  'model is pooled across epochs and is not an independent APS-only calibration;\n'
                                  'uncertainty due to filtering, covariance parameter estimation, anisotropy,\n'
                                  'geometry and correlated deformation is not included in the kriging variance.\n'
                                  '\n'
                                  '## Direct linked observation\n'
                                  '\n'
                                  "`geodetic_densification.ds_observation: raw_diff` retains S06's final raw "
                                  'DIFF\n'
                                  'observations. `linked` uses the EMI/EVD target observation itself for the '
                                  'final\n'
                                  'fixed-integer GLS while continuing to use raw DIFF support agreement as a\n'
                                  'quality gate. PS controls and the spatial reference retain their raw DIFF\n'
                                  'observations. The two target observations are not combined or double counted.\n'
                                  '`linked_epoch_sigma_rad` is required in linked mode and is a calibrated\n'
                                  'positive scalar latent acquisition noise standard deviation, not an estimate\n'
                                  'from the EMI eigenvalue gap. With directed incidence D, reference noise\n'
                                  'covariance Q_r=s_r Q and target epoch variance sigma^2, the assumed '
                                  'covariance\n'
                                  'of the relative DS IFGs is D sigma^2 I D^T + Q_r. Nonoverlapping '
                                  'target/reference\n'
                                  'support is assumed independent for this measurement-noise model; selection,\n'
                                  'APS and integer uncertainty are outside it. The raw DS variance scale is not\n'
                                  'reused. The identical covariance is used in the fixed-integer parameter\n'
                                  'estimate, temporal GLS, conditional phase variance and temporal diagnostic.\n'
                                  '\n'
                                  'Linked IFGs are differences of an acquisition phase and must be representable\n'
                                  'in the incidence space. Project the raw target residual-height coefficient H\n'
                                  'onto col(D); reject targets where max|H-H_proj| times the maximum allowed\n'
                                  'absolute residual height exceeds `max_linked_geometry_error_rad`. The '
                                  'reference\n'
                                  'and anchors keep their measured raw geometry. The projection is a controlled\n'
                                  'approximation, not a new exact orbit model. Since linked phase has built-in\n'
                                  'closure, the temporal diagnostic cannot independently establish its noise\n'
                                  'quality or detect epoch-consistent wrong cycles. Multiple-anchor proposals\n'
                                  'are still conditional and may share errors. `point_observation_type`,\n'
                                  '`linked_geometry_error_bound_rad`, and '
                                  '`ds_linked_relative_ifg_covariance_rad2`\n'
                                  'record the observation choice and model used. The output remains research\n'
                                  'height/APS-corrected LOS with residual orbit errors and separate conditional\n'
                                  'uncertainty components. No new claim of total precision or deformation bias\n'
                                  'removal follows from a successful numerical solve.\n'
                                  '\n'
                                  '## Configuration and execution\n'
                                  '\n'
                                  '```yaml\n'
                                  'geodetic_aps:\n'
                                  '  kriging_solver: joint\n'
                                  '  covariance_method: pooled_robust  # fixed is default\n'
                                  '  variogram_max_points: 256\n'
                                  '  variogram_max_epochs: 64\n'
                                  '  variogram_bins: 12\n'
                                  'geodetic_densification:\n'
                                  '  ds_observation: linked            # raw_diff is default\n'
                                  '  linked_epoch_sigma_rad: 0.1        # example only; calibrate first\n'
                                  '  max_linked_geometry_error_rad: 0.3\n'
                                  '```\n'
                                  '\n'
                                  'Other required physical settings remain unchanged. `pystamps process\n'
                                  'pystamps.yaml --plan` lists missing linked sigma when linked mode is '
                                  'selected.\n'
                                  'The software-signature mechanism invalidates old research receipts after an\n'
                                  'upgrade: use a new work directory or rerun the dependent tasks with '
                                  '`--rerun`.\n'
                                  'No external data have been validated by this migration. Larger adaptive SHP\n'
                                  'neighborhoods, data-derived full DS noise covariance, jointly iterative\n'
                                  'APS/geometry/deformation estimation and native scientific acceleration remain\n'
                                  'open. The new direct observation pathway does not remove existing DIFF '
                                  'quality\n'
                                  'screening and cannot automatically recover every low-coherence cell.\n'
                                  '\n'
                                  '## Regression\n'
                                  '\n'
                                  '`tests/test_v2_s07.py` checks the joint weights against an independently '
                                  'solved\n'
                                  'augmented system, conditional variance, datum invariance, pooled covariance\n'
                                  'calibration and HDF5/CLI integration, linked covariance and geometry '
                                  'projection.\n'
                                  '`tests/test_v2_s04.py` runs both final observation pathways; for linked mode '
                                  'a\n'
                                  'known coherent raw-only target velocity perturbation must not enter the final\n'
                                  'linked estimate. The existing full repository Python and Rust tests gate '
                                  'commit.\n',
 'pystamps/corrections/atmosphere/geodetic_aps.py': '"""Local differential ordinary kriging for a temporally '
                                                    'referenced APS field.\n'
                                                    '\n'
                                                    'Exponential covariance, fixed or pooled robust calibration. '
                                                    'Leave the target\n'
                                                    'and reference out of samples. Joint difference weights sum '
                                                    'to zero, so a\n'
                                                    'common reference error cancels. Variance is conditional on '
                                                    'the\n'
                                                    'spatial covariance model, not total time-series or '
                                                    'deformation uncertainty.\n'
                                                    '"""\n'
                                                    'from dataclasses import dataclass\n'
                                                    'import numpy as np\n'
                                                    'from scipy.linalg import cho_factor, cho_solve\n'
                                                    'from scipy.spatial import cKDTree, distance\n'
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
                                                    "covariance, search radius and temporal bandwidth required')\n"
                                                    '        if not (2 <= self.min_neighbors <= self.neighbors <= '
                                                    '128 and self.temporal_min_samples >= 2 and '
                                                    'self.min_observations >= 3):\n'
                                                    "            raise ValueError('invalid APS neighborhood or "
                                                    "temporal support')\n"
                                                    '        if self.deformation_model not in '
                                                    "('linear','linear_annual','quadratic_annual') or "
                                                    "self.anchor_policy not in ('all_estimable','unflagged'):\n"
                                                    "            raise ValueError('unsupported APS model or "
                                                    "anchor policy')\n"
                                                    "        if self.kriging_solver not in ('joint','separate') "
                                                    "or self.covariance_method not in ('fixed','pooled_robust'):\n"
                                                    "            raise ValueError('unsupported APS covariance or "
                                                    "kriging solver')\n"
                                                    '        if any(not isinstance(x,(int,np.integer)) or '
                                                    'isinstance(x,(bool,np.bool_)) for x in '
                                                    '(self.variogram_max_points,self.variogram_max_epochs,self.variogram_bins)) '
                                                    'or not 16<=self.variogram_max_points<=1024 or not '
                                                    '4<=self.variogram_max_epochs<=256 or not '
                                                    '6<=self.variogram_bins<=32:\n'
                                                    "            raise ValueError('invalid variogram sampling "
                                                    "limits')\n"
                                                    '\n'
                                                    '\n'
                                                    'def deformation_design(dates, reference, model):\n'
                                                    '    from pystamps.deformation.models import time_design\n'
                                                    '    '
                                                    'A,names=time_design(dates,reference_date=dates[reference],linear=True,\n'
                                                    '                         '
                                                    "quadratic=model=='quadratic_annual',annual=model!='linear',intercept=False)\n"
                                                    '    return A-A[reference],names\n'
                                                    '\n'
                                                    '\n'
                                                    'def temporal_atmosphere_residual(y, dates, reference, A, '
                                                    'config):\n'
                                                    '    """Protect chosen deformation basis plus slow residual; '
                                                    'no interpolation of missing data."""\n'
                                                    '    y=np.asarray(y,dtype=float); '
                                                    "dates=np.asarray(dates,dtype='datetime64[D]')\n"
                                                    '    good=np.isfinite(y); good[reference]=False\n'
                                                    '    out=np.full_like(y,np.nan)\n'
                                                    '    if not np.isfinite(y[reference]) or '
                                                    'abs(y[reference])>1e-6 or '
                                                    'good.sum()<max(config.min_observations,A.shape[1]+1):\n'
                                                    '        return out\n'
                                                    '    design=A[good]\n'
                                                    '    if np.linalg.matrix_rank(design)!=A.shape[1]: return '
                                                    'out\n'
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
                                                    '        if use.sum()<config.temporal_min_samples: continue\n'
                                                    '        d=dx[use]/config.smooth_days; w=np.exp(-0.5*d*d); '
                                                    'B=np.column_stack((np.ones(len(d)),d))\n'
                                                    '        BW=B*np.sqrt(w[:,None]); '
                                                    'yy=residual[ix[use]]*np.sqrt(w)\n'
                                                    '        if np.linalg.matrix_rank(BW)<2: continue\n'
                                                    '        smooth[i]=np.linalg.lstsq(BW,yy,rcond=None)[0][0]\n'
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
                                                    'def differential_prediction(xy, values, target, reference, '
                                                    'target_ids, reference_ids, cfg):\n'
                                                    '    """Predict target-reference latent field and conditional '
                                                    'error variance."""\n'
                                                    '    it=np.asarray(target_ids,dtype=int); '
                                                    'ir=np.asarray(reference_ids,dtype=int)\n'
                                                    '    ids,inv=np.unique(np.r_[it,ir],return_inverse=True)\n'
                                                    '    X=xy[ids]\n'
                                                    '    '
                                                    'K=cfg.sill_rad2*np.exp(-distance.cdist(X,X)/cfg.range_m); '
                                                    'K.flat[::len(ids)+1]+=cfg.nugget_rad2\n'
                                                    '    '
                                                    'c=cfg.sill_rad2*(np.exp(-np.linalg.norm(X-target,axis=1)/cfg.range_m)-np.exp(-np.linalg.norm(X-reference,axis=1)/cfg.range_m))\n'
                                                    "    if cfg.kriging_solver=='joint':\n"
                                                    '        # Minimize w.T K w - 2 w.T c subject to sum(w)=0.\n'
                                                    '        # A joint union of both local neighborhoods admits '
                                                    'the separate\n'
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
                                                    "ArithmeticError('negative conditional kriging variance')\n"
                                                    '    return float(w@values[ids]),max(0.,float(variance))\n'
                                                    '\n'
                                                    '\n'
                                                    'def predict_epoch(xy, residual, eligible, observed, '
                                                    'reference, cfg, *, workers=1, block=512):\n'
                                                    '    xy=np.asarray(xy,dtype=float); '
                                                    'residual=np.asarray(residual,dtype=float)\n'
                                                    '    ids=np.flatnonzero(eligible & np.isfinite(residual)); '
                                                    'ids=ids[ids!=reference]\n'
                                                    '    n=len(xy); pred=np.full(n,np.nan); var=pred.copy(); '
                                                    "count=np.zeros(n,dtype='i4')\n"
                                                    '    if observed[reference]: '
                                                    'pred[reference]=var[reference]=0.\n'
                                                    '    if not observed[reference] or '
                                                    'len(ids)<cfg.min_neighbors: return pred,var,count\n'
                                                    '    tree=cKDTree(xy[ids]); k=min(len(ids),cfg.neighbors+1)\n'
                                                    '    def query(points):\n'
                                                    '        '
                                                    'd,j=tree.query(points,k=k,distance_upper_bound=cfg.max_distance_m,workers=workers)\n'
                                                    '        return np.atleast_2d(d),np.atleast_2d(j)\n'
                                                    '    d,j=query(xy[reference]); '
                                                    'ir=ids[j[0,np.isfinite(d[0])]]\n'
                                                    '    if len(ir)<cfg.min_neighbors: return pred,var,count\n'
                                                    '    targets=np.flatnonzero(observed); '
                                                    'targets=targets[targets!=reference]\n'
                                                    '    for a in range(0,len(targets),block):\n'
                                                    '        ii=targets[a:a+block]; d,j=query(xy[ii])\n'
                                                    '        for p,dd,jj in zip(ii,d,j):\n'
                                                    '            it=ids[jj[np.isfinite(dd)]]; '
                                                    'it=it[it!=p][:cfg.neighbors]\n'
                                                    '            # Leave target out of BOTH predictors, not just '
                                                    'its local neighborhood.\n'
                                                    '            irp=ir[ir!=p][:cfg.neighbors]\n'
                                                    '            if len(irp)<cfg.min_neighbors or '
                                                    'len(it)<cfg.min_neighbors: continue\n'
                                                    '            '
                                                    'pred[p],var[p]=differential_prediction(xy,residual,xy[p],xy[reference],it,irp,cfg)\n'
                                                    '            count[p]=min(len(it),len(irp))\n'
                                                    '    return pred,var,count\n',
 'pystamps/corrections/atmosphere/geodetic_variogram.py': '"""Bounded pooled robust exponential residual semivariogram '
                                                 'calibration.\n'
                                                 '\n'
                                                 'The median squared pair difference, scaled for a Gaussian '
                                                 'marginal, is\n'
                                                 'robust to outlying residuals. Use equal temporal weighting of '
                                                 'per-epoch bin\n'
                                                 'estimates. Pair counts are support diagnostics, not independent '
                                                 'samples.\n'
                                                 'Reject unsupported or poorly identifiable fits rather than '
                                                 'silently fall\n'
                                                 'back to the initial parameters. This estimates a residual-field '
                                                 'model, not\n'
                                                 'an independently validated APS-only covariance.\n'
                                                 '"""\n'
                                                 'from dataclasses import dataclass\n'
                                                 'import numpy as np\n'
                                                 'from scipy.optimize import least_squares\n'
                                                 '\n'
                                                 '@dataclass(frozen=True,slots=True)\n'
                                                 'class VariogramFit:\n'
                                                 '    range_m: float\n'
                                                 '    sill_rad2: float\n'
                                                 '    nugget_rad2: float\n'
                                                 '    condition: float\n'
                                                 '    distance_m: np.ndarray\n'
                                                 '    semivariance_rad2: np.ndarray\n'
                                                 '    count: np.ndarray\n'
                                                 '    sample_points: int\n'
                                                 '    sample_epochs: int\n'
                                                 '\n'
                                                 '\n'
                                                 'def '
                                                 'fit_pooled_variogram(xy,residual,eligible,reference_epoch,cfg,*,work_bytes=64*1024**2):\n'
                                                 '    xy=np.asarray(xy,dtype=float); '
                                                 'eligible=np.asarray(eligible,dtype=bool)\n'
                                                 '    t,n=residual.shape\n'
                                                 '    if xy.shape!=(n,2) or eligible.shape!=(n,) or not '
                                                 'np.isfinite(xy).all() or not 0<=reference_epoch<t: raise '
                                                 "ValueError('invalid variogram axes')\n"
                                                 '    ids=np.flatnonzero(eligible); '
                                                 'rng=np.random.default_rng(42)\n'
                                                 "    if len(ids)<16: raise ValueError('at least 16 eligible APS "
                                                 "controls needed for pooled calibration')\n"
                                                 '    if len(ids)>cfg.variogram_max_points: '
                                                 'ids=np.sort(rng.choice(ids,cfg.variogram_max_points,replace=False))\n'
                                                 '    epochs=np.flatnonzero(np.arange(t)!=reference_epoch)\n'
                                                 '    if len(epochs)>cfg.variogram_max_epochs: '
                                                 'epochs=np.sort(rng.choice(epochs,cfg.variogram_max_epochs,replace=False))\n'
                                                 "    if len(epochs)<4: raise ValueError('at least four "
                                                 "nonreference epochs needed for calibration')\n"
                                                 '    if 128*len(ids)*(len(ids)-1)//2+64*n>work_bytes: raise '
                                                 "MemoryError('variogram sample exceeds working budget')\n"
                                                 '    u,v=np.triu_indices(len(ids),1); '
                                                 'dist=np.linalg.norm(xy[ids[u]]-xy[ids[v]],axis=1)\n'
                                                 '    usable=(dist>0)&(dist<=cfg.max_distance_m)\n'
                                                 "    if usable.sum()<96: raise ValueError('insufficient spatial "
                                                 "pair support for variogram')\n"
                                                 '    u,v,dist=u[usable],v[usable],dist[usable]\n'
                                                 '    # Log-distance bins preserve short lags needed to separate '
                                                 'nugget and sill.\n'
                                                 '    '
                                                 'edges=np.geomspace(max(dist.min(),np.quantile(dist,.001)),dist.max(),cfg.variogram_bins+1)\n'
                                                 '    '
                                                 "code=np.clip(np.searchsorted(edges,dist,side='right')-1,0,cfg.variogram_bins-1)\n"
                                                 '    bins=[b for k in range(cfg.variogram_bins) if '
                                                 'len(b:=np.flatnonzero(code==k))>=16]\n'
                                                 '    meddist=np.asarray([np.median(dist[b]) for b in bins]); '
                                                 'samples=np.full((len(epochs),len(bins)),np.nan); '
                                                 'counts=np.zeros(len(bins),dtype=np.int64)\n'
                                                 '    for i,j in enumerate(epochs):\n'
                                                 '        z=np.asarray(residual[j,ids],dtype=float); '
                                                 'dd=z[v]-z[u]\n'
                                                 '        for k,b in enumerate(bins):\n'
                                                 '            x=dd[b]; x=x[np.isfinite(x)]\n'
                                                 '            if len(x)>=16:\n'
                                                 '                '
                                                 'samples[i,k]=np.median(x*x)/(2*.4549364231195727); '
                                                 'counts[k]+=len(x)\n'
                                                 '    good=(np.isfinite(samples).sum(axis=0)>=4)&(counts>=64)\n'
                                                 '    x=meddist[good]; y=np.array([np.median(z[np.isfinite(z)]) '
                                                 'for z in samples[:,good].T]); count=counts[good]\n'
                                                 '    if len(x)<6 or len(np.unique(x))<6 or x.max()/x.min()<2 or '
                                                 'not np.isfinite(y).all() or np.max(y)<=1e-12: raise '
                                                 "ValueError('variogram has insufficient distinct lags or nonzero "
                                                 "variance')\n"
                                                 '    amp=float(np.max(y)); '
                                                 'lower=np.array([x.min()*.1,amp*1e-6,amp*1e-6]); '
                                                 'upper=np.array([x.max()*10,amp*20,amp*20])\n'
                                                 '    def model(p):\n'
                                                 '        a,s,nug=np.exp(p); return nug+s*(-np.expm1(-x/a))\n'
                                                 '    lo,hi=np.log(lower),np.log(upper); '
                                                 'initial=np.clip(np.log([cfg.range_m,cfg.sill_rad2,cfg.nugget_rad2]),lo+1e-6,hi-1e-6)\n'
                                                 '    # Fit log semivariances to balance short and long lag '
                                                 'scales; no zero logs.\n'
                                                 '    target=np.log(np.maximum(y,amp*1e-8)); '
                                                 'f=least_squares(lambda '
                                                 "p:np.log(model(p))-target,initial,bounds=(lo,hi),loss='soft_l1',f_scale=.2,max_nfev=1000)\n"
                                                 '    s=np.linalg.svd(f.jac,compute_uv=False); '
                                                 'cond=float(s[0]/s[-1]) if s[-1]>0 else np.inf\n'
                                                 '    a,sill,nug=np.exp(f.x)\n'
                                                 '    if not f.success or not np.isfinite(cond) or cond>1e4 or '
                                                 'a<x.min()*.25 or a>x.max()*2 or '
                                                 'np.any(np.isclose(f.x,lo,atol=1e-5,rtol=0)) or '
                                                 'np.any(np.isclose(f.x,hi,atol=1e-5,rtol=0)):\n'
                                                 "        raise ValueError('pooled exponential variogram is "
                                                 "poorly identifiable; use calibrated fixed covariance')\n"
                                                 '    return '
                                                 'VariogramFit(float(a),float(sill),float(nug),cond,x,y,count,len(ids),len(epochs))\n',
 'pystamps/estimation/linked_observation.py': '"""Conditional linked DS observation model; do not double count '
                                              'raw DIFF.\n'
                                              '\n'
                                              'An acquisition phase estimate has a datum ambiguity, eliminated by '
                                              'D. The\n'
                                              'specified independent latent acquisition noise is a calibrated '
                                              'model input,\n'
                                              'not a covariance inferred from the EMI eigenvalues. Raw reference '
                                              'IFG noise\n'
                                              "is modeled independently of the nonoverlapping target's footprint. "
                                              'Project\n'
                                              'IFG target geometry into the temporal incidence space; bound the '
                                              'discarded\n'
                                              'coefficient at the supplied physical absolute-height limit.\n'
                                              '"""\n'
                                              'import numpy as np\n'
                                              'from scipy.linalg import cholesky\n'
                                              '\n'
                                              '\n'
                                              'class LinkedObservationModel:\n'
                                              '    def '
                                              '__init__(self,pairs,n_epochs,epoch_sigma_rad,reference_ifg_covariance):\n'
                                              '        e=np.asarray(pairs); '
                                              'q=np.asarray(reference_ifg_covariance,dtype=float)\n'
                                              '        if e.ndim!=2 or e.shape[1]!=2 or not len(e) or '
                                              "e.dtype.kind not in 'iu' or np.any(e<0) or np.any(e>=n_epochs) or "
                                              'np.any(e[:,0]==e[:,1]):\n'
                                              "            raise ValueError('invalid linked temporal network')\n"
                                              '        sigma=np.asarray(epoch_sigma_rad,dtype=float)\n'
                                              '        if sigma.ndim==0: sigma=np.full(n_epochs,float(sigma))\n'
                                              '        if sigma.shape!=(n_epochs,) or not '
                                              'np.isfinite(sigma).all() or np.any(sigma<=0): raise '
                                              "ValueError('positive calibrated linked epoch sigma required')\n"
                                              '        if q.shape!=(len(e),len(e)) or not np.isfinite(q).all() or '
                                              'not np.allclose(q,q.T,rtol=1e-10,atol=1e-12): raise '
                                              "ValueError('invalid reference IFG covariance')\n"
                                              '        cholesky(q,lower=True)\n'
                                              '        '
                                              'D=(e[:,1,None]==np.arange(n_epochs)).astype(float)-(e[:,0,None]==np.arange(n_epochs)).astype(float)\n'
                                              '        U,s,_=np.linalg.svd(D,full_matrices=False)\n'
                                              '        self.basis=U[:,s>max(D.shape)*np.finfo(float).eps*s[0]]\n'
                                              '        A=D*sigma[None,:]; self.covariance=A@A.T+q\n'
                                              '\n'
                                              '    def project_geometry(self,coefficients,max_abs_height_m):\n'
                                              '        H=np.asarray(coefficients,dtype=float)\n'
                                              '        if H.ndim!=2 or H.shape[1]!=self.basis.shape[0] or not '
                                              'np.isfinite(H).all() or not np.isfinite(max_abs_height_m) or '
                                              "max_abs_height_m<=0: raise ValueError('invalid linked target "
                                              "geometry')\n"
                                              '        projected=(H@self.basis)@self.basis.T\n'
                                              '        return '
                                              'projected,np.max(np.abs(H-projected),axis=1)*max_abs_height_m\n',
 'pystamps/phase/geodetic_densify.py': '"""DS-assisted fixed-integer densification from redundant PS controls.\n'
                                       '\n'
                                       'The default final observation is measured GAMMA DIFF; linked phase '
                                       'proposes\n'
                                       'integers. The S07 linked-observation mode passes the linked phase itself '
                                       'as\n'
                                       '``raw`` and supplies a compatible covariance and target geometry. In '
                                       'either\n'
                                       'case the result is an exact integer lift of the chosen observation, not '
                                       'an\n'
                                       'independent combination of both. Shared wrong integer shifts are '
                                       'possible.\n'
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
                                       '    p=np.asarray(proposals,dtype=float); '
                                       'raw=np.asarray(raw_relative,dtype=float)\n'
                                       '    if p.ndim!=2 or p.shape[1:]!=raw.shape or min_anchors<2: raise '
                                       "ValueError('invalid integer proposals')\n"
                                       '    good=np.isfinite(p); count=good.sum(axis=0)\n'
                                       '    lo=np.min(np.where(good,p,np.inf),axis=0); '
                                       'hi=np.max(np.where(good,p,-np.inf),axis=0)\n'
                                       '    conflict=(count>=2)&(lo!=hi)\n'
                                       '    accepted=(count>=min_anchors)&~conflict&np.isfinite(raw)\n'
                                       '    out=np.full_like(raw,np.nan); '
                                       'out[accepted]=raw[accepted]+CYCLE*lo[accepted]\n'
                                       '    return out,accepted,conflict\n'
                                       '\n'
                                       '\n'
                                       'def '
                                       'fit_target(raw,linked,matched,reference_raw,target_height_coeff,reference_height_coeff,\n'
                                       '               '
                                       'anchor_relative,anchor_height_coeff,anchor_abs_heights,velocity_coeff,whitening,config,*,\n'
                                       '               '
                                       'reference_height_m,min_anchors=2,min_consensus_fraction=0.75,max_mismatch_rad=0.5,\n'
                                       '               max_fit_rms_rad=2.,work_bytes=64*1024**2):\n'
                                       '    raw=np.asarray(raw,dtype=float); '
                                       'linked=np.asarray(linked,dtype=float); '
                                       'match=np.asarray(matched,dtype=bool)\n'
                                       '    ref=np.asarray(reference_raw,dtype=float); '
                                       'h=np.asarray(target_height_coeff,dtype=float); '
                                       'hr=np.asarray(reference_height_coeff,dtype=float)\n'
                                       '    ar=np.asarray(anchor_relative,dtype=float); '
                                       'ah=np.asarray(anchor_height_coeff,dtype=float); '
                                       'ha=np.asarray(anchor_abs_heights,dtype=float); '
                                       'v=np.asarray(velocity_coeff,dtype=float)\n'
                                       '    t=len(raw)\n'
                                       '    if any(x.shape!=(t,) for x in (linked,match,ref,h,hr,v)) or '
                                       'ar.ndim!=2 or ar.shape[1]!=t or ah.shape!=ar.shape or '
                                       "ha.shape!=(len(ar),): raise ValueError('misaligned densification "
                                       "observations')\n"
                                       '    if min_anchors<2 or not 0<min_consensus_fraction<=1 or not '
                                       '0<max_mismatch_rad<np.pi or not np.isfinite(max_fit_rms_rad) or '
                                       "max_fit_rms_rad<=0: raise ValueError('invalid densification controls')\n"
                                       '    if not all(np.isfinite(x).all() for x in (h,hr,ah,ha,v)) or not '
                                       "np.isfinite(reference_height_m): raise ValueError('nonfinite geometry or "
                                       "anchor heights')\n"
                                       '    if np.any(np.abs(ha)>config.max_abs_node_height_m) or '
                                       'abs(reference_height_m)>config.max_abs_node_height_m: raise '
                                       "ValueError('anchor/reference height exceeds configured physical bound')\n"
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
                                       '        # Exact identity b_t*h_t - b_a*h_a = '
                                       'b_t*(h_t-h_a)+(b_t-b_a)*h_a.\n'
                                       '        offset=(h-ah[i])*ha[i]\n'
                                       '        phase=wrap(linked-ref-ar[i]-offset); phase[~good]=np.nan\n'
                                       '        # Target-reference covariance is a search metric for '
                                       'target-anchor\n'
                                       '        # proposals; it is the supplied observation covariance for final '
                                       'GLS.\n'
                                       '        '
                                       'f=fit_geodetic_arc(phase,h,h,v,whitening,config,work_bytes=work_bytes)\n'
                                       '        if f.status!=0: continue\n'
                                       '        pred=ar[i]+f.unwrapped+offset\n'
                                       '        k=np.rint((pred-raw_rel)/CYCLE)\n'
                                       '        err=pred-(raw_rel+CYCLE*k)\n'
                                       '        '
                                       'valid=good&np.isfinite(k)&(np.abs(err)<=max_mismatch_rad+1e-6)&(np.abs(k)<2**31)\n'
                                       '        if valid.sum()<config.min_observations: continue\n'
                                       '        k[~valid]=np.nan; proposals.append(k)\n'
                                       '    na=len(proposals)\n'
                                       '    if na<min_anchors: return failure(1,na)\n'
                                       '    '
                                       'relative,good,conflict=integer_consensus(proposals,raw_rel,min_anchors=min_anchors)\n'
                                       '    nc=int(good.sum()); nf=int(conflict.sum())\n'
                                       '    if nc<config.min_observations or '
                                       'nc/mask.sum()<min_consensus_fraction: return failure(2,na,nc,nf)\n'
                                       '    A=np.column_stack((h[good],v[good])); '
                                       'y=relative[good]-(h[good]-hr[good])*reference_height_m\n'
                                       '    L,_=whitening.factor(good); Aw=whiten(L,A); yw=whiten(L,y)\n'
                                       '    scale=np.linalg.norm(Aw,axis=0)\n'
                                       '    if np.any(scale<=np.finfo(float).tiny): return failure(3,na,nc,nf)\n'
                                       '    U,s,Vt=np.linalg.svd(Aw/scale,full_matrices=False)\n'
                                       '    if s[-1]<=0 or s[0]/s[-1]>config.max_condition: return '
                                       'failure(3,na,nc,nf)\n'
                                       '    P=(Vt.T/s)@U.T/scale[:,None]; par=P@yw; cov=P@P.T\n'
                                       '    rms=float(np.sqrt(np.mean((y-A@par)**2)))\n'
                                       '    if abs(par[0]+reference_height_m)>config.max_abs_node_height_m or '
                                       'rms>max_fit_rms_rad:\n'
                                       '        return failure(4,na,nc,nf)\n'
                                       '    '
                                       'corrected=relative-(h*(par[0]+reference_height_m)-hr*reference_height_m)\n'
                                       '    return DensificationFit(relative,corrected,par,cov,0,na,nc,nf,rms)\n',
 'pystamps/workflows/application.py': '"""MintPy-inspired unified project configuration and named workflow '
                                      'control.\n'
                                      '\n'
                                      'The audited StaMPS path delegates to the existing runner. The three '
                                      'research\n'
                                      'paths use the actual adaptive CLI commands, with explicit prerequisites '
                                      'and\n'
                                      'an atomic per-task receipt. No new numerical approximation is introduced.\n'
                                      '"""\n'
                                      'from __future__ import annotations\n'
                                      '\n'
                                      'import argparse\n'
                                      'from contextlib import contextmanager\n'
                                      'from copy import deepcopy\n'
                                      'from importlib.resources import files\n'
                                      'import hashlib\n'
                                      'import json\n'
                                      'import math\n'
                                      'import os\n'
                                      'from pathlib import Path\n'
                                      'import subprocess\n'
                                      'import sys\n'
                                      'import tempfile\n'
                                      'import time\n'
                                      'import uuid\n'
                                      '\n'
                                      'import yaml\n'
                                      '\n'
                                      'APP_REVISION = 1\n'
                                      "STAMPS = ('gamma.prepare','scatterers.coherence','scatterers.select',\n"
                                      "          'scatterers.weed','scatterers.merge','phase.unwrap',\n"
                                      "          'corrections.scla','corrections.scn','products.export')\n"
                                      "CONTROL = 'control.estimate'\n"
                                      "DS = 'ds.link'\n"
                                      "FUSE = 'hybrid.fuse'\n"
                                      "GEODETIC = 'arcs.estimate'\n"
                                      "NETWORK = 'network.adjust'\n"
                                      "APS = 'corrections.aps'\n"
                                      "SUPPORT = 'ds.support'\n"
                                      "DENSIFY = 'points.densify'\n"
                                      'from pystamps.workflows.geodetic_densify_cli import '
                                      'SUPPORT_OPTIONS,SUPPORT_REQUIRED,DENSIFY_OPTIONS,DENSIFY_REQUIRED\n'
                                      'from pystamps.workflows.geodetic_aps_cli import OPTIONS as APS_OPTIONS, '
                                      'REQUIRED as APS_REQUIRED\n'
                                      'from pystamps.workflows.geodetic_network_cli import OPTIONS as '
                                      'NETWORK_OPTIONS, REQUIRED as NETWORK_REQUIRED\n'
                                      'from pystamps.workflows.geodetic_cli import OPTIONS as GEODETIC_OPTIONS, '
                                      'REQUIRED as GEODETIC_REQUIRED\n'
                                      "PROFILES = {'stamps-sbas': STAMPS, 'adaptive-psi': (CONTROL,),\n"
                                      "            'ds-link': (DS,), 'hybrid-psds': (CONTROL, DS, FUSE), "
                                      "'geodetic-psi': (GEODETIC, NETWORK, APS),\n"
                                      "            'geodetic-psds': (GEODETIC, NETWORK, APS, SUPPORT, DENSIFY)}\n"
                                      'DEPS = {CONTROL: (), DS: (), FUSE: (CONTROL, DS), GEODETIC: (), NETWORK: '
                                      '(GEODETIC,), APS: (NETWORK,), SUPPORT: (), DENSIFY: (NETWORK, APS, '
                                      'SUPPORT)}\n'
                                      "SECTIONS = {CONTROL:'control', DS:'ds', FUSE:'hybrid', "
                                      "GEODETIC:'geodetic', NETWORK:'network_adjustment', APS:'geodetic_aps', "
                                      "SUPPORT:'ds_support', DENSIFY:'geodetic_densification'}\n"
                                      "COMMANDS = {CONTROL:'control-estimate', DS:'ds-link', FUSE:'hybrid-fuse', "
                                      "GEODETIC:'geodetic-arcs', NETWORK:'geodetic-network', APS:'geodetic-aps', "
                                      "SUPPORT:'geodetic-support', DENSIFY:'geodetic-densify'}\n"
                                      "METHODS = {CONTROL:('ols','huber'), DS:('evd_ks','emi_ks'), "
                                      "FUSE:('multi_anchor',), GEODETIC:('periodogram_gls',), "
                                      "NETWORK:('integer_consensus_gls',), APS:('local_differential_kriging',), "
                                      "SUPPORT:('footprint_emi_ks','footprint_evd_ks'), "
                                      "DENSIFY:('integer_consensus_gls',)}\n"
                                      '# CLI option names map one-to-one to actual argparse options. The method '
                                      'is\n'
                                      '# handled separately; there are no inert algorithm switches.\n'
                                      'TASK_OPTIONS = {\n'
                                      '    GEODETIC: GEODETIC_OPTIONS,\n'
                                      '    NETWORK: NETWORK_OPTIONS,\n'
                                      '    APS: APS_OPTIONS,\n'
                                      '    SUPPORT: SUPPORT_OPTIONS,\n'
                                      '    DENSIFY: DENSIFY_OPTIONS,\n'
                                      '    CONTROL: '
                                      "('cell_m','reference_point_id','reference_epoch','min_coherence',\n"
                                      '              '
                                      "'neighbors','per_cell','max_arc_m','prior_weight','huber_delta','scratch_dir'),\n"
                                      '    DS: '
                                      "('phase_aligned','max_ks','radius','min_samples','reference_epoch','tile_size','backend','emi_regularization'),\n"
                                      '    FUSE: '
                                      "('same_geometry','xy_crs','phase_sign','max_anchor_distance_m','max_control_mismatch_rad',\n"
                                      '           '
                                      "'max_anchor_spread_rad','min_dominant_fraction','min_model_score','min_shp','min_score_gap',\n"
                                      "           'neighbors','min_anchors','wavelength_m','phase_to_los_sign'),\n"
                                      '}\n'
                                      'REQUIRED = {\n'
                                      '    GEODETIC: GEODETIC_REQUIRED,\n'
                                      '    NETWORK: NETWORK_REQUIRED,\n'
                                      '    APS: APS_REQUIRED,\n'
                                      '    SUPPORT: SUPPORT_REQUIRED,\n'
                                      '    DENSIFY: DENSIFY_REQUIRED,\n'
                                      '    CONTROL: '
                                      "('cell_m','reference_point_id','reference_epoch','min_coherence'),\n"
                                      "    DS: ('phase_aligned','max_ks','reference_epoch'),\n"
                                      '    FUSE: '
                                      "('same_geometry','xy_crs','phase_sign','max_anchor_distance_m','max_control_mismatch_rad',\n"
                                      '           '
                                      "'max_anchor_spread_rad','min_dominant_fraction','min_model_score'),\n"
                                      '}\n'
                                      'BASE_SECTIONS = '
                                      "{'paths','runtime','ifg_selection','tolerance','tools','gacos',\n"
                                      "                 'post_unwrap_deramp','postprocess','reference','compat',\n"
                                      '                 '
                                      "'gamma_prepare','stamps_parameters','runtime_tuning','application',\n"
                                      '                 '
                                      "'adaptive_resources','control','ds','hybrid','geodetic','network_adjustment','geodetic_aps','ds_support','geodetic_densification'}\n"
                                      '\n'
                                      '\n'
                                      'class UniqueKeyLoader(yaml.SafeLoader):\n'
                                      '    pass\n'
                                      '\n'
                                      '\n'
                                      'def _unique_mapping(loader,node,deep=False):\n'
                                      '    loader.flatten_mapping(node)\n'
                                      '    result={}\n'
                                      '    for key_node,value_node in node.value:\n'
                                      '        key=loader.construct_object(key_node,deep=deep)\n'
                                      "        if key in result: raise ValueError(f'duplicate YAML option: "
                                      "{key}')\n"
                                      '        result[key]=loader.construct_object(value_node,deep=deep)\n'
                                      '    return result\n'
                                      '\n'
                                      '\n'
                                      'UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_unique_mapping)\n'
                                      '\n'
                                      '\n'
                                      'def _mapping(x, section):\n'
                                      '    if not isinstance(x,dict):\n'
                                      "        raise ValueError(f'{section} must be a mapping')\n"
                                      '    if any(not isinstance(k,str) for k in x):\n'
                                      "        raise ValueError(f'{section} requires string keys')\n"
                                      '    return x\n'
                                      '\n'
                                      '\n'
                                      'def _merge(default, override):\n'
                                      '    result=deepcopy(default)\n'
                                      '    for key,value in override.items():\n'
                                      '        if key in result and isinstance(result[key],dict) and '
                                      'isinstance(value,dict):\n'
                                      '            result[key]=_merge(result[key],value)\n'
                                      '        else:\n'
                                      '            result[key]=deepcopy(value)\n'
                                      '    return result\n'
                                      '\n'
                                      '\n'
                                      'def load_project_config(path):\n'
                                      '    path=Path(path).expanduser().resolve()\n'
                                      '    '
                                      "defaults=yaml.safe_load(files('pystamps').joinpath('data','production.yaml').read_text(encoding='utf-8'))\n"
                                      '    '
                                      "supplied=_mapping(yaml.load(path.read_text(encoding='utf-8'),Loader=UniqueKeyLoader) "
                                      "or {},'project config')\n"
                                      '    unknown=set(supplied)-BASE_SECTIONS\n'
                                      "    if unknown: raise ValueError(f'unknown configuration sections: "
                                      "{sorted(unknown)}')\n"
                                      '    raw=_merge(defaults,supplied)\n'
                                      '    for section in raw:\n'
                                      '        _mapping(raw[section],section)\n'
                                      "    app=raw['application']\n"
                                      "    if set(app)-{'workflow'}: raise ValueError('unknown application "
                                      "option; step range is selected on the command line')\n"
                                      "    profile=app.get('workflow','stamps-sbas')\n"
                                      "    if profile not in PROFILES: raise ValueError(f'unknown workflow: "
                                      "{profile}')\n"
                                      "    if set(raw['adaptive_resources'])-{'cpu_threads','work_mib'}:\n"
                                      "        raise ValueError('unknown adaptive_resources option')\n"
                                      "    for key in ('cpu_threads','work_mib'):\n"
                                      "        value=raw['adaptive_resources'].get(key)\n"
                                      '        if value is not None and (type(value) is not int or value<1):\n'
                                      "            raise ValueError(f'adaptive_resources.{key} must be a positive "
                                      "integer or null')\n"
                                      '    for task,section in SECTIONS.items():\n'
                                      '        opts=raw[section]\n'
                                      "        if task in (NETWORK,APS,DENSIFY) and opts.get('input') is not "
                                      'None:\n'
                                      "            raise ValueError(f'{section} uses its upstream output; do not "
                                      "specify input')\n"
                                      "        if set(opts)-set(TASK_OPTIONS[task])-{'method','input','output'}:\n"
                                      "            raise ValueError(f'unknown {section} options: "
                                      '{sorted(set(opts)-set(TASK_OPTIONS[task])-{"method","input","output"})}\')\n'
                                      "        if opts.get('method') not in METHODS[task]:\n"
                                      "            raise ValueError(f'{section}.method must be one of "
                                      "{METHODS[task]}')\n"
                                      '    from pystamps.config import parse_run_config\n'
                                      '    parse_run_config(raw)\n'
                                      '    if '
                                      "set(raw['paths'])-{'work_dir','data_dir','rslc_dir','diff_dir','mli_dir','dem_dir','rslc_tab','itab'}:\n"
                                      "        raise ValueError('unknown paths option')\n"
                                      '    return raw\n'
                                      '\n'
                                      '\n'
                                      'def select_steps(profile, start=None, end=None, dostep=None, *, '
                                      'export=True):\n'
                                      '    tasks=PROFILES[profile]\n'
                                      "    if profile=='stamps-sbas' and not export:\n"
                                      '        tasks=tasks[:-1]\n'
                                      '    if dostep is not None:\n'
                                      '        if start is not None or end is not None:\n'
                                      "            raise ValueError('--dostep cannot be combined with "
                                      "--start/--end')\n"
                                      '        start=end=dostep\n'
                                      '    try:\n'
                                      '        a=tasks.index(start) if start is not None else 0\n'
                                      '        b=tasks.index(end) if end is not None else len(tasks)-1\n'
                                      '    except ValueError as exc:\n'
                                      "        raise ValueError(f'unknown or disabled step; choose from {tasks}') "
                                      'from exc\n'
                                      "    if a>b: raise ValueError('--start is after --end')\n"
                                      '    return tasks[a:b+1]\n'
                                      '\n'
                                      '\n'
                                      'def _absolute(value, base):\n'
                                      '    if not isinstance(value,str) or not value.strip():\n'
                                      "        raise ValueError('nonempty path string required')\n"
                                      '    p=Path(os.path.expandvars(value)).expanduser()\n'
                                      '    return (base/p).resolve() if not p.is_absolute() else p.resolve()\n'
                                      '\n'
                                      '\n'
                                      'def project_locations(raw, config_path):\n'
                                      '    base=Path(config_path).resolve().parent\n'
                                      "    paths=raw['paths']\n"
                                      "    work=_absolute(paths['work_dir'],base) if paths.get('work_dir') else "
                                      'base\n'
                                      '    # Keep legacy GAMMA path conventions: data_dir is relative to '
                                      'work_dir.\n'
                                      "    data=_absolute(paths['data_dir'],work) if paths.get('data_dir') else "
                                      'work.parent\n'
                                      '    return base,work,data\n'
                                      '\n'
                                      '\n'
                                      'def task_output(raw, task, work):\n'
                                      "    path=_absolute(raw[SECTIONS[task]]['output'],work)\n"
                                      "    if path.suffix.lower() not in {'.h5','.hdf5'}:\n"
                                      "        raise ValueError('research output must have .h5 or .hdf5 suffix')\n"
                                      '    return path\n'
                                      '\n'
                                      '\n'
                                      'def _required_options(task,opts):\n'
                                      "    extra=('linked_epoch_sigma_rad',) if task==DENSIFY and "
                                      "opts.get('ds_observation')=='linked' else ()\n"
                                      '    return (*REQUIRED[task],*extra)\n'
                                      '\n'
                                      '\n'
                                      'def task_args(raw,task,base,work,data):\n'
                                      '    section=SECTIONS[task]; opts=raw[section]\n'
                                      "    mandatory=('output',*_required_options(task,opts)) if task in "
                                      '(NETWORK,APS,DENSIFY) else '
                                      "('input','output',*_required_options(task,opts))\n"
                                      '    missing=[k for k in mandatory if opts.get(k) is None]\n'
                                      "    if missing: raise ValueError(f'{section}: configure {missing} before "
                                      "running')\n"
                                      '    input_path=task_output(raw,DEPS[task][0],work) if task in '
                                      "(NETWORK,APS,DENSIFY) else _absolute(opts['input'],base)\n"
                                      '    output=task_output(raw,task,work)\n'
                                      "    if output==input_path: raise ValueError('task input and output must be "
                                      "distinct')\n"
                                      '    if task==DENSIFY:\n'
                                      '        '
                                      "args=[COMMANDS[task],'--gamma-root',str(data),'--network',str(input_path),'--output',str(output)]\n"
                                      '    elif task in (NETWORK,APS):\n'
                                      "        args=[COMMANDS[task],'--arcs' if task==NETWORK else "
                                      "'--network',str(input_path),'--output',str(output)]\n"
                                      '    else:\n'
                                      '        '
                                      "args=[COMMANDS[task],'--gamma-root',str(data),'--input',str(input_path),'--output',str(output)]\n"
                                      '    inputs=[input_path]\n'
                                      '    if task==CONTROL:\n'
                                      "        args.extend(('--parameter-method',opts['method']))\n"
                                      '    if task==DS:\n'
                                      "        args.extend(('--estimator', 'emi' if opts['method']=='emi_ks' else "
                                      "'evd'))\n"
                                      '    if task==SUPPORT:\n'
                                      "        args.extend(('--estimator','emi' if "
                                      "opts['method']=='footprint_emi_ks' else 'evd'))\n"
                                      '    if task==DENSIFY:\n'
                                      "        for dep,flag in ((APS,'--aps'),(SUPPORT,'--support')):\n"
                                      '            p=task_output(raw,dep,work)\n'
                                      "            if p==output: raise ValueError('densification output must "
                                      "differ from dependency products')\n"
                                      '            args.extend((flag,str(p))); inputs.append(p)\n'
                                      '    if task==FUSE:\n'
                                      "        for dep,flag in ((CONTROL,'--control'),(DS,'--linked')):\n"
                                      '            p=task_output(raw,dep,work)\n'
                                      "            if p==output: raise ValueError('hybrid output must differ from "
                                      "dependency products')\n"
                                      '            args.extend((flag,str(p))); inputs.append(p)\n'
                                      '    for k in TASK_OPTIONS[task]:\n'
                                      '        v=opts.get(k)\n'
                                      '        if v is None: continue\n'
                                      "        flag='--'+k.replace('_','-')\n"
                                      '        if k in '
                                      "('phase_aligned','same_geometry','phase_geometry_confirmed'):\n"
                                      "            if v is not True: raise ValueError(f'{section}.{k} must "
                                      "explicitly be true before running')\n"
                                      '            args.append(flag)\n'
                                      '        else:\n'
                                      "            if type(v) not in {str,int,float}: raise ValueError(f'invalid "
                                      "{section}.{k}')\n"
                                      "            if k=='scratch_dir': v=_absolute(v,base)\n"
                                      '            if isinstance(v,float) and not math.isfinite(v): raise '
                                      "ValueError(f'{section}.{k} must be finite or null')\n"
                                      '            args.extend((flag,str(v)))\n'
                                      "    res=raw['adaptive_resources']\n"
                                      "    for k in ('cpu_threads','work_mib'):\n"
                                      '        if res.get(k) is not None:\n'
                                      "            args.extend(('--'+k.replace('_','-'),str(res[k])))\n"
                                      '    return args,inputs,output\n'
                                      '\n'
                                      '\n'
                                      'def _stat(path):\n'
                                      '    p=Path(path).resolve(); s=p.stat()\n'
                                      "    if not p.is_file(): raise ValueError(f'expected input file: {p}')\n"
                                      '    return '
                                      "{'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino}\n"
                                      '\n'
                                      '\n'
                                      'def _sha(obj):\n'
                                      '    return '
                                      'hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()\n'
                                      '\n'
                                      '\n'
                                      'def _software_signature():\n'
                                      '    root=Path(__file__).resolve().parents[1]\n'
                                      '    h=hashlib.sha256()\n'
                                      "    for path in sorted(root.rglob('*.py')):\n"
                                      "        if '__pycache__' in path.parts: continue\n"
                                      '        h.update(str(path.relative_to(root)).encode()); '
                                      'h.update(path.read_bytes())\n'
                                      "    for path in sorted((root/'kernels').glob('*.so')):\n"
                                      '        h.update(json.dumps(_stat(path),sort_keys=True).encode())\n'
                                      '    return h.hexdigest()\n'
                                      '\n'
                                      '\n'
                                      'def _project_signature(project):\n'
                                      '    # Metadata fingerprint, not a byte-for-byte hash of multi-TB SAR '
                                      'files.\n'
                                      '    src=project.source\n'
                                      '    p=[src.rslc_tab,src.itab]\n'
                                      '    for a in src.acquisitions:\n'
                                      '        p.extend((a.rslc,a.par,a.mli,a.mli_par))\n'
                                      '    for i in src.interferograms:\n'
                                      '        p.extend((i.diff,i.base,i.diff_par,i.off,i.coherence))\n'
                                      '    paths=sorted({str(Path(x).resolve()) for x in p if x is not None})\n'
                                      '    return _sha([_stat(x) for x in paths])\n'
                                      '\n'
                                      '\n'
                                      'def receipt_matches(record,signature,output):\n'
                                      "    if not record or record.get('status')!='completed' or "
                                      "record.get('signature')!=signature:\n"
                                      '        return False\n'
                                      "    try: return record.get('output')==_stat(output)\n"
                                      '    except (OSError,ValueError): return False\n'
                                      '\n'
                                      '\n'
                                      'def _write_json(path,payload):\n'
                                      '    path=Path(path)\n'
                                      "    fd,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)\n"
                                      '    try:\n'
                                      "        with os.fdopen(fd,'w',encoding='utf-8') as f:\n"
                                      '            json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False); '
                                      "f.write('\\n')\n"
                                      '            f.flush(); os.fsync(f.fileno())\n'
                                      '        os.replace(name,path)\n'
                                      '    finally: Path(name).unlink(missing_ok=True)\n'
                                      '\n'
                                      '\n'
                                      '@contextmanager\n'
                                      'def _lock(state_dir):\n'
                                      '    state_dir.mkdir(parents=True,exist_ok=True)\n'
                                      "    path=state_dir/'lock'\n"
                                      '    try: fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n'
                                      '    except FileExistsError as exc:\n'
                                      "        raise RuntimeError(f'project application locked: {path}; inspect "
                                      "running process before removing stale lock') from exc\n"
                                      '    try:\n'
                                      "        with os.fdopen(fd,'w') as f: f.write(str(os.getpid())+'\\n')\n"
                                      '        yield\n'
                                      '    finally: path.unlink(missing_ok=True)\n'
                                      '\n'
                                      '\n'
                                      'def _read_state(state_dir):\n'
                                      "    p=state_dir/'state.json'\n"
                                      "    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else "
                                      '{}\n'
                                      '\n'
                                      '\n'
                                      'def _run(command,cwd,env=None):\n'
                                      "    print('[RUN]', ' '.join(map(str,command)),flush=True)\n"
                                      '    subprocess.run(command,cwd=cwd,env=env,check=True)\n'
                                      '\n'
                                      '\n'
                                      'def _validate_research_argv(argv):\n'
                                      '    # Use the same CLI schema as the actual commands, including required '
                                      'flags.\n'
                                      '    from pystamps.workflows.adaptive_cli import '
                                      'register_adaptive_commands\n'
                                      '    from pystamps.workflows.final_cli import register_final_commands\n'
                                      "    p=argparse.ArgumentParser(prog='pystamps process')\n"
                                      "    sub=p.add_subparsers(dest='command',required=True)\n"
                                      '    register_adaptive_commands(sub); register_final_commands(sub)\n'
                                      '    p.parse_args(argv)\n'
                                      '\n'
                                      '\n'
                                      'def _research(raw, tasks, base, work, data, config_path, *, rerun):\n'
                                      '    from pystamps.io.gamma import import_gamma_project\n'
                                      '    from pystamps.project_paths import resolve_project_paths, '
                                      'export_project_paths\n'
                                      '    work.mkdir(parents=True,exist_ok=True)\n'
                                      "    state_dir=work/'.pystamps-app'\n"
                                      '    with _lock(state_dir):\n'
                                      '        state=_read_state(state_dir)\n'
                                      '        # Resolve component overrides using the same project discovery as '
                                      'production.\n'
                                      '        '
                                      'paths=resolve_project_paths(config_path=config_path,cli_work_dir=work,cli_data_dir=data,cwd=base,strict_gamma=True)\n'
                                      '        export_project_paths(paths)\n'
                                      '        source_sig=_project_signature(import_gamma_project(data))\n'
                                      '        software_sig=_software_signature()\n'
                                      '        env=os.environ.copy()\n'
                                      '        selected=set(tasks)\n'
                                      '        required=set(tasks)\n'
                                      '        pending=list(required)\n'
                                      '        while pending:\n'
                                      '            for dep in DEPS[pending.pop()]:\n'
                                      '                if dep not in required: required.add(dep); '
                                      'pending.append(dep)\n'
                                      '        specs={t:task_args(raw,t,base,work,data) for t in '
                                      '(CONTROL,DS,FUSE,GEODETIC,NETWORK,APS,SUPPORT,DENSIFY) if t in required}\n'
                                      '        outputs=[s[2] for s in specs.values()]\n'
                                      "        if len(set(outputs))!=len(outputs): raise ValueError('research "
                                      "output paths must be unique')\n"
                                      '        primary_inputs={s[1][0] for t,s in specs.items() if t not in '
                                      '(NETWORK,APS,DENSIFY)}\n'
                                      "        if set(outputs)&primary_inputs: raise ValueError('research outputs "
                                      "must not overwrite NPZ inputs')\n"
                                      '        for t,(argv,inputs,output) in specs.items():\n'
                                      '            _validate_research_argv(argv)\n'
                                      '            if t not in (NETWORK,APS,DENSIFY) and not inputs[0].is_file(): '
                                      'raise FileNotFoundError(inputs[0])\n'
                                      '        def signature(task):\n'
                                      '            argv,inputs,_=specs[task]\n'
                                      '            return '
                                      "_sha({'revision':APP_REVISION,'argv':argv,'source':source_sig,'software':software_sig,'inputs':[_stat(p) "
                                      'for p in inputs]})\n'
                                      '        def require_current(dep):\n'
                                      '            for ancestor in DEPS[dep]: require_current(ancestor)\n'
                                      '            if not '
                                      'receipt_matches(state.get(dep),signature(dep),specs[dep][2]):\n'
                                      "                raise RuntimeError(f'workflow requires current {dep}; run "
                                      "that step first (or rerun the range)')\n"
                                      '        for task in tasks:\n'
                                      '            for dep in DEPS[task]: require_current(dep)\n'
                                      '            argv,inputs,output=specs[task]\n'
                                      '            sig=signature(task)\n'
                                      '            if not rerun and receipt_matches(state.get(task),sig,output):\n'
                                      "                print(f'[SKIP_CURRENT] {task}',flush=True); continue\n"
                                      '            if output.exists():\n'
                                      '                if not rerun:\n'
                                      "                    raise RuntimeError(f'stale or unmanaged {output}; use "
                                      "--rerun to archive and regenerate, or a new output path')\n"
                                      '                '
                                      "archive=output.with_name(output.name+'.bak.'+uuid.uuid4().hex[:12])\n"
                                      "                output.rename(archive); print(f'[ARCHIVE] "
                                      "{archive}',flush=True)\n"
                                      '            output.parent.mkdir(parents=True,exist_ok=True)\n'
                                      '            started=time.monotonic()\n'
                                      '            '
                                      "state[task]={'status':'running','signature':sig,'output_path':str(output)}\n"
                                      "            _write_json(state_dir/'state.json',state)\n"
                                      '            try:\n'
                                      "                _run([sys.executable,'-m','pystamps.cli',*argv],base,env)\n"
                                      '                '
                                      "state[task]={'status':'completed','signature':sig,'output':_stat(output),'seconds':time.monotonic()-started}\n"
                                      '            except BaseException:\n'
                                      "                state[task]['status']='failed'; raise\n"
                                      '            finally:\n'
                                      "                _write_json(state_dir/'state.json',state)\n"
                                      '    return 0\n'
                                      '\n'
                                      '\n'
                                      'def _stamps(raw,tasks,base,work,data):\n'
                                      '    # One contiguous legacy run retains its native dispatch and '
                                      'provenance.\n'
                                      '    from pystamps.config import load_config\n'
                                      "    if raw['runtime'].get('backend')=='native':\n"
                                      "        raise ValueError('managed stamps-sbas requires Python "
                                      'orchestration (runtime.backend=auto/threads/processes/gpu); native kernels '
                                      "remain selectable')\n"
                                      "    legacy=[STAMPS.index(t)+1 for t in tasks if t!='products.export']\n"
                                      '    run_raw=deepcopy(raw)\n'
                                      "    export='products.export' in tasks\n"
                                      "    run_raw['postprocess']['enabled']=False  # independent named export "
                                      'below\n'
                                      "    with tempfile.TemporaryDirectory(prefix='pystamps-config-') as tmp:\n"
                                      "        effective=Path(tmp)/'effective.yaml'\n"
                                      '        '
                                      "effective.write_text(yaml.safe_dump(run_raw,sort_keys=False),encoding='utf-8')\n"
                                      '        run_config=load_config(effective)  # validate all native '
                                      'production settings before run\n'
                                      '        if legacy:\n'
                                      '            '
                                      "_run([sys.executable,'-m','pystamps.cli','--config',str(effective),'run',\n"
                                      '                  '
                                      "'--dataset',str(work),'--data-dir',str(data),'--start-step',str(legacy[0]),'--end-step',str(legacy[-1])],base)\n"
                                      '        if export:\n'
                                      '            from pystamps.pipeline.postprocess_runner import '
                                      'run_engineering_postprocess\n'
                                      "            for name in ('ps2.mat','phuw2.mat','scla2.mat','scn2.mat'):\n"
                                      '                if not (work/name).is_file(): raise '
                                      'FileNotFoundError(work/name)\n'
                                      '            from pystamps.workflow_settings import '
                                      'check_pending_parameters,apply_stamps_parameters,check_prepared\n'
                                      '            check_pending_parameters(work,9,9)\n'
                                      '            check_prepared(work,run_config.gamma_prepare)\n'
                                      '            '
                                      'apply_stamps_parameters(work,run_config.stamps_parameters,9,dry_run=True,\n'
                                      '                '
                                      'gacos_enabled=run_config.gacos.enabled,deramp_enabled=run_config.post_unwrap_deramp.enabled)\n'
                                      '            run_engineering_postprocess(work,run_config.postprocess)\n'
                                      '    return 0\n'
                                      '\n'
                                      '\n'
                                      'def register_application_commands(subparsers):\n'
                                      "    p=subparsers.add_parser('process',help='Run a configured named "
                                      "workflow (MintPy-style step selection)')\n"
                                      "    p.add_argument('template',nargs='?',default='pystamps.yaml')\n"
                                      "    p.add_argument('--start'); p.add_argument('--end'); "
                                      "p.add_argument('--dostep')\n"
                                      '    mode=p.add_mutually_exclusive_group()\n'
                                      "    mode.add_argument('--plan',action='store_true',help='Print resolved "
                                      "task plan; do not touch project data')\n"
                                      "    mode.add_argument('--status',action='store_true',help='Print last "
                                      "research receipts or legacy production status')\n"
                                      "    mode.add_argument('--show-config',action='store_true',help='Print "
                                      "merged effective YAML configuration')\n"
                                      "    p.add_argument('--rerun',action='store_true',help='Research only: "
                                      "archive selected existing products, then recompute')\n"
                                      '\n'
                                      '\n'
                                      'def run_application_command(args):\n'
                                      '    config_path=Path(args.template).expanduser().resolve()\n'
                                      '    raw=load_project_config(config_path)\n'
                                      "    profile=raw['application']['workflow']\n"
                                      '    '
                                      "tasks=select_steps(profile,args.start,args.end,args.dostep,export=raw['postprocess']['enabled'])\n"
                                      '    base,work,data=project_locations(raw,config_path)\n'
                                      '    if args.show_config:\n'
                                      "        print(yaml.safe_dump(raw,sort_keys=False),end=''); return 0\n"
                                      '    if args.plan:\n'
                                      '        # Plan remains useful even before users supply experimental input '
                                      'NPZs.\n'
                                      '        '
                                      "out={'workflow':profile,'work_dir':str(work),'data_dir':str(data),'tasks':[]}\n"
                                      '        for task in tasks:\n'
                                      "            if profile=='stamps-sbas':\n"
                                      '                '
                                      "methods={'gamma.prepare':raw['gamma_prepare']['candidate_source'], "
                                      "'scatterers.coherence':raw['runtime']['stage2_kernel_backend'], "
                                      "'scatterers.select':raw['stamps_parameters'].get('select_method') or "
                                      "'existing/default', "
                                      "'phase.unwrap':raw['stamps_parameters'].get('unwrap_method') or "
                                      "'existing/default', 'corrections.scla':'StaMPS L2', "
                                      "'corrections.scn':{'y':'kriging','n':'stamps_filter'}.get(raw['stamps_parameters'].get('scn_kriging_flag'),'existing/default')}\n"
                                      "                out['tasks'].append({'task':task,'legacy_step':None if "
                                      "task=='products.export' else "
                                      "STAMPS.index(task)+1,'method':methods.get(task,'existing production "
                                      "algorithm')})\n"
                                      '            else:\n'
                                      '                opts=raw[SECTIONS[task]]\n'
                                      '                '
                                      "out['tasks'].append({'task':task,'method':opts['method'],'depends_on':DEPS[task],\n"
                                      "                  'output':str(task_output(raw,task,work)),'missing':[k "
                                      'for k in (_required_options(task,opts) if task in (NETWORK,APS,DENSIFY) '
                                      "else ('input',*_required_options(task,opts))) if opts.get(k) is None or (k "
                                      "in ('phase_aligned','same_geometry','phase_geometry_confirmed') and "
                                      'opts.get(k) is not True)]})\n'
                                      '        print(json.dumps(out,indent=2)); return 0\n'
                                      '    if args.status:\n'
                                      "        if profile=='stamps-sbas':\n"
                                      '            '
                                      "_run([sys.executable,'-m','pystamps.cli','--config',str(config_path),'status','--dataset',str(work)],base)\n"
                                      '        else:\n'
                                      '            '
                                      "print(json.dumps({'workflow':profile,'last_receipts':_read_state(work/'.pystamps-app')},indent=2))\n"
                                      '        return 0\n'
                                      "    if profile=='stamps-sbas':\n"
                                      "        if args.rerun: raise ValueError('legacy production reuses "
                                      "provenance; select affected start step or use a new work_dir')\n"
                                      '        return _stamps(raw,tasks,base,work,data)\n'
                                      '    return '
                                      '_research(raw,tasks,base,work,data,config_path,rerun=args.rerun)\n',
 'pystamps/workflows/geodetic_aps.py': '"""S03: local APS prediction and deformation-model refit on S02 control '
                                       'points."""\n'
                                       'from dataclasses import asdict,replace\n'
                                       'import os\n'
                                       'from pathlib import Path\n'
                                       'import tempfile\n'
                                       'import shutil\n'
                                       'import h5py\n'
                                       'import numpy as np\n'
                                       'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, '
                                       'deformation_design, temporal_atmosphere_residual, predict_epoch\n'
                                       'from pystamps.runtime.resources import ResourceBudget\n'
                                       'from pystamps.estimation.aps_temporal_cache import APSResidualProjector\n'
                                       '\n'
                                       '\n'
                                       'def '
                                       'correct_geodetic_aps(network_path,output,*,config,budget=None,scratch_dir=None):\n'
                                       '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                       '    src=Path(network_path).resolve(); out=Path(output).resolve()\n'
                                       '    if out.exists(): raise FileExistsError(out)\n'
                                       '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                       "    with h5py.File(src,'r') as f:\n"
                                       "        if f.attrs.get('schema')!='pystamps.geodetic_network.v1': raise "
                                       "ValueError('S02 network schema required')\n"
                                       "        n,t=f['acquisition_phase_rad'].shape\n"
                                       "        ref_epoch=int(f.attrs['reference_epoch']); "
                                       "dates=f['dates'][:].astype('datetime64[D]')\n"
                                       "        ids=f['point_ids'][:]; xy=f['xy_m'][:]; "
                                       "flag=f['node_model_flag'][:]\n"
                                       "        ref=np.flatnonzero(ids==f.attrs['reference_point_id'])\n"
                                       '        if len(ref)!=1 or not 0<=ref_epoch<t or dates.shape!=(t,) or '
                                       'np.isnat(dates).any() or len(np.unique(dates))!=t or xy.shape!=(n,2) or '
                                       'not np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=n or '
                                       'flag.shape!=(n,):\n'
                                       "            raise ValueError('invalid network identity, date or "
                                       "coordinate axis')\n"
                                       "        ref=int(ref[0]); wavelength=float(f.attrs['wavelength_m']); "
                                       "sign=int(f.attrs['los_phase_sign'])\n"
                                       '        if not np.isfinite(wavelength) or wavelength<=0 or sign not in '
                                       "(-1,1): raise ValueError('invalid LOS conversion')\n"
                                       '        factor=sign*wavelength*1000/(4*np.pi)\n'
                                       "        eligible=(flag==0) if config.anchor_policy=='unflagged' else "
                                       'np.isin(flag,[0,1]); eligible[ref]=False\n'
                                       "        if eligible.sum()<config.min_neighbors: raise ValueError('too few "
                                       "eligible APS anchors')\n"
                                       '        '
                                       'A,names=deformation_design(dates,ref_epoch,config.deformation_model)\n'
                                       '        # Histories are disk-backed. Bound metadata and spatial solve '
                                       'workspace.\n'
                                       '        free=budget.work_bytes-512*n-512*t*t-512*(2*config.neighbors)**2\n'
                                       "        if free<max(1024**2,128*t): raise MemoryError('APS "
                                       "metadata/workspace exceeds budget')\n"
                                       '        cache_bytes=min(32*1024**2,free//4)\n'
                                       '        '
                                       'projector=APSResidualProjector(dates,ref_epoch,A,config,cache_bytes=cache_bytes)\n'
                                       '        block=max(1,min(512,(free-cache_bytes)//(128*t)))\n'
                                       '        with '
                                       "tempfile.TemporaryDirectory(prefix='pystamps-aps-',dir=scratch_dir) as "
                                       'td:\n'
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
                                       '                    residual[:,i]=projector.apply(y[i-a]) if eligible[i] '
                                       'else np.nan\n'
                                       '            if np.any(np.isfinite(phase[:,ref]) & '
                                       "(np.abs(phase[:,ref])>1e-6)): raise ValueError('spatial reference phase "
                                       "must be zero')\n"
                                       '            if np.any(np.isfinite(phase[ref_epoch]) & '
                                       "(np.abs(phase[ref_epoch])>1e-6)): raise ValueError('temporal reference "
                                       "phase must be zero')\n"
                                       '            phase.flush(); residual.flush()\n'
                                       '            '
                                       'requested_covariance=(config.range_m,config.sill_rad2,config.nugget_rad2)\n'
                                       '            calibration=None\n'
                                       "            if config.covariance_method=='pooled_robust':\n"
                                       '                from pystamps.corrections.atmosphere.geodetic_variogram import '
                                       'fit_pooled_variogram\n'
                                       '                '
                                       'calibration=fit_pooled_variogram(xy,residual,eligible,ref_epoch,config,work_bytes=free-cache_bytes)\n'
                                       '                '
                                       'config=replace(config,range_m=calibration.range_m,sill_rad2=calibration.sill_rad2,nugget_rad2=calibration.nugget_rad2)\n'
                                       "                print(f'[APS_VARIOGRAM] range={config.range_m:.3f} m; "
                                       'sill={config.sill_rad2:.6g}; '
                                       "nugget={config.nugget_rad2:.6g}',flush=True)\n"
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
                                       "                        los_interpretation='residual-height and modeled "
                                       'APS removed; residual orbit and model errors remain; positive toward '
                                       "radar',\n"
                                       "                        parameter_fit='OLS descriptive fit on corrected "
                                       "observed acquisition phases; no formal covariance',\n"
                                       "                        model_parameter_units='velocity: mm/year; "
                                       "acceleration: mm/year^2; harmonic coefficients: mm')\n"
                                       '                    for k,v in asdict(config).items(): o.attrs[k]=v\n'
                                       '                    '
                                       "o.attrs['requested_covariance_range_sill_nugget']=requested_covariance\n"
                                       '                    if calibration is not None:\n'
                                       "                        o.attrs['variogram_fit_interpretation']='pooled "
                                       'robust residual semivariogram; conditional empirical spatial model, not '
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
                                       "los=ds('aps_corrected_los_mm'); valid=ds('aps_applied','bool',False)\n"
                                       '                    # epoch-major computation, batched writes by column; '
                                       'use bounded disk buffers for final row fits.\n'
                                       '                    for j in range(t):\n'
                                       '                        y=np.asarray(phase[j]); observed=np.isfinite(y)\n'
                                       '                        if j==ref_epoch:\n'
                                       '                            p=np.where(observed,0.,np.nan); v=p.copy(); '
                                       "c=np.zeros(n,'i4')\n"
                                       '                        else:\n'
                                       '                            '
                                       'p,v,c=predict_epoch(xy,np.asarray(residual[j]),eligible,observed,ref,config,workers=budget.cpu_threads,block=block)\n'
                                       '                        z=y-p; aps[:,j]=p; var[:,j]=v; cnt[:,j]=c; '
                                       'corr[:,j]=z; los[:,j]=z*factor; valid[:,j]=np.isfinite(z)\n'
                                       "                        if j==0 or j+1==t or (j+1)%20==0: print(f'[APS] "
                                       "{j+1}/{t} epochs',flush=True)\n"
                                       '                    # Keep conditional pre-APS and spatial APS '
                                       'uncertainties separate.\n'
                                       "                    o.attrs['uncertainty_interpretation']='pre-APS "
                                       'propagated BLUE noise and conditional APS prediction standard deviations '
                                       "are separate; no total corrected LOS uncertainty claimed'\n"
                                       "                    ast=ds('aps_prediction_std_mm'); "
                                       "pst=ds('height_corrected_los_std_mm')\n"
                                       "                    has_variance='acquisition_phase_variance_rad2' in f\n"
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
                                       '                            good=np.isfinite(y); good[ref_epoch]=False; '
                                       'counts[i]=good.sum()\n'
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
 'pystamps/workflows/geodetic_aps_cli.py': '"""S03 APS correction command."""\n'
                                           'from dataclasses import fields,MISSING\n'
                                           'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           '\n'
                                           "OPTIONS=tuple(f.name for f in fields(APSConfig))+('scratch_dir',)\n"
                                           'REQUIRED=tuple(f.name for f in fields(APSConfig) if f.default is '
                                           'MISSING)\n'
                                           '\n'
                                           'def register_aps_commands(subparsers):\n'
                                           "    p=subparsers.add_parser('geodetic-aps',help='S03 local "
                                           "differential kriging and model refit')\n"
                                           "    p.add_argument('--network',required=True); "
                                           "p.add_argument('--output',required=True)\n"
                                           '    for f in fields(APSConfig):\n'
                                           '        kw={}\n'
                                           "        if f.name=='deformation_model': "
                                           "kw['choices']=('linear','linear_annual','quadratic_annual')\n"
                                           "        elif f.name=='anchor_policy': "
                                           "kw['choices']=('all_estimable','unflagged')\n"
                                           "        elif f.name=='kriging_solver': "
                                           "kw['choices']=('joint','separate')\n"
                                           "        elif f.name=='covariance_method': "
                                           "kw['choices']=('fixed','pooled_robust')\n"
                                           "        else: kw['type']=int if f.name in "
                                           "('neighbors','min_neighbors','temporal_min_samples','min_observations','variogram_max_points','variogram_max_epochs','variogram_bins') "
                                           'else float\n'
                                           "        if f.default is MISSING: kw['required']=True\n"
                                           "        else: kw['default']=f.default\n"
                                           "        p.add_argument('--'+f.name.replace('_','-'),**kw)\n"
                                           "    p.add_argument('--scratch-dir'); "
                                           "p.add_argument('--cpu-threads',type=int); "
                                           "p.add_argument('--work-mib',type=int,default=1024)\n"
                                           '\n'
                                           'def run_aps_command(args):\n'
                                           '    from pystamps.workflows.geodetic_aps import correct_geodetic_aps\n'
                                           '    cfg=APSConfig(**{f.name:getattr(args,f.name) for f in '
                                           'fields(APSConfig)})\n'
                                           '    '
                                           'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                           '    '
                                           'out=correct_geodetic_aps(args.network,args.output,config=cfg,budget=budget,scratch_dir=args.scratch_dir)\n'
                                           "    print(f'[APS_CORRECTED_SOURCE_PHASE] {out}',flush=True)\n"
                                           '    return 0\n',
 'pystamps/workflows/geodetic_densify.py': '"""S04: common-datum PS/DS-assisted densification, physical refit and '
                                           'APS."""\n'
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
                                           'from pystamps.estimation.correlated_network import TemporalProjector\n'
                                           'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, '
                                           'deformation_design, '
                                           'temporal_atmosphere_residual,differential_prediction\n'
                                           'from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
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
                                           '    """Predict target-reference APS using S03\'s same conditional '
                                           'model, only PS anchors."""\n'
                                           '    ids=np.flatnonzero(eligible&np.isfinite(residual)); '
                                           'n=len(target_xy)\n'
                                           "    pred=np.full(n,np.nan); var=pred.copy(); count=np.zeros(n,'i4')\n"
                                           '    if len(ids)<cfg.min_neighbors: return pred,var,count\n'
                                           '    tree=cKDTree(anchor_xy[ids]); k=min(len(ids),cfg.neighbors)\n'
                                           '    '
                                           'd,j=tree.query(ref_xy,k=k,distance_upper_bound=cfg.max_distance_m,workers=workers)\n'
                                           '    ir=ids[np.asarray(j)[np.isfinite(d)]]\n'
                                           '    if len(ir)<cfg.min_neighbors: return pred,var,count\n'
                                           '    ix=np.flatnonzero(observed)\n'
                                           '    for a in range(0,len(ix),block):\n'
                                           '        ii=ix[a:a+block]; '
                                           'd,j=tree.query(target_xy[ii],k=k,distance_upper_bound=cfg.max_distance_m,workers=workers)\n'
                                           '        for p,dd,jj in zip(ii,d,j):\n'
                                           '            it=ids[jj[np.isfinite(dd)]]\n'
                                           '            if len(it)<cfg.min_neighbors: continue\n'
                                           '            '
                                           'pred[p],var[p]=differential_prediction(anchor_xy,residual,target_xy[p],ref_xy,it,ir,cfg)\n'
                                           '            count[p]=min(len(it),len(ir))\n'
                                           '    return pred,var,count\n'
                                           '\n'
                                           '\n'
                                           'def checked_temporal_solution(projector, y, *, min_redundancy, '
                                           'max_rms_rad):\n'
                                           '    phase,residual,dof=projector.solve(y)\n'
                                           '    good=np.isfinite(residual)\n'
                                           '    rms=float(np.sqrt(np.mean(residual[good]**2))) if good.any() else '
                                           'np.nan\n'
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
                                           'budget=None,scratch_dir=None,temporal_qc="diagnose",temporal_alpha=.01,temporal_max_cycles=2,temporal_min_gap=9.,temporal_max_errors=1,temporal_max_hypotheses=1000000,\n'
                                           '                      '
                                           "ds_observation='raw_diff',linked_epoch_sigma_rad=None,max_linked_geometry_error_rad=.3):\n"
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    if not np.isfinite(max_anchor_distance_m) or '
                                           'max_anchor_distance_m<=0 or not 2<=min_anchors<=neighbors<=64 or not '
                                           '0<min_consensus_fraction<=1 or min_temporal_redundancy<1 or not '
                                           'np.isfinite(max_temporal_rms_rad) or max_temporal_rms_rad<=0 or not '
                                           'np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0 or anchor_policy '
                                           "not in ('unflagged','all_estimable'):\n"
                                           "        raise ValueError('invalid densification controls')\n"
                                           '    if type(temporal_max_errors) is not int or temporal_max_errors '
                                           'not in (1,2) or type(temporal_max_hypotheses) is not int or '
                                           'temporal_max_hypotheses<1: raise ValueError("invalid temporal '
                                           'hypothesis bounds")\n'
                                           "    if temporal_qc not in ('off','diagnose','reject') or not "
                                           '0<temporal_alpha<1 or type(temporal_max_cycles) is not int or not '
                                           '1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or '
                                           "temporal_min_gap<0: raise ValueError('invalid temporal hypothesis "
                                           "settings')\n"
                                           "    if ds_observation not in ('raw_diff','linked') or not "
                                           'np.isfinite(max_linked_geometry_error_rad) or '
                                           'max_linked_geometry_error_rad<=0:\n'
                                           "        raise ValueError('invalid DS observation or geometry "
                                           "tolerance')\n"
                                           "    if ds_observation=='linked' and (linked_epoch_sigma_rad is None "
                                           'or not np.isfinite(linked_epoch_sigma_rad) or '
                                           'linked_epoch_sigma_rad<=0):\n'
                                           "        raise ValueError('linked observation requires calibrated "
                                           "positive linked_epoch_sigma_rad')\n"
                                           "    if ds_observation=='raw_diff' and linked_epoch_sigma_rad is not "
                                           'None:\n'
                                           "        raise ValueError('linked_epoch_sigma_rad is only valid for "
                                           "linked observation')\n"
                                           '    out=Path(output).resolve(); src=Path(network_path).resolve(); '
                                           'ap=Path(aps_path).resolve(); sp=Path(support_path).resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                           '    dates=project.network.acquisitions.dates; '
                                           'pairs=project.network.pairs; ne=len(dates); t=len(pairs)\n'
                                           "    with h5py.File(src,'r') as c,h5py.File(ap,'r') as "
                                           "a,h5py.File(sp,'r') as d:\n"
                                           "        if c.attrs.get('schema')!='pystamps.geodetic_network.v1' or "
                                           "a.attrs.get('schema')!='pystamps.geodetic_aps.v1' or "
                                           "d.attrs.get('schema')!='pystamps.geodetic_support.v1': raise "
                                           "ValueError('S02, S03 and S04 support schemas required')\n"
                                           "        if Path(a.attrs['source_network']).resolve()!=src: raise "
                                           "ValueError('APS must derive from supplied network')\n"
                                           '        for f in (c,a,d):\n'
                                           '            if not '
                                           "np.array_equal(f['dates'][:].astype('datetime64[D]'),dates): raise "
                                           "ValueError('acquisition axis mismatch')\n"
                                           '        for f in (c,d):\n'
                                           "            if not np.array_equal(f['ifg_pairs'][:],pairs): raise "
                                           "ValueError('directed IFG axis mismatch')\n"
                                           "        for key in ('reference_epoch','xy_crs'):\n"
                                           '            if c.attrs[key]!=a.attrs[key] or '
                                           "c.attrs[key]!=d.attrs[key]: raise ValueError(f'{key} mismatch')\n"
                                           '        for key in '
                                           "('reference_point_id','reference_height_m','wavelength_m','los_phase_sign'):\n"
                                           '            if c.attrs[key]!=a.attrs[key]: raise '
                                           "ValueError(f'network/APS {key} mismatch')\n"
                                           '        for key in '
                                           "('range_looks','azimuth_looks','rslc_shape','ifg_shape'):\n"
                                           '            if not np.array_equal(c.attrs[key],d.attrs[key]): raise '
                                           "ValueError(f'{key} mismatch')\n"
                                           '        source_signature=gamma_metadata_signature(project)\n'
                                           "        if not bool(d.attrs.get('phase_aligned',False)) or "
                                           "d.attrs.get('source_metadata_signature')!=source_signature: raise "
                                           "ValueError('aligned support from the unchanged GAMMA source "
                                           "required')\n"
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
                                           "            if d[key].shape!=(n,t): raise ValueError('support IFG "
                                           "dimension differs')\n"
                                           "        if c['relative_ifg_phase_rad'].shape!=(nr,t) or "
                                           "c['height_coefficient_rad_per_m'].shape!=(nr,t) or "
                                           "c['acquisition_phase_rad'].shape!=(nr,ne): raise ValueError('control "
                                           "phase axis mismatch')\n"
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
                                           "            if rr.dtype.kind not in 'iu' or cc.dtype.kind not in 'iu' "
                                           'or np.any(rr<0) or np.any(cc<0) or np.any(rr>=height) or '
                                           "np.any(cc>=width): raise ValueError('invalid multilook coordinates')\n"
                                           "        if len(np.unique(rows.astype('i8')*width+cols))!=n or "
                                           "len(np.unique(pr.astype('i8')*width+pc))!=nr: raise "
                                           "ValueError('duplicate within source')\n"
                                           '        '
                                           "duplicate=np.isin(rows.astype('i8')*width+cols,pr.astype('i8')*width+pc)\n"
                                           '        # Construct baseline geometry once; recalculate target pixel '
                                           'coefficients in blocks.\n'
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
                                           "raise ValueError('physical geometry/velocity coefficients differ')\n"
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
                                           '        white=MaskWhitening(Q,max_bytes=max(8*t*t+256,32*1024**2)); '
                                           'temporal=TemporalProjector(pairs,Q,n_epochs=ne,reference=ref_epoch)\n'
                                           '        '
                                           'tester=TemporalHypothesisTest(pairs,Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//8,32*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses) '
                                           "if temporal_qc!='off' else None\n"
                                           "        eligible=(flag==0) if anchor_policy=='unflagged' else "
                                           'np.isin(flag,[0,1])\n'
                                           '        eligible &= '
                                           'np.isfinite(ppar).all(axis=1)&(np.abs(ppar[:,0]+rh)<=config.max_abs_node_height_m); '
                                           'eligible[ref]=False\n'
                                           '        anchor_ids=np.flatnonzero(eligible)\n'
                                           "        if len(anchor_ids)<min_anchors: raise ValueError('too few "
                                           "eligible nonreference PS anchors')\n"
                                           '        tree=cKDTree(pxy[anchor_ids]); '
                                           'k=min(neighbors,len(anchor_ids)); '
                                           'block=max(1,min(256,(free*3//4)//max(1,256*(t+ne)+128*k)))\n'
                                           "        apscfg=APSConfig(**{f.name:a.attrs.get(f.name,'separate' if "
                                           "f.name=='kriging_solver' else f.default) for f in "
                                           'fields(APSConfig)})\n'
                                           '        '
                                           'A,names=deformation_design(dates,ref_epoch,apscfg.deformation_model)\n'
                                           '        if not '
                                           "np.array_equal(a['model_names'][:],np.asarray(names,dtype='S40')) or "
                                           "not np.allclose(a['model_design'][:],A): raise ValueError('APS model "
                                           "design differs')\n"
                                           "        apseligible=a['aps_anchor_eligible'][:].astype(bool); "
                                           'apseligible[ref]=False\n'
                                           '        # Validate source raw anchor phase modulo 2pi against S02. '
                                           'Sample once per IFG.\n'
                                           '        reference_raw=np.full(t,np.nan)\n'
                                           '        order=np.lexsort((pc,pr));\n'
                                           '        for j in range(t):\n'
                                           '            z=project.interferogram(j).sample(pr[order],pc[order]); '
                                           'zz=np.empty(nr,dtype=np.complex64); zz[order]=z\n'
                                           '            if np.isfinite(zz[ref]) and abs(zz[ref])>0: '
                                           'reference_raw[j]=np.angle(zz[ref])\n'
                                           "            y=c['relative_ifg_phase_rad'][:,j]; good=np.isfinite(y)\n"
                                           '            if good.any():\n'
                                           '                if not np.isfinite(reference_raw[j]) or '
                                           'np.any(~np.isfinite(zz[good])|(np.abs(zz[good])==0)) or '
                                           'np.max(np.abs(wrap(y[good]-np.angle(zz[good])+reference_raw[j])))>1e-5:\n'
                                           "                    raise ValueError(f'S02 anchor phase inconsistent "
                                           "with GAMMA DIFF {j}')\n"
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
                                           "raise ValueError('APS corrected phase does not correspond to current "
                                           "S02 input')\n"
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
                                           "                        phase_method=('DS linked phase for integer "
                                           'proposals and final linked observation GLS; raw DIFF used only for '
                                           "support screening' if linked_model is not None else 'DS linked phase "
                                           'for integer proposals; consensus raw GAMMA DIFF lift; exact '
                                           "fixed-integer target GLS'),\n"
                                           "                        covariance_interpretation=('conditional "
                                           'linked target epoch noise plus raw reference IFG covariance; not '
                                           "total corrected displacement uncertainty' if linked_model is not None "
                                           "else 'conditional target parameter covariance from assumed "
                                           '(scale_target+scale_ref)*Q; not total corrected displacement '
                                           "uncertainty'),\n"
                                           "                        los_interpretation='residual height and "
                                           'modeled APS removed; residual orbit and integer/model errors remain; '
                                           "positive toward radar',\n"
                                           "                        status_codes='0: accepted; 1: duplicate "
                                           'control; 2: support rejected; 3: insufficient anchors; 4: integer '
                                           'consensus failure; 5: rank/condition failure; 6: physical model '
                                           'failure; 7: temporal redundancy or residual failure; 8: insufficient '
                                           'APS/model support; 9: control model unavailable; 10: linked geometry '
                                           "mismatch',\n"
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
                                           "                        f.attrs['linked_geometry_model']='orthogonal "
                                           'projection of target baseline coefficient to directed temporal '
                                           'incidence space; reference coefficient unchanged; discarded target '
                                           "term bounded'\n"
                                           '                        '
                                           "f.attrs['linked_covariance_interpretation']='calibrated independent "
                                           'latent target epoch noise, differenced to IFGs, plus independent raw '
                                           'reference IFG noise; selection, overlapping support, atmosphere and '
                                           "integer uncertainty excluded'\n"
                                           '                        '
                                           "f.attrs['linked_temporal_qc_interpretation']='linked phases have "
                                           'built-in temporal closure; QC tests integer lifts and '
                                           'reference/geometry inconsistency, not independent linked-phase '
                                           "quality'\n"
                                           '                        '
                                           "f.attrs['point_variance_scale_interpretation']='raw DIFF variance "
                                           "scale only; DS values unused in linked mode'\n"
                                           '                        '
                                           "f.create_dataset('ds_linked_relative_ifg_covariance_rad2',data=Q)\n"
                                           '                    total=nr+n\n'
                                           '                    '
                                           "f.create_dataset('point_observation_type',data=np.r_[np.zeros(nr,'u1'),np.full(n,1 "
                                           "if linked_model is not None else 0,'u1')])\n"
                                           "                    f.attrs['point_observation_type_codes']='0: raw "
                                           "DIFF; 1: linked target minus raw reference'\n"
                                           "                    def ds(key,shape,dtype='f8',fill=np.nan): return "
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
                                           "                    pst=ds('height_corrected_los_std_mm',(total,ne)); "
                                           "ast=ds('aps_prediction_std_mm',(total,ne))\n"
                                           '                    '
                                           "f.attrs['uncertainty_interpretation']='conditional pre-APS BLUE "
                                           'measurement standard deviation and separate conditional APS '
                                           'prediction standard deviation; cross covariance not modeled; not '
                                           "total corrected LOS uncertainty'\n"
                                           "                    ac=ds('integer_anchor_count',(total,),'i4',0); "
                                           "nc=ds('consensus_ifg_count',(total,),'i4',0); "
                                           "fc=ds('conflicting_ifg_count',(total,),'i4',0); "
                                           "tdof=ds('temporal_redundancy',(total,),'i4',0); "
                                           "fitr=ds('physical_residual_rms_rad',(total,))\n"
                                           '                    '
                                           'f.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,\n'
                                           "                        temporal_qc_interpretation='conditional "
                                           'closure diagnostics; proposed integer changes not applied; reject '
                                           "mode excludes nonpassing DS targets',temporal_qc_codes='0: null "
                                           'passes; 1: unique tested bounded alternative; 2: failed or ambiguous; '
                                           "3: no redundancy; 4: hypothesis cap; 255: not tested')\n"
                                           "                    qs=ds('temporal_qc_status',(total,),'u1',255); "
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
                                           "phase[sl]=c['acquisition_phase_rad'][sl]; aps[sl]=a['aps_rad'][sl]; "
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
                                           "                            r=c['temporal_ifg_residual_rad'][sl]; "
                                           'tr[sl]=r; count=np.isfinite(r).sum(axis=1); '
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
                                           "linked=d['linked_ifg_rad'][b0:b1]; matched=d['matched_ifg'][b0:b1]; "
                                           "support_status=d['support_status'][b0:b1]\n"
                                           '                        for j,i in enumerate(range(b0,b1)):\n'
                                           '                            p=nr+i\n'
                                           '                            if duplicate[i]: stat[p]=1; continue\n'
                                           '                            if support_status[j]!=0: stat[p]=2; '
                                           'continue\n'
                                           '                            '
                                           'anchor=anchor_ids[ix[j,np.isfinite(distances[j])]]\n'
                                           '                            if len(anchor)<min_anchors: stat[p]=3; '
                                           'continue\n'
                                           '                            if linked_model is not None and '
                                           'error[j]>max_linked_geometry_error_rad: stat[p]=10; continue\n'
                                           '                            # Raw DIFF matching is retained as a '
                                           'gate, never as an independent extra observation.\n'
                                           '                            obs=linked[j] if linked_model is not None '
                                           'else raw[j]\n'
                                           '                            noise_scale=1. if linked_model is not '
                                           'None else (dvs[i]+cvs[ref])/2\n'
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
                                           'qi[p]=q.candidate_ifg; qk[p]=q.candidate_cycles; qp[p]=q.p_value; '
                                           'qg[p]=q.gap\n'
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
                                           '                            stat[p]=8; pars[p]=result.parameters; '
                                           'cov[p]=result.covariance; fitr[p]=result.residual_rms_rad; '
                                           'ri[p]=result.relative_ifg; hi[p]=result.height_corrected_ifg; '
                                           'phase[p]=z\n'
                                           '                        if b0==0 or b1==n or (b0//block)%20==0: '
                                           "print(f'[DENSIFY] {b1}/{n} DS targets',flush=True)\n"
                                           '                    # No target contributes to its own APS or to '
                                           'other DS targets.\n'
                                           '                    for j in range(ne):\n'
                                           '                        z=phase[nr:,j]; observed=np.isfinite(z)\n'
                                           '                        if not '
                                           "np.isfinite(c['acquisition_phase_rad'][ref,j]): p=np.full(n,np.nan); "
                                           "v=p.copy(); count=np.zeros(n,'i4')\n"
                                           '                        elif j==ref_epoch: '
                                           "p=np.where(observed,0.,np.nan); v=p.copy(); count=np.zeros(n,'i4')\n"
                                           '                        else: '
                                           'p,v,count=predict_new_targets(pxy,np.asarray(res[j]),apseligible,xy,observed,pxy[ref],apscfg,workers=budget.cpu_threads,block=block)\n'
                                           '                        aps[nr:,j]=p; var[nr:,j]=v; cnt[nr:,j]=count; '
                                           'los[nr:,j]=(z-p)*factor; ast[nr:,j]=np.sqrt(v)*abs(factor)\n'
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
                                           'p=np.linalg.lstsq(A[good],y[j,good],rcond=None)[0]; final[nr+i]=p; '
                                           'rms[nr+i]=np.sqrt(np.mean((y[j,good]-A[good]@p)**2)); stat[nr+i]=0; '
                                           'accepted+=1\n'
                                           "                    f.attrs['control_count']=nr; "
                                           "f.attrs['ds_target_count']=n; f.attrs['ds_accepted_count']=accepted\n"
                                           '                if '
                                           'gamma_metadata_signature(project)!=source_signature: raise '
                                           "RuntimeError('GAMMA source metadata changed during densification')\n"
                                           '                os.link(tmp,out)\n'
                                           '            finally: tmp.unlink(missing_ok=True)\n'
                                           '            del rel,hc,res\n'
                                           '    return out\n',
 'pystamps/workflows/geodetic_densify_cli.py': '"""S04 support-aligned DS and conditional geodetic densification '
                                               'commands."""\n'
                                               'from dataclasses import fields,MISSING\n'
                                               'import numpy as np\n'
                                               'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                                               'from pystamps.runtime.resources import ResourceBudget\n'
                                               '\n'
                                               "SUPPORT_OPTIONS=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad','min_match_fraction','min_samples','min_support_fraction','min_model_score','emi_regularization','backend','tile_size')\n"
                                               "SUPPORT_REQUIRED=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad')\n"
                                               'FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig) if '
                                               "f.name!='max_geometry_error_rad')\n"
                                               "DENSIFY_OPTIONS=('max_anchor_distance_m','neighbors','min_anchors','min_consensus_fraction','min_temporal_redundancy','max_temporal_rms_rad','max_fit_rms_rad','anchor_policy','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap','temporal_max_errors','temporal_max_hypotheses','ds_observation','linked_epoch_sigma_rad','max_linked_geometry_error_rad',*FIT_OPTIONS)\n"
                                               "DENSIFY_REQUIRED=('max_anchor_distance_m',*(f.name for f in "
                                               'fields(ArcFitConfig) if f.default is MISSING))\n'
                                               '\n'
                                               '\n'
                                               'def register_densify_commands(subparsers):\n'
                                               "    p=subparsers.add_parser('geodetic-support',help='S04 DS "
                                               "linking on complete GAMMA multilook support')\n"
                                               "    for key in ('gamma-root','input','output','xy-crs'): "
                                               "p.add_argument('--'+key,required=True)\n"
                                               "    for key in ('range-looks','azimuth-looks','reference-epoch'): "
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
                                               "    for key in ('gamma-root','network','aps','support','output'): "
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
                                               "    p.add_argument('--temporal-alpha',type=float,default=.01); "
                                               "p.add_argument('--temporal-max-cycles',type=int,default=2); "
                                               "p.add_argument('--temporal-min-gap',type=float,default=9.)\n"
                                               '    '
                                               "p.add_argument('--temporal-max-errors',type=int,choices=(1,2),default=1); "
                                               "p.add_argument('--temporal-max-hypotheses',type=int,default=1000000)\n"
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
                                               "np.array_equal(inp['ifg_pairs'],project.network.pairs): raise "
                                               "ValueError('input acquisition and directed IFG order must match "
                                               "GAMMA')\n"
                                               '            '
                                               "out=prepare_ds_support(project,inp['rows'],inp['cols'],inp['xy_m'],args.output,\n"
                                               '                '
                                               "budget=budget,estimator=args.estimator,amplitude_scale=inp['amplitude_scale'] "
                                               "if 'amplitude_scale' in inp else None,\n"
                                               "                point_variance_scale=inp['point_variance_scale'] "
                                               "if 'point_variance_scale' in inp else None,\n"
                                               '                **{k:getattr(args,k) for k in SUPPORT_OPTIONS})\n'
                                               "    elif args.command=='geodetic-densify':\n"
                                               '        from pystamps.workflows.geodetic_densify import '
                                               'densify_geodetic\n'
                                               '        cfg=ArcFitConfig(**{k:getattr(args,k) for k in '
                                               'FIT_OPTIONS})\n'
                                               '        '
                                               'out=densify_geodetic(project,args.network,args.aps,args.support,args.output,config=cfg,budget=budget,\n'
                                               '                **{k:getattr(args,k) for k in DENSIFY_OPTIONS if '
                                               'k not in FIT_OPTIONS})\n'
                                               "    else: raise ValueError('unknown S04 command')\n"
                                               "    print(f'[S04_RESEARCH] {out}',flush=True)\n"
                                               '    return 0\n',
 'tests/test_v2_s04.py': 'import numpy as np\n'
                         'import h5py\n'
                         'import pytest\n'
                         'from types import SimpleNamespace\n'
                         'from pystamps.runtime.resources import ResourceBudget\n'
                         'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                         'from pystamps.estimation.stochastic import MaskWhitening\n'
                         'from pystamps.phase.geodetic_densify import fit_target,integer_consensus,wrap\n'
                         'from pystamps.scatterers.multilook_support import '
                         'link_footprint,directed_linked_ifgs,support_agreement\n'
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
                         '        '
                         'np.testing.assert_allclose(wrap(linked+p[pairs[:,1]]-p[pairs[:,0]]),0,atol=1e-6)\n'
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
                         '    rng=np.random.default_rng(42); t=27; h=rng.uniform(-.45,.45,t); '
                         'hr=h+.03*rng.normal(size=t); '
                         'ah=np.stack([h+.02*rng.normal(size=t),h+.04*rng.normal(size=t)])\n'
                         '    v=rng.uniform(-.8,.8,t); rh=2.; heights=np.array([4.1,-2.5]); target_height=5.3; '
                         'target_velocity=-9.2\n'
                         '    ref=wrap(hr*rh+np.linspace(.1,2.,t)); '
                         'ar=ah*heights[:,None]-hr*rh+np.array([-2.3,3.8])[:,None]*v\n'
                         '    relative=h*target_height-hr*rh+v*target_velocity\n'
                         '    raw=wrap(relative+ref); linked=wrap(raw+.02*np.sin(np.arange(t))); '
                         'match=np.ones(t,bool); match[3]=False\n'
                         '    Q=.02*np.eye(t)+.003*np.ones((t,t)); '
                         'cfg=ArcFitConfig(12,.5,25.,1.,15.,min_observations=8,min_coherence=.9,min_objective_gap=.1,max_seeds=32)\n'
                         '    '
                         'r=fit_target(raw,linked,match,ref,h,hr,ar,ah,heights,v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)\n'
                         '    assert r.status==0 and r.anchor_count==2 and r.consensus_count==t-1\n'
                         '    '
                         'np.testing.assert_allclose(r.parameters,[target_height-rh,target_velocity],atol=1e-8)\n'
                         '    np.testing.assert_allclose(r.relative_ifg[match],relative[match],atol=1e-8)\n'
                         '    '
                         'np.testing.assert_allclose(r.height_corrected_ifg[match],v[match]*target_velocity,atol=1e-8)\n'
                         '    A=np.column_stack((h[match],v[match])); '
                         'np.testing.assert_allclose(r.covariance,np.linalg.inv(A.T@np.linalg.solve(Q[np.ix_(match,match)],A)),atol=1e-10)\n'
                         '    '
                         'r2=fit_target(raw,linked,match,ref,h,hr,ar[:1],ah[:1],heights[:1],v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)\n'
                         '    assert r2.status==1 and np.isnan(r2.relative_ifg).all()\n'
                         '\n'
                         '\n'
                         'def test_ps_only_aps_prediction_reference_invariance():\n'
                         '    xy=np.column_stack((np.arange(6)*100.,np.zeros(6))); '
                         'target=np.array([[150.,200.],[400.,100.],[10000.,0.]])\n'
                         '    '
                         "cfg=APSConfig(1000.,.3,.01,1000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear'); "
                         'y=np.arange(6)*.1\n'
                         '    eligible=np.ones(6,bool); eligible[0]=False; observed=np.ones(3,bool)\n'
                         '    p,v,c=predict_new_targets(xy,y,eligible,target,observed,xy[0],cfg)\n'
                         '    p2,v2,c2=predict_new_targets(xy,y+123,eligible,target,observed,xy[0],cfg)\n'
                         '    np.testing.assert_allclose(p,p2,atol=1e-10,equal_nan=True); '
                         'np.testing.assert_allclose(v,v2,equal_nan=True); np.testing.assert_array_equal(c,c2)\n'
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
                         '    pairs=np.array(sorted({(i,i+1) for i in range(len(days)-1)}|{(i,i+2) for i in '
                         'range(len(days)-2)}|{(i,i+3) for i in range(len(days)-3)}))\n'
                         "    acqs=tuple(SimpleNamespace(par=par,mli_par=ml,rslc=tmp_path/f'{j}.rslc',mli=None) "
                         'for j in range(len(dates)))\n'
                         '    rng=np.random.default_rng(321); baseline=rng.uniform(-150,150,len(dates)); ifgs=[]\n'
                         '    for j,(u,v) in enumerate(pairs):\n'
                         "        base=tmp_path/f'{j}.base'; base.write_text(f'initial_baseline(TCN): 0 "
                         "{baseline[v]-baseline[u]} 0\\ninitial_baseline_rate: 0 0 0\\n')\n"
                         '        '
                         "ifgs.append(SimpleNamespace(base=base,diff=tmp_path/f'{j}.diff',diff_par=None,off=None,coherence=None))\n"
                         "    tab=tmp_path/'RSLC_tab'; tab.write_text('synthetic source identity'); "
                         "itab=tmp_path/'itab'; np.savetxt(itab,pairs+1,fmt='%d')\n"
                         '    '
                         'source=SimpleNamespace(width=4,length=10,acquisitions=acqs,interferograms=tuple(ifgs),rslc_tab=tab,itab=itab)\n'
                         '    '
                         'project=SimpleNamespace(source=source,network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs))\n'
                         '    project.interferogram=lambda '
                         "i:GammaRasterReader.open(ifgs[i].diff,width=4,length=10,dtype='fcomplex')\n"
                         '    project.rslc=lambda '
                         "i:GammaRasterReader.open(acqs[i].rslc,width=40,length=20,dtype='fcomplex')\n"
                         '    rows=np.array([0,1,2,3,4,5,6,7,8]); cols=np.ones(len(rows),int); '
                         'xy=np.column_stack((rows*100.,cols*100.))\n'
                         '    h=np.array([1.7,2.4,-1.7,4.2,1.,-2.,3.,5.3,-.4]); '
                         'vel=np.array([2.3,-5.7,8.2,3.,-4.,1.,-1.,-9.2,4.])\n'
                         '    '
                         'geometry=GammaArcGeometry.from_project(project,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)\n'
                         '    H=np.column_stack([geometry.height_column(j) for j in range(len(pairs))]); '
                         'vcoef=geometry.velocity_rad_per_mm_yr\n'
                         '    D=np.eye(len(dates))[pairs[:,1]]-np.eye(len(dates))[pairs[:,0]]; '
                         'phi=H*h[:,None]+vcoef*vel[:,None]\n'
                         '    epoch=np.linalg.lstsq(D[:,1:],phi.T,rcond=None)[0]; '
                         'epoch=np.column_stack((np.zeros(len(rows)),epoch.T))\n'
                         '    for j,a in enumerate(acqs):\n'
                         "        z=np.ones((20,40),dtype='c8')\n"
                         '        for i,(r,c) in enumerate(zip(rows,cols)): '
                         'z[2*r:2*r+2,10*c:10*c+10]=np.exp(1j*epoch[i,j])\n'
                         "        z.astype('>c8').tofile(a.rslc)\n"
                         '    for j,f in enumerate(ifgs):\n'
                         "        z=np.ones((10,4),dtype='c8'); z[rows,cols]=np.exp(1j*phi[:,j]); "
                         "z[rows[-1],cols[-1]]*=np.exp(1.5j); z.astype('>c8').tofile(f.diff)\n"
                         '    return project,geometry,rows,cols,xy,h,vel,H,vcoef,phi\n'
                         '\n'
                         '\n'
                         '@pytest.mark.parametrize("ds_observation",["raw_diff","linked"])\n'
                         'def test_real_gamma_support_and_densification(tmp_path,ds_observation):\n'
                         '    from pystamps.workflows.geodetic_support import prepare_ds_support\n'
                         '    from pystamps.workflows.geodetic_densify import densify_geodetic\n'
                         '    from pystamps.workflows.geodetic_aps import correct_geodetic_aps\n'
                         '    p,g,rows,cols,xy,h,vel,H,vcoef,phi=_project(tmp_path)\n'
                         '    dates=p.network.acquisitions.dates; pairs=p.network.pairs; n=7; ref=2; '
                         'Q=.01*np.eye(len(pairs)); relative=phi[:n]-phi[0]\n'
                         '    corrected=relative-(H[:n]*h[:n,None]-H[0]*h[0]); '
                         "day=(dates-dates[ref]).astype('int64')/365.2425; "
                         'phase=-(4*np.pi/(1000*g.radar.wavelength))*(vel[:n]-vel[0])[:,None]*day\n'
                         "    src=tmp_path/'network.h5'; aps=tmp_path/'aps.h5'; support=tmp_path/'support.h5'; "
                         "out=tmp_path/'psds.h5'; budget=ResourceBudget(1,128*1024**2)\n"
                         "    with h5py.File(src,'w') as f:\n"
                         '        '
                         "f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=g.radar.wavelength,los_phase_sign=-1,topo_phase_sign=1,xy_crs='EPSG:32650',reference_height_m=h[0],geometry_epoch=0,range_looks=10,azimuth_looks=2,rslc_shape=(20,40),ifg_shape=(10,4))\n"
                         '        for k,z in '
                         "dict(dates=dates.astype('S10'),ifg_pairs=pairs,point_ids=np.arange(n),xy_m=xy[:n],radar_rows=rows[:n],radar_cols=cols[:n],node_model_flag=np.zeros(n,'u1'),node_parameters=np.column_stack((h[:n]-h[0],vel[:n]-vel[0])),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=phase,relative_ifg_phase_rad=relative,height_corrected_ifg_phase_rad=corrected,height_coefficient_rad_per_m=H[:n],velocity_coefficient_rad_per_mm_yr=vcoef,point_ifg_covariance_rad2=Q,temporal_redundancy=np.full(n,len(pairs)-len(dates)+1)).items(): "
                         'f.create_dataset(k,data=z)\n'
                         '    '
                         "c=APSConfig(1000.,.3,.01,3000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear')\n"
                         '    correct_geodetic_aps(src,aps,config=c,budget=budget)\n'
                         '    # Add a coherent velocity bias to only the raw target DIFF, within the\n'
                         '    # support-agreement threshold. Linked mode must not inherit that bias.\n'
                         "    if ds_observation=='linked':\n"
                         '        for j,f in enumerate(p.source.interferograms):\n'
                         "            arr=np.fromfile(f.diff,dtype='>c8').reshape(10,4)\n"
                         '            arr[rows[n],cols[n]]*=np.exp(1j*.25*vcoef[j]); arr.tofile(f.diff)\n'
                         '    '
                         "prepare_ds_support(p,rows[n:],cols[n:],xy[n:],support,xy_crs='EPSG:32650',range_looks=10,azimuth_looks=2,reference_epoch=ref,phase_aligned=True,phase_sign=1,max_ks=.2,max_mismatch_rad=.2,min_samples=8,min_support_fraction=.5,backend='python',tile_size=2,budget=budget)\n"
                         '    with h5py.File(support) as f: '
                         "np.testing.assert_array_equal(f['support_status'][:],[0,4]); assert "
                         "f['shp_count'][0]==20\n"
                         '    '
                         'cfg=ArcFitConfig(12,.5,30.,1.,15.,min_observations=8,min_coherence=.85,min_objective_gap=.01,max_seeds=40)\n'
                         '    '
                         'densify_geodetic(p,src,aps,support,out,config=cfg,max_anchor_distance_m=3000.,neighbors=5,min_anchors=2,budget=budget,ds_observation=ds_observation,linked_epoch_sigma_rad=.05 '
                         "if ds_observation=='linked' else None)\n"
                         '    with h5py.File(out) as f:\n'
                         "        assert f.attrs['ds_accepted_count']==1 and f['point_status'][n]==0 and "
                         "f['point_status'][n+1]==2\n"
                         "        assert f['temporal_qc_status'][n]==0\n"
                         "        assert f.attrs['ds_observation']==ds_observation\n"
                         "        assert f['point_observation_type'][n]==(1 if ds_observation=='linked' else 0)\n"
                         "        if ds_observation=='linked':\n"
                         '            from pystamps.estimation.linked_observation import LinkedObservationModel\n'
                         '            model=LinkedObservationModel(pairs,len(dates),.05,Q)\n'
                         '            Hlink,_=model.project_geometry(H[n:n+1],cfg.max_abs_node_height_m)\n'
                         '            X=np.column_stack((Hlink[0],vcoef)); C=model.covariance\n'
                         '            '
                         "np.testing.assert_allclose(f['ds_linked_relative_ifg_covariance_rad2'][:],C)\n"
                         '            '
                         "np.testing.assert_allclose(f['physical_parameter_covariance'][n],np.linalg.inv(X.T@np.linalg.solve(C,X)),rtol=1e-8)\n"
                         '            # The stored observation must be an integer lift of the linked\n'
                         '            # phase, not an integer lift of biased raw target DIFF.\n'
                         '            with h5py.File(support) as sf:\n'
                         "                relative=f['relative_ifg_phase_rad'][n]; reference=wrap(phi[0])\n"
                         '                assert '
                         "np.max(np.abs(wrap(relative-sf['linked_ifg_rad'][0]+reference)))<1e-6\n"
                         '                assert '
                         "np.max(np.abs(wrap(relative-sf['diff_wrapped_rad'][0]+reference)))>.01\n"
                         "        assert np.isfinite(f['height_corrected_los_std_mm'][n]).all()\n"
                         "        assert f['height_corrected_los_std_mm'][n,ref]==0.\n"
                         "        assert np.isfinite(f['aps_prediction_std_mm'][n]).all()\n"
                         "        assert np.isnan(f['height_corrected_los_std_mm'][n+1]).all()\n"
                         '        '
                         "np.testing.assert_allclose(f['physical_parameters'][n],[h[n]-h[0],vel[n]-vel[0]],atol=3e-5)\n"
                         '        '
                         "np.testing.assert_allclose(f['aps_corrected_los_mm'][n],(vel[n]-vel[0])*day,atol=3e-5)\n"
                         '        '
                         "np.testing.assert_allclose(f['deformation_model_parameters_mm'][n,0],vel[n]-vel[0],atol=3e-5)\n"
                         "        assert np.isnan(f['aps_corrected_los_mm'][n+1]).all() and "
                         "f['integer_anchor_count'][n]>=2\n"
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
                         "    assert select_steps('geodetic-psds')[-2:]==(SUPPORT,DENSIFY) and "
                         'DEPS[DENSIFY]==(NETWORK,APS,SUPPORT)\n'
                         '    '
                         "raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5'},'ds_support':{'input':'points.npz','output':'support.h5','method':'footprint_emi_ks','xy_crs':'EPSG:32650','range_looks':10,'azimuth_looks':2,'reference_epoch':0,'phase_aligned':True,'phase_sign':1,'max_ks':.2,'max_mismatch_rad':.3},'geodetic_densification':{'method':'integer_consensus_gls','output':'combined.h5','max_anchor_distance_m':3000.,'height_bound_m':12.,'height_step_m':.5,'velocity_bound_mm_yr':30.,'velocity_step_mm_yr':1.,'max_abs_node_height_m':15.},'adaptive_resources':{'work_mib':128}}\n"
                         "    argv,inputs,out=task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path/'gamma'); assert "
                         "argv[0]=='geodetic-support' and argv[argv.index('--estimator')+1]=='emi'; "
                         '_validate_research_argv(argv)\n'
                         "    argv,inputs,out=task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path/'gamma'); assert "
                         "argv[0]=='geodetic-densify' and inputs==[tmp_path/x for x in "
                         "('net.h5','aps.h5','support.h5')]; _validate_research_argv(argv)\n"
                         '\n'
                         '\n'
                         'def test_temporal_integer_loop_gate():\n'
                         '    from pystamps.estimation.correlated_network import TemporalProjector\n'
                         '    from pystamps.workflows.geodetic_densify import checked_temporal_solution\n'
                         '    pairs=np.array([[0,1],[1,2],[0,2]])\n'
                         '    p=TemporalProjector(pairs,np.eye(3),n_epochs=3,reference=0)\n'
                         '    '
                         'x,r,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.]),min_redundancy=1,max_rms_rad=.5)\n'
                         '    assert ok and dof==1 and rms<1e-12\n'
                         '    np.testing.assert_allclose(x,[0.,1.,3.])\n'
                         '    '
                         '_,_,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.+2*np.pi]),min_redundancy=1,max_rms_rad=.5)\n'
                         '    assert not ok and rms>2.\n',
 'tests/test_v2_s07.py': '"""S07 joint differential BLUP, empirical variogram, and linked DS model."""\n'
                         'from dataclasses import replace\n'
                         'import numpy as np\n'
                         'import pytest\n'
                         'from scipy.spatial.distance import cdist\n'
                         'from pystamps.corrections.atmosphere.geodetic_aps import '
                         'APSConfig,differential_prediction\n'
                         'from pystamps.corrections.atmosphere.geodetic_variogram import fit_pooled_variogram\n'
                         'from pystamps.estimation.linked_observation import LinkedObservationModel\n'
                         '\n'
                         '\n'
                         'def test_joint_differential_matches_augmented_system():\n'
                         '    rng=np.random.default_rng(42); xy=rng.uniform(0,2000,(24,2)); '
                         'y=rng.normal(size=24); target=xy[0]; ref=xy[1]\n'
                         '    cfg=APSConfig(600.,.8,.05,4000.,neighbors=6,min_neighbors=3)\n'
                         '    it=np.arange(2,10); ir=np.arange(7,15); ids=np.union1d(it,ir); X=xy[ids]\n'
                         '    K=.8*np.exp(-cdist(X,X)/600)+.05*np.eye(len(ids)); '
                         'c=.8*(np.exp(-np.linalg.norm(X-target,axis=1)/600)-np.exp(-np.linalg.norm(X-ref,axis=1)/600))\n'
                         '    aug=np.block([[K,np.ones((len(ids),1))],[np.ones((1,len(ids))),np.zeros((1,1))]])\n'
                         '    w=np.linalg.solve(aug,np.r_[c,0])[:-1]; '
                         'prior=1.6*(1-np.exp(-np.linalg.norm(target-ref)/600))\n'
                         '    got,var=differential_prediction(xy,y,target,ref,it,ir,cfg)\n'
                         '    assert got==pytest.approx(w@y[ids],abs=1e-12); assert '
                         'var==pytest.approx(prior-2*w@c+w@K@w)\n'
                         '    '
                         "_,old=differential_prediction(xy,y,target,ref,it,ir,replace(cfg,kriging_solver='separate'))\n"
                         '    assert var<old\n'
                         '    a,b=differential_prediction(xy,y+123.,target,ref,it,ir,cfg); assert '
                         'a==pytest.approx(got,abs=1e-10) and b==pytest.approx(var)\n'
                         '    a,b=differential_prediction(xy,y,ref,target,ir,it,cfg); assert '
                         'a==pytest.approx(-got) and b==pytest.approx(var)\n'
                         '    a,b=differential_prediction(xy,y,target,target,it,it,cfg); assert a==0 and b==0\n'
                         '\n'
                         '\n'
                         'def test_variogram_calibration_and_limits():\n'
                         '    rng=np.random.default_rng(55); xy=rng.uniform(0,3000,(200,2)); n=len(xy); t=128\n'
                         '    true_range=600.; sill=.7; nug=.08\n'
                         '    K=sill*np.exp(-cdist(xy,xy)/true_range)+nug*np.eye(n)\n'
                         '    y=rng.standard_normal((t,n))@np.linalg.cholesky(K).T\n'
                         '    y+=rng.normal(0,20,(t,1)); y[0]=0.; y[5,0]=1000.\n'
                         '    '
                         "cfg=APSConfig(500.,.5,.1,3500.,covariance_method='pooled_robust',variogram_max_points=200,variogram_max_epochs=120)\n"
                         '    f=fit_pooled_variogram(xy,y,np.ones(n,bool),0,cfg)\n'
                         '    assert .5*true_range<f.range_m<2*true_range\n'
                         '    assert .65*(sill+nug)<f.sill_rad2+f.nugget_rad2<1.35*(sill+nug)\n'
                         '    assert f.condition<1e4 and len(f.count)>=6 and np.all(f.count>=64)\n'
                         '    with pytest.raises(ValueError): '
                         'fit_pooled_variogram(xy,np.zeros_like(y),np.ones(n,bool),0,cfg)\n'
                         '    with pytest.raises(MemoryError): '
                         'fit_pooled_variogram(xy,y,np.ones(n,bool),0,cfg,work_bytes=1)\n'
                         '\n'
                         '\n'
                         'def test_linked_covariance_and_geometry_projection():\n'
                         '    e=np.array([[0,1],[1,2],[0,2],[2,3],[0,3]]); D=np.eye(4)[e[:,1]]-np.eye(4)[e[:,0]]; '
                         'Q=.03*np.eye(len(e)); sig=np.array([.1,.2,.3,.4])\n'
                         '    m=LinkedObservationModel(e,4,sig,Q)\n'
                         '    np.testing.assert_allclose(m.covariance,D@np.diag(sig**2)@D.T+Q)\n'
                         '    H=np.array([D@np.array([.1,-.2,.3,.4]),[.1,.2,.9,.4,.5]])\n'
                         '    projected,bound=m.project_geometry(H,10.)\n'
                         '    expected=(D@np.linalg.lstsq(D,H.T,rcond=None)[0]).T\n'
                         '    np.testing.assert_allclose(projected,expected,atol=1e-12)\n'
                         '    np.testing.assert_allclose(bound,10*np.max(np.abs(H-expected),axis=1),atol=1e-12)\n'
                         '    assert bound[0]<1e-10 and bound[1]>.3\n'
                         '    assert np.linalg.eigvalsh(m.covariance)[0]>0\n'
                         '    with pytest.raises(ValueError): LinkedObservationModel(e,4,0.,Q)\n'
                         '\n'
                         '\n'
                         'def test_s07_managed_arguments(tmp_path):\n'
                         '    from pystamps.workflows.application import '
                         'task_args,APS,DENSIFY,_validate_research_argv\n'
                         '    '
                         "raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5','method':'local_differential_kriging','range_m':1000.,'sill_rad2':.3,'nugget_rad2':.01,'max_distance_m':3000.,'kriging_solver':'joint','covariance_method':'pooled_robust','variogram_max_points':128},'ds_support':{'output':'support.h5'},'geodetic_densification':{'method':'integer_consensus_gls','output':'combined.h5','max_anchor_distance_m':3000.,'height_bound_m':12.,'height_step_m':.5,'velocity_bound_mm_yr':30.,'velocity_step_mm_yr':1.,'max_abs_node_height_m':15.,'ds_observation':'linked'},'adaptive_resources':{'work_mib':128}}\n"
                         '    argv,_,_=task_args(raw,APS,tmp_path,tmp_path,tmp_path); '
                         '_validate_research_argv(argv)\n'
                         "    assert argv[argv.index('--kriging-solver')+1]=='joint' and "
                         "argv[argv.index('--covariance-method')+1]=='pooled_robust'\n"
                         "    with pytest.raises(ValueError,match='linked_epoch_sigma_rad'): "
                         'task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path)\n'
                         "    raw['geodetic_densification']['linked_epoch_sigma_rad']=.12\n"
                         '    argv,_,_=task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path); '
                         '_validate_research_argv(argv)\n'
                         "    assert argv[argv.index('--ds-observation')+1]=='linked' and "
                         "argv[argv.index('--linked-epoch-sigma-rad')+1]=='0.12'\n"
                         '\n'
                         '\n'
                         'def test_pooled_variogram_product(tmp_path):\n'
                         '    import h5py\n'
                         '    from pystamps.corrections.atmosphere.geodetic_aps import deformation_design\n'
                         '    from pystamps.workflows.geodetic_aps import correct_geodetic_aps\n'
                         '    from pystamps.runtime.resources import ResourceBudget\n'
                         '    rng=np.random.default_rng(551); n=100; t=80; xy=rng.uniform(0,2000,(n,2)); '
                         "dates=np.datetime64('2020-01-01')+np.arange(t)*np.timedelta64(18,'D'); ref=0\n"
                         '    C=.6*np.exp(-cdist(xy,xy)/400)+.15*np.eye(n)\n'
                         '    y=np.linalg.cholesky(C)@rng.standard_normal((n,t)); y-=y[:1]; y-=y[:,ref,None]\n'
                         '    '
                         "cfg=APSConfig(300.,.5,.1,2500.,neighbors=5,min_neighbors=3,deformation_model='linear',min_observations=5,covariance_method='pooled_robust',variogram_max_epochs=79,variogram_bins=16)\n"
                         "    src=tmp_path/'network.h5'; out=tmp_path/'aps.h5'\n"
                         "    with h5py.File(src,'w') as f:\n"
                         '        '
                         "f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=.056,los_phase_sign=-1,xy_crs='EPSG:32650',reference_height_m=0.)\n"
                         '        for k,z in '
                         "dict(dates=dates.astype('S10'),point_ids=np.arange(n),xy_m=xy,radar_rows=np.arange(n),radar_cols=np.zeros(n,int),node_model_flag=np.zeros(n,'u1'),node_parameters=np.zeros((n,2)),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=y).items(): "
                         'f.create_dataset(k,data=z)\n'
                         '    correct_geodetic_aps(src,out,config=cfg,budget=ResourceBudget(1,64*1024**2))\n'
                         '    with h5py.File(out) as f:\n'
                         "        assert f.attrs['covariance_method']=='pooled_robust' and "
                         "f.attrs['kriging_solver']=='joint'\n"
                         '        '
                         "np.testing.assert_array_equal(f.attrs['requested_covariance_range_sill_nugget'],[300.,.5,.1])\n"
                         "        assert f.attrs['range_m']>0 and f.attrs['sill_rad2']>0 and "
                         "f.attrs['nugget_rad2']>0\n"
                         '        assert '
                         "f['variogram_distance_m'].shape==f['variogram_semivariance_rad2'].shape==f['variogram_pair_epoch_count'].shape\n"
                         "        assert np.isfinite(f['aps_rad'][:]).all() and "
                         "np.all(f['aps_prediction_variance_rad2'][:]>=0.)\n"}

EXPECTED = {'pystamps/corrections/atmosphere/geodetic_aps.py': '0a4419bb606af4e1f6c5121f1a7569a8247a2207adc7b94ccab5405fa2168950',
 'pystamps/phase/geodetic_densify.py': 'ff816cf1814add375a9a4c9d3ba497eaeda1b201a1733230fd059782c585985f',
 'pystamps/workflows/application.py': '7d5bcbc9b446c9fb68c503fe530004a4ef3397fb7e511f33d24cf8cf97ce3452',
 'pystamps/workflows/geodetic_aps.py': '61e2c58dccaf5acfa834a0a8260baee4ec347e6f07d2eed162adf1f1f57285a3',
 'pystamps/workflows/geodetic_aps_cli.py': '3f4f8e2d7a78b2aac6e70082d22c86bcb3f90b424492901421316e79900338eb',
 'pystamps/workflows/geodetic_densify.py': 'b3bfb8a9fc07f4c495406f0042326ed958ff5629c0e4268de64828caf4451b17',
 'pystamps/workflows/geodetic_densify_cli.py': 'd5b15eedf4aaeae230c9b47f82e036b78d5b3358c673847f426dd6c771dca017',
 'tests/test_v2_s04.py': 'd6a8f358e8b98226b757ad91a5ca5902b751ecfcdbd437612ca887bd64d150fd'}

def rep(s,a,b,n=1):
    if s.count(a)!=n: raise RuntimeError(f'expected {n} matches, found {s.count(a)}: {a[:160]}')
    return s.replace(a,b)


def patch_yaml(s):
    a=s.index('\ngeodetic_aps:'); b=s.index('\nds_support:',a)
    aps=s[a:b]
    aps=rep(aps,'  anchor_policy: all_estimable    # all_estimable | unflagged','  anchor_policy: all_estimable    # all_estimable | unflagged\n  kriging_solver: joint           # joint | separate (legacy)\n  covariance_method: fixed       # fixed | pooled_robust; configured range/sill/nugget are initial values for pooled fitting\n  variogram_max_points: 256\n  variogram_max_epochs: 64\n  variogram_bins: 12')
    s=s[:a]+aps+s[b:]
    a=s.index('\ngeodetic_densification:')
    d=rep(s[a:],'  method: integer_consensus_gls','  method: integer_consensus_gls\n  ds_observation: raw_diff       # raw_diff | linked; no double counting\n  linked_epoch_sigma_rad: null   # required calibrated positive epoch sigma for linked mode\n  max_linked_geometry_error_rad: 0.3 # reject nonclosing target geometry beyond bound')
    return s[:a]+d

PATCHERS={"pystamps/data/production.yaml":patch_yaml}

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
    for path,sha in EXPECTED.items():
        value=((root/path).read_text(encoding='utf-8').rstrip()+'\n').encode()
        if hashlib.sha256(value).hexdigest()!=sha:
            raise RuntimeError(f'base source differs: {path}')
    yaml_path='pystamps/data/production.yaml'
    yaml_source=(root/yaml_path).read_text(encoding='utf-8').rstrip()+'\n'
    # Independently retrieved GitHub source checksum, computed on code points.
    h=2166136261
    for c in yaml_source: h=((h^ord(c))*16777619)&0xffffffff
    if len(yaml_source)!=20270 or h!=3168576151: raise RuntimeError('base production.yaml differs')
    writes[yaml_path]=patch_yaml(yaml_source)
    writes['README.md']=(root/'README.md').read_text(encoding='utf-8').rstrip()+"\n\n## S07: minimum-variance differential APS and linked DS observation\n\nSee [S07 documentation](docs/V2_S07_JOINT_PSDS_APS.md) for joint differential kriging, robust pooled residual variograms and optional linked DS GLS.\n"
    allowed=set(EXPECTED)|{yaml_path,'README.md'}
    for path,src in writes.items():
        if (root/path).exists() and path not in allowed: raise RuntimeError(f'refusing to overwrite {path}')
        if path.endswith('.py'): ast.parse(src,filename=path)
    import yaml
    raw=yaml.safe_load(writes[yaml_path]); assert raw['geodetic_aps']['kriging_solver']=='joint' and raw['geodetic_densification']['ds_observation']=='raw_diff'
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
    logs=root.parent/('pystamps-v2-s07-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s07.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s07-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psds}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-densify','--help'],logs/'geodetic-help.log',env)
        custom.write_text('application: {workflow: geodetic-psds}\ngeodetic_densification: {ds_observation: linked}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'linked-plan.log',env)
        import json
        result=json.loads((logs/'linked-plan.log').read_text(encoding='utf-8'))
        assert any('linked_epoch_sigma_rad' in t['missing'] for t in result['tasks'] if t['task']=='points.densify')
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-aps','--help'],logs/'aps-help.log',env)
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
        subprocess.run(['git','commit','-m','feat: optimize differential APS and support direct linked DS observations'],check=True)
        commit=git('rev-parse','--short','HEAD')
        print('[COMMITTED]',commit,flush=True)
        result=subprocess.run(['git','push','origin',BRANCH],check=False)
        if result.returncode:
            print(f'[PUSH_PENDING] Local commit {commit} is intact; push failed (exit {result.returncode}). Retry: git push origin {BRANCH}',flush=True)
            raise SystemExit(result.returncode)
        print('[PUSHED]',commit,flush=True)
        print('[NEXT] S08 measured scientific-kernel optimization; full DS covariance, iterative corrections and independent validation remain; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
