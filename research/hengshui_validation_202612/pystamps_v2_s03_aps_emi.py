#!/usr/bin/env python3
"""S03: geodetic APS, segmented scatterer quality and EMI on beedc1e.

Adds a dependent APS task and optional quality/EMI methods. Does not change the audited
StaMPS production path, execute a real project or modify its data.
"""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import time

BASE='beedc1e'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S03_APS_EMI.md'
VERSION='pystamps/_version.py'

FILES = {'docs/V2_S03_APS_EMI.md': '# S03: APS, scatterer quality and EMI\n'
                           '\n'
                           'Base `beedc1e`. No change to the original StaMPS scientific kernels or native ABI.\n'
                           '\n'
                           '## Managed geodetic workflow\n'
                           '\n'
                           '`geodetic-psi` now has `arcs.estimate`, `network.adjust`, `corrections.aps`.\n'
                           'APS consumes the current S02 receipt, not another input NPZ. To stop at S02,\n'
                           'use `--end network.adjust`. To rerun only APS after changing APS parameters,\n'
                           'use `--dostep corrections.aps --rerun`. The managed application protects inputs\n'
                           'and archives stale outputs according to its established receipt rules.\n'
                           '\n'
                           'The S02 acquisition phase is already height-corrected, but may contain orbit,\n'
                           'APS and integer/model errors. S03 fits a referenced linear, linear+annual, or\n'
                           'quadratic+annual model, then subtracts a Gaussian local-linear smoother from\n'
                           'the model residual on actual acquisition dates. The high-pass residual is\n'
                           're-referenced temporally. The temporal model reduces leakage of specified\n'
                           'motion signals but does not guarantee their separation from the atmosphere.\n'
                           'Spatial kriging predicts a differential field, target minus spatial reference,\n'
                           'using exponential covariance and caller-supplied positive range, sill and nugget.\n'
                           'The target and spatial datum are excluded from both sets of samples; a common\n'
                           'spatial reference offset cancels because both ordinary kriging weight vectors\n'
                           'sum to one. The conditional spatial prediction error variance uses the union of\n'
                           'both neighborhoods, including their cross-covariance. It is not a variance of\n'
                           'final deformation or a full temporal covariance. No prediction is used to fill\n'
                           'missing phase. Insufficient spatial or temporal support gives missing results.\n'
                           '\n'
                           'The output `pystamps.geodetic_aps.v1` includes APS, spatial prediction variance,\n'
                           'anchor counts, corrected source phase, equivalent LOS in mm (toward radar),\n'
                           'model coefficients, residual RMS and valid counts. The descriptive final OLS\n'
                           'fit is not a propagated GLS uncertainty estimate. Orbit removal, joint height\n'
                           'and APS re-estimation, automatic variogram calibration and external precision\n'
                           'validation are outstanding. Spatially correlated nonlinear deformation may\n'
                           'leak into APS; perform model and bandwidth sensitivity tests.\n'
                           '\n'
                           '## Optional segmented amplitude quality\n'
                           '\n'
                           '`geodetic.quality_method: external` preserves the old default. Set\n'
                           '`segmented_amplitude` to replace the external quality array with a score based\n'
                           'on valid fraction and within-regime normalized MAD. Supply `amplitude` in NPZ\n'
                           'with shape `(points, acquisitions)` in the original chronological GAMMA order;\n'
                           'these must be radiometrically calibrated positive amplitudes on the same\n'
                           'multilook support, not power. A robust adjacent-window log-amplitude change\n'
                           'heuristic identifies regimes, then masks large within-regime outliers and\n'
                           'missing epochs. Any IFG sharing an invalid acquisition is masked before arc\n'
                           'estimation. Segment counts and selected epoch validity are recorded. The\n'
                           "heuristic is not a port of DePSI's PELT/NMAD statistical calibration and does\n"
                           'not automatically assign absolute phase variances.\n'
                           '\n'
                           '## DS phase linking\n'
                           '\n'
                           'The existing `ds-link` and `hybrid-psds` profiles accept `ds.method: evd_ks`\n'
                           '(default) or `emi_ks`. The latter forms the normalized coherence R, applies\n'
                           'explicit diagonal shrinkage, and uses the smallest eigenvector of the Hermitian\n'
                           '`inv(abs(R)) * R` matrix (elementwise product). Non-PD magnitude matrices or\n'
                           'degenerate estimates are rejected without fallback. Both methods export a\n'
                           'weighted circular phase model score and status; `eigen_gap` is estimator-specific.\n'
                           'The EMI implementation follows the inverse-magnitude formulation, not a bytewise\n'
                           'port of DePSI. Full-epoch eigenproblems remain per target. Inputs must be calibrated\n'
                           'and phase aligned; raw RSLC phase does not automatically satisfy this condition.\n'
                           'The existing hybrid path still requires the same radar grid and phase convention.\n'
                           'No automatic PS/DS fusion with the S02 multilook geometry is asserted. The next\n'
                           'scientific batch must solve matching observation support, PS/DS joint densification,\n'
                           'full network adaptation, uncertainty propagation and real-data validation.\n',
 'pystamps/corrections/atmosphere/geodetic_aps.py': '"""Local differential ordinary kriging for a temporally '
                                                    'referenced APS field.\n'
                                                    '\n'
                                                    'Fixed exponential covariance, calibrated by the caller. '
                                                    'Leave the target and\n'
                                                    'spatial reference out of the samples. Both predictors sum to '
                                                    'one, so their\n'
                                                    'difference cancels a common reference error. Variance is '
                                                    'conditional on the\n'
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
                                                    '    wt=_weights(xy[it],target,cfg); '
                                                    'wr=_weights(xy[ir],reference,cfg)\n'
                                                    '    ids,inv=np.unique(np.r_[it,ir],return_inverse=True)\n'
                                                    '    w=np.zeros(len(ids)); np.add.at(w,inv,np.r_[wt,-wr]); '
                                                    'X=xy[ids]\n'
                                                    '    '
                                                    'K=cfg.sill_rad2*np.exp(-distance.cdist(X,X)/cfg.range_m); '
                                                    'K.flat[::len(ids)+1]+=cfg.nugget_rad2\n'
                                                    '    '
                                                    'c=cfg.sill_rad2*(np.exp(-np.linalg.norm(X-target,axis=1)/cfg.range_m)-np.exp(-np.linalg.norm(X-reference,axis=1)/cfg.range_m))\n'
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
 'pystamps/workflows/geodetic_aps.py': '"""S03: local APS prediction and deformation-model refit on S02 control '
                                       'points."""\n'
                                       'from dataclasses import asdict\n'
                                       'import os\n'
                                       'from pathlib import Path\n'
                                       'import tempfile\n'
                                       'import shutil\n'
                                       'import h5py\n'
                                       'import numpy as np\n'
                                       'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, '
                                       'deformation_design, temporal_atmosphere_residual, predict_epoch\n'
                                       'from pystamps.runtime.resources import ResourceBudget\n'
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
                                       '        block=max(1,min(512,free//(128*t)))\n'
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
                                       '                    '
                                       'residual[:,i]=temporal_atmosphere_residual(y[i-a],dates,ref_epoch,A,config) '
                                       'if eligible[i] else np.nan\n'
                                       '            if np.any(np.isfinite(phase[:,ref]) & '
                                       "(np.abs(phase[:,ref])>1e-6)): raise ValueError('spatial reference phase "
                                       "must be zero')\n"
                                       '            if np.any(np.isfinite(phase[ref_epoch]) & '
                                       "(np.abs(phase[ref_epoch])>1e-6)): raise ValueError('temporal reference "
                                       "phase must be zero')\n"
                                       '            phase.flush(); residual.flush()\n'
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
                                       "                        aps_model='local differential ordinary kriging; "
                                       "leave target and reference out; fixed exponential covariance',\n"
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
                                           "        else: kw['type']=int if f.name in "
                                           "('neighbors','min_neighbors','temporal_min_samples','min_observations') "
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
 'pystamps/scatterers/emi.py': '"""Regularized EMI phase linking on normalized complex coherence.\n'
                               '\n'
                               'The Hermitian inverse-magnitude Hadamard matrix is solved at its smallest\n'
                               'algebraic eigenvalue. Shrinkage is explicit; non-positive-definite magnitude\n'
                               'matrices and degenerate solutions are rejected, not silently switched to EVD.\n'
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
                               '    if C.ndim!=2 or C.shape[0]!=C.shape[1] or len(C)<2 or not 0<=reference<len(C) '
                               'or not np.isfinite(regularization) or not 0<=regularization<1:\n'
                               "        raise ValueError('invalid EMI covariance, reference or shrinkage')\n"
                               '    if not np.isfinite(C).all() or not '
                               "np.allclose(C,C.conj().T,rtol=1e-8,atol=1e-10): raise ValueError('finite "
                               "Hermitian covariance required')\n"
                               '    diag=C.diagonal().real\n'
                               "    if np.any(diag<=0): raise ValueError('positive covariance diagonal "
                               "required')\n"
                               '    C=C/np.sqrt(diag[:,None]*diag[None,:]); lam=np.linalg.eigvalsh(C)\n'
                               "    if lam[0]<-1e-8*max(1.,lam[-1]): raise ValueError('covariance is not PSD')\n"
                               '    fraction=float(lam[-1]/lam.sum()); '
                               'nan=np.full(len(C),np.nan+1j*np.nan,dtype=np.complex64)\n'
                               '    R=(1-regularization)*C+regularization*np.eye(len(C)); mag=np.abs(R)\n'
                               '    try:\n'
                               '        inv=cho_solve(cho_factor(mag,lower=True),np.eye(len(C)))\n'
                               '    except np.linalg.LinAlgError: return EMIResult(nan,fraction,np.nan,np.nan,1)\n'
                               '    M=inv*R; M=(M+M.conj().T)/2\n'
                               '    eig,V=np.linalg.eigh(M); gap=float(eig[1]-eig[0]); v=V[:,0]; amp=np.abs(v)\n'
                               '    if gap<=1e-8*max(1.,np.max(np.abs(eig))) or np.any(amp<=1e-10): return '
                               'EMIResult(nan,fraction,gap,np.nan,2)\n'
                               '    z=v/amp; z=(z*z[reference].conj()).astype(np.complex64)\n'
                               '    return EMIResult(z,fraction,gap,phase_model_score(C,z),0)\n',
 'pystamps/quality/segmented.py': '"""Piecewise amplitude stability and per-epoch validity for calibrated MLI '
                                  'support.\n'
                                  '\n'
                                  'Detect adjacent-window log-amplitude median shifts, then compute normalized\n'
                                  'MAD within each regime. This is a deterministic change detector, not PELT or\n'
                                  'an independently calibrated statistical test. Missing/outlier epochs may be\n'
                                  'masked before S01; no missing phase is synthesized.\n'
                                  '"""\n'
                                  'from dataclasses import dataclass\n'
                                  'import numpy as np\n'
                                  '\n'
                                  '@dataclass(frozen=True,slots=True)\n'
                                  'class SegmentedQuality:\n'
                                  '    quality: np.ndarray\n'
                                  '    valid: np.ndarray\n'
                                  '    break_count: np.ndarray\n'
                                  '\n'
                                  '\n'
                                  'def '
                                  'segmented_amplitude_quality(amplitude,dates,*,window_epochs=8,log_shift=0.5,outlier_sigma=6.,min_segment=8,work_bytes=1024**3):\n'
                                  "    a=np.asarray(amplitude); d=np.asarray(dates,dtype='datetime64[D]')\n"
                                  '    if a.ndim!=2 or a.shape[1]!=len(d) or np.isnat(d).any() or '
                                  "np.any(np.diff(d).astype('i8')<=0): raise ValueError('amplitude requires "
                                  "chronological calibrated point/epoch axes')\n"
                                  '    if min(window_epochs,min_segment)<3 or not np.isfinite(log_shift) or '
                                  'log_shift<=0 or not np.isfinite(outlier_sigma) or outlier_sigma<=0:\n'
                                  "        raise ValueError('invalid amplitude segmentation parameters')\n"
                                  '    n,t=a.shape\n'
                                  "    if a.nbytes+n*t+64*n+128*t>work_bytes: raise MemoryError('amplitude "
                                  "quality arrays exceed work budget')\n"
                                  "    valid=np.isfinite(a)&(a>0); q=np.zeros(n); counts=np.zeros(n,'i4')\n"
                                  '    for i in range(n):\n'
                                  '        x=np.full(t,np.nan); x[valid[i]]=np.log(a[i,valid[i]])\n'
                                  '        candidates=[]\n'
                                  '        for j in range(window_epochs,t-window_epochs+1):\n'
                                  '            l=x[j-window_epochs:j]; r=x[j:j+window_epochs]\n'
                                  '            if np.isfinite(l).sum()<window_epochs//2+1 or '
                                  'np.isfinite(r).sum()<window_epochs//2+1: continue\n'
                                  '            gap=abs(np.nanmedian(r)-np.nanmedian(l))\n'
                                  '            if gap>=log_shift: candidates.append((gap,j))\n'
                                  '        breaks=[0,t]\n'
                                  '        for _,j in sorted(candidates,key=lambda v:(-v[0],v[1])):\n'
                                  '            if min(abs(j-k) for k in breaks)>=min_segment: breaks.append(j)\n'
                                  '        breaks.sort(); counts[i]=len(breaks)-2; disp=[]; weights=[]\n'
                                  '        for lo,hi in zip(breaks[:-1],breaks[1:]):\n'
                                  '            seg=x[lo:hi]; mask=np.isfinite(seg)\n'
                                  '            if mask.sum()<min_segment: valid[i,lo:hi]=False; continue\n'
                                  '            med=np.nanmedian(seg); mad=np.nanmedian(np.abs(seg-med)); '
                                  'lim=max(0.1,outlier_sigma*1.4826*mad)\n'
                                  '            ok=mask&(np.abs(seg-med)<=lim); valid[i,lo:hi]=ok\n'
                                  '            if ok.sum()>=min_segment:\n'
                                  '                z=a[i,lo:hi][ok]; v=np.median(z); '
                                  'disp.append(np.median(np.abs(z-v))/v); weights.append(ok.sum())\n'
                                  '            else: valid[i,lo:hi]=False\n'
                                  '        if weights: q[i]=valid[i].mean()/(1+np.average(disp,weights=weights))\n'
                                  '    return SegmentedQuality(q,valid,counts)\n',
 'tests/test_v2_s03.py': 'import numpy as np\n'
                         'import h5py\n'
                         'import pytest\n'
                         'from pystamps.corrections.atmosphere.geodetic_aps import '
                         'APSConfig,deformation_design,temporal_atmosphere_residual,predict_epoch,differential_prediction\n'
                         'from pystamps.scatterers.emi import link_emi\n'
                         'from pystamps.quality.segmented import segmented_amplitude_quality\n'
                         'from pystamps.runtime.resources import ResourceBudget\n'
                         '\n'
                         '\n'
                         'def cfg(**kw):\n'
                         '    return '
                         'APSConfig(**dict(range_m=3000.,sill_rad2=0.3,nugget_rad2=0.01,max_distance_m=10000.,neighbors=5,min_neighbors=3,min_observations=5,**kw))\n'
                         '\n'
                         '\n'
                         'def test_emi_known_phase_and_reference():\n'
                         '    p=np.array([0.,.5,-1.2,2.,-.3]); z=np.exp(1j*p); '
                         'M=.8**np.abs(np.subtract.outer(np.arange(len(z)),np.arange(len(z))))\n'
                         '    C=M*z[:,None]*z[None,:].conj()\n'
                         '    r=link_emi(C,reference=2,regularization=.1)\n'
                         '    assert r.status==0 and r.eigen_gap>0 and r.model_score>0.99999\n'
                         '    np.testing.assert_allclose(r.phasor,z*z[2].conj(),atol=1e-6)\n'
                         '    assert link_emi(np.eye(5),regularization=.1).status==2\n'
                         '    assert link_emi(np.ones((5,5)),regularization=0.).status==1\n'
                         '    assert link_emi(np.ones((5,5)),regularization=.1).status==0\n'
                         '\n'
                         '\n'
                         'def test_segmented_quality_and_outlier():\n'
                         '    rng=np.random.default_rng(42); t=48\n'
                         "    dates=np.datetime64('2020-01-01')+np.arange(t)*np.timedelta64(12,'D')\n"
                         '    a=np.exp(rng.normal(0,.01,(2,t))); a[0,24:]*=3; a[0,13]=30; a[1,8]=np.nan\n'
                         '    q=segmented_amplitude_quality(a,dates,window_epochs=6,min_segment=6)\n'
                         '    assert q.break_count[0]>=1 and not q.valid[0,13] and not q.valid[1,8]\n'
                         '    assert q.quality[0]>.7 and q.quality[1]>.9\n'
                         '\n'
                         '\n'
                         'def test_aps_protects_linear_seasonal_and_missing():\n'
                         "    dates=np.datetime64('2020-01-01')+np.arange(30)*np.timedelta64(24,'D'); ref=4; "
                         'c=cfg()\n'
                         "    A,names=deformation_design(dates,ref,'linear_annual'); y=A@np.array([.4,1.3,-.6]); "
                         'y[3]=np.nan\n'
                         '    r=temporal_atmosphere_residual(y,dates,ref,A,c)\n'
                         '    assert np.isnan(r[3]) and r[ref]==0 and np.nanmax(np.abs(r))<1e-10\n'
                         '\n'
                         '\n'
                         'def test_spatial_prediction_differential_variance_and_leaveout():\n'
                         '    '
                         'xy=np.array([[0,0],[100,100],[200,100],[300,100],[400,100],[500,100],[600,100]],float); '
                         'n=len(xy)\n'
                         '    y=np.linspace(0,1,n); c=cfg(); ok=np.ones(n,bool)\n'
                         '    p,v,count=predict_epoch(xy,y,ok,ok,0,c)\n'
                         '    assert p[0]==v[0]==0 and (count[1:]>=3).all() and (v[1:]>0).all()\n'
                         '    y[3]+=10000; y[0]+=10000\n'
                         '    p2,v2,_=predict_epoch(xy,y,ok,ok,0,c)\n'
                         '    assert p[3]==pytest.approx(p2[3]) and v[3]==pytest.approx(v2[3])\n'
                         '    a,b=differential_prediction(xy,y,xy[3],xy[0],[1,2,4,5],[1,2,4,5],c)\n'
                         '    a2,b2=differential_prediction(xy,y+500,xy[3],xy[0],[1,2,4,5],[1,2,4,5],c)\n'
                         '    assert a==pytest.approx(a2,abs=1e-8) and b==pytest.approx(b2)\n'
                         '\n'
                         '\n'
                         'def test_aps_hdf5_product(tmp_path):\n'
                         '    from pystamps.workflows.geodetic_aps import correct_geodetic_aps\n'
                         '    n=8; t=24; ref=2; '
                         "dates=np.datetime64('2020-01-01')+np.arange(t)*np.timedelta64(24,'D'); c=cfg()\n"
                         "    A,_=deformation_design(dates,ref,'linear_annual'); "
                         'p=np.column_stack((np.arange(n)*.1,np.arange(n)*.2,np.arange(n)*-.1)); y=p@A.T\n'
                         '    y[2,7]=np.nan; xy=np.column_stack((np.arange(n)*100.,np.zeros(n)))\n'
                         "    src=tmp_path/'network.h5'; out=tmp_path/'aps.h5'\n"
                         "    with h5py.File(src,'w') as f:\n"
                         '        '
                         "f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=.056,los_phase_sign=-1,xy_crs='EPSG:32650',reference_height_m=0.)\n"
                         '        for k,z in '
                         "dict(dates=dates.astype('S10'),point_ids=np.arange(n),xy_m=xy,radar_rows=np.arange(n),radar_cols=np.zeros(n,int),node_model_flag=np.zeros(n,'u1'),node_parameters=np.zeros((n,2)),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=y).items(): "
                         'f.create_dataset(k,data=z)\n'
                         '    correct_geodetic_aps(src,out,config=c,budget=ResourceBudget(1,64*1024**2))\n'
                         '    with h5py.File(out) as f:\n'
                         "        assert f.attrs['schema']=='pystamps.geodetic_aps.v1'; assert "
                         "np.isnan(f['aps_corrected_phase_rad'][2,7]); assert "
                         "np.nanmax(np.abs(f['aps_rad'][:]))<1e-9\n"
                         '        '
                         "np.testing.assert_allclose(f['aps_corrected_los_mm'][:],y*(-.056*1000/(4*np.pi)),atol=1e-9,equal_nan=True)\n"
                         '        '
                         "np.testing.assert_allclose(f['deformation_model_parameters_mm'][:],p*(-.056*1000/(4*np.pi)),atol=1e-9)\n"
                         '\n'
                         '\n'
                         'def test_aps_managed_dependency(tmp_path):\n'
                         '    from pystamps.workflows.application import '
                         'task_args,select_steps,DEPS,APS,NETWORK,_validate_research_argv\n'
                         "    assert select_steps('geodetic-psi')[-1]==APS and DEPS[APS]==(NETWORK,)\n"
                         '    '
                         "raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5','method':'local_differential_kriging','range_m':1000.,'sill_rad2':.3,'nugget_rad2':.01,'max_distance_m':3000.},'adaptive_resources':{'work_mib':128}}\n"
                         "    argv,inputs,out=task_args(raw,APS,tmp_path,tmp_path,tmp_path/'gamma')\n"
                         "    assert argv[0]=='geodetic-aps' and inputs==[tmp_path/'net.h5'] and "
                         "out==tmp_path/'aps.h5'\n"
                         '    _validate_research_argv(argv)\n'
                         '\n'
                         '\n'
                         'def test_emi_ds_product(tmp_path):\n'
                         '    from types import SimpleNamespace\n'
                         '    from pystamps.workflows.ds_gamma import link_gamma_targets\n'
                         "    dates=np.datetime64('2020-01-01')+np.arange(5)*np.timedelta64(12,'D')\n"
                         "    z=np.exp(1j*np.array([0.,.5,-1.,2.,.2])).astype('c8')\n"
                         '    class Reader:\n'
                         "        shape=(8,8); dtype=np.dtype('complex64')\n"
                         '        def __init__(self,j): self.j=j\n'
                         "        def read(self,w): return np.full((w.height,w.width),z[self.j],dtype='c8')\n"
                         '    '
                         'p=SimpleNamespace(network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates)),rslc=Reader)\n'
                         '    '
                         "out=link_gamma_targets(p,np.array([2,4]),np.array([2,4]),tmp_path/'ds.h5',phase_aligned=True,max_ks=.2,radius=1,min_samples=4,reference=1,backend='python',estimator='emi',budget=ResourceBudget(1,64*1024**2))\n"
                         '    with h5py.File(out) as f:\n'
                         "        assert 'EMI' in f.attrs['estimator'] and np.all(f['link_status'][:]==0)\n"
                         '        '
                         "np.testing.assert_allclose(f['phasor'][:],np.tile(z*z[1].conj(),(2,1)),atol=1e-6)\n"
                         "        assert np.all(f['phase_model_score'][:]>0.99999)\n"
                         '\n'
                         '\n'
                         'def test_emi_managed_arguments(tmp_path):\n'
                         '    from pystamps.workflows.application import DS, task_args, _validate_research_argv\n'
                         '    '
                         "raw={'ds':{'method':'emi_ks','input':'points.npz','output':'ds.h5','phase_aligned':True,'max_ks':.2,'reference_epoch':0,'emi_regularization':.15},'adaptive_resources':{'work_mib':128}}\n"
                         "    argv,_,_=task_args(raw,DS,tmp_path,tmp_path,tmp_path/'gamma')\n"
                         "    assert argv[argv.index('--estimator')+1]=='emi' and "
                         "argv[argv.index('--emi-regularization')+1]=='0.15'\n"
                         '    _validate_research_argv(argv)\n'}

def replace_once(src,old,new,path):
    if src.count(old)!=1: raise RuntimeError(f'{path}: expected one anchor: {old[:120]!r}, got {src.count(old)}')
    return src.replace(old,new,1)

def patch_application(src):
    path='pystamps/workflows/application.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep("NETWORK = 'network.adjust'\n", "NETWORK = 'network.adjust'\nAPS = 'corrections.aps'\nfrom pystamps.workflows.geodetic_aps_cli import OPTIONS as APS_OPTIONS, REQUIRED as APS_REQUIRED\n")
    rep("'geodetic-psi': (GEODETIC, NETWORK)}","'geodetic-psi': (GEODETIC, NETWORK, APS)}")
    rep('NETWORK: (GEODETIC,)}','NETWORK: (GEODETIC,), APS: (NETWORK,)}')
    rep("NETWORK:'network_adjustment'}","NETWORK:'network_adjustment', APS:'geodetic_aps'}")
    rep("NETWORK:'geodetic-network'}","NETWORK:'geodetic-network', APS:'geodetic-aps'}")
    rep("NETWORK:('integer_consensus_gls',)}","NETWORK:('integer_consensus_gls',), APS:('local_differential_kriging',)}")
    rep("DS:('evd_ks',)","DS:('evd_ks','emi_ks')")
    rep('    NETWORK: NETWORK_OPTIONS,','    NETWORK: NETWORK_OPTIONS,\n    APS: APS_OPTIONS,')
    rep('    NETWORK: NETWORK_REQUIRED,','    NETWORK: NETWORK_REQUIRED,\n    APS: APS_REQUIRED,')
    rep("'reference_epoch','tile_size','backend'),","'reference_epoch','tile_size','backend','emi_regularization'),")
    rep("'adaptive_resources','control','ds','hybrid','geodetic','network_adjustment'}","'adaptive_resources','control','ds','hybrid','geodetic','network_adjustment','geodetic_aps'}")
    rep("if task==NETWORK and opts.get('input') is not None:","if task in (NETWORK,APS) and opts.get('input') is not None:")
    rep("raise ValueError('network_adjustment uses geodetic.output; do not specify input')","raise ValueError(f'{section} uses its upstream output; do not specify input')")
    rep("if task==NETWORK else ('input','output',*REQUIRED[task])","if task in (NETWORK,APS) else ('input','output',*REQUIRED[task])")
    rep("input_path=task_output(raw,GEODETIC,work) if task==NETWORK else _absolute(opts['input'],base)","input_path=task_output(raw,DEPS[task][0],work) if task in (NETWORK,APS) else _absolute(opts['input'],base)")
    rep("if task==NETWORK:\n        args=[COMMANDS[task],'--arcs',str(input_path),'--output',str(output)]","if task in (NETWORK,APS):\n        args=[COMMANDS[task],'--arcs' if task==NETWORK else '--network',str(input_path),'--output',str(output)]")
    rep("    if task==CONTROL:\n        args.extend(('--parameter-method',opts['method']))","    if task==CONTROL:\n        args.extend(('--parameter-method',opts['method']))\n    if task==DS:\n        args.extend(('--estimator', 'emi' if opts['method']=='emi_ks' else 'evd'))")
    rep('(CONTROL,DS,FUSE,GEODETIC,NETWORK) if t in required','(CONTROL,DS,FUSE,GEODETIC,NETWORK,APS) if t in required')
    rep('if t!=NETWORK}', 'if t not in (NETWORK,APS)}')
    rep('if t!=NETWORK and not inputs[0].is_file()', 'if t not in (NETWORK,APS) and not inputs[0].is_file()')
    rep("REQUIRED[task] if task==NETWORK else ('input',*REQUIRED[task])","REQUIRED[task] if task in (NETWORK,APS) else ('input',*REQUIRED[task])")
    return src

def patch_adaptive(src):
    path='pystamps/workflows/adaptive_cli.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep('    register_network_commands(subparsers)\n','    register_network_commands(subparsers)\n    from pystamps.workflows.geodetic_aps_cli import register_aps_commands\n    register_aps_commands(subparsers)\n')
    rep("    p.add_argument('--backend', choices=('auto','python','native'), default='auto')", "    p.add_argument('--backend', choices=('auto','python','native'), default='auto')\n    p.add_argument('--estimator',choices=('evd','emi'),default='evd')\n    p.add_argument('--emi-regularization',type=float,default=0.1)")
    rep('def run_adaptive_command(args):\n','def run_adaptive_command(args):\n    if args.command==\'geodetic-aps\':\n        from pystamps.workflows.geodetic_aps_cli import run_aps_command\n        return run_aps_command(args)\n')
    rep("backend=args.backend,budget=budget,amplitude_scale=inp['amplitude_scale'] if 'amplitude_scale' in inp else None)","backend=args.backend,budget=budget,amplitude_scale=inp['amplitude_scale'] if 'amplitude_scale' in inp else None,\n                estimator=getattr(args,'estimator','evd'),emi_regularization=getattr(args,'emi_regularization',0.1))")
    return src

def patch_cli(src):
    return replace_once(src,'    if args.command in {"control-estimate", "ds-link", "geodetic-arcs", "geodetic-network"}:','    if args.command in {"control-estimate", "ds-link", "geodetic-arcs", "geodetic-network", "geodetic-aps"}:','pystamps/cli.py')

def patch_ds(src):
    path='pystamps/workflows/ds_gamma.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep('from pystamps.scatterers.phase_linking import link_covariance\n','from pystamps.scatterers.phase_linking import link_covariance\nfrom pystamps.scatterers.emi import link_emi,phase_model_score\n')
    rep("backend='auto', budget=None, amplitude_scale=None):","backend='auto', budget=None, amplitude_scale=None, estimator='evd', emi_regularization=0.1):")
    rep('    budget = budget or ResourceBudget.detect()','    if estimator not in (\'evd\',\'emi\') or not np.isfinite(emi_regularization) or not 0<=emi_regularization<1:\n        raise ValueError(\'invalid phase-linking estimator or EMI regularization\')\n    budget = budget or ResourceBudget.detect()')
    rep('reserve=256*t*t+160*(2*radius+1)**2*t+64*len(rows)','reserve=512*t*t+160*(2*radius+1)**2*t+80*len(rows)')
    rep("estimator='coherence EVD; KS effect-size selection',tile_size=tile)","estimator=f'coherence {estimator.upper()}; KS effect-size selection',tile_size=tile,\n                emi_regularization=emi_regularization if estimator=='emi' else 0.,\n                gap_definition='smallest EMI eigenvalue gap' if estimator=='emi' else 'largest coherence eigenvalue gap',\n                status_codes='0: accepted; 1: non-PD magnitude matrix; 2: degenerate phase estimate; 3: insufficient SHP')")
    rep("            gap=f.create_dataset('eigen_gap',shape=(len(rows),),dtype='float64',fillvalue=np.nan)","            gap=f.create_dataset('eigen_gap',shape=(len(rows),),dtype='float64',fillvalue=np.nan)\n            model_score=f.create_dataset('phase_model_score',shape=(len(rows),),dtype='float64',fillvalue=np.nan)\n            status=f.create_dataset('link_status',shape=(len(rows),),dtype='u1',fillvalue=3)")
    rep('c_out=np.zeros(len(ids),dtype=np.int32); f_out=np.full(len(ids),np.nan); g_out=f_out.copy()','c_out=np.zeros(len(ids),dtype=np.int32); f_out=np.full(len(ids),np.nan); g_out=f_out.copy(); score_out=f_out.copy(); status_out=np.full(len(ids),3,dtype=np.uint8)')
    rep('                    result=link_covariance(cov[None,:,:],reference=reference,budget=sub)\n                    z_out[q]=result.phasor[0]; f_out[q]=result.dominant_fraction[0]; g_out[q]=result.eigen_gap[0]\n                ph[ids]=z_out; count[ids]=c_out; frac[ids]=f_out; gap[ids]=g_out', '''                    if estimator=='emi':
                        result=link_emi(cov,reference=reference,regularization=emi_regularization)
                        z_out[q]=result.phasor; f_out[q]=result.dominant_fraction; g_out[q]=result.eigen_gap
                        score_out[q]=result.model_score; status_out[q]=result.status
                    else:
                        result=link_covariance(cov[None,:,:],reference=reference,budget=sub)
                        z_out[q]=result.phasor[0]; f_out[q]=result.dominant_fraction[0]; g_out[q]=result.eigen_gap[0]
                        diag=cov.diagonal().real
                        score_out[q]=phase_model_score(cov/np.sqrt(diag[:,None]*diag[None,:]),z_out[q])
                        status_out[q]=0 if np.isfinite(z_out[q]).all() else 2
                ph[ids]=z_out; count[ids]=c_out; frac[ids]=f_out; gap[ids]=g_out
                model_score[ids]=score_out; status[ids]=status_out''')
    return src

def patch_arc(src):
    path='pystamps/workflows/geodetic_arcs.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep('neighbors=6, per_cell=4, min_quality=0., budget=None, scratch_dir=None):','neighbors=6, per_cell=4, min_quality=0., budget=None, scratch_dir=None,\n         epoch_valid=None, amplitude_break_count=None, quality_source="external"):')
    rep('    dates=project.network.acquisitions.dates; pairs=project.network.pairs; t=len(pairs)','    dates=project.network.acquisitions.dates; pairs=project.network.pairs; t=len(pairs)\n    if epoch_valid is not None:\n        epoch_valid=np.asarray(epoch_valid)\n        if epoch_valid.shape!=(n,len(dates)) or epoch_valid.dtype.kind!=\'b\': raise ValueError(\'amplitude validity must align to point/epoch axes\')\n    if amplitude_break_count is not None and np.shape(amplitude_break_count)!=(n,): raise ValueError(\'amplitude break counts must align to points\')')
    rep('reserve=192*n+256*nr+96*m+80*t*t+256*t','reserve=192*n+256*nr+96*m+80*t*t+256*t+(epoch_valid.nbytes if epoch_valid is not None else 0)')
    rep('                    ok=np.isfinite(z)&np.isfinite(amp)&(amp>0)','                    ok=np.isfinite(z)&np.isfinite(amp)&(amp>0)\n                    if epoch_valid is not None:\n                        i0,i1=pairs[j]; ordered_ids=ids[order]\n                        ok &= epoch_valid[ordered_ids,i0]&epoch_valid[ordered_ids,i1]')
    rep("                    bn=min(nr,256)","                    f.attrs['quality_source']=quality_source\n                    if amplitude_break_count is not None: f.create_dataset('amplitude_break_count',data=np.asarray(amplitude_break_count)[ids])\n                    if epoch_valid is not None: f.create_dataset('amplitude_epoch_valid',data=epoch_valid[ids],chunks=(min(nr,256),len(dates)))\n                    bn=min(nr,256)")
    return src

def patch_arc_cli(src):
    path='pystamps/workflows/geodetic_cli.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep("'cell_m','reference_point_id','max_arc_m','neighbors','per_cell','min_quality','epoch_sigma_rad','ifg_sigma_rad','scratch_dir',*FIT_OPTIONS)","'cell_m','reference_point_id','max_arc_m','neighbors','per_cell','min_quality','epoch_sigma_rad','ifg_sigma_rad','scratch_dir',\n         'quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment',*FIT_OPTIONS)")
    rep("    p.add_argument('--min-quality',type=float,default=0.)", "    p.add_argument('--min-quality',type=float,default=0.)\n    p.add_argument('--quality-method',choices=('external','segmented_amplitude'),default='external')\n    p.add_argument('--amplitude-window-epochs',type=int,default=8)\n    p.add_argument('--amplitude-log-shift',type=float,default=0.5)\n    p.add_argument('--amplitude-outlier-sigma',type=float,default=6.)\n    p.add_argument('--amplitude-min-segment',type=int,default=8)")
    rep("        options={k:getattr(args,k) for k in OPTIONS if k not in FIT_OPTIONS}", "        quality_keys=('quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment')\n        options={k:getattr(args,k) for k in OPTIONS if k not in FIT_OPTIONS and k not in quality_keys}\n        method=getattr(args,'quality_method','external'); quality=inp['quality'] if method=='external' else None\n        if method=='segmented_amplitude':\n            from pystamps.quality.segmented import segmented_amplitude_quality\n            q=segmented_amplitude_quality(inp['amplitude'],project.network.acquisitions.dates,window_epochs=args.amplitude_window_epochs,\n                log_shift=args.amplitude_log_shift,outlier_sigma=args.amplitude_outlier_sigma,min_segment=args.amplitude_min_segment,work_bytes=budget.work_bytes)\n            quality=q.quality; options.update(epoch_valid=q.valid,amplitude_break_count=q.break_count,quality_source=method)")
    rep("project,inp['rows'],inp['cols'],inp['xy_m'],inp['quality'],args.output,", "project,inp['rows'],inp['cols'],inp['xy_m'],quality,args.output,")
    return src

def patch_test1(src):
    return replace_once(src,"assert select_steps('geodetic-psi')==(GEODETIC,'network.adjust')","assert select_steps('geodetic-psi')==(GEODETIC,'network.adjust','corrections.aps')",'tests/test_v2_geodetic.py')
def patch_test2(src):
    return replace_once(src,"assert select_steps('geodetic-psi')==(GEODETIC,NETWORK)","assert select_steps('geodetic-psi')==(GEODETIC,NETWORK,'corrections.aps')",'tests/test_v2_geodetic_network.py')

PATCHERS={'pystamps/workflows/application.py':patch_application,'pystamps/workflows/adaptive_cli.py':patch_adaptive,'pystamps/cli.py':patch_cli,'pystamps/workflows/ds_gamma.py':patch_ds,'pystamps/workflows/geodetic_arcs.py':patch_arc,'pystamps/workflows/geodetic_cli.py':patch_arc_cli,'tests/test_v2_geodetic.py':patch_test1,'tests/test_v2_geodetic_network.py':patch_test2}

def patch_yaml(src):
    p='pystamps/data/production.yaml'
    src=replace_once(src,'method: evd_ks                   # implemented: KS selection + EVD only','method: evd_ks                   # evd_ks | emi_ks',p)
    src=replace_once(src,'  backend: auto                    # auto | python | native (KS kernel)','  backend: auto                    # auto | python | native (KS kernel)\n  emi_regularization: 0.1          # [0,1); used only by EMI',p)
    src=replace_once(src,'  min_quality: 0.0\n  epoch_sigma_rad: null','  min_quality: 0.0\n  quality_method: external         # external | segmented_amplitude (calibrated NPZ amplitude)\n  amplitude_window_epochs: 8\n  amplitude_log_shift: 0.5\n  amplitude_outlier_sigma: 6.0\n  amplitude_min_segment: 8\n  epoch_sigma_rad: null',p)
    return src.rstrip()+'\n\n'+TEMPLATE

PATCHERS['pystamps/data/production.yaml']=patch_yaml
TEMPLATE='''# S03: consumes network_adjustment.output; no independent NPZ.
# Specify calibrated spatial covariance in radians squared for relative APS.
geodetic_aps:
  method: local_differential_kriging
  output: research/geodetic_aps.h5
  range_m: null                   # exponential covariance range
  sill_rad2: null
  nugget_rad2: null               # positive observation noise variance
  max_distance_m: null
  neighbors: 24
  min_neighbors: 4
  smooth_days: 180.0              # Gaussian sigma for slow residual on actual dates
  temporal_min_samples: 4
  deformation_model: linear_annual # linear | linear_annual | quadratic_annual
  min_observations: 12
  anchor_policy: all_estimable    # all_estimable | unflagged
  scratch_dir: null
'''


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
    writes[path]=(root/path).read_text(encoding='utf-8').rstrip()+"\n\n## S03: geodetic APS and phase linking\n\nThe research `geodetic-psi` profile adds `corrections.aps`. Optional segmented amplitude quality and regularized EMI are configurable. See [S03](docs/V2_S03_APS_EMI.md) for phase datum, uncertainty and input requirements.\n"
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
    logs=root.parent/('pystamps-v2-s03-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s03.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s03-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psi}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-aps','--help'],logs/'geodetic-help.log',env)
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
        subprocess.run(['git','commit','-m','feat: add geodetic APS correction, segmented scatterer quality and regularized EMI'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] PS/DS observation-support alignment, joint densification and independent validation; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
