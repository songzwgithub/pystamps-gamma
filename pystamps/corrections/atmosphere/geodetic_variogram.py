"""Bounded pooled robust exponential residual semivariogram calibration.

The median squared pair difference, scaled for a Gaussian marginal, is
robust to outlying residuals. Use equal temporal weighting of per-epoch bin
estimates. Pair counts are support diagnostics, not independent samples.
Reject unsupported or poorly identifiable fits rather than silently fall
back to the initial parameters. This estimates a residual-field model, not
an independently validated APS-only covariance.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

@dataclass(frozen=True,slots=True)
class VariogramFit:
    range_m: float
    sill_rad2: float
    nugget_rad2: float
    condition: float
    distance_m: np.ndarray
    semivariance_rad2: np.ndarray
    count: np.ndarray
    sample_points: int
    sample_epochs: int


def fit_pooled_variogram(xy,residual,eligible,reference_epoch,cfg,*,work_bytes=64*1024**2):
    xy=np.asarray(xy,dtype=float); eligible=np.asarray(eligible,dtype=bool)
    t,n=residual.shape
    if xy.shape!=(n,2) or eligible.shape!=(n,) or not np.isfinite(xy).all() or not 0<=reference_epoch<t: raise ValueError('invalid variogram axes')
    ids=np.flatnonzero(eligible); rng=np.random.default_rng(42)
    if len(ids)<16: raise ValueError('at least 16 eligible APS controls needed for pooled calibration')
    if len(ids)>cfg.variogram_max_points: ids=np.sort(rng.choice(ids,cfg.variogram_max_points,replace=False))
    epochs=np.flatnonzero(np.arange(t)!=reference_epoch)
    if len(epochs)>cfg.variogram_max_epochs: epochs=np.sort(rng.choice(epochs,cfg.variogram_max_epochs,replace=False))
    if len(epochs)<4: raise ValueError('at least four nonreference epochs needed for calibration')
    if 128*len(ids)*(len(ids)-1)//2+64*n>work_bytes: raise MemoryError('variogram sample exceeds working budget')
    u,v=np.triu_indices(len(ids),1); dist=np.linalg.norm(xy[ids[u]]-xy[ids[v]],axis=1)
    usable=(dist>0)&(dist<=cfg.max_distance_m)
    if usable.sum()<96: raise ValueError('insufficient spatial pair support for variogram')
    u,v,dist=u[usable],v[usable],dist[usable]
    # Log-distance bins preserve short lags needed to separate nugget and sill.
    edges=np.geomspace(max(dist.min(),np.quantile(dist,.001)),dist.max(),cfg.variogram_bins+1)
    code=np.clip(np.searchsorted(edges,dist,side='right')-1,0,cfg.variogram_bins-1)
    bins=[b for k in range(cfg.variogram_bins) if len(b:=np.flatnonzero(code==k))>=16]
    meddist=np.asarray([np.median(dist[b]) for b in bins]); samples=np.full((len(epochs),len(bins)),np.nan); counts=np.zeros(len(bins),dtype=np.int64)
    for i,j in enumerate(epochs):
        z=np.asarray(residual[j,ids],dtype=float); dd=z[v]-z[u]
        for k,b in enumerate(bins):
            x=dd[b]; x=x[np.isfinite(x)]
            if len(x)>=16:
                samples[i,k]=np.median(x*x)/(2*.4549364231195727); counts[k]+=len(x)
    good=(np.isfinite(samples).sum(axis=0)>=4)&(counts>=64)
    x=meddist[good]; y=np.array([np.median(z[np.isfinite(z)]) for z in samples[:,good].T]); count=counts[good]
    if len(x)<6 or len(np.unique(x))<6 or x.max()/x.min()<2 or not np.isfinite(y).all() or np.max(y)<=1e-12: raise ValueError('variogram has insufficient distinct lags or nonzero variance')
    amp=float(np.max(y)); lower=np.array([x.min()*.1,amp*1e-6,amp*1e-6]); upper=np.array([x.max()*10,amp*20,amp*20])
    def model(p):
        a,s,nug=np.exp(p); return nug+s*(-np.expm1(-x/a))
    lo,hi=np.log(lower),np.log(upper); initial=np.clip(np.log([cfg.range_m,cfg.sill_rad2,cfg.nugget_rad2]),lo+1e-6,hi-1e-6)
    # Fit log semivariances to balance short and long lag scales; no zero logs.
    target=np.log(np.maximum(y,amp*1e-8)); f=least_squares(lambda p:np.log(model(p))-target,initial,bounds=(lo,hi),loss='soft_l1',f_scale=.2,max_nfev=1000)
    s=np.linalg.svd(f.jac,compute_uv=False); cond=float(s[0]/s[-1]) if s[-1]>0 else np.inf
    a,sill,nug=np.exp(f.x)
    if not f.success or not np.isfinite(cond) or cond>1e4 or a<x.min()*.25 or a>x.max()*2 or np.any(np.isclose(f.x,lo,atol=1e-5,rtol=0)) or np.any(np.isclose(f.x,hi,atol=1e-5,rtol=0)):
        raise ValueError('pooled exponential variogram is poorly identifiable; use calibrated fixed covariance')
    return VariogramFit(float(a),float(sill),float(nug),cond,x,y,count,len(ids),len(epochs))
