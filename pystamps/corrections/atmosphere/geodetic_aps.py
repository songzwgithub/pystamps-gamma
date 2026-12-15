"""Local differential ordinary kriging for a temporally referenced APS field.

Exponential covariance, fixed or pooled robust calibration. Leave the target
and reference out of samples. Joint difference weights sum to zero, so a
common reference error cancels. Variance is conditional on the
spatial covariance model, not total time-series or deformation uncertainty.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree, distance

@dataclass(frozen=True, slots=True)
class APSConfig:
    range_m: float
    sill_rad2: float
    nugget_rad2: float
    max_distance_m: float
    neighbors: int = 24
    min_neighbors: int = 4
    smooth_days: float = 180.0
    temporal_min_samples: int = 4
    deformation_model: str = 'linear_annual'
    min_observations: int = 12
    anchor_policy: str = 'all_estimable'
    kriging_solver: str = 'joint'
    covariance_method: str = 'fixed'
    variogram_max_points: int = 256
    variogram_max_epochs: int = 64
    variogram_bins: int = 12

    def __post_init__(self):
        if any(not np.isfinite(x) or x <= 0 for x in (self.range_m,self.sill_rad2,self.nugget_rad2,self.max_distance_m,self.smooth_days)):
            raise ValueError('positive finite APS covariance, search radius and temporal bandwidth required')
        if not (2 <= self.min_neighbors <= self.neighbors <= 128 and self.temporal_min_samples >= 2 and self.min_observations >= 3):
            raise ValueError('invalid APS neighborhood or temporal support')
        if self.deformation_model not in ('linear','linear_annual','quadratic_annual') or self.anchor_policy not in ('all_estimable','unflagged'):
            raise ValueError('unsupported APS model or anchor policy')
        if self.kriging_solver not in ('joint','separate') or self.covariance_method not in ('fixed','pooled_robust'):
            raise ValueError('unsupported APS covariance or kriging solver')
        if any(not isinstance(x,(int,np.integer)) or isinstance(x,(bool,np.bool_)) for x in (self.variogram_max_points,self.variogram_max_epochs,self.variogram_bins)) or not 16<=self.variogram_max_points<=1024 or not 4<=self.variogram_max_epochs<=256 or not 6<=self.variogram_bins<=32:
            raise ValueError('invalid variogram sampling limits')


def deformation_design(dates, reference, model):
    from pystamps.deformation.models import time_design
    A,names=time_design(dates,reference_date=dates[reference],linear=True,
                         quadratic=model=='quadratic_annual',annual=model!='linear',intercept=False)
    return A-A[reference],names


def temporal_atmosphere_residual(y, dates, reference, A, config):
    """Protect chosen deformation basis plus slow residual; no interpolation of missing data."""
    y=np.asarray(y,dtype=float); dates=np.asarray(dates,dtype='datetime64[D]')
    good=np.isfinite(y); good[reference]=False
    out=np.full_like(y,np.nan)
    if not np.isfinite(y[reference]) or abs(y[reference])>1e-6 or good.sum()<max(config.min_observations,A.shape[1]+1):
        return out
    design=A[good]
    if np.linalg.matrix_rank(design)!=A.shape[1]: return out
    p=np.linalg.lstsq(design,y[good],rcond=None)[0]
    residual=y-A@p
    # Evaluate Gaussian local-linear smoother on actual dates, with no extrapolation.
    day=(dates-dates[reference]).astype('int64').astype(float)
    ix=np.flatnonzero(np.isfinite(residual)); smooth=np.full_like(y,np.nan)
    for i in ix:
        dx=day[ix]-day[i]; use=np.abs(dx)<=3*config.smooth_days
        if use.sum()<config.temporal_min_samples: continue
        d=dx[use]/config.smooth_days; w=np.exp(-0.5*d*d); B=np.column_stack((np.ones(len(d)),d))
        BW=B*np.sqrt(w[:,None]); yy=residual[ix[use]]*np.sqrt(w)
        if np.linalg.matrix_rank(BW)<2: continue
        smooth[i]=np.linalg.lstsq(BW,yy,rcond=None)[0][0]
    high=residual-smooth
    if np.isfinite(high[reference]):
        out=high-high[reference]; out[reference]=0.
    return out


def _weights(xy, target, cfg):
    K=cfg.sill_rad2*np.exp(-distance.cdist(xy,xy)/cfg.range_m)
    K.flat[::len(xy)+1]+=cfg.nugget_rad2
    k=cfg.sill_rad2*np.exp(-np.linalg.norm(xy-target,axis=1)/cfg.range_m)
    u=cho_solve(cho_factor(K,lower=True),np.column_stack((k,np.ones(len(xy)))))
    return u[:,0]+u[:,1]*(1-u[:,0].sum())/u[:,1].sum()


def differential_prediction(xy, values, target, reference, target_ids, reference_ids, cfg):
    """Predict target-reference latent field and conditional error variance."""
    it=np.asarray(target_ids,dtype=int); ir=np.asarray(reference_ids,dtype=int)
    ids,inv=np.unique(np.r_[it,ir],return_inverse=True)
    X=xy[ids]
    K=cfg.sill_rad2*np.exp(-distance.cdist(X,X)/cfg.range_m); K.flat[::len(ids)+1]+=cfg.nugget_rad2
    c=cfg.sill_rad2*(np.exp(-np.linalg.norm(X-target,axis=1)/cfg.range_m)-np.exp(-np.linalg.norm(X-reference,axis=1)/cfg.range_m))
    if cfg.kriging_solver=='joint':
        # Minimize w.T K w - 2 w.T c subject to sum(w)=0.
        # A joint union of both local neighborhoods admits the separate
        # predictor as a feasible point, so its modeled variance cannot increase.
        u=cho_solve(cho_factor(K,lower=True),np.column_stack((c,np.ones(len(ids)))))
        w=u[:,0]-u[:,1]*(u[:,0].sum()/u[:,1].sum())
    else:
        wt=_weights(xy[it],target,cfg); wr=_weights(xy[ir],reference,cfg)
        w=np.zeros(len(ids)); np.add.at(w,inv,np.r_[wt,-wr])
    prior=2*cfg.sill_rad2*(-np.expm1(-np.linalg.norm(target-reference)/cfg.range_m))
    variance=prior-2*w@c+w@K@w
    if variance < -1e-8*cfg.sill_rad2: raise ArithmeticError('negative conditional kriging variance')
    return float(w@values[ids]),max(0.,float(variance))


def predict_epoch(xy, residual, eligible, observed, reference, cfg, *, workers=1, block=512):
    xy=np.asarray(xy,dtype=float); residual=np.asarray(residual,dtype=float)
    ids=np.flatnonzero(eligible & np.isfinite(residual)); ids=ids[ids!=reference]
    n=len(xy); pred=np.full(n,np.nan); var=pred.copy(); count=np.zeros(n,dtype='i4')
    if observed[reference]: pred[reference]=var[reference]=0.
    if not observed[reference] or len(ids)<cfg.min_neighbors: return pred,var,count
    tree=cKDTree(xy[ids]); k=min(len(ids),cfg.neighbors+1)
    def query(points):
        d,j=tree.query(points,k=k,distance_upper_bound=cfg.max_distance_m,workers=workers)
        return np.atleast_2d(d),np.atleast_2d(j)
    d,j=query(xy[reference]); ir=ids[j[0,np.isfinite(d[0])]]
    if len(ir)<cfg.min_neighbors: return pred,var,count
    targets=np.flatnonzero(observed); targets=targets[targets!=reference]
    for a in range(0,len(targets),block):
        ii=targets[a:a+block]; d,j=query(xy[ii])
        for p,dd,jj in zip(ii,d,j):
            it=ids[jj[np.isfinite(dd)]]; it=it[it!=p][:cfg.neighbors]
            # Leave target out of BOTH predictors, not just its local neighborhood.
            irp=ir[ir!=p][:cfg.neighbors]
            if len(irp)<cfg.min_neighbors or len(it)<cfg.min_neighbors: continue
            pred[p],var[p]=differential_prediction(xy,residual,xy[p],xy[reference],it,irp,cfg)
            count[p]=min(len(it),len(irp))
    return pred,var,count
