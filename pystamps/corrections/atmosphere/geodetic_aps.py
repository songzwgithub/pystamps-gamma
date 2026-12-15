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
from collections import OrderedDict
from scipy.sparse import csr_matrix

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


def differential_weights(xy, target, reference, target_ids, reference_ids, cfg):
    """Weights on the union of both neighborhoods, independent of phase values."""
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
    return ids,w,max(0.,float(variance))


def differential_prediction(xy, values, target, reference, target_ids, reference_ids, cfg):
    ids,w,var=differential_weights(xy,target,reference,target_ids,reference_ids,cfg)
    return float(w@values[ids]),var


class SpatialAPSProjector:
    """Exact local predictor, cached by complete anchor/target observation masks.

    Coordinates, eligibility and covariance are fixed for the lifetime of this
    object. A different finite mask always triggers new neighborhood selection.
    Sparse weights never exceed the declared cache budget. Oversized patterns
    use the original streaming prediction instead. No phase data are cached.
    """
    def __init__(self,anchor_xy,eligible,target_xy,ref_xy,cfg,*,reference_index=None,
                 cache_bytes=0,workers=1,block=512):
        self.xy=np.array(anchor_xy,dtype=float,copy=True)
        self.targets=self.xy if reference_index is not None else np.array(target_xy,dtype=float,copy=True)
        self.eligible=np.array(eligible,dtype=bool,copy=True)
        self.ref=np.array(ref_xy,dtype=float,copy=True); self.cfg=cfg; self.ri=reference_index
        if self.xy.ndim!=2 or self.xy.shape[1]!=2 or self.targets.ndim!=2 or self.targets.shape[1]!=2 or self.eligible.shape!=(len(self.xy),) or self.ref.shape!=(2,) or not np.isfinite(self.xy).all() or not np.isfinite(self.targets).all() or not np.isfinite(self.ref).all():
            raise ValueError('invalid APS geometry or eligibility')
        if reference_index is not None:
            if not 0<=reference_index<len(self.xy) or not np.array_equal(self.ref,self.xy[reference_index]): raise ValueError('invalid reference')
            self.eligible[reference_index]=False
        if type(cache_bytes) is not int or cache_bytes<0 or workers<1 or block<1: raise ValueError('invalid spatial APS resource limits')
        self.cache_bytes=cache_bytes; self.workers=workers; self.block=block
        self.cache=OrderedDict(); self.bytes=0; self.hits=0; self.misses=0; self.streamed=0

    def _rows(self,ids,observed):
        cfg=self.cfg; ri=self.ri
        if ri is not None and observed[ri]: yield ri,np.empty(0,dtype=int),np.empty(0),0.,0
        if (ri is not None and not observed[ri]) or len(ids)<cfg.min_neighbors: return
        tree=cKDTree(self.xy[ids]); k=min(len(ids),cfg.neighbors+(ri is not None))
        d,j=tree.query(self.ref,k=k,distance_upper_bound=cfg.max_distance_m,workers=self.workers)
        ir=ids[np.asarray(j)[np.isfinite(d)]]
        if len(ir)<cfg.min_neighbors: return
        targets=np.flatnonzero(observed)
        if ri is not None: targets=targets[targets!=ri]
        for a in range(0,len(targets),self.block):
            ii=targets[a:a+self.block]
            d,j=tree.query(self.targets[ii],k=k,distance_upper_bound=cfg.max_distance_m,workers=self.workers)
            for p,dd,jj in zip(ii,d,j):
                it=ids[jj[np.isfinite(dd)]]
                if ri is not None:
                    it=it[it!=p][:cfg.neighbors]; irp=ir[ir!=p][:cfg.neighbors]
                else: irp=ir
                if len(it)<cfg.min_neighbors or len(irp)<cfg.min_neighbors: continue
                ix,w,var=differential_weights(self.xy,self.targets[p],self.ref,it,irp,cfg)
                yield p,ix,w,var,min(len(it),len(irp))

    def predict(self,residual,observed):
        y=np.asarray(residual,dtype=float); observed=np.asarray(observed,dtype=bool)
        n=len(self.targets)
        if y.shape!=(len(self.xy),) or observed.shape!=(n,): raise ValueError('invalid APS data axes')
        good=self.eligible & np.isfinite(y)
        key=(np.packbits(good).tobytes(),np.packbits(observed).tobytes())
        val=self.cache.get(key)
        if val is not None:
            self.hits+=1; self.cache.move_to_end(key)
            W,var,count,size=val
            p=W@np.where(good,y,0.); p[~np.isfinite(var)]=np.nan
            return p,var.copy(),count.copy()
        self.misses+=1
        ids=np.flatnonzero(good); p=np.full(n,np.nan); var=p.copy(); count=np.zeros(n,'i4')
        # Worst-case allocation, including temporary CSR construction buffers.
        # Cache only when it fits without evicting during row construction.
        cap=int(observed.sum())*2*self.cfg.neighbors
        estimated=48*cap+64*n+sum(map(len,key))+1024
        use_cache=estimated<=self.cache_bytes
        if use_cache:
            while self.cache and self.bytes+estimated>self.cache_bytes:
                _,old=self.cache.popitem(last=False); self.bytes-=old[-1]
            col=np.empty(cap,'i8'); data=np.empty(cap,'f8'); row=np.empty(cap,'i8'); pos=0
        else: self.streamed+=1
        for i,ix,w,v,c in self._rows(ids,observed):
            p[i]=w@y[ix]; var[i]=v; count[i]=c
            if use_cache:
                end=pos+len(ix); col[pos:end]=ix; data[pos:end]=w; row[pos:end]=i; pos=end
        if use_cache:
            W=csr_matrix((data[:pos],(row[:pos],col[:pos])),shape=(n,len(y)))
            # CSR owns only actual nonzeros; cache immutable metadata, return copies.
            size=W.data.nbytes+W.indices.nbytes+W.indptr.nbytes+var.nbytes+count.nbytes+sum(map(len,key))+512
            if self.bytes+size<=self.cache_bytes:
                self.cache[key]=(W,var.copy(),count.copy(),size); self.bytes+=size
        return p,var,count


def predict_epoch(xy, residual, eligible, observed, reference, cfg, *, workers=1, block=512):
    xy=np.asarray(xy,dtype=float)
    return SpatialAPSProjector(xy,eligible,xy,xy[reference],cfg,reference_index=reference,workers=workers,block=block).predict(residual,observed)
