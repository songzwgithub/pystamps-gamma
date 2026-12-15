"""Reusable actual-date APS residual operator by observation mask.

Algebraically equivalent to S03 OLS + Gaussian local-linear residual smoothing.
Bound the mask cache explicitly. No change in temporal bandwidth or model.
"""
from collections import OrderedDict
import numpy as np


class APSResidualProjector:
    def __init__(self, dates, reference, design, config, *, cache_bytes=32*1024**2):
        self.day=(np.asarray(dates,dtype='datetime64[D]')-np.datetime64(dates[reference],'D')).astype('int64').astype(float)
        self.A=np.asarray(design,dtype=float); self.ref=reference; self.cfg=config
        if self.A.ndim!=2 or len(self.day)!=len(self.A) or not np.isfinite(self.A).all() or cache_bytes<0: raise ValueError('invalid temporal APS projector')
        self.cache_bytes=cache_bytes; self.cache=OrderedDict(); self.bytes=0

    def _operator(self, mask):
        key=mask.tobytes()
        if key in self.cache:
            v=self.cache.pop(key); self.cache[key]=v; return v
        ix=np.flatnonzero(mask); good=ix!=self.ref; X=self.A[ix][good]
        if good.sum()<max(self.cfg.min_observations,self.A.shape[1]+1) or np.linalg.matrix_rank(X)!=X.shape[1]: return None
        # Construct local-linear rows using the same weighted design as S03.
        S=np.zeros((len(ix),len(ix))); supported=np.zeros(len(ix),bool)
        day=self.day[ix]
        for i in range(len(ix)):
            dx=day-day[i]; use=np.abs(dx)<=3*self.cfg.smooth_days
            if use.sum()<self.cfg.temporal_min_samples: continue
            d=dx[use]/self.cfg.smooth_days; w=np.exp(-.5*d*d); B=np.column_stack((np.ones(len(d)),d)); BW=B*np.sqrt(w[:,None])
            if np.linalg.matrix_rank(BW)<2: continue
            S[i,use]=np.linalg.pinv(BW)[0]*np.sqrt(w); supported[i]=True
        ref=int(np.flatnonzero(ix==self.ref)[0])
        if not supported[ref]: return None
        P=np.linalg.pinv(X); value=(ix,good,P,S,supported,ref)
        size=sum(z.nbytes for z in value if isinstance(z,np.ndarray))
        while self.cache and self.bytes+size>self.cache_bytes:
            _,v=self.cache.popitem(last=False); self.bytes-=sum(z.nbytes for z in v if isinstance(z,np.ndarray))
        if size<=self.cache_bytes: self.cache[key]=value; self.bytes+=size
        return value

    def apply(self,y):
        y=np.asarray(y,dtype=float); out=np.full_like(y,np.nan)
        if y.shape!=(len(self.day),): raise ValueError('invalid temporal APS observations')
        if not np.isfinite(y[self.ref]) or abs(y[self.ref])>1e-6: return out
        op=self._operator(np.isfinite(y))
        if op is None: return out
        ix,good,P,S,supported,ref=op
        r=y[ix]-self.A[ix]@(P@y[ix][good]); high=r-S@r
        out[ix[supported]]=high[supported]-high[ref]; out[self.ref]=0.
        return out
