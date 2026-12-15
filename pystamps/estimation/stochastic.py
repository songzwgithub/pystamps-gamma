"""IFG covariance from explicit acquisition and independent IFG noise terms."""
from __future__ import annotations
from collections import OrderedDict
from threading import RLock
import numpy as np
from scipy.linalg import cholesky, solve_triangular


def _sigmas(values,n,name,allow_zero=False):
    a=np.asarray(values,dtype=float)
    if a.ndim==0: a=np.full(n,float(a))
    if a.shape!=(n,) or not np.isfinite(a).all() or np.any(a<0 if allow_zero else a<=0):
        raise ValueError(f'{name} must be a scalar or aligned finite sigma vector')
    return a


def ifg_covariance(n_epochs,pairs,epoch_sigma_rad,ifg_sigma_rad):
    """Per-point Q = D diag(sigma_epoch^2) D^T + diag(sigma_ifg^2).

    This is an assumed noise model, not an empirical estimate of APS. An
    independent positive IFG component ensures positive definiteness on a
    redundant temporal graph. Two equal independent endpoints yield 2*Q.
    Arcs sharing endpoints remain correlated and S02 must account for that.
    """
    from pystamps.network.adjustment import incidence_matrix
    D=incidence_matrix(n_epochs,pairs)
    se=_sigmas(epoch_sigma_rad,n_epochs,'epoch sigma',True)
    si=_sigmas(ifg_sigma_rad,D.shape[0],'IFG sigma')
    q=(D.multiply(se[None,:]**2)@D.T).toarray()
    q.flat[::len(q)+1]+=si**2
    return q,se,si


class MaskWhitening:
    """Bounded LRU for observation-mask-specific covariance factors."""
    def __init__(self,covariance,*,max_bytes=32*1024**2):
        self.q=np.asarray(covariance,dtype=float)
        if self.q.ndim!=2 or self.q.shape[0]!=self.q.shape[1] or not np.isfinite(self.q).all() or not np.allclose(self.q,self.q.T,rtol=1e-10,atol=1e-12):
            raise ValueError('finite symmetric covariance required')
        if max_bytes<8*self.q.size: raise MemoryError('whitening cache too small for one full factor')
        self.max_bytes=int(max_bytes); self.cache=OrderedDict(); self.bytes=0; self._lock=RLock()

    def factor(self,valid):
        with self._lock:
            return self._factor(valid)

    def _factor(self,valid):
        valid=np.asarray(valid,dtype=bool)
        if valid.shape!=(len(self.q),) or not valid.any(): raise ValueError('invalid observation mask')
        key=np.packbits(valid).tobytes()
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        i=np.flatnonzero(valid); C=self.q[np.ix_(i,i)]
        L=cholesky(C,lower=True,check_finite=False)
        diag=1/np.diag(C); value=(L,diag/diag.sum())
        size=L.nbytes+value[1].nbytes+len(key)+128
        while self.cache and self.bytes+size>self.max_bytes:
            k,(old,w)=self.cache.popitem(last=False); self.bytes-=old.nbytes+w.nbytes+len(k)+128
        if size<=self.max_bytes:
            self.cache[key]=value; self.bytes+=size
        return value


def whiten(L,A):
    return solve_triangular(L,A,lower=True,check_finite=False)


def point_variance_scales(values,n):
    """Calibrated positive variance multipliers, aligned to the point axis."""
    v=np.ones(n,dtype=float) if values is None else np.asarray(values,dtype=float)
    if v.shape!=(n,) or not np.isfinite(v).all() or np.any(v<=0): raise ValueError('positive point variance scales required')
    return v


class ScaledWhitening:
    """Reuse a base covariance factor for a positive scalar multiple."""
    def __init__(self,base,variance_scale):
        if not np.isfinite(variance_scale) or variance_scale<=0: raise ValueError('invalid variance scale')
        self.base=base; self.scale=float(variance_scale)
    def factor(self,valid):
        L,w=self.base.factor(valid)
        return (L if self.scale==1. else L*np.sqrt(self.scale)),w
