"""Correlated temporal-network screening of bounded one/two-IFG integer alternatives.

The null model includes arbitrary acquisition phase and an unknown residual
height. Thus non-linear deformation is not rejected merely for being non-linear.
Epoch-consistent integer shifts are in the null space and cannot be detected.
Probabilities are model diagnostics conditional on the supplied covariance and
observation set, not certified after the spatial integer selection.
"""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cholesky, solve_triangular, svd
from scipy.stats import chi2
from pystamps.estimation.sparse_integer import sparse_integer_search


@dataclass(frozen=True, slots=True)
class TemporalHypothesis:
    status: int  # 0 null passes; 1 unique tested alternative; 2 failed/ambiguous; 3 no redundancy; 4 capped
    dof: int
    objective: float
    p_value: float
    candidate_ifg: int
    candidate_cycles: int  # additive correction, never applied here
    improvement: float
    gap: float
    alternative_p: float
    candidate_ifgs: tuple = ()
    candidate_cycle_vector: tuple = ()
    hypotheses: int = 0


class TemporalHypothesisTest:
    def __init__(self, pairs, covariance, *, n_epochs, alpha=.01, max_cycles=2,
                 min_gap=9., cache_bytes=64*1024**2, max_errors=1, max_hypotheses=1000000):
        e=np.asarray(pairs); Q=np.asarray(covariance,dtype=float)
        if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' or not len(e) or n_epochs<2 or np.any(e<0) or np.any(e>=n_epochs) or np.any(e[:,0]==e[:,1]):
            raise ValueError('invalid directed temporal network')
        if Q.shape!=(len(e),len(e)) or not np.isfinite(Q).all() or not np.allclose(Q,Q.T,rtol=1e-10,atol=1e-12): raise ValueError('invalid covariance')
        if not 0<alpha<1 or type(max_cycles) is not int or not 1<=max_cycles<=16 or not np.isfinite(min_gap) or min_gap<0 or cache_bytes<0: raise ValueError('invalid hypothesis controls')
        self.D=(e[:,1,None]==np.arange(n_epochs)).astype(float)-(e[:,0,None]==np.arange(n_epochs)).astype(float)
        if type(max_errors) is not int or max_errors not in (1,2) or type(max_hypotheses) is not int or max_hypotheses<1: raise ValueError("invalid sparse hypothesis bounds")
        self.max_errors=max_errors; self.max_hypotheses=max_hypotheses
        self.Q=Q; self.alpha=alpha; self.max_cycles=max_cycles; self.min_gap=min_gap
        self.cache=OrderedDict(); self.cache_bytes=cache_bytes; self.bytes=0

    def _basis(self, mask):
        key=mask.tobytes()
        if key in self.cache:
            val=self.cache.pop(key); self.cache[key]=val; return val
        ix=np.flatnonzero(mask); n=len(ix)
        if n==0: return ix,np.empty((0,0)),np.empty(0),0.
        L=cholesky(self.Q[np.ix_(ix,ix)],lower=True)
        W=solve_triangular(L,np.eye(n),lower=True)
        U,s,_=svd(W@self.D[ix],full_matrices=True,check_finite=False)
        rank=int(np.count_nonzero(s>max(self.D.shape)*np.finfo(float).eps*s[0])) if len(s) and s[0]>0 else 0
        B=U[:,rank:].T@W  # independent unit-variance closure coordinates
        norm2=np.einsum("ij,ij->j",B,B); fnorm=float(np.sqrt(norm2.sum()))
        val=(ix,B,norm2,fnorm); size=ix.nbytes+B.nbytes+norm2.nbytes
        while self.cache and self.bytes+size>self.cache_bytes:
            _,old=self.cache.popitem(last=False); self.bytes-=old[0].nbytes+old[1].nbytes+old[2].nbytes
        if size<=self.cache_bytes: self.cache[key]=val; self.bytes+=size
        return val

    def test(self, relative, height, reference_height, reference_height_m, *, variance_scale=1.):
        y=np.asarray(relative,dtype=float); h=np.asarray(height,dtype=float); hr=np.asarray(reference_height,dtype=float)
        if y.shape!=(len(self.Q),) or h.shape!=y.shape or hr.shape!=y.shape or not np.isfinite(h).all() or not np.isfinite(hr).all() or not np.isfinite(reference_height_m): raise ValueError('invalid phase/height model')
        if not np.isfinite(variance_scale) or variance_scale<=0: raise ValueError("invalid temporal variance scale")
        ix,B,norm2,fnorm=self._basis(np.isfinite(y)); dof=len(B)
        if not dof: return TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)
        # Project out the target's unknown differential height after removing
        # the known reference-height contribution. No dense per-point QR/SVD.
        z=y[ix]-(h[ix]-hr[ix])*reference_height_m
        q=B@h[ix]; qnorm=np.linalg.norm(q); r=B@z
        gradient=B.T@r; cross=None
        if qnorm>1e-10*max(1.,fnorm*np.linalg.norm(h[ix])):
            a=q/qnorm; cross=B.T@a; ar=float(a@r)
            r=r-a*ar; gradient-=cross*ar; norm2=np.maximum(0.,norm2-cross*cross); dof-=1
        if dof<=0: return TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)
        obj=float(r@r)/variance_scale; p=float(chi2.sf(obj,dof))
        if p>=self.alpha: return TemporalHypothesis(0,dof,obj,p,-1,0,0.,np.nan,np.nan)
        # Exact enumeration of the declared one/two-error support. Neither
        # an invisible epoch integer shift nor larger supports are certified.
        def gram_column(i):
            c=B.T@B[:,i]
            return (c if cross is None else c-cross*cross[i])/variance_scale
        search=sparse_integer_search(gradient/variance_scale,norm2/variance_scale,gram_column,max_cycles=self.max_cycles,
                                     max_errors=self.max_errors,max_hypotheses=self.max_hypotheses)
        if search.capped: return TemporalHypothesis(4,dof,obj,p,-1,0,np.nan,np.nan,np.nan,hypotheses=search.count)
        if not search.indices: return TemporalHypothesis(2,dof,obj,p,-1,0,search.improvement,search.gap,np.nan,hypotheses=search.count)
        # Conservative familywise bound over each tested coordinate support;
        # the unconstrained real shift improvement has chi-square rank <=2.
        m=int(np.count_nonzero(norm2/variance_scale>1e-10*max(1.,float((norm2/variance_scale).max(initial=0)))))
        families=m+(m*(m-1)//2 if self.max_errors==2 else 0)
        threshold=float(chi2.isf(self.alpha/max(1,families),self.max_errors))
        alt=float(chi2.sf(max(0.,obj-search.improvement),dof))
        unique=search.improvement>=threshold and search.gap>=self.min_gap and alt>=self.alpha
        indices=tuple(int(ix[j]) for j in search.indices); cycles=search.cycles
        return TemporalHypothesis(1 if unique else 2,dof,obj,p,indices[0] if len(indices)==1 else -1,cycles[0] if len(indices)==1 else 0,search.improvement,search.gap,alt,indices,cycles,search.count)
