"""Exact endpoint physical GLS with shared spatial-reference noise.

For fixed integers and independent point noises with covariance s_i Q,
relative observations have covariance delta_ij s_i Q + s_ref Q, with missing masks.
Eliminate each point's two parameters, solve a small epoch-domain Schur
system for the common reference noise, and back-substitute. No dense
(point*IFG)^2 matrix or independent-arc covariance fiction.
"""
from dataclasses import dataclass
from collections import OrderedDict
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

@dataclass(frozen=True, slots=True)
class PhysicalNetworkFit:
    parameters: np.ndarray
    covariance: np.ndarray
    marginal_objective: np.ndarray
    marginal_p: np.ndarray
    dof: np.ndarray
    reference_noise: np.ndarray
    objective: float
    degrees_of_freedom: int
    p_value: float


def _factor(Q):
    return cho_factor(Q,lower=True,check_finite=True)


def joint_physical_gls(relative, height, velocity, Q, *, reference, reference_height_m,
                       min_observations=8, max_condition=1e4, cache_masks=4, point_variance_scale=None, block_rows=128):
    n,t=relative.shape; Q=np.asarray(Q,dtype=float); v=np.asarray(velocity,dtype=float)
    if height.shape!=(n,t) or Q.shape!=(t,t) or v.shape!=(t,) or not np.isfinite(Q).all() or not np.allclose(Q,Q.T) or not np.isfinite(v).all() or not 0<=reference<n or not np.isfinite(reference_height_m):
        raise ValueError('invalid physical network arrays or datum')
    if min_observations<3 or max_condition<=1 or cache_masks<1 or type(block_rows) is not int or block_rows<1: raise ValueError('invalid fit controls')
    hr=np.asarray(height[reference],dtype=float)
    if not np.isfinite(hr).all(): raise ValueError('reference height coefficients missing')
    from pystamps.estimation.stochastic import point_variance_scales
    vs=point_variance_scales(point_variance_scale,n); sr=vs[reference]
    invQ=cho_solve(_factor(Q),np.eye(t))/sr; S=invQ.copy(); rhs=np.zeros(t)
    cache=OrderedDict(); params=np.full((n,2),np.nan); cov=np.full((n,2,2),np.nan)
    marginal=np.full(n,np.nan); pval=marginal.copy(); dof=np.zeros(n,dtype=np.int32)
    # Block-local grouping preserves missing masks while avoiding an N*T^2
    # intermediate. The two-column normal equation is solved in batches.
    def groups():
        for start in range(0,n,block_rows):
            end=min(n,start+block_rows); obs=np.asarray(relative[start:end],dtype=float); hh=np.asarray(height[start:end],dtype=float)
            if not np.isfinite(hh).all(): raise ValueError('nonfinite endpoint geometry')
            masks=np.isfinite(obs); mask_groups={}
            for i,mask in enumerate(masks):
                if start+i!=reference and mask.sum()>=min_observations:
                    mask_groups.setdefault(np.packbits(mask).tobytes(),[]).append(i)
            for key,local in mask_groups.items():
                local=np.asarray(local); ix=np.flatnonzero(masks[local[0]])
                if key in cache:
                    W=cache.pop(key); cache[key]=W
                else:
                    W=cho_solve(_factor(Q[np.ix_(ix,ix)]),np.eye(len(ix)))
                    cache[key]=W
                    if len(cache)>cache_masks: cache.popitem(last=False)
                H=hh[np.ix_(local,ix)]; Y=obs[np.ix_(local,ix)]-(H-hr[ix])*reference_height_m
                A=np.stack((H,np.broadcast_to(v[ix],H.shape)),axis=-1)
                WA=W@A; N=A.swapaxes(1,2)@WA
                scale=np.sqrt(np.maximum(np.diagonal(N,axis1=1,axis2=2),0))
                good=np.all(scale>np.finfo(float).tiny,axis=1)
                denom=np.where(good[:,None],scale,1.)
                Ns=N/denom[:,:,None]/denom[:,None,:]
                # Explicit symmetrization avoids last-bit asymmetric products.
                Ns=(Ns+Ns.swapaxes(1,2))*.5
                lam=np.linalg.eigvalsh(Ns)
                good &= (lam[:,0]>0)&(lam[:,1]<=max_condition**2*np.maximum(lam[:,0],0.))
                if not good.any(): continue
                jj=local[good]+start; A=A[good]; WA=WA[good]; Y=Y[good]; scale=scale[good]; Ns=Ns[good]
                C=np.linalg.solve(Ns,np.broadcast_to(np.eye(2),Ns.shape))/scale[:,:,None]/scale[:,None,:]
                G=C@WA.swapaxes(1,2)
                yield jj,ix,A,Y,W,WA,C,G
    total_dof=0
    for jj,ix,A,Y,W,WA,C,G in groups():
        invs=1/vs[jj]
        # W_i - W_i A_i C_i A_i.T W_i, summed as a rank-2k update.
        # C here is for base Q, so multiply by each point precision 1/s_i.
        left=WA.transpose(1,0,2).reshape(len(ix),-1)
        right=(G*invs[:,None,None]).reshape(-1,len(ix))
        update=W*invs.sum()-left@right
        S[np.ix_(ix,ix)]+=(update+update.T)*.5
        pred=(G@Y[:,:,None])[:,:,0]; r=Y-(A@pred[:,:,None])[:,:,0]
        wr=r@W.T; rhs[ix]-=np.sum(wr*invs[:,None],axis=0)
        marginal[jj]=np.sum(r*wr,axis=1)/(vs[jj]+sr)
        dof[jj]=len(ix)-2; pval[jj]=chi2.sf(marginal[jj],dof[jj]); total_dof+=int(dof[jj].sum())
    if total_dof==0: raise ValueError('no estimable nonreference points after integer synchronization')
    fac=_factor((S+S.T)/2); ref_noise=cho_solve(fac,rhs); Sinv=cho_solve(fac,np.eye(t))
    objective=float(ref_noise@invQ@ref_noise)
    params[reference]=0; cov[reference]=0
    for jj,ix,A,Y,W,WA,C,G in groups():
        corrected=Y+ref_noise[ix]; beta=(G@corrected[:,:,None])[:,:,0]
        params[jj]=beta; cov[jj]=C*vs[jj,None,None]+G@Sinv[np.ix_(ix,ix)]@G.swapaxes(1,2)
        r=corrected-(A@beta[:,:,None])[:,:,0]; objective+=float(np.sum(r*(r@W.T)/vs[jj,None]))
    return PhysicalNetworkFit(params,cov,marginal,pval,dof,ref_noise,objective,int(total_dof),float(chi2.sf(objective,total_dof)))


class TemporalProjector:
    """Reuse a bounded temporal GLS projector by actual valid-IFG pattern."""
    def __init__(self,pairs,Q,*,n_epochs,reference,cache_masks=4):
        self.e=np.asarray(pairs); self.Q=np.asarray(Q,dtype=float)
        self.n_epochs=n_epochs; self.reference=reference; self.cache_masks=cache_masks
        if self.e.ndim!=2 or self.e.shape[1]!=2 or self.e.dtype.kind not in 'iu' or np.any(self.e<0) or np.any(self.e>=n_epochs) or self.Q.shape!=(len(self.e),len(self.e)) or not 0<=reference<n_epochs or cache_masks<1:
            raise ValueError('invalid temporal graph or covariance')
        self.cache=OrderedDict()

    def solve(self,y):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        e=self.e; y=np.asarray(y,dtype=float)
        if y.shape!=(len(e),): raise ValueError('invalid temporal observations')
        ix=np.flatnonzero(np.isfinite(y)); key=ix.tobytes()
        out=np.full(self.n_epochs,np.nan); residual=np.full(len(e),np.nan)
        if key in self.cache:
            value=self.cache.pop(key); self.cache[key]=value
        else:
            a,b=e[ix].T
            _,labels=connected_components(coo_matrix((np.ones(len(ix)*2),(np.r_[a,b],np.r_[b,a])),shape=(self.n_epochs,self.n_epochs)).tocsr(),directed=False)
            nodes=np.flatnonzero(labels==labels[self.reference]); value=None
            if len(nodes)>=2:
                use=ix[(labels[a]==labels[self.reference])&(labels[b]==labels[self.reference])]; keep=nodes[nodes!=self.reference]
                A=(e[use,1,None]==keep).astype(float)-(e[use,0,None]==keep).astype(float)
                W=cho_solve(_factor(self.Q[np.ix_(use,use)]),np.eye(len(use)))
                WA=W@A; fac=_factor(A.T@WA); P=cho_solve(fac,WA.T)
                base=np.diag(cho_solve(fac,np.eye(len(keep)))).copy()
                value=(use,keep,A,P,base)
            self.cache[key]=value
            if len(self.cache)>self.cache_masks: self.cache.popitem(last=False)
        if value is None: return out,residual,0
        use,keep,A,P,base=value; p=P@y[use]; out[self.reference]=0; out[keep]=p
        residual[use]=y[use]-A@p
        return out,residual,len(use)-len(keep)


    def conditional_variance(self,y,height,velocity,parameter_covariance,*,spatial_reference=False,covariance_scale=1.):
        """Use the same reference-connected GLS projection and fixed-integer BLUE covariance."""
        from pystamps.estimation.phase_uncertainty import propagated_phase_diagonal
        y=np.asarray(y,dtype=float); h=np.asarray(height,dtype=float); v=np.asarray(velocity,dtype=float)
        if y.shape!=(len(self.e),) or h.shape!=y.shape or v.shape!=y.shape:
            raise ValueError('invalid phase uncertainty axes')
        if not np.isfinite(covariance_scale) or covariance_scale<=0: raise ValueError("invalid temporal covariance scale")
        key=np.flatnonzero(np.isfinite(y)).tobytes()
        if key not in self.cache: self.solve(y)
        value=self.cache[key]
        out=np.full(self.n_epochs,np.nan)
        if value is None: return out
        use,keep,A,P,base=value
        if spatial_reference:
            out[keep]=0.
        else:
            out[keep]=propagated_phase_diagonal(P,base*covariance_scale,h[use],v[use],parameter_covariance)
        out[self.reference]=0.
        return out


def temporal_gls(y,pairs,Q,*,n_epochs,reference):
    """Invert reference-connected temporal component; return NaN elsewhere."""
    return TemporalProjector(pairs,Q,n_epochs=n_epochs,reference=reference).solve(y)
