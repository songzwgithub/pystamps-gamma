"""Conditional linked DS observation model; do not double count raw DIFF.

An acquisition phase estimate has a datum ambiguity, eliminated by D. The
specified independent latent acquisition noise is a calibrated model input,
not a covariance inferred from the EMI eigenvalues. Raw reference IFG noise
is modeled independently of the nonoverlapping target's footprint. Project
IFG target geometry into the temporal incidence space; bound the discarded
coefficient at the supplied physical absolute-height limit.
"""
import numpy as np
from scipy.linalg import cholesky


class LinkedObservationModel:
    def __init__(self,pairs,n_epochs,epoch_sigma_rad,reference_ifg_covariance):
        e=np.asarray(pairs); q=np.asarray(reference_ifg_covariance,dtype=float)
        if e.ndim!=2 or e.shape[1]!=2 or not len(e) or e.dtype.kind not in 'iu' or np.any(e<0) or np.any(e>=n_epochs) or np.any(e[:,0]==e[:,1]):
            raise ValueError('invalid linked temporal network')
        sigma=np.asarray(epoch_sigma_rad,dtype=float)
        if sigma.ndim==0: sigma=np.full(n_epochs,float(sigma))
        if sigma.shape!=(n_epochs,) or not np.isfinite(sigma).all() or np.any(sigma<=0): raise ValueError('positive calibrated linked epoch sigma required')
        if q.shape!=(len(e),len(e)) or not np.isfinite(q).all() or not np.allclose(q,q.T,rtol=1e-10,atol=1e-12): raise ValueError('invalid reference IFG covariance')
        cholesky(q,lower=True)
        D=(e[:,1,None]==np.arange(n_epochs)).astype(float)-(e[:,0,None]==np.arange(n_epochs)).astype(float)
        U,s,_=np.linalg.svd(D,full_matrices=False)
        self.basis=U[:,s>max(D.shape)*np.finfo(float).eps*s[0]]
        A=D*sigma[None,:]; self.covariance=A@A.T+q

    def project_geometry(self,coefficients,max_abs_height_m):
        H=np.asarray(coefficients,dtype=float)
        if H.ndim!=2 or H.shape[1]!=self.basis.shape[0] or not np.isfinite(H).all() or not np.isfinite(max_abs_height_m) or max_abs_height_m<=0: raise ValueError('invalid linked target geometry')
        projected=(H@self.basis)@self.basis.T
        return projected,np.max(np.abs(H-projected),axis=1)*max_abs_height_m
