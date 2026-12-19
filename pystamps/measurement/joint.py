"""Shared-reference GLS with heterogeneous covariance and observation axes.
Reference noise is a latent variable, not an independent extra IFG. Covariance
is conditional on fixed integers, chosen reference and uncalibrated proxy Q.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from .model import require

def inverse(q):
    return cho_solve(cho_factor((q+q.T)*.5,lower=True,check_finite=False),np.eye(len(q)),check_finite=False)

def fit(observations,designs,covariances,maps,reference_covariance,*,condition_limit=1e4):
    """y_i=A_i b_i+e_i-M_i e_ref. Individual Q_i positive definite.
    Uses Schur complement in reference-noise dimension, no dense N*E covariance.
    Returns NaNs for rank-deficient physical models; no pseudo-observations.
    """
    qr=np.asarray(reference_covariance,float);S=inverse(qr);rhs=np.zeros(len(qr));records=[];dof=0
    for y,A,Q,M in zip(observations,designs,covariances,maps):
        y=np.asarray(y,float);A=np.asarray(A,float);Q=np.asarray(Q,float);M=np.asarray(M,float)
        require(y.shape==(len(A),) and Q.shape==(len(y),len(y)) and M.shape==(len(y),len(qr)) and np.isfinite(y).all(),'GLS dimensions')
        W=inverse(Q);WA=W@A;N=A.T@WA;scale=np.sqrt(np.maximum(np.diag(N),0));good=np.all(scale>1e-12)
        if good:
            Ns=N/scale[:,None]/scale[None,:];ev=np.linalg.eigvalsh((Ns+Ns.T)*.5);good=ev[0]>0 and ev[-1]/ev[0]<=condition_limit**2
        if not good:records.append(None);continue
        C=inverse(Ns)/scale[:,None]/scale[None,:];G=C@WA.T
        # When square/full rank, the residual space is exactly zero.
        if A.shape[0]>A.shape[1]:
            P=W-WA@G;P=(P+P.T)*.5;S+=M.T@P@M;rhs-=M.T@P@y
        records.append((G,C));dof+=len(y)-A.shape[1]
    Sinv=inverse(S);r=Sinv@rhs;beta=[];cov=[];res=[];obj=float(r@inverse(qr)@r)
    for y,A,Q,M,record in zip(observations,designs,covariances,maps,records):
        if record is None:beta.append(np.full(A.shape[1],np.nan));cov.append(np.full((A.shape[1],)*2,np.nan));res.append(np.full(len(y),np.nan));continue
        G,C=record;b=G@(y+M@r);U=G@M;V=C+U@Sinv@U.T;delta=y+M@r-A@b;obj+=float(delta@inverse(Q)@delta);beta.append(b);cov.append((V+V.T)*.5);res.append(delta)
    return dict(beta=beta,covariance=cov,residual=res,reference_noise=r,objective=obj,dof=dof)
