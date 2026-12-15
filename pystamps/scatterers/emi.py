"""Regularized EMI phase linking on normalized complex coherence.

The Hermitian inverse-magnitude Hadamard matrix is solved at its smallest
algebraic eigenvalue. Shrinkage is explicit; non-positive-definite magnitude
matrices and degenerate solutions are rejected, not silently switched to EVD.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve

@dataclass(frozen=True,slots=True)
class EMIResult:
    phasor: np.ndarray
    dominant_fraction: float
    eigen_gap: float
    model_score: float
    status: int


def phase_model_score(C,z):
    ix=np.triu_indices(len(z),1); weight=np.abs(C[ix]); total=weight.sum()
    if not np.isfinite(z).all() or total<=0: return np.nan
    return float(np.clip(np.sum((C[ix]*np.conj(z[ix[0]])*z[ix[1]]).real)/total,-1,1))


def link_emi(covariance,*,reference=0,regularization=0.1):
    C=np.asarray(covariance,dtype=np.complex128)
    if C.ndim!=2 or C.shape[0]!=C.shape[1] or len(C)<2 or not 0<=reference<len(C) or not np.isfinite(regularization) or not 0<=regularization<1:
        raise ValueError('invalid EMI covariance, reference or shrinkage')
    if not np.isfinite(C).all() or not np.allclose(C,C.conj().T,rtol=1e-8,atol=1e-10): raise ValueError('finite Hermitian covariance required')
    diag=C.diagonal().real
    if np.any(diag<=0): raise ValueError('positive covariance diagonal required')
    C=C/np.sqrt(diag[:,None]*diag[None,:]); lam=np.linalg.eigvalsh(C)
    if lam[0]<-1e-8*max(1.,lam[-1]): raise ValueError('covariance is not PSD')
    return _solve_emi(C,float(lam[-1]/lam.sum()),reference,regularization)


def link_emi_samples(samples,*,reference=0,regularization=0.1,budget=None):
    """Use the exact sample Gram spectrum for the coherence quality metric.

    If L<T, nonzero eigenvalues of normalized sample coherence (T x T)
    equal those of its L x L Gram matrix. Positive semidefiniteness follows
    from the sample factorization. The actual EMI matrix and its eigensolve
    are unchanged, including degeneracy and magnitude-matrix checks.
    """
    from pystamps.scatterers.homogeneity import sample_covariance
    z=np.asarray(samples)
    C=sample_covariance(z,budget=budget)
    n,t=z.shape
    if not 0<=reference<t or not np.isfinite(regularization) or not 0<=regularization<1:
        raise ValueError('invalid EMI reference or shrinkage')
    if n>=t:
        return link_emi(C,reference=reference,regularization=regularization)
    diag=C.diagonal().real
    if not np.isfinite(C).all() or np.any(diag<=0): raise ValueError('finite positive covariance diagonal required')
    C=C/np.sqrt(diag[:,None]*diag[None,:])
    B=z.astype(np.complex128,copy=False)/np.sqrt(n*diag)[None,:]
    gram=B@B.conj().T
    fraction=float(np.linalg.eigvalsh(gram)[-1]/np.trace(C).real)
    return _solve_emi(C,fraction,reference,regularization)


def _solve_emi(C,fraction,reference,regularization):
    nan=np.full(len(C),np.nan+1j*np.nan,dtype=np.complex64)
    R=(1-regularization)*C+regularization*np.eye(len(C)); mag=np.abs(R)
    try:
        inv=cho_solve(cho_factor(mag,lower=True),np.eye(len(C)))
    except np.linalg.LinAlgError: return EMIResult(nan,fraction,np.nan,np.nan,1)
    M=inv*R; M=(M+M.conj().T)/2
    eig,V=np.linalg.eigh(M); gap=float(eig[1]-eig[0]); v=V[:,0]; amp=np.abs(v)
    if gap<=1e-8*max(1.,np.max(np.abs(eig))) or np.any(amp<=1e-10): return EMIResult(nan,fraction,gap,np.nan,2)
    z=v/amp; z=(z*z[reference].conj()).astype(np.complex64)
    return EMIResult(z,fraction,gap,phase_model_score(C,z),0)
