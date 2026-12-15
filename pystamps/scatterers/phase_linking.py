"""Eigenvector phase linking for caller-selected homogeneous SLC samples.

C[i,j] = E[s_i conj(s_j)]. Output is the relative complex phase of
each acquisition to a declared reference, not a displacement sign.
This EVD estimator is a research kernel, not EMI or a Dolphin replacement.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from pystamps.runtime.resources import ResourceBudget

@dataclass(frozen=True, slots=True)
class LinkedPhase:
    phasor: np.ndarray
    dominant_fraction: np.ndarray
    eigen_gap: np.ndarray

def link_covariance(covariance, *, reference=0, budget=None):
    if len(covariance.shape)!=3 or covariance.shape[1]!=covariance.shape[2] or covariance.shape[1]<2:
        raise ValueError("covariance must have shape (targets, epochs, epochs)")
    n,t,_=covariance.shape
    if not 0<=reference<t:
        raise ValueError("invalid reference")
    budget=budget or ResourceBudget.detect()
    block=budget.block_rows(total_rows=n,bytes_per_row=128*t*t+128*t)
    out=np.full((n,t),np.nan+1j*np.nan,dtype=np.complex64)
    frac=np.full(n,np.nan); gap=np.full(n,np.nan)
    for a in range(0,n,max(1,block)):
        b=min(a+block,n); C=np.asarray(covariance[a:b],dtype=np.complex128)
        if not np.isfinite(C).all() or not np.allclose(C,C.conj().swapaxes(-1,-2),rtol=1e-8,atol=1e-10):
            raise ValueError("finite Hermitian covariance required")
        diag=C.diagonal(axis1=-2,axis2=-1).real
        if np.any(diag<=0): raise ValueError("positive diagonal required")
        C=C/np.sqrt(diag[:,:,None]*diag[:,None,:])
        lam,V=np.linalg.eigh(C)
        if np.any(lam[:,0] < -1e-8*np.maximum(lam[:,-1],1)):
            raise ValueError("covariance is not positive semidefinite")
        top=lam[:,-1]; g=top-lam[:,-2]; gap[a:b]=g
        frac[a:b]=top/np.sum(lam,axis=1)
        v=V[:,:,-1]; amp=np.abs(v)
        valid=(g>1e-8*np.maximum(top,1)) & (amp[:,reference]>1e-10)
        z=np.divide(v,amp,out=np.full_like(v,np.nan+1j*np.nan),where=amp>1e-10)
        out[a:b][valid]=(z[valid]*z[valid,reference,None].conj()).astype(np.complex64)
    return LinkedPhase(out,frac,gap)
