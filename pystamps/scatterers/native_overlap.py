"""Bounded real-epoch overlap phase linking. No external InSAR runtime.
The overlap provides a multi-epoch gauge tie, not a compressed observation.
The caller supplies fixed point/sample ordering and SHP masks; this module
never interprets a weak gauge tie as evidence of integer correctness.
"""
from dataclasses import dataclass
import numpy as np
from .native_ds import BatchEMI

@dataclass(frozen=True)
class OverlapState:
    real: np.ndarray       # (overlap,H,W) original geometrically corrected SLCs
    phase: np.ndarray      # (points,overlap) frozen globally referenced estimates
    valid: np.ndarray      # numerical chain validity
    reliable: np.ndarray   # heuristic gauge tie flag (not a calibrated probability)
    epochs: int

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.real,self.phase,self.valid,self.reliable))


def align(old, new, usable):
    """Estimate one complex unit gauge per point from multiple real overlaps."""
    old=np.asarray(old);new=np.asarray(new);usable=np.asarray(usable,bool)
    if old.ndim!=2 or old.shape!=new.shape or usable.shape!=(len(old),) or old.shape[1]<2:
        raise ValueError('invalid overlap gauge')
    good=usable & np.all(np.isfinite(old)&np.isfinite(new),axis=1)
    v=np.where(good[:,None],old*new.conj(),0).astype('c16').mean(axis=1)
    r=np.abs(v); ok=good & (r>1e-8)
    g=np.full(len(old),complex(np.nan,np.nan),'c8');g[ok]=(v[ok]/r[ok]).astype('c8')
    return g,np.where(good,r,np.nan),ok


def advance(real, idx, mask, *, overlap, previous=None, batch=128, regularization=.1, min_looks=20, tie_threshold=.8):
    """Return new epoch phases, validity, tie flags, resultant and next state.
    Old overlap estimates are frozen; each new window is solved independently.
    Never uses full-stack estimates to align windows. Input support must remain
    fixed across calls; checkpoint/resume caller must verify dates and ordering.
    """
    real=np.asarray(real,dtype='c8');idx=np.asarray(idx);mask=np.asarray(mask,bool)
    if real.ndim!=3 or not len(real) or overlap<2 or not 0<tie_threshold<=1:
        raise ValueError('invalid overlap configuration')
    if previous is None:
        if len(real)<=overlap: raise ValueError('first window must exceed overlap')
        data=real; nold=0
    else:
        if previous.real.shape!=(overlap,*real.shape[1:]) or previous.phase.shape!=(len(idx),overlap) or previous.valid.shape!=(len(idx),) or previous.reliable.shape!=(len(idx),) or previous.epochs<overlap:
            raise ValueError('incompatible overlap state')
        data=np.concatenate((previous.real,real),axis=0);nold=overlap
    kernel=BatchEMI(regularization=regularization,min_looks=min_looks)
    ph,count,valid,_,_=kernel.run(data,idx,mask,batch=batch)
    if previous is None:
        ph[valid,0]=1+0j; result=np.where(valid,1.,np.nan);reliable=valid.copy()
    else:
        g,result,valid=align(previous.phase,ph[:,:overlap],valid&previous.valid)
        ph*=g[:,None];reliable=valid&previous.reliable&(result>=tie_threshold)
    ph[~valid]=np.nan+1j*np.nan
    new=ph[:,nold:].copy()
    # Use previously published estimates for epochs carried across multiple windows.
    # The current API normally advances by window-overlap >= overlap.
    published=ph if previous is None else np.concatenate((previous.phase,new),axis=1)
    state=OverlapState(data[-overlap:].copy(),published[:,-overlap:].copy(),valid.copy(),reliable.copy(),(0 if previous is None else previous.epochs)+len(real))
    return new,valid,reliable,result,state


def sequence_overlap(stack, idx, mask, *, window=10, overlap=5, batch=128, regularization=.1, min_looks=20, tie_threshold=.8):
    """Small-tile driver; advance() is the bounded streaming interface."""
    z=np.asarray(stack,dtype='c8')
    if z.ndim!=3 or not 2<=overlap<window<=len(z): raise ValueError('bad window size')
    state=None;start=0;ph=[];reports=[]
    while start<len(z):
        end=min(len(z),start+(window if state is None else window-overlap))
        p,ok,good,r,state=advance(z[start:end],idx,mask,overlap=overlap,previous=state,batch=batch,regularization=regularization,min_looks=min_looks,tie_threshold=tie_threshold)
        reports.append(dict(start=start,end=end,valid=ok,reliable=good,resultant=r));ph.append(p);start=end
    return np.concatenate(ph,axis=1),state.valid,state.reliable,reports,state
