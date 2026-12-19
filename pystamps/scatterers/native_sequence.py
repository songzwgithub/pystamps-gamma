"""Independent per-support sequential EMI. Phase convention z_i * conj(z_j).
A compressed anchor is a coherent sample-vector mean, not an independent real
acquisition. Supports are fixed by the caller, with missing samples removed.
No external InSAR runtime and no coarse-grid phase replication across pixels.
"""
from dataclasses import dataclass
import numpy as np
from .native_ds import _batch

@dataclass(frozen=True)
class State:
    total: np.ndarray  # B x L coherent sum, complex128
    mask: np.ndarray   # B x L persistent complete-case sample support
    epochs: int        # real acquisitions represented; not an effective look count


def advance(real, mask, previous=None, *, regularization=.1, min_looks=20):
    """Link B x T x L real samples to previous compressed anchor (if present).
    Return B x T global-gauge phasors, valid B, count B, and new State.
    Caller must maintain identical point/sample ordering across calls.
    """
    real=np.asarray(real,dtype=np.complex64); mask=np.asarray(mask,dtype=bool)
    if real.ndim!=3 or real.shape[1]<2 or mask.shape!=(real.shape[0],real.shape[2]) or not 0<=regularization<1 or min_looks<2:
        raise ValueError('invalid sequential sample data')
    b,t,l=real.shape
    if not b or not l: raise ValueError('empty support')
    use=mask & np.all(np.isfinite(real)&(abs(real)>0),axis=1)
    if previous is None:
        data=real; old=np.zeros((b,l),np.complex128); n=0
    else:
        if previous.total.shape!=(b,l) or previous.mask.shape!=(b,l) or previous.epochs<2 or not np.isfinite(previous.total).all():
            raise ValueError('incompatible compressed state')
        n=previous.epochs; old=previous.total
        anchor=(old/n).astype('c8');use &= previous.mask & np.isfinite(anchor)&(abs(anchor)>0)
        data=np.concatenate((anchor[:,None,:],real),axis=1)
    # Flatten individual support vectors into independent synthetic columns.
    # This is only an in-memory layout: no raster interpolation/overlap mixing.
    matrix=data.transpose(1,0,2).reshape(data.shape[1],b*l)
    ix=np.arange(b*l,dtype=np.int32).reshape(b,l)
    ph,count,ok,_,_,_=_batch(np,matrix,ix,use,0,regularization,min_looks)
    ph=ph[:,int(previous is not None):].copy()
    if previous is None: ph[ok,0]=1+0j
    use &= ok[:,None]
    # Mean preserves complex amplitude and inherited first-real phase gauge.
    # Accumulate in double precision; do not count compressed anchor as a real SLC.
    safe=np.where(ok[:,None],ph,0).astype('c16')
    new=np.where(use[:,None,:],real,0).astype('c16')
    total=np.where(use,old+np.sum(new*safe.conj()[:,:,None],axis=1),0)
    if not np.isfinite(total).all(): raise RuntimeError('nonfinite compressed sum')
    return ph,ok,count,State(total,use,n+t)


def sequence(stack, idx, mask, groups, *, batch=128, regularization=.1, min_looks=20):
    """Small-tile reference implementation, with bounded sample-vector batches.
    All real acquisitions are supplied here; future streaming can call advance.
    Returns phasors, final valid, per-group valid/counts, final compressed state.
    """
    z=np.asarray(stack,dtype='c8');idx=np.asarray(idx);mask=np.asarray(mask,bool)
    groups=tuple(groups)
    if z.ndim!=3 or idx.ndim!=2 or idx.shape!=mask.shape or idx.dtype.kind not in 'iu' or not len(idx) or min(groups,default=0)<2 or any(not isinstance(g,(int,np.integer)) for g in groups) or sum(groups)!=len(z) or batch<1 or np.any(idx<0) or np.any(idx>=np.prod(z.shape[1:])):
        raise ValueError('invalid sequential tile inputs')
    n,l=idx.shape;flat=z.reshape(len(z),-1);phase=np.full((n,len(z)),complex(np.nan,np.nan),'c8');valid=np.zeros((n,len(groups)),bool);looks=np.zeros((n,len(groups)),np.int32)
    total=np.zeros((n,l),'c16');keep=np.zeros((n,l),bool)
    for i in range(0,n,batch):
        j=min(n,i+batch); state=None; start=0
        for k,g in enumerate(groups):
            end=start+g; samples=np.take(flat[start:end],idx[i:j],axis=1).transpose(1,0,2)
            ph,ok,c,state=advance(samples,mask[i:j],state,regularization=regularization,min_looks=min_looks)
            phase[i:j,start:end]=ph;valid[i:j,k]=ok;looks[i:j,k]=c;start=end
        total[i:j]=state.total;keep[i:j]=state.mask
    final=valid.all(axis=1)
    return phase,final,valid,looks,State(total,keep,len(z))
