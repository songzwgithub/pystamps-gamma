"""Independent sparse temporal angular synchronization, no InSAR runtime.
C_ij = z_i conj(z_j). Fixed complete-case spatial support. The objective
is coherence-weighted phase consistency, NOT the EMI likelihood.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eig_banded


def plan_edges(n, lags=(1,2,3,4,5,10)):
    if n<2 or not lags or any(not isinstance(k,(int,np.integer)) or k<1 for k in lags) or 1 not in lags:
        raise ValueError('positive lags including 1 required')
    return np.array([(i,i+k) for k in sorted(set(lags)) if k<n for i in range(n-k)],dtype=np.int32)


def _check_edges(edges,n):
    e=np.asarray(edges)
    if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' or not len(e) or np.any(e<0) or np.any(e>=n) or np.any(e[:,0]>=e[:,1]) or len(np.unique(e,axis=0))!=len(e):
        raise ValueError('unique forward temporal edges required')
    return e


def _coherence(stack,idx,mask,edges):
    z=np.take(stack,idx,axis=1).transpose(1,0,2)
    use=mask & np.all(np.isfinite(z)&(abs(z)>0),axis=1)
    z=np.where(use[:,None,:],z,0);count=use.sum(1)
    d=np.sum(abs(z)**2,axis=-1,dtype=np.float64)
    out=np.empty((len(idx),len(edges)),dtype='c8')
    # Group contiguous temporal lags; no B x T x T matrix and no B x E x L gather.
    for k in np.unique(edges[:,1]-edges[:,0]):
        j=np.flatnonzero(edges[:,1]-edges[:,0]==k);i=edges[j,0]
        # contiguous plan_edges lags use slices, irregular edge lists use indexed arrays
        if len(i)==len(stack)-k and np.array_equal(i,np.arange(len(i))):
            v=np.sum(z[:,:-k]*z[:,k:].conj(),axis=-1,dtype=np.complex128)
        else:
            v=np.sum(z[:,i]*z[:,i+k].conj(),axis=-1,dtype=np.complex128)
        den=np.sqrt(d[:,i]*d[:,i+k]);out[:,j]=v/np.where(den>0,den,1)
    return out,count,np.all(d>0,axis=1)


def edge_coherence(stack,idx,mask,edges,*,batch=128):
    s=np.asarray(stack,dtype='c8');i=np.asarray(idx);m=np.asarray(mask,bool)
    if s.ndim!=3 or len(s)<2 or i.ndim!=2 or i.shape!=m.shape or i.dtype.kind not in 'iu' or not len(i) or batch<1 or np.any(i<0) or np.any(i>=np.prod(s.shape[1:])):raise ValueError('invalid support or stack')
    e=_check_edges(edges,len(s));s=s.reshape(len(s),-1)
    rows=[_coherence(s,i[k:k+batch],m[k:k+batch],e) for k in range(0,len(i),batch)]
    return tuple(np.concatenate(x,axis=0) for x in zip(*rows))


def _unit(z):
    return z/np.where(abs(z)>1e-14,abs(z),1)


def _adj(z,c,e):
    out=np.zeros_like(z)
    # each lag has unique sources and unique destinations
    for k in np.unique(e[:,1]-e[:,0]):
        j=np.flatnonzero(e[:,1]-e[:,0]==k);a,b=e[j].T
        out[:,a]+=c[:,j]*z[:,b];out[:,b]+=c[:,j].conj()*z[:,a]
    return out


def score(z,c,e):
    a,b=e.T
    return np.sum(np.real(c*z[:,a].conj()*z[:,b]),axis=1)/np.maximum(abs(c).sum(1),1e-30)


@dataclass(frozen=True)
class SyncResult:
    phase: np.ndarray
    valid: np.ndarray
    score_initial: np.ndarray
    score_final: np.ndarray
    stationarity_rad: np.ndarray
    min_cut_weight: np.ndarray
    spectral_gap: np.ndarray


def synchronize(c,edges,n,*,min_looks=None,counts=None,max_iter=80):
    """Banded spectral start + monotone unit-circle generalized power iteration.
    Requires a usable adjacent chain (conservative sufficient connectivity gate).
    Banded Hermitian eigensolver is CPU; no optimality certificate is claimed.
    """
    c=np.asarray(c,dtype='c16');e=_check_edges(edges,n)
    if c.ndim!=2 or c.shape[1]!=len(e) or max_iter<1:raise ValueError('invalid graph input')
    a,b=e.T;near=np.flatnonzero(b-a==1);near=near[np.argsort(a[near])]
    if len(near)!=n-1 or not np.array_equal(a[near],np.arange(n-1)):raise ValueError('adjacent chain missing')
    valid=np.all(np.isfinite(c),axis=1)&np.all(abs(c[:,near])>1e-8,axis=1)
    if min_looks is not None:
        counts=np.asarray(counts)
        if counts.shape!=(len(c),):raise ValueError('count shape mismatch')
        valid &= counts>=min_looks
    phase=np.full((len(c),n),complex(np.nan,np.nan),'c8');initial=np.full(len(c),np.nan);final=initial.copy();station=initial.copy();cut=initial.copy();gap=initial.copy()
    ids=np.flatnonzero(valid)
    if not len(ids):return SyncResult(phase,valid,initial,final,station,cut,gap)
    cc=c[ids];w=abs(cc);degree=np.zeros((len(ids),n));dc=np.zeros_like(degree)
    for k in np.unique(b-a):
        j=np.flatnonzero(b-a==k);i,l=e[j].T;degree[:,i]+=w[:,j];degree[:,l]+=w[:,j];dc[:,i]+=w[:,j];dc[:,l]-=w[:,j]
    cut[ids]=np.min(np.cumsum(dc,axis=1)[:,:-1],axis=1)
    chain=np.concatenate((np.ones((len(ids),1),'c16'),np.cumprod(_unit(cc[:,near].conj()),axis=1)),axis=1)
    bw=int(max(b-a));norm=cc/np.sqrt(degree[:,a]*degree[:,b]);z=chain.copy()
    # Banded upper storage: ab[bw+i-j,j] = A[i,j].
    for row in range(len(ids)):
        ab=np.zeros((bw+1,n),'c16');ab[bw+a-b,b]=norm[row]
        ev,v=eig_banded(ab,lower=False,select='i',select_range=(n-2,n-1),check_finite=False)
        gap[ids[row]]=ev[-1]-ev[-2];q=v[:,-1]
        if np.all(abs(q)>1e-12):z[row]=_unit(q)
    choose=score(chain,cc,e)>score(z,cc,e);z[choose]=chain[choose]
    initial[ids]=score(z,cc,e)
    # D+A is PSD by diagonal dominance; unit projection maximizes the minorizer.
    # Degree shift is constant on the unit torus, so this cannot lower objective.
    for _ in range(max_iter):
        v=_adj(z,cc,e)+degree*z;new=np.where(abs(v)>1e-14,_unit(v),z)
        step=np.max(abs(new-z));z=new
        if step<1e-8:break
    z*=z[:,:1].conj();final[ids]=score(z,cc,e)
    if np.any(final[ids]<initial[ids]-1e-10):raise RuntimeError('synchronization objective decreased')
    v=_adj(z,cc,e);station[ids]=np.sqrt(np.mean(np.where(abs(v)>1e-14,np.angle(v*z.conj()),np.pi)**2,axis=1))
    phase[ids]=z.astype('c8');phase[ids,0]=1+0j
    return SyncResult(phase,valid,initial,final,station,cut,gap)


def link_sparse(stack,idx,mask,*,lags=(1,2,3,4,5,10),batch=128,min_looks=20,max_iter=80):
    s=np.asarray(stack,dtype='c8');idx=np.asarray(idx);mask=np.asarray(mask,bool)
    e=plan_edges(len(s),lags);c,count,good=edge_coherence(s,idx,mask,e,batch=batch)
    c[~good]=np.nan
    out=[]
    for i in range(0,len(idx),batch):out.append(synchronize(c[i:i+batch],e,len(s),counts=count[i:i+batch],min_looks=min_looks,max_iter=max_iter))
    return SyncResult(*(np.concatenate([getattr(q,k) for q in out],axis=0) for k in SyncResult.__dataclass_fields__)),e,c,count
