"""Independent batched DS kernels. NumPy CPU and optional JAX GPU.
Input SLC axis (epoch,row,column), output phase convention C_ij=z_i conj(z_j).
No external InSAR runtime. All windows must fit in the supplied halo.
"""
import numpy as np
from scipy.stats import chi2


def amplitude_power(stack):
    z=np.asarray(stack)
    if z.ndim!=3 or len(z)<2 or z.dtype.kind!='c': raise ValueError('complex (epoch,row,col) stack required')
    valid=np.isfinite(z)&(np.abs(z)>0)
    # Complete-case common support; do not treat missing acquisitions as observations.
    power=np.mean(np.where(valid,np.abs(z).astype('f8')**2,0),axis=0)
    return np.where(valid.all(axis=0)&(power>0),power,np.nan)


def centers(shape, half=(7,14), stride=(2,10)):
    if len(shape)!=2 or any(a<1 for a in (*half,*stride)): raise ValueError('bad window')
    y=np.arange(stride[0]//2,shape[0],stride[0]); x=np.arange(stride[1]//2,shape[1],stride[1])
    y=y[(y>=half[0])&(y+half[0]<shape[0])]; x=x[(x>=half[1])&(x+half[1]<shape[1])]
    yy,xx=np.meshgrid(y,x,indexing='ij'); return np.column_stack((yy.ravel(),xx.ravel()))


def support(power, points, n, half=(7,14), alpha=.001):
    """Two-sample exponential-intensity GLRT, asymptotic chi-square(1).
    Uses the same n real acquisitions at each pixel. Not a calibrated p-value
    under temporal correlation. Excludes the center from covariance support.
    """
    power=np.asarray(power,float);p=np.asarray(points);hy,hx=half
    if power.ndim!=2 or p.ndim!=2 or p.shape[1]!=2 or p.dtype.kind not in 'iu' or n<2 or not 0<alpha<1: raise ValueError('invalid support input')
    if np.any(p<np.array(half)) or np.any(p+np.array(half)>=power.shape): raise ValueError('missing halo')
    dy,dx=np.meshgrid(np.arange(-hy,hy+1),np.arange(-hx,hx+1),indexing='ij')
    idx=(p[:,0,None]+dy.ravel())*power.shape[1]+p[:,1,None]+dx.ravel()
    a=power[p[:,0],p[:,1]][:,None]; b=power.ravel()[idx]
    good=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
    # 2 log((a+b)/2)-log(a)-log(b), stable for large dynamic ranges.
    la=np.log(np.where(good,a,1)); lb=np.log(np.where(good,b,1))
    stat=2*n*(2*(np.logaddexp(la,lb)-np.log(2.))-la-lb)
    mask=good&(stat<=chi2.ppf(1-alpha,1));mask[:,len(dy.ravel())//2]=False
    return idx.astype(np.int32),mask


def _batch(xp, stack, idx, mask, reference, regularization, min_looks):
    # gather B x T x L; all epochs must be valid in each sample
    z=xp.take(stack,idx,axis=1).transpose(1,0,2)
    use=mask & xp.all(xp.isfinite(z)&(xp.abs(z)>0),axis=1)
    z=xp.where(use[:,None,:],z,0);count=xp.sum(use,axis=1)
    g=z@xp.conj(z.swapaxes(-1,-2));d=xp.real(xp.diagonal(g,axis1=-2,axis2=-1));den=xp.sqrt(d[:,:,None]*d[:,None,:])
    C=g/xp.where(den>0,den,1);C=(C+xp.conj(C.swapaxes(-1,-2)))*.5
    t=stack.shape[0];I=xp.eye(t,dtype=C.dtype);valid=(count>=min_looks)&xp.all(d>0,axis=1)&xp.all(xp.isfinite(C),axis=(1,2))
    R=(1-regularization)*C+regularization*I; mag=xp.abs(R)
    # Reject indefinite magnitude matrices rather than silently switching estimator.
    ev=xp.linalg.eigvalsh(xp.where(valid[:,None,None],mag,I.real));pd=valid&(ev[:,0]>1e-7*ev[:,-1])
    mag=xp.where(pd[:,None,None],mag,I.real)
    inv=xp.linalg.solve(mag,xp.broadcast_to(I.real,mag.shape));M=inv*R;M=(M+xp.conj(M.swapaxes(-1,-2)))*.5
    M=xp.where(pd[:,None,None],M,I);eig,V=xp.linalg.eigh(M);v=V[:,:,0];amp=xp.abs(v);gap=eig[:,1]-eig[:,0]
    ok=pd&(gap>1e-7*xp.maximum(1,xp.max(xp.abs(eig),axis=1)))&xp.all(amp>1e-8,axis=1)
    ph=v/xp.where(amp>0,amp,1);ph=ph*xp.conj(ph[:,reference:reference+1]);ph=xp.where(ok[:,None],ph,xp.asarray(complex(np.nan,np.nan),dtype=ph.dtype))
    iu,ju=np.triu_indices(t,1);w=xp.abs(C[:,iu,ju]);ws=xp.sum(w,axis=1)
    score=xp.sum(xp.real(C[:,iu,ju]*xp.conj(ph[:,iu])*ph[:,ju]),axis=1)/xp.where(ws>0,ws,1)
    return ph,count,ok,xp.where(ok,gap,np.nan),xp.where(ok,score,np.nan),C


class BatchEMI:
    """Reusable compiled kernel with bounded batch memory; no silent GPU fallback."""
    def __init__(self, *, reference=0, regularization=.1, min_looks=20, device='cpu'):
        if reference<0 or not 0<=regularization<1 or min_looks<2 or device not in ('cpu','gpu'): raise ValueError('invalid estimator parameters')
        self.ref=reference;self.reg=regularization;self.min=min_looks;self.device=device
        if device=='gpu':
            import jax, jax.numpy as jnp
            jax.config.update('jax_default_matmul_precision','highest');self.jax=jax; self.gpu=jax.devices('gpu')[0]
            self.fn=jax.jit(lambda s,i,m:_batch(jnp,s,i,m,self.ref,self.reg,self.min))
    def run(self, stack, idx, mask, *, batch=128, covariance=False):
        s=np.asarray(stack,dtype='c8'); idx=np.asarray(idx);mask=np.asarray(mask,bool)
        if s.ndim!=3 or not 2<=len(s) or self.ref>=len(s) or idx.ndim!=2 or idx.shape!=mask.shape or idx.dtype.kind not in 'iu' or not len(idx) or batch<1 or np.any(idx<0) or np.any(idx>=s.shape[1]*s.shape[2]): raise ValueError('invalid batch input')
        s=s.reshape(len(s),-1); parts=[]
        if self.device=='gpu': s=self.jax.device_put(s,self.gpu)
        for start in range(0,len(idx),batch):
            i=idx[start:start+batch]; m=mask[start:start+batch];n=len(i)
            if self.device=='gpu':
                # pad final block to prevent a second compilation
                i=np.pad(i,((0,batch-n),(0,0)));m=np.pad(m,((0,batch-n),(0,0)))
                r=self.fn(s,self.jax.device_put(i,self.gpu),self.jax.device_put(m,self.gpu))
            else:r=_batch(np,s,i,m,self.ref,self.reg,self.min)
            parts.append(tuple(np.asarray(x)[:n] for x in (r if covariance else r[:5])))
        return tuple(np.concatenate(x,axis=0) for x in zip(*parts))
