"""S16C rectangular sublook statistics. Not calibrated to native sp_stat.
Apply validity masks and temporal averaging externally; threshold on mean amplitude.
"""
import numpy as np
from scipy import fft
def req(c,m):
    if not c: raise RuntimeError(m)
def bands(power,n=4):
    power=np.asarray(power,dtype='f8');req(np.isfinite(power).all() and power.sum()>0,'bad spectral energy');c=np.cumsum(power)/power.sum();a=int(np.searchsorted(c,.01));b=int(np.searchsorted(c,.99))+1;req(b-a>=n,'too narrow spectrum');return np.linspace(a,b,n+1).round().astype(int)
def divide(num,den,valid):
    return np.clip(np.divide(num,den,out=np.full(den.shape,np.nan,'f4'),where=valid&(den>0)),0,1)
def formulas(s,e,r,valid):
    # Use S16A identical float32 accumulation for baseline power.  Excluding
    # reference is algebraic; compute difference in float64 to limit cancellation.
    p=np.abs(s)**2
    c0=divide(p,16*e,valid)
    c1=np.sqrt(c0)
    e15=np.maximum(e.astype('f8')-np.abs(r.astype('c16'))**2,0)
    c2=divide(np.abs(s.astype('c16')-r),np.sqrt(15*e15),valid&(np.abs(r)>0))
    c3=divide(np.abs(p-e),15*e,valid)
    return (c0,c1,c2,c3)
def score(z,workers=1,ref=5):
    valid=np.isfinite(z)&(abs(z)>0);z=np.where(valid,z,0).astype('c8');F=fft.fftshift(fft.fft2(z,workers=workers));del z
    p=np.abs(F)**2;yy=bands(p.sum(1,dtype='f8'));xx=bands(p.sum(0,dtype='f8'));del p
    accum=np.zeros(F.shape,'c8');energy=np.zeros(F.shape,'f4');tmp=np.zeros(F.shape,'c8');r=None
    for i in range(4):
        for j in range(4):
            sl=np.s_[yy[i]:yy[i+1],xx[j]:xx[j+1]];tmp[sl]=F[sl]
            look=fft.ifft2(fft.ifftshift(tmp),workers=workers)/np.sqrt((yy[i+1]-yy[i])*(xx[j+1]-xx[j]))
            accum+=look;energy+=abs(look)**2;tmp[sl]=0
            if i*4+j==ref:r=look.astype('c8',copy=True)
    del F,tmp,look
    return formulas(accum,energy,r,valid),dict(range_bins=xx.tolist(),azimuth_bins=yy.tolist())

def mean_amplitude(slcs, workers=1, min_valid_fraction=1.0):
    """Average per-date amplitude16 scores, not sqrt(mean power)."""
    if not 0 < min_valid_fraction <= 1: raise ValueError('invalid valid fraction')
    total=count=None; n=0
    for z in slcs:
        a=score(z,workers)[0][1]; good=np.isfinite(a)
        if total is None: total=np.zeros(a.shape,'f8');count=np.zeros(a.shape,'i4')
        if a.shape!=total.shape: raise ValueError('SLC shape mismatch')
        total+=np.where(good,a,0);count+=good;n+=1
    if not n: raise ValueError('empty SLC stack')
    return np.divide(total,count,out=np.full(total.shape,np.nan),where=(count>=np.ceil(n*min_valid_fraction))&(count>0)),count
