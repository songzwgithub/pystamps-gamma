"""Independent amplitude-dispersion PS candidate selection and phase observations.
Candidate selection is not deformation quality certification. No InSAR imports.
Coordinates are zero-based radar (x range, y azimuth)."""
import numpy as np


def amplitude_dispersion(stack):
    z=np.asarray(stack)
    if z.ndim!=3 or z.dtype.kind!='c' or len(z)<3:
        raise ValueError('complex (epoch,row,col) stack, >=3 epochs required')
    # S21A complete-case amplitude calibration: one gain per acquisition.
    valid=np.all(np.isfinite(z)&(np.abs(z)>0),axis=0)
    if valid.sum()<10: raise ValueError('insufficient complete-case calibration pixels')
    amp=np.abs(z[:,valid]).astype('f8')
    gains=amp.mean(axis=1);gains/=np.exp(np.mean(np.log(gains)))
    amp/=gains[:,None];mean=amp.mean(axis=0)
    adi=np.full(valid.shape,np.nan);power=adi.copy()
    adi[valid]=amp.std(axis=0)/mean;power[valid]=mean
    return adi,power,gains,valid


def select_candidates(adi,mean,*,threshold=.4,cap=None,block=32,margin=0):
    """Fixed ADI gate; optional pilot budget by round-robin spatial block rank.
    Budget is a diagnostic restriction, not a production PS selection rule."""
    adi=np.asarray(adi,float);mean=np.asarray(mean,float)
    if adi.ndim!=2 or mean.shape!=adi.shape or not 0<threshold<1 or block<1 or margin<0 or (cap is not None and cap<1):
        raise ValueError('invalid candidate parameters')
    h,w=adi.shape
    y,x=np.indices((h,w));eligible=np.isfinite(adi)&np.isfinite(mean)&(mean>0)&(adi<=threshold)&(x>=margin)&(x<w-margin)&(y>=margin)&(y<h-margin)
    k=np.flatnonzero(eligible);n=len(k)
    if cap is not None and n>cap:
        cell=(y.ravel()[k]//block)*((w+block-1)//block)+x.ravel()[k]//block
        # First order each block by ADI, brightness and deterministic pixel index.
        order=np.lexsort((k,-mean.ravel()[k],adi.ravel()[k],cell));s=cell[order]
        start=np.r_[True,s[1:]!=s[:-1]];rank=np.arange(n)-np.maximum.accumulate(np.where(start,np.arange(n),0))
        # Equal round-robin ranks across blocks; prefer best ADI within a rank.
        j=k[order];keep=np.lexsort((j,-mean.ravel()[j],adi.ravel()[j],rank))[:cap];k=np.sort(j[keep])
    return np.column_stack((k%w,k//w)),n


def sample_radar_dem(dem,xy,looks=1):
    """Linear range interpolation on declared multilook pixel-center grid."""
    d=np.asarray(dem);p=np.asarray(xy)
    if d.ndim!=2 or p.ndim!=2 or p.shape[1]!=2 or p.dtype.kind not in 'iu' or looks<1:raise ValueError('invalid DEM grid/coordinates')
    x,y=p.T;u=(x-(looks-1)/2)/looks;lo=np.floor(u).astype(int);f=u-lo;hi=lo+(f!=0)
    ok=(y>=0)&(y<d.shape[0])&(lo>=0)&(hi<d.shape[1]);h=np.full(len(p),np.nan)
    j=np.flatnonzero(ok);a=np.asarray(d[y[j],lo[j]],float);b=np.asarray(d[y[j],hi[j]],float)
    h[j]=(1-f[j])*a+f[j]*b
    ok &= np.isfinite(h)&(h>-1000)&(h<9000);h[~ok]=np.nan
    return h,ok


def network(n,lag=3):
    if n<3 or lag<1:raise ValueError('invalid time network')
    return np.array([(i,j) for i in range(n) for j in range(i+1,min(i+lag+1,n))],dtype='i4')


def observations(slc,ranges,ranges_plus,ranges_minus,pairs,wavelength,reference,delta=1.):
    """Native phase convention master*conj(slave), height derivative of
    +4pi/lambda*(R_slave-R_master) at fixed reference radar coordinate.
    Central differences use *differential* ranges to limit cancellation."""
    s=np.asarray(slc);r,rp,rm=map(lambda a:np.asarray(a,float),(ranges,ranges_plus,ranges_minus));pairs=np.asarray(pairs)
    if s.ndim!=2 or not (s.shape==r.shape==rp.shape==rm.shape) or wavelength<=0 or delta<=0 or not 0<=reference<len(s):raise ValueError('invalid phase inputs')
    if not np.all(np.isfinite(s)&(np.abs(s)>0)) or not all(np.isfinite(a).all() for a in (r,rp,rm)):raise ValueError('nonfinite geometry or samples')
    if pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype.kind not in 'iu' or np.any(pairs<0) or np.any(pairs>=len(s)) or np.any(pairs[:,0]>=pairs[:,1]):raise ValueError('invalid network')
    k=4*np.pi/wavelength;i,j=pairs.T
    phase=k*(r-r[reference]);p=s.astype('c16')/np.abs(s).astype('f8')*np.exp(1j*phase)
    z=(p[i]*p[j].conj()).astype('c8');hc=k*((rp[j]-rp[i])-(rm[j]-rm[i]))/(2*delta)
    return z,hc
