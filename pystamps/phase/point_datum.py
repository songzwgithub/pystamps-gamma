"""S16E empirical cross-support datum. Not a joint integer adjustment."""
import numpy as np
def req(c,m):
    if not c: raise ValueError(m)
def stat(a):
    a=np.asarray(a,dtype='f8').ravel();req(np.isfinite(a).all(),'nonfinite statistic')
    return dict(n=len(a),median=float(np.median(a)),rmse=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.percentile(abs(a),95)),max_abs=float(np.max(abs(a)))) if len(a) else dict(n=0)
def axis(dates):
    d=dates.astype('U8');dt=np.array([np.datetime64(z[:4]+'-'+z[4:6]+'-'+z[6:]) for z in d]);t=(dt-dt[0]).astype('timedelta64[D]').astype(float)/365.2425;req(len(t)>2 and np.all(np.diff(t)>0),'date axis');x=t-t.mean();return x/(x@x)
def fit(diff,xy,w,block_m=500.,min_per_block=3,min_blocks=8):
    """diff = single - multi, epochs x matches; equal spatial-block weight."""
    req(diff.shape==(len(w),len(xy)) and np.isfinite(diff).all() and np.isfinite(xy).all(),'invalid inputs')
    grid=np.floor(xy/block_m).astype('i8');_,inv=np.unique(grid,axis=0,return_inverse=True);counts=np.bincount(inv);eligible=np.flatnonzero(counts>=min_per_block);req(len(eligible)>=min_blocks,f'only {len(eligible)} eligible blocks')
    med=np.stack([np.median(diff[:,inv==i],axis=1) for i in eligible],axis=1);offset=np.median(med,axis=1);offset-=offset[0]
    use=np.isin(inv,eligible);pred=np.zeros_like(diff[:,use]);actual=diff[:,use];groups=inv[use]
    loo=[]
    for i,b in enumerate(eligible):
        c=np.median(np.delete(med,i,axis=1),axis=1);c-=c[0];loo.append(c);pred[:,groups==b]=c[:,None]
    loo=np.stack(loo,axis=1);change=loo-offset[:,None];res=actual-pred
    return offset,dict(matches=len(xy),used=int(use.sum()),eligible_blocks=len(eligible),offset_mm=offset.tolist(),offset_rate_mm_yr=float(w@offset),pair_residual_mm=stat(diff-offset[:,None]),pair_rate_residual_mm_yr=stat(w@(diff-offset[:,None])),heldout_block_residual_mm=stat(res),heldout_block_rate_residual_mm_yr=stat(w@res),leave_block_offset_mm=stat(change),leave_block_offset_rate_mm_yr=stat(w@change),block_median_rate_spread_mm_yr=stat(w@(med-offset[:,None])))
