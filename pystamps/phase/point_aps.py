import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


def spatial_average(source_xy, values, target_xy, radius, min_count=4,
                    source_ids=None, target_ids=None):
    """Triangular distance weights; exclude identical observation IDs if supplied.
    Values are (epoch, source); no extrapolation beyond radius.
    """
    source_xy=np.asarray(source_xy,float); target_xy=np.asarray(target_xy,float)
    values=np.asarray(values,float)
    if values.ndim!=2 or values.shape[1]!=len(source_xy) or not np.isfinite(values).all():
        raise ValueError('invalid spatial observations')
    out=np.full((len(values),len(target_xy)),np.nan); count=np.zeros(len(target_xy),int)
    tree=cKDTree(source_xy)
    for a in range(0,len(target_xy),256):
        b=min(a+256,len(target_xy)); groups=tree.query_ball_point(target_xy[a:b],radius,workers=4)
        ii=[];jj=[];ww=[]
        for k,g in enumerate(groups):
            j=np.asarray(g,dtype=int)
            if source_ids is not None and target_ids is not None:
                j=j[source_ids[j]!=target_ids[a+k]]
            d=np.linalg.norm(source_xy[j]-target_xy[a+k],axis=1); w=np.maximum(0,1-d/radius)
            keep=w>0; j=j[keep];w=w[keep];count[a+k]=len(j)
            if len(j)>=min_count:
                ii.extend([k]*len(j));jj.extend(j.tolist());ww.extend((w/w.sum()).tolist())
        mat=csr_matrix((ww,(ii,jj)),shape=(b-a,len(source_xy)))
        good=count[a:b]>=min_count; block=(mat@values.T).T
        out[:,a:b][:,good]=block[:,good]
    return out,count


def robust_height_field(h, y, target_h):
    """Robust per-epoch intercept + elevation term; no temporal detrending."""
    h=np.asarray(h,float); y=np.asarray(y,float); target_h=np.asarray(target_h,float)
    center=np.median(h); scale=max(1.,np.std(h)); X=np.column_stack((np.ones(len(h)),(h-center)/scale)); Z=np.column_stack((np.ones(len(target_h)),(target_h-center)/scale))
    beta=np.linalg.lstsq(X,y.T,rcond=None)[0]
    for k in range(len(y)):
        for _ in range(3):
            r=y[k]-X@beta[:,k]; med=np.median(r); s=max(.1,1.4826*np.median(abs(r-med)))
            w=np.sqrt(np.minimum(1,1.5*s/np.maximum(abs(r-med),1e-12)))
            beta[:,k]=np.linalg.lstsq(X*w[:,None],y[k]*w,rcond=None)[0]
    return (X@beta).T,(Z@beta).T


def shared_epoch_aps(xy,h,series,stable,ids,refs,pixel,min_overlap=30):
    """Shared APS on two support types with independently referenced phase series.
    Offset is estimated only from nearby stable cross-type pairs and used solely
    to align APS samples, not to align final deformation. No extrapolation.
    Multi-look guide is spatially averaged only for APS estimation. Outputs are
    relative to each input type's reference; unsupported locations flagged.
    """
    guide=[np.array(s,float,copy=True) for s in series]
    j=np.flatnonzero(stable[1]); sm,c=spatial_average(xy[1][j],guide[1][:,j],xy[1],15*pixel,4,ids[1][j],ids[1]); good=c>=4
    guide[1][:,good]=sm[:,good]
    a=np.flatnonzero(stable[0]); b=np.flatnonzero(stable[1]);
    if min(len(a),len(b))<20: raise ValueError('too few stable APS samples')
    # Use unsmoothed single-look, smoothed multi-look guide; cross-support local
    # differences may include residual deformation or integer error, use median.
    cross,crossn=spatial_average(xy[0][a],guide[0][:,a],xy[1][b],20*pixel,4)
    goodcross=crossn>=4
    if goodcross.sum()<min_overlap: raise ValueError('insufficient cross-support overlap')
    diff=guide[1][:,b[goodcross]]-cross[:,goodcross]; offset=np.median(diff,axis=1)
    guide[1]-=offset[:,None]
    X=np.concatenate([xy[0][a],xy[1][b]]); H=np.r_[h[0][a],h[1][b]]; Y=np.concatenate([guide[0][:,a],guide[1][:,b]],axis=1); sid=np.r_[ids[0][a],ids[1][b]]
    T=np.concatenate(xy); th=np.concatenate(h); tid=np.concatenate(ids)
    trend_src,trend=robust_height_field(H,Y,th)
    residual,n=spatial_average(X,Y-trend_src,T,75*pixel,4,sid,tid)
    field=residual+trend; ok=(n>=4)&np.isfinite(field).all(0)
    ret=[]; support=[]; counts=[]; start=0
    for k in (0,1):
        end=start+len(xy[k]); f=field[:,start:end].copy(); m=ok[start:end].copy(); r=int(refs[k]);
        if not m[r]: raise ValueError(f'no shared APS support at type {k} reference')
        f-=f[:,r,None].copy();f-=f[0].copy();f[:,~m]=np.nan
        ret.append(f);support.append(m);counts.append(n[start:end].copy());start=end
    return ret,support,dict(overlap=int(goodcross.sum()),offset=offset,offset_mad=np.median(abs(diff-offset[:,None]),axis=1),multi_guide_supported=int(good.sum()),counts=counts)
