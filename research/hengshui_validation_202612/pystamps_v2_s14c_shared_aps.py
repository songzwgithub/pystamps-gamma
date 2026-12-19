#!/usr/bin/env python3
"""S14C cached shared epoch APS experiment; optional additive module installation.
Requires S14A/B caches. No new integer lifts, no final-product input to prediction.
"""
# BEGIN CORE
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
# END CORE

import argparse, datetime as dt, json, os
from pathlib import Path
ROOT=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc')
WORK=Path.home()/'software/pystamps-v2-validation'
A=WORK/'aletsch_s14a_20261216-102721-466539'
B=WORK/'aletsch_s14b_20261216-103051-383234'
AUD=WORK/'aletsch_fast_audit_20261216-101713-518631'
N=183308

def require(c,m):
    if not c: raise ValueError(m)
def emit(k,v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(len(a)),median=float(np.median(a)),rmse=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.quantile(abs(a),.95))) if len(a) else dict(n=0)
def read(p,typ,shape):
    require(p.is_file() and p.stat().st_size==int(np.prod(shape))*np.dtype(typ).itemsize,f'wrong size {p}');return np.memmap(p,mode='r',dtype=typ,shape=shape)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def quality(p,k):return (p[k+'rms']<=.7)&p[k+'support'].astype(bool)&(p[k+'local_coherence']>=.7)
def selftest():
    rng=np.random.default_rng(42);xy=[rng.uniform(-100,100,(300,2)),rng.uniform(-100,100,(300,2))];h=[rng.uniform(500,2000,300) for k in (0,1)];t=np.arange(5,dtype=float);ids=[np.arange(300),np.arange(300,600)];s=[t[:,None]*np.ones((1,300))*c for c in (3.,-4.)];stable=[np.ones(300,bool),np.ones(300,bool)]
    f,ok,diag=shared_epoch_aps(xy,h,s,stable,ids,[0,0],7.)
    require(all(x.all() for x in ok),'missing synthetic support');np.testing.assert_allclose(diag['offset'],-7*t,atol=1e-9)
    for x in f:np.testing.assert_allclose(x,0,atol=1e-9)
    # Full temporal slope must be retained for an elevation-dependent field.
    s=[t[:,None]*(.02*z)[None,:] for z in h]
    # height trend itself is independently exactly recoverable
    _,pred=robust_height_field(h[0],s[0],h[1]);np.testing.assert_allclose(pred,s[1],atol=1e-9)
    val,c=spatial_average(xy[0],np.ones((5,300)),np.array([[1e5,1e5]]),100,4);require(c[0]==0 and np.isnan(val).all(),'unsupported target extrapolated')
    emit('PASS S14C SELFTEST',dict(cross_type_offset=True,height_trend=True,no_extrapolation=True))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--cache-a',type=Path,default=A);p.add_argument('--cache-b',type=Path,default=B);p.add_argument('--audit',type=Path,default=AUD);p.add_argument('--selftest',action='store_true');p.add_argument('--install',action='store_true');a=p.parse_args();selftest()
    if a.install:
        dest=Path.cwd()/'pystamps/phase/point_aps.py';require(dest.parent.is_dir(),'run from repository root')
        code=Path(__file__).read_text().split('# BEGIN CORE\n',1)[1].split('# END CORE',1)[0];compile(code,str(dest),'exec')
        require(not dest.exists() or dest.read_text()==code,'point_aps.py already exists with different contents');dest.write_text(code);emit('INSTALLED',dict(path=str(dest),default_pipeline_changed=False))
    if a.selftest:return
    import h5py
    r=a.root/'results';f=r/'Aletsch_final_result';out=a.cache_a.parent/('aletsch_s14c_'+dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'));out.mkdir(exist_ok=False)
    with h5py.File(a.audit/'official_reference.h5','r') as z:
        require(z.attrs['schema']=='aletsch.official_reference.v1','wrong reference schema');pairs=z['ifg_pairs'][:];dates=z['dates'][:].astype('U8');typ=z['support_type'][:];pt=z['radar_xy'][:];h0=z['initial_height_m'][:]
    require(np.array_equal(pt,read(r/'pt','>i4',(N,2))),'archive point identity mismatch')
    dd=np.array([dt.datetime.strptime(d,'%Y%m%d').date() for d in dates],dtype='datetime64[D]');t=(dd-dd[0]).astype(float)/365.2425;x=t-t.mean();D=np.zeros((len(pairs),len(t)));D[np.arange(len(pairs)),pairs[:,0]]=-1;D[np.arange(len(pairs)),pairs[:,1]]=1;require(np.linalg.matrix_rank(D)==24,'unexpected network rank');I=np.linalg.pinv(D[:,1:]);wave=.055465759531382094;fac=-wave*1000/(4*np.pi)
    def slope(mm):return x@mm/(x@x)
    def ifg_mm(y):return fac*np.vstack((np.zeros(y.shape[1]),I@y))
    par={k.strip():v.strip().split()[0] for line in (r/'EQA.dem_par').read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()};pixel=abs(float(par['post_lon']))*111320*np.cos(np.deg2rad(float(par['corner_lat'])+float(par['post_lat'])*int(par['nlines'])/2))
    rows=[];xy=[];hs=[];series=[];stable=[];ids=[];refs=[]
    for k in (0,1):
        p=load(a.cache_a/f'type_{k}_prediction.npz');b=load(a.cache_b/f'type_{k}_prediction.npz');i=p['point_id'];require(np.array_equal(i,b['point_id']) and np.all(typ[i]==k),'cache mismatch');refidx=np.flatnonzero(i==int(p['reference_id']));require(len(refidx)==1 and int(p['reference_id'])==int(b['reference_id']),'reference mismatch');ref=int(refidx[0]);n=len(i)
        require(p['iter_los'].shape==(25,n) and p['iter_aps'].shape==(66,n),'unexpected cache dimensions');np.testing.assert_allclose(b['los_mm'],p['iter_los']-t[:,None]*b['aps_slope_removed_mm_yr'],atol=1e-7)
        mm=p['iter_los']+ifg_mm(p['iter_aps']);mm-=mm[0].copy();mm-=mm[:,ref,None].copy();q=quality(p,'iter_');s=b['stable'].astype(bool)&q
        xy.append(p['xy_initial_m']);hs.append(h0[i]+p['iter_height']);series.append(mm);stable.append(s);ids.append(i);refs.append(ref);rows.append((p,b,q))
    fields,supported,diag=shared_epoch_aps(xy,hs,series,stable,ids,refs,pixel)
    emit('SHARED_APS',dict(stable=[int(x.sum()) for x in stable],cross_support_overlap=diag['overlap'],offset_mm=stat(diag['offset']),offset_mad_mm=stat(diag['offset_mad']),multi_guide_supported=diag['multi_guide_supported'],spatial_support=[int(x.sum()) for x in supported],radius_m=float(75*pixel)))
    predictions=[]
    for k,(p,b,q) in enumerate(rows):
        ok=supported[k];m=fields[k];old=b['los_mm'];new=old.copy();new[:,ok]=series[k][:,ok]-m[:,ok];aps=b['aps_rad'].copy();aps[:,ok]=(D@m[:,ok])/fac
        np.testing.assert_allclose(new,series[k]-ifg_mm(aps),atol=1e-7)
        require(np.max(abs(new[:,refs[k]]))<1e-7,'reference datum changed');np.testing.assert_allclose(D[:,1:]@I@aps,aps,atol=1e-7)
        # Freeze predictions before final data reads. Unsupported points keep B result.
        np.savez_compressed(out/f'type_{k}_prediction.npz',point_id=ids[k],reference_id=p['reference_id'],los_mm=new,velocity_mm_yr=slope(new),aps_rad=aps,shared_support=ok,stable=stable[k],quality=q,unwrapped=p['iter_unwrapped'])
        predictions.append(new)
        emit('PREDICTION',dict(support=k,points=len(ids[k]),shared_supported=int(ok.sum()),correction_from_b_mm_yr=stat((slope(new)-slope(old))[ok]),integer_changes=0,quality_unchanged=int(q.sum())))
    truth=read(f/'pmask_070A','u1',(N,))==1;gd0=read(f/'pdisp_ts2','>f4',(25,N))
    for k,(p,b,q) in enumerate(rows):
        i=ids[k];ref=refs[k];gt=truth[i];require(gt[ref],'reference not official-valid');gd=np.array(gd0[:,i],float)*1000;gd-=gd[0].copy();gd-=gd[:,ref,None].copy();fixed=gt&quality(p,'baseline_')&q
        def ev(mm,m):return dict(points=int(m.sum()),los_mm=stat((mm-gd)[:,m]),rate_mm_yr=stat((slope(mm)-slope(gd))[m]))
        result={name:dict(all_official=ev(mm,gt),fixed_common=ev(mm,fixed),fixed_shared=ev(mm,fixed&supported[k])) for name,mm in [('iter2',p['iter_los']),('s14b',b['los_mm']),('shared_epoch',predictions[k])]}
        emit('FIXED_COMPARISON',dict(support=k,models=result))
    emit('COMPLETE',dict(work=str(out),note='cached shared epoch APS, stable mask inherited from S14B; unsupported fallback; separate deformation datums; no integer changes or new acceptance claim; final products evaluation only'))
if __name__=='__main__':main()
