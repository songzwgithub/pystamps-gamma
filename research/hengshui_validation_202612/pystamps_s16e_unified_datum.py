#!/usr/bin/env python3
"""S16E: cached S16D datum harmonization, no integer/APS/quality changes.
Cross-support shifts are candidate empirical estimates, not physical identity.
"""
import argparse, json, os, hashlib
from pathlib import Path
import numpy as np
import h5py

WORK=Path.home()/'software/pystamps-v2-validation'
ROOT=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc')

def req(c,m):
    if not c: raise ValueError(m)
def emit(k,**v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,dtype='f8').ravel();req(np.isfinite(a).all(),'nonfinite statistic')
    return dict(n=len(a),median=float(np.median(a)),rmse=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.percentile(abs(a),95)),max_abs=float(np.max(abs(a)))) if len(a) else dict(n=0)
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def keys(x):
    x=np.asarray(x);req(x.ndim==2 and x.shape[1]==2 and np.issubdtype(x.dtype,np.integer),'bad radar coordinates');req(np.all((x>=0)&(x<np.array([8100,1500]))),'radar bounds');return x[:,1].astype('i8')*8100+x[:,0]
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
def selftest():
    rng=np.random.default_rng(42);t=np.arange(5.)/10;x=t-t.mean();w=x/(x@x);xy=np.repeat(np.array([[1000*i,1000*j] for i in range(4) for j in range(4)]),6,axis=0)+rng.uniform(10,30,(96,2));d=t[:,None]*np.ones((1,96))*7.;d[:,0]+=t*1000
    off,diag=fit(d,xy,w);np.testing.assert_allclose(off,7*t);assert diag['eligible_blocks']==16;assert diag['leave_block_offset_rate_mm_yr']['max_abs']<1e-10
    try: fit(d[:,:6],xy[:6],w)
    except ValueError: pass
    else: raise AssertionError('missing support accepted')
    a=rng.normal(size=(5,96));np.testing.assert_allclose(np.diff(a+off[:,None],axis=1),np.diff(a,axis=1),atol=1e-12)
    emit('PASS S16E SELFTEST',offset=True,outlier=True,insufficient_support=True,spatial_difference_invariance=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p,dt,shape):
    req(p.stat().st_size==np.prod(shape)*np.dtype(dt).itemsize,f'wrong archive size {p}');return np.memmap(p,mode='r',dtype=dt,shape=shape)
def evaluate(root,s,aligned,w,refxy):
    r=root/'results';f=r/'Aletsch_final_result';n=183308;pt=read(f/'pt','>i4',(n,2));typ=read(r/'pmask_multilook','u1',(n,));q=read(f/'pmask_070A','u1',(n,)).astype(bool);g=read(f/'pdisp_ts2','>f4',(len(w),n));ref=np.flatnonzero((typ==0)&q&np.all(pt==refxy,axis=1));req(len(ref)==1,'single datum not official final; cannot evaluate global datum');gd=np.asarray(g[:,ref[0]],float)*1000;gd-=gd[0]
    for k in (0,1):
        j=np.flatnonzero((typ==k)&q);p=np.flatnonzero(s[k]['quality']);_,a,b=np.intersect1d(keys(s[k]['radar_xy'][p]),keys(pt[j]),return_indices=True);ii=p[a];jj=j[b];truth=np.asarray(g[:,jj],float)*1000;truth-=truth[0].copy();truth-=gd[:,None]
        res={}
        for m in ('B','C'):
            diff=aligned[m][k][:,ii]-truth;res[m]=dict(los_mm=stat(diff),rate_mm_yr=stat(w@diff))
        emit('GLOBAL_DATUM_EVALUATION',support=k,common=len(ii),reference_radar=refxy.tolist(),models=res)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=WORK/'aletsch_s16d_amplitude_v1');p.add_argument('--out',type=Path,default=WORK/'aletsch_s16e_datum_v1');p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--block-m',type=float,default=500);p.add_argument('--min-per-block',type=int,default=3);p.add_argument('--min-blocks',type=int,default=8);p.add_argument('--max-loo-mm',type=float,default=2);p.add_argument('--max-loo-rate',type=float,default=2);p.add_argument('--no-evaluation',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    req(a.block_m>0 and a.min_per_block>=2 and a.min_blocks>=4 and a.max_loo_mm>0 and a.max_loo_rate>0,'invalid settings');src=a.source.resolve();out=a.out.resolve();req(out!=src and src not in out.parents and out not in src.parents,'separate output directory required');files=[src/f'type_{k}_final.npz' for k in (0,1)];s=[load(p) for p in files];w=axis(s[0]['dates']);req(np.array_equal(s[0]['dates'],s[1]['dates']),'dates mismatch')
    ref=[]
    for k,z in enumerate(s):
        n=len(z['point_id']);req(len(np.unique(keys(z['radar_xy'])))==n and len(np.unique(z['point_id']))==n,'nonunique type identity');req(z['quality'].shape==(n,) and z['xy_initial_m'].shape==(n,2),'bad shapes');r=np.flatnonzero(z['point_id']==int(z['reference_id']));req(len(r)==1,'bad reference');ref.append(int(r[0]));req(np.isfinite(z['xy_initial_m']).all(),'invalid xy')
        for m in ('B','C'):
            y=z[m+'_los_mm'];req(y.shape==(len(w),n) and np.isfinite(y).all(),'bad displacement');req(np.max(abs(y[0]))<1e-6 and np.max(abs(y[:,r[0]]))<1e-6,'unexpected reference datum');np.testing.assert_allclose(w@y,z[m+'_velocity_mm_yr'],atol=1e-6,rtol=1e-6)
    req(not np.intersect1d(s[0]['point_id'],s[1]['point_id']).size,'overlapping IDs');i=[np.flatnonzero(z['quality']) for z in s];_,u,v=np.intersect1d(keys(s[0]['radar_xy'][i[0]]),keys(s[1]['radar_xy'][i[1]]),return_indices=True);j=[i[0][u],i[1][v]];xy=s[0]['xy_initial_m'][j[0]];refxy=s[0]['radar_xy'][ref[0]];emit('DATUM_INPUT',accepted=[len(x) for x in i],exact_colocated_accepted=len(u),reference_radar=[z['radar_xy'][r].tolist() for z,r in zip(s,ref)],reference_quality=[bool(z['quality'][r]) for z,r in zip(s,ref)])
    aligned={};diags={};offsets={}
    for m in ('B','C'):
        y=[z[m+'_los_mm'] for z in s];diff=y[0][:,j[0]]-y[1][:,j[1]];off,d=fit(diff,xy,w,a.block_m,a.min_per_block,a.min_blocks);ok=d['leave_block_offset_mm']['max_abs']<=a.max_loo_mm and d['leave_block_offset_rate_mm_yr']['max_abs']<=a.max_loo_rate;d['stability_gate_pass']=bool(ok);d['stability_gate_only']=True;diags[m]=d;offsets[m]=off;aligned[m]=[y[0],y[1]+off[:,None]];emit('DATUM_ESTIMATE',model=m,**d)
    emit('DATUM_METHOD_SENSITIVITY',offset_difference_mm=stat(offsets['C']-offsets['B']),rate_difference_mm_yr=float(w@(offsets['C']-offsets['B'])))
    out.mkdir(parents=True,exist_ok=True);target=out/'unified_datum_candidate.h5';req(not target.exists(),'output exists; choose new --out');tmp=out/'unified_datum_candidate.tmp.h5';req(not tmp.exists(),'stale temp output exists')
    with h5py.File(tmp,'x') as f:
        f.attrs.update(schema='pystamps.point_deformation.datum_candidate.v1',source=str(src),source_hashes=json.dumps({p.name:sha(p) for p in files}),reference_radar=refxy,reference_point_id=int(s[0]['reference_id']),note='Empirical cross-support datum; not a joint integer solve. Exact radar center does not imply identical physical scattering support. Original quality unchanged.',diagnostics=json.dumps(diags),settings=json.dumps(dict(block_m=a.block_m,min_per_block=a.min_per_block,min_blocks=a.min_blocks,max_loo_mm=a.max_loo_mm,max_loo_rate=a.max_loo_rate)))
        f.create_dataset('dates',data=s[0]['dates']);f.create_dataset('point_id',data=np.concatenate([z['point_id'] for z in s]));f.create_dataset('support_type',data=np.repeat([0,1],[len(z['point_id']) for z in s]).astype('u1'))
        for key in ('radar_xy','xy_initial_m','height_m','quality','slope_support','shared_support'):f.create_dataset(key,data=np.concatenate([z[key] for z in s],axis=0))
        f.create_dataset('anchor_point_ids',data=np.column_stack([z['point_id'][ii] for z,ii in zip(s,j)]))
        for m in ('B','C'):
            g=f.create_group(m);g.attrs['stability_gate_pass']=diags[m]['stability_gate_pass'];g.create_dataset('multi_offset_mm',data=offsets[m]);y=np.concatenate(aligned[m],axis=1);g.create_dataset('los_mm',data=y,chunks=(1,min(65536,y.shape[1])),compression='lzf');g.create_dataset('velocity_mm_yr',data=w@y);g.create_dataset('original_reference_ids',data=[int(z['reference_id']) for z in s])
    os.replace(tmp,target);(out/'datum_diagnostics.json').write_text(json.dumps(diags,indent=2));emit('DATUM_CANDIDATE_FROZEN',path=str(target),accepted=sum(map(len,i)),stable_models=[m for m in diags if diags[m]['stability_gate_pass']],production_modified=False)
    if not a.no_evaluation:evaluate(a.root,s,aligned,w,refxy)
if __name__=='__main__':main()
