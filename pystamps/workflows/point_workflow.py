"""Explicit point-observation workflow. Separate support solves; optional datum alignment.
Replay imports frozen products without claiming independent recomputation. Solve requires
explicit initial geometry and per-observation height sensitivities. No official truth input.
"""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import h5py
import yaml
from pystamps.phase import point_inversion as k
from pystamps.phase.point_datum import fit, axis


def require(c,m):
    if not c: raise ValueError(m)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def load_npz(p):
    with np.load(p,allow_pickle=False) as f:return {n:f[n] for n in f.files}
def save_npz(p,**d):
    t=p.with_suffix('.tmp.npz');np.savez(t,**d);os.replace(t,p)
def keys(x):
    x=np.asarray(x);require(x.ndim==2 and x.shape[1]==2 and np.issubdtype(x.dtype,np.integer) and np.all(x>=0),'bad radar coordinates')
    return np.ascontiguousarray(x,dtype='i8').view([('x','i8'),('y','i8')]).ravel()
def validate(s):
    w=axis(s[0]['dates']); require(np.array_equal(s[0]['dates'],s[1]['dates']),'date mismatch')
    for z in s:
        n=len(z['point_id']);require(len(np.unique(z['point_id']))==n and len(np.unique(keys(z['radar_xy'])))==n,'nonunique ID or coordinate within support')
        for name in ('quality','slope_support','shared_support','height_m'):require(z[name].shape==(n,),f'bad {name}')
        require(z['xy_initial_m'].shape==(n,2) and np.isfinite(z['xy_initial_m']).all() and np.isfinite(z['height_m']).all(),'invalid geometry')
        r=np.flatnonzero(z['point_id']==int(z['reference_id']));require(len(r)==1 and bool(z['quality'][r[0]]),'invalid reference')
        for m in ('B','C'):
            y=z[m+'_los_mm'];require(y.shape==(len(w),n) and np.isfinite(y).all(),'invalid LOS')
            np.testing.assert_allclose(y[0],0,atol=1e-6);np.testing.assert_allclose(y[:,r[0]],0,atol=1e-6);np.testing.assert_allclose(w@y,z[m+'_velocity_mm_yr'],atol=1e-6,rtol=1e-6)
    require(not np.intersect1d(s[0]['point_id'],s[1]['point_id']).size,'overlapping IDs')
    return w

def export(s,out,mode,datum,provenance):
    w=validate(s); refs=[int(z['reference_id']) for z in s];inds=[np.flatnonzero(z['quality']) for z in s]
    _,a,b=np.intersect1d(keys(s[0]['radar_xy'][inds[0]]),keys(s[1]['radar_xy'][inds[1]]),return_indices=True);j=[inds[0][a],inds[1][b]]
    aligned={};diags={};offsets={}
    for m in ('B','C'):
        y=[z[m+'_los_mm'] for z in s];off=np.zeros(len(w));d={'applied':False}
        if datum['method']=='colocated_block_median':
            off,d=fit(y[0][:,j[0]]-y[1][:,j[1]],s[0]['xy_initial_m'][j[0]],w,datum['block_m'],datum['min_per_block'],datum['min_blocks'])
            require(d['leave_block_offset_mm']['max_abs']<=datum['max_loo_mm'] and d['leave_block_offset_rate_mm_yr']['max_abs']<=datum['max_loo_rate'],'datum stability gate failed; use separate or investigate')
            d['applied']=True;d['stability_gate_only']=True
        offsets[m]=off;diags[m]=d;aligned[m]=np.concatenate([y[0],y[1]+off[:,None]],axis=1)
    dest=out/'point_deformation.h5';tmp=out/'point_deformation.tmp.h5';require(not dest.exists() and not tmp.exists(),'output exists')
    with h5py.File(tmp,'x') as f:
        f.attrs.update(schema='pystamps.point_deformation.s17.v1',mode=mode,datum_method=datum['method'],provenance=json.dumps(provenance),diagnostics=json.dumps(diags),note='Independent support solutions; empirical offset is not joint phase adjustment')
        f['dates']=s[0]['dates'];f['support_type']=np.repeat([0,1],[len(z['point_id']) for z in s]).astype('u1');f['reference_ids']=refs
        for name in ('point_id','radar_xy','xy_initial_m','height_m','quality','slope_support','shared_support'):f[name]=np.concatenate([z[name] for z in s],axis=0)
        for m in ('B','C'):
            g=f.create_group(m);g['multi_offset_mm']=offsets[m];g.create_dataset('los_mm',data=aligned[m],chunks=(1,min(65536,aligned[m].shape[1])),compression='lzf');g['velocity_mm_yr']=w@aligned[m]
    os.replace(tmp,dest);print('[POINT_EXPORT]',json.dumps({'path':str(dest),'accepted':[len(i) for i in inds],'datum':datum['method'],'mode':mode}),flush=True)
    return dest

def solve(cfg,out,obs,geom):
    # Inputs are explicit rather than inferring a DEM grid or wavelength.
    g=load_npz(geom)
    with h5py.File(obs,'r') as f:
        require(f.attrs.get('schema')=='pystamps.point_observations.v1','wrong observations schema');require(f.attrs.get('phase_orientation')=='master*conj(slave)','unexpected phase orientation')
        ids=f['point_id'][:];pt=f['radar_xy'][:];types=f['support_type'][:];h0=f['initial_height_m'][:];dates=f['dates'][:];pairs=f['ifg_pairs'][:];z=f['raw_complex'][:]
    require(np.array_equal(ids,g['point_id']) and len(np.unique(ids))==len(ids),'geometry point ID mismatch')
    n=len(ids);xy=g['xy_m'];good=g['valid'].astype(bool);hc=g['height_coefficient_rad_per_m'];wave=float(g['wavelength_m']);require(xy.shape==(n,2) and good.shape==(n,) and hc.shape==z.shape==(len(pairs),n) and wave>0,'geometry dimension or wavelength mismatch');require(np.all(np.isin(types,[0,1])),'unsupported type')
    require(pairs.ndim==2 and pairs.shape[1]==2 and np.issubdtype(pairs.dtype,np.integer) and np.all(pairs>=0) and np.all(pairs<len(dates)) and np.all(pairs[:,0]<pairs[:,1]) and len(np.unique(pairs,axis=0))==len(pairs),'invalid pairs')
    axis(dates);dd=np.array([np.datetime64(d[:4]+'-'+d[4:6]+'-'+d[6:]) for d in dates.astype('U8')]);A,D,I,P,t,x,v=k.design(pairs,dd)
    pixel=float(cfg['pixel_m']);require(pixel>0,'pixel_m required');radii=np.array([20,50,75])*pixel
    policy=cfg['aps_policy'];solutions=[]
    for typ in (0,1):
        path=out/f'type_{typ}_ab.npz'
        if path.exists():
            s=load_npz(path);s['ref']=int(s['ref']);solutions.append(s);continue
        idx=np.flatnonzero(good&(types==typ));require(len(idx)>=20,'too few mapped observations');require(np.isfinite(xy[idx]).all() and np.isfinite(h0[idx]).all() and np.isfinite(hc[:,idx]).all() and np.isfinite(z[:,idx]).all() and np.all(abs(z[:,idx])>0),'invalid observations; adapter must mark invalid points')
        _,keep=np.unique(xy[idx],axis=0,return_index=True);idx=idx[np.sort(keep)];coords=xy[idx];r=np.flatnonzero(ids[idx]==int(cfg['reference_ids'][typ]));require(len(r)==1,'explicit reference missing after geometry QC');ref=int(r[0]);zz=z[:,idx].astype('c16');raw=np.angle(zz*zz[:,ref,None].conj());raw[:,ref]=0
        _,res=k.solve(raw,coords,h0[idx],hc[:,idx],A,D,I,P,t,x,v,wave,ref,int(cfg['iterations']));q=k.quality(res)
        if policy=='protect_linear':
            corr=np.zeros(len(idx));ok=np.zeros(len(idx),bool);stable=np.zeros(len(idx),bool)
        else:
            corr,ok,stable,*_=k.predict_slope(coords,res['velocity'],q,ref,radii,wave)
        B=res['los']-t[:,None]*corr;series=res['los']+k.ifg_mm(res['aps'],I,wave);series-=series[0].copy();series-=series[:,ref,None].copy()
        s=dict(idx=idx,xy=coords,ref=ref,B=B,series=series,h=h0[idx]+res['height'],q=q,stable=stable&q,ok=ok,unwrapped=res['unwrapped'],height=res['height'],aps=res['aps']);save_npz(path,**s);solutions.append(s)
    support=[np.zeros(len(s['idx']),bool) for s in solutions];fields=[np.full_like(s['B'],np.nan) for s in solutions]
    if policy=='shared_epoch':
        try: fields,support,diag=k.shared_epoch_aps([s['xy'] for s in solutions],[s['h'] for s in solutions],[s['series'] for s in solutions],[s['stable'] for s in solutions],[ids[s['idx']] for s in solutions],[s['ref'] for s in solutions],pixel)
        except ValueError as e: print('[SHARED_UNAVAILABLE]',str(e),flush=True)
    ret=[]
    for typ,s in enumerate(solutions):
        C=s['B'].copy();ok=support[typ];C[:,ok]=s['series'][:,ok]-fields[typ][:,ok];i=s['idx'];ref=s['ref'];r=dict(point_id=ids[i],radar_xy=pt[i],xy_initial_m=s['xy'],height_m=s['h'],reference_id=ids[i[ref]],dates=dates,quality=s['q'],B_los_mm=s['B'],C_los_mm=C,B_velocity_mm_yr=x@s['B']/(x@x),C_velocity_mm_yr=x@C/(x@x),slope_support=s['ok'],shared_support=ok);save_npz(out/f'type_{typ}_final.npz',**r);ret.append(r)
    return ret

def compare(p,q):
    # Compare against previous S16E output without reading GAMMA ground truth.
    with h5py.File(p,'r') as a,h5py.File(q,'r') as b:
        for key in ('dates','point_id','radar_xy','support_type','quality'):np.testing.assert_array_equal(a[key][:],b[key][:])
        for m in ('B','C'):
            for key in ('los_mm','velocity_mm_yr','multi_offset_mm'):np.testing.assert_allclose(a[m+'/'+key][:],b[m+'/'+key][:],atol=1e-9,rtol=1e-10)
    print('[PASS S17 DATUM REPLAY] exact identities; LOS, velocity, offset within 1e-9 absolute plus relative tolerance',flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('--plan',action='store_true');p.add_argument('--compare',type=Path);a=p.parse_args(argv);cfg=yaml.safe_load(a.config.read_text());allowed={'mode','source','observations','geometry','output','aps_policy','iterations','pixel_m','reference_ids','datum'};require(isinstance(cfg,dict) and set(cfg)<=allowed,'unknown YAML keys');mode=cfg['mode'];require(mode in ('replay','solve'),'invalid mode')
    def path(v):return (a.config.parent/Path(v).expanduser()).resolve()
    out=path(cfg['output']);datum=dict(method='separate',block_m=500.,min_per_block=3,min_blocks=8,max_loo_mm=2.,max_loo_rate=2.);d=cfg.get('datum',{});require(set(d)<=set(datum),'unknown datum settings');datum.update(d);require(datum['method'] in ('separate','colocated_block_median') and datum['block_m']>0 and datum['min_per_block']>=2 and datum['min_blocks']>=4 and datum['max_loo_mm']>0 and datum['max_loo_rate']>0,'invalid datum settings')
    if mode=='replay':
        src=path(cfg['source']);inputs=[src/f'type_{i}_final.npz' for i in (0,1)];require(out!=src and src not in out.parents and out not in src.parents,'separate output required')
    else:
        require(cfg['aps_policy'] in ('protect_linear','independent_slope','shared_epoch') and isinstance(cfg['iterations'],int) and cfg['iterations']>=1 and len(cfg['reference_ids'])==2 and cfg['pixel_m']>0,'invalid solve settings');inputs=[path(cfg['observations']),path(cfg['geometry'])];require(all(out not in f.parents for f in inputs),'output contains input')
    require(all(f.is_file() for f in inputs),'missing input')
    print('[POINT_PLAN]',json.dumps(dict(mode=mode,inputs=list(map(str,inputs)),output=str(out),datum=datum,aps_policy=cfg.get('aps_policy'),replay_is_not_recompute=mode=='replay')),flush=True)
    if a.plan:return
    out.mkdir(parents=True,exist_ok=True);manifest=out/'manifest.json';source_files=[Path(__file__),Path(k.__file__)]+[Path(__import__(n,fromlist=['x']).__file__) for n in ('pystamps.phase.point_mcf','pystamps.phase.point_aps','pystamps.phase.point_datum')];meta=dict(config=cfg,inputs={str(f):sha(f) for f in inputs},code={str(f):sha(f) for f in source_files})
    if manifest.exists():require(json.loads(manifest.read_text())==meta,'input, settings or code changed; use new output')
    else:
        require(not any(out.iterdir()),'unmanaged nonempty output');tmp=out/'manifest.tmp';tmp.write_text(json.dumps(meta,indent=2));os.replace(tmp,manifest)
    dest=out/'point_deformation.h5'
    if not dest.exists():s=[load_npz(f) for f in inputs] if mode=='replay' else solve(cfg,out,*inputs);dest=export(s,out,mode,datum,meta)
    if a.compare:compare(dest,a.compare)
if __name__=='__main__':main()
