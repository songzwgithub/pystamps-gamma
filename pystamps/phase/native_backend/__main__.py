"""Standalone point backend CLI. Takes native point-workflow inputs; no external InSAR software."""
import argparse, json, time, tempfile
from pathlib import Path
import h5py
import numpy as np
import yaml
from . import aps, arcs as arc, gls, product as export

req=aps.req; emit=aps.emit

def load_input(config):
    cfg=yaml.safe_load(config.read_text())
    req(cfg.get('mode')=='solve','requires explicit completed solve, not replay')
    def path(v):return (config.parent/Path(v).expanduser()).resolve(strict=True)
    ob,gp,sol=[path(cfg[k]) for k in ('observations','geometry','output')]
    fp=sol/'point_deformation.h5'
    paths=[config,ob,gp,fp]+[sol/f'type_{t}_{kind}.npz' for t in (0,1) for kind in ('ab','final')]
    req(all(p.is_file() for p in paths),'missing solve files')
    with h5py.File(ob,'r') as z:
        req(z.attrs['schema']=='pystamps.point_observations.v1' and z.attrs['phase_orientation']=='master*conj(slave)','observation schema/orientation')
        ids=z['point_id'][:];pt=z['radar_xy'][:];ty=z['support_type'][:];dates=z['dates'][:];pairs=z['ifg_pairs'][:];h0=z['initial_height_m'][:]
        req(z['raw_complex'].shape==(len(pairs),len(ids)),'observation dimensions')
    req(len(np.unique(ids))==len(ids) and pt.shape==(len(ids),2) and ty.shape==h0.shape==ids.shape and np.all(np.isin(ty,[0,1])),'bad observation identities')
    req(pairs.ndim==2 and pairs.shape[1]==2 and pairs.dtype.kind in 'iu' and np.all(pairs>=0) and np.all(pairs<len(dates)) and np.all(pairs[:,0]<pairs[:,1]) and len(np.unique(pairs,axis=0))==len(pairs),'bad IFG network')
    with np.load(gp,allow_pickle=False) as g:
        np.testing.assert_array_equal(g['point_id'],ids);hc=g['height_coefficient_rad_per_m'][:];wave=float(g['wavelength_m']);xy=g['xy_m'][:];valid=g['valid'].astype(bool)
    req(hc.shape==(len(pairs),len(ids)) and xy.shape==pt.shape and valid.shape==ids.shape and np.isfinite(wave) and wave>0,'geometry dimensions')
    D=np.zeros((len(pairs),len(dates)));D[np.arange(len(pairs)),pairs[:,0]]=-1;D[np.arange(len(pairs)),pairs[:,1]]=1
    req(np.linalg.matrix_rank(D[:,1:])==len(dates)-1,'disconnected graph');I=np.linalg.pinv(D[:,1:]);f=-wave*1000/(4*np.pi);w=aps.axis(dates);ret=[]
    with h5py.File(fp,'r') as z:
        req(z.attrs['schema']=='pystamps.point_deformation.s17.v1','solution schema')
        np.testing.assert_array_equal(z['dates'][:],dates);sid=z['point_id'][:];refs=z['reference_ids'][:];quality=z['quality'][:];published=z['C/los_mm'][:];support=z['support_type'][:];spt=z['radar_xy'][:]
        np.testing.assert_array_equal(refs,cfg['reference_ids'])
        for t in (0,1):
            with np.load(sol/f'type_{t}_ab.npz',allow_pickle=False) as a, np.load(sol/f'type_{t}_final.npz',allow_pickle=False) as b:
                idx=a['idx'][:];r=int(a['ref']);q=a['q'][:].astype(bool);stable=a['stable'][:].astype(bool);series=a['series'][:];u=a['unwrapped'][:];dh=a['height'][:];h=a['h'][:];C=b['C_los_mm'][:];B=b['B_los_mm'][:]
                req(idx.ndim==1 and idx.dtype.kind in 'iu' and np.all(idx>=0) and np.all(idx<len(ids)) and len(np.unique(idx))==len(idx),'invalid cache indices')
                j=aps.align(sid,ids[idx]);n=len(idx);req(0<=r<n and q.shape==stable.shape==dh.shape==h.shape==(n,) and u.shape==(len(pairs),n) and C.shape==B.shape==series.shape==(len(dates),n),'cache dimensions')
                req(np.all(ty[idx]==t) and np.all(valid[idx]) and np.all(support[j]==t) and ids[idx[r]]==refs[t] and q[r],'cache identity/reference')
                for x,y in [(b['point_id'],ids[idx]),(b['radar_xy'],pt[idx]),(spt[j],pt[idx]),(q,quality[j]),(q,b['quality']),(b['dates'],dates)]:np.testing.assert_array_equal(x,y)
                np.testing.assert_allclose(h,h0[idx]+dh,atol=1e-7);np.testing.assert_allclose(a['xy'],xy[idx],atol=1e-8)
                hh=hc[:,idx]*dh;direct=np.vstack((np.zeros((1,n)),f*(I@(u-hh))));direct-=direct[:,r,None].copy()
                np.testing.assert_allclose(direct,series,atol=1e-6,rtol=1e-8);np.testing.assert_allclose(C[0],0,atol=1e-6);np.testing.assert_allclose(C[:,r],0,atol=1e-6)
                req(all(np.isfinite(v).all() for v in (series,h,u,hh,xy[idx],C,B)),'invalid cached values')
                ret.append(dict(id=ids[idx],pt=pt[idx],xy=xy[idx],h=h,ref=r,q=q,stable=stable&q,series=series,C=C,B=B,published=published[:,j],height_ifg=hh,unwrapped=u))
        req(len(sid)==sum(len(s['id']) for s in ret),'unaccounted solution points')
    return ret,dates,w,cfg,paths,D,I,f

def map_grid(s,cfg,par,step,origin):
    if par is not None:return aps.map_pixels(s['xy'],par,float(cfg['pixel_m']))
    step=np.asarray(step,float);origin=np.asarray(origin,float)
    req(step.shape==origin.shape==(2,) and np.isfinite(step).all() and np.isfinite(origin).all() and np.all(step!=0),'invalid map step/origin')
    req(np.isclose(abs(step[0]),float(cfg['pixel_m']),rtol=1e-8),'map scale differs from solve pixel_m')
    q=np.rint((s['xy']-origin)/step).astype('i8');return q,step

def run_backend(data,D,I,f,w,cfg,grid,scale,threads,chunk,wd):
    times={};t=time.perf_counter()
    # Only DS native APS is used by S20/S33. PS keeps its C branch.
    a=aps.one(data[1],D,I,f,w,grid,scale,None,wd,1,threads);times['ds_aps']=time.perf_counter()-t
    base=[data[0]['C'].copy(),a['los']];selected=[]
    for typ,s in enumerate(data):
        t=time.perf_counter();r=arc.repair_arcs(s,base[typ],D,I,f,w,threads,chunk,typ,a['slow'] if typ==1 else None);times[f'arc_{typ}']=time.perf_counter()-t
        t=time.perf_counter();g=gls.one(s,r,base[typ],D,I,f,w,typ,threads,chunk);times[f'gls_{typ}']=time.perf_counter()-t
        y=g['los'] if typ==0 else r['los'];new=g['new'].astype(bool);req(not np.any(new&s['q']),'overlap quality tiers')
        scores={k:g[k] for k in ('cycle_score','holdout_score','arc_nonlinear_mm','arc_rate_mm_yr','spatial_supported','fold')}
        selected.append(dict(id=s['id'],pt=s['pt'],xy=s['xy'],height=s['h'],q=s['q'],new=new,ref=s['ref'],los=y,scores=scores))
        emit('S37_SUPPORT',support=typ,primary=int(s['q'].sum()),recovery=int(new.sum()),covariance_folds=r['covariance_fold'].tolist(),gls_supported=int(g['ok'].sum()),integer_changed=int(r['ok'].sum()))
    t=time.perf_counter();datum=aps.resolve_datum(cfg);off=np.zeros(len(w));diag={'method':datum['method']}
    if datum['method']=='colocated_block_median':
        from pystamps.phase import point_datum
        u,v=[np.flatnonzero(s['q']) for s in selected];i,j=export.join(export.keys(selected[0]['pt'][u]),export.keys(selected[1]['pt'][v]));i=u[i];j=v[j]
        off,diag=point_datum.fit(selected[0]['los'][:,i]-selected[1]['los'][:,j],selected[0]['xy'][i],w,datum['block_m'],datum['min_per_block'],datum['min_blocks'])
        req(diag['leave_block_offset_mm']['max_abs']<=datum['max_loo_mm'] and diag['leave_block_offset_rate_mm_yr']['max_abs']<=datum['max_loo_rate'],'mixed datum gate failed')
    times['datum']=time.perf_counter()-t;emit('S37_DATUM',method=datum['method'],offset_rate_mm_yr=float(w@off),diagnostics=diag)
    return selected,off,diag,times

def compare(dest,ref):
    """Strict all-point identity/quality/LOS check against frozen S33, no official truth."""
    with h5py.File(dest,'r') as a,h5py.File(ref,'r') as b:
        req(a.attrs['schema']==b.attrs['schema']=='pystamps.point_deformation.s20_candidate.v1','comparison schema')
        np.testing.assert_array_equal(a['dates'][:],b['dates'][:]);np.testing.assert_array_equal(a['reference_ids'][:],b['reference_ids'][:]);ia=a['point_id'][:];ib=b['point_id'][:];req(len(ia)==len(ib),'different point counts');j=aps.align(ib,ia)
        for k in ('support_type','radar_xy','quality','quality_candidate_new','quality_tier'):np.testing.assert_array_equal(a[k][:],b[k][:][j])
        result={};passed=True
        for k in ('local/los_mm','published/los_mm','local/velocity_mm_yr','published/velocity_mm_yr','multi_offset_mm'):
            x=a[k][:];y=b[k][:];y=y if k=='multi_offset_mm' else y[...,j];d=x-y;lim=1e-6;ok=bool(np.all(np.isfinite(d)) and np.max(abs(d),initial=0)<=lim);passed &= ok;result[k]=dict(**aps.stat(d),passed=ok,tolerance=lim)
        emit('S37_PARITY',passed=passed,points=len(ia),metrics=result);return passed,result

def selftest():
    aps.selftest();arc.selftest();gls.selftest();export.selftest()
    # Exercise complete computational chain on a non-Aletsch date/network/grid.
    rng=np.random.default_rng(42);T=8;dates=np.array(['20200101','20200201','20200301','20200401','20200501','20200601','20200701','20200801'],dtype='S8');w=aps.axis(dates)
    pairs=np.array([(i,j) for i in range(T) for j in range(i+1,min(T,i+4))]);D=np.eye(T)[pairs[:,1]]-np.eye(T)[pairs[:,0]];I=np.linalg.pinv(D[:,1:]);f=-4.4
    xx,yy=np.meshgrid(np.arange(50)*60.,np.arange(24)*60.);xy=np.column_stack((xx.ravel(),yy.ravel()));n=len(xy);pt=(xy/60).astype('i4');grid=np.rint(xy/10).astype('i4');q=np.ones(n,bool);q[::13]=False;q[0]=True;data=[]
    for typ in (0,1):
        z=rng.normal(0,.15,(T,n));z-=z[0].copy();z-=z[:,0,None].copy();u=D@z;h=100+xy[:,0]/30+xy[:,1]/60;series=f*z
        data.append(dict(id=np.arange(n)+typ*n,pt=pt,xy=xy,h=h,ref=0,q=q.copy(),stable=q.copy(),series=series,C=series.copy(),B=series.copy(),height_ifg=np.zeros_like(u),unwrapped=u))
    cfg={'pixel_m':10.,'datum':{'method':'separate'}}
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);sol=d/'solve';sol.mkdir();ids=np.concatenate([s['id'] for s in data]);pts=np.concatenate([s['pt'] for s in data]);heights=np.concatenate([s['h'] for s in data]);qall=np.concatenate([s['q'] for s in data]);types=np.repeat([0,1],n);y=np.concatenate([s['series'] for s in data],axis=1);refs=[0,n]
        with h5py.File(d/'obs.h5','w') as h:
            h.attrs.update(schema='pystamps.point_observations.v1',phase_orientation='master*conj(slave)')
            for k,v in dict(point_id=ids,radar_xy=pts,support_type=types,dates=dates,ifg_pairs=pairs,initial_height_m=heights,raw_complex=np.exp(1j*np.concatenate([s['unwrapped'] for s in data],axis=1))).items():h[k]=v
        np.savez(d/'geometry.npz',point_id=ids,xy_m=np.concatenate([s['xy'] for s in data]),height_coefficient_rad_per_m=np.ones((len(D),2*n)),wavelength_m=-f*4*np.pi/1000,valid=np.ones(2*n,bool))
        with h5py.File(sol/'point_deformation.h5','w') as h:
            h.attrs['schema']='pystamps.point_deformation.s17.v1'
            for k,v in dict(point_id=ids,radar_xy=pts,support_type=types,dates=dates,reference_ids=refs,quality=qall).items():h[k]=v
            h.create_group('C')['los_mm']=y
        for k,s in enumerate(data):
            np.savez(sol/f'type_{k}_ab.npz',idx=s['id'],ref=0,q=s['q'],stable=s['stable'],series=s['series'],unwrapped=s['unwrapped'],height=np.zeros(n),h=s['h'],xy=s['xy'])
            np.savez(sol/f'type_{k}_final.npz',point_id=s['id'],radar_xy=s['pt'],quality=s['q'],dates=dates,C_los_mm=s['C'],B_los_mm=s['B'])
        cfg.update(mode='solve',observations='obs.h5',geometry='geometry.npz',output='solve',reference_ids=refs);cp=d/'solve.yaml';cp.write_text(yaml.safe_dump(cfg))
        loaded,dt,wt,cfg2,_,DD,II,ff=load_input(cp);np.testing.assert_array_equal(dt,dates)
        for k,s in enumerate(loaded):np.testing.assert_allclose(s['series'],data[k]['series'],atol=1e-12)
        a,off,_,_=run_backend(loaded,DD,II,ff,wt,cfg2,grid,np.array([10.,10.]),1,512,d)
        for k,s in enumerate(a):np.testing.assert_array_equal(s['q'],data[k]['q']);np.testing.assert_allclose(s['los'][:,0],0,atol=1e-9)
        p=d/'a.h5';p2=d/'b.h5';export.write_candidate(p,dates,w,a,off,{});export.write_candidate(p2,dates,w,a,off,{});ok,_=compare(p,p2);req(ok,'roundtrip compare')
        with h5py.File(p2,'r+') as h:h['local/los_mm'][1,1]+=0.01
        ok,_=compare(p,p2);req(not ok,'failed to reject altered LOS')
        # Different grid dimensions and dates accepted; separate gauge is explicit.
        np.testing.assert_array_equal(map_grid(data[0],cfg,None,[10.,10.],[0.,0.])[0],grid)
    emit('S37_SELFTEST',checks=['frozen numerical kernels','non-Aletsch eight-epoch backend chain','separate datum','explicit metric grid','quality preservation','explicit solve-cache loading','HDF5 compare and altered LOS rejection'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path);p.add_argument('--map-par',type=Path);p.add_argument('--map-step',nargs=2,type=float);p.add_argument('--map-origin',nargs=2,type=float,default=[0.,0.]);p.add_argument('--out',type=Path);p.add_argument('--compare',type=Path);p.add_argument('--threads',type=int,default=8);p.add_argument('--chunk',type=int,default=512);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest();return
    req(a.config is not None and a.out is not None and (a.map_par is None)!=(a.map_step is None) and a.threads>=1 and a.chunk>=1,'provide config, output, exactly one map specification')
    start=time.perf_counter();data,dates,w,cfg,paths,D,I,f=load_input(a.config.resolve(strict=True));grid,scale=map_grid(data[1],cfg,a.map_par,a.map_step,a.map_origin)
    if a.map_par:paths.append(a.map_par.resolve(strict=True))
    ref=a.compare.resolve(strict=True) if a.compare else None
    if ref:paths.append(ref)
    out=a.out.resolve();req(all(out!=x and out not in x.parents for x in paths),'output overlaps sources');req(not out.exists() or not any(out.iterdir()),'use a new empty output directory');out.mkdir(parents=True,exist_ok=True)
    # Provenance uses immutable input files and the actual imported code, not official results.
    code=[Path(m.__file__).resolve() for m in (aps,arc,gls,export)]+[Path(__file__).resolve()]
    if aps.resolve_datum(cfg)['method']=='colocated_block_median':
        from pystamps.phase import point_datum
        code.append(Path(point_datum.__file__).resolve())
    meta=dict(inputs={str(x):aps.sha(x) for x in paths},code={str(x):aps.sha(x) for x in code},datum_method=aps.resolve_datum(cfg)['method'],map_step=scale.tolist(),map_origin=a.map_origin,threads=a.threads,chunk=a.chunk,selection=['S19E single GLS','S19D multi OLS'],note='Direct observation backend; no joint network, no official reference in estimation; separate recovery tier')
    emit('S37_INPUT',epochs=len(dates),ifgs=len(D),points=[len(s['id']) for s in data],map_step=scale.tolist(),datum=meta['datum_method']);aps.save_json(out/'manifest.json',meta)
    selected,off,diag,times=run_backend(data,D,I,f,w,cfg,grid,scale,a.threads,a.chunk,out);dest=out/'point_deformation.h5';export.write_candidate(dest,dates,w,selected,off,meta)
    with h5py.File(dest,'r+') as h:h.attrs['datum_method']=meta['datum_method'];h.attrs['status']='explicit_input_backend_candidate';h.attrs['note']='Independent support solves; published group is common-datum only if datum_method is colocated_block_median. Recovery separate.'
    ok,parity=compare(dest,ref) if ref else (None,{})
    report=dict(status='parity_pass' if ok else 'parity_failed' if ok is False else 'not_compared',timing_seconds=times,wall_seconds=time.perf_counter()-start,primary=[int(s['q'].sum()) for s in selected],recovery=[int(s['new'].sum()) for s in selected],datum=diag,parity=parity,output=str(out))
    aps.save_json(out/'metrics.json',report);emit('S37_DONE',**report);req(ok is not False,'frozen S33 parity failed; do not promote')
if __name__=='__main__':main()
