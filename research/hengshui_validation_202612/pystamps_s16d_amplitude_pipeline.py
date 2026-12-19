#!/usr/bin/env python3
"""S16D: reuse frozen S16C amplitude16 selection and S15B phase caches.
No new FFT, no new multilook observations or multilook MCF.
Archive data used only for post-solve evaluation.
"""
import argparse, hashlib, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path
import h5py
import numpy as np
from scipy import fft

HOME=Path.home()/'software/pystamps-v2-validation'
ROOT=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc')
SH=(1500,8100)
def req(c,m):
    if not c: raise RuntimeError(m)
def emit(k,**v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sig(p):
    p=Path(p).resolve();s=p.stat();return [str(p),s.st_size,s.st_mtime_ns]
def savejson(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def npz(p,**x):
    t=p.with_suffix('.tmp.npz');np.savez(t,**x);t.replace(p)
def mm(p,dtype,shape):
    req(p.stat().st_size==np.prod(shape)*np.dtype(dtype).itemsize,f'wrong size {p}')
    return np.memmap(p,dtype=dtype,shape=shape,mode='r')
def module(p):
    s=importlib.util.spec_from_file_location('s15b_frozen',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def keys(pt):
    p=np.asarray(pt)
    req(p.ndim==2 and p.shape[1]==2 and np.issubdtype(p.dtype,np.integer),'bad coordinates')
    req(np.all((p[:,0]>=0)&(p[:,0]<SH[1])&(p[:,1]>=0)&(p[:,1]<SH[0])),'out of bounds coordinates')
    return p[:,1].astype('i8')*SH[1]+p[:,0]

def frozen_candidates(path,old,avg):
    with np.load(path,allow_pickle=False) as f:
        sp=f['radar_xy'];es=f['score'];union=f['union_xy']
    k=keys(sp);o=keys(old);u=keys(union)
    req(len(np.unique(k))==len(k) and len(np.unique(o))==len(o),'duplicate candidates')
    req(es.shape==(len(k),) and np.isfinite(es).all() and np.all((es>=.42)&(es<=1)), 'bad amplitude scores')
    req(np.array_equal(es,avg[sp[:,1],sp[:,0]]),'score cache mismatch')
    req(np.array_equal(np.sort(u),np.union1d(k,o)),'union cache mismatch')
    add=~np.isin(k,o)
    return sp,es,add

def stats(z):
    z=np.asarray(z,dtype='f8').ravel();req(np.isfinite(z).all(),'nonfinite evaluation')
    if not len(z):return {'n':0}
    return dict(n=len(z),median=float(np.median(z)),rmse=float(np.sqrt(np.mean(z*z))),p95_abs=float(np.percentile(abs(z),95)))

def fixed_eval(src,out,root,ref_radar):
    rr=root/'results';ff=rr/'Aletsch_final_result';N=183308
    op=np.array(mm(ff/'pt','>i4',(N,2)),int);typ=np.array(mm(rr/'pmask_multilook','u1',(N,)),int);gt=np.array(mm(ff/'pmask_070A','u1',(N,)),bool);gd=mm(ff/'pdisp_ts2','>f4',(25,N))
    report={}
    for t in (0,1):
        with np.load(src/f'type_{t}_final.npz',allow_pickle=False) as a,np.load(out/f'type_{t}_final.npz',allow_pickle=False) as b:
            ka=keys(a['radar_xy']);kb=keys(b['radar_xy']);oi=np.flatnonzero(gt&(typ==t));ko=keys(op[oi]);req(len(np.unique(ko))==len(ko),'duplicate official points')
            common,ia,ib=np.intersect1d(ka,kb,return_indices=True);qo=a['quality'][ia].astype(bool)&b['quality'][ib].astype(bool)
            common,ia,ib=common[qo],ia[qo],ib[qo];kk,jj,jg=np.intersect1d(common,ko,return_indices=True);ia,ib,ig=ia[jj],ib[jj],oi[jg]
            req(len(kk)>0,'no fixed official accepted common points');req(np.array_equal(a['dates'],b['dates']),'date mismatch')
            dates=a['dates'].astype('U8');dt=np.array([np.datetime64(d[:4]+'-'+d[4:6]+'-'+d[6:]) for d in dates]);x=(dt-dt[0]).astype('timedelta64[D]').astype(float)/365.2425;x-=x.mean()
            pp=op[ig];d=(pp-np.asarray(ref_radar))*[1.164781/np.sin(np.deg2rad(40.7838)),13.91013];r=int(np.argmin(np.sum(d*d,axis=1)))
            def relative(z):
                z=np.array(z,dtype='f8');z-=z[0].copy();z-=z[:,r,None].copy();return z
            truth=relative(gd[:,ig])*1000
            oldaccepted=ka[a['quality'].astype(bool)];newaccepted=kb[b['quality'].astype(bool)]
            row=dict(fixed_common=len(kk),reference=pp[r].tolist(),old_accepted=len(oldaccepted),new_accepted=len(newaccepted),accepted_gained=int(len(np.setdiff1d(newaccepted,oldaccepted))),accepted_lost=int(len(np.setdiff1d(oldaccepted,newaccepted))),new_official_accepted=int(len(np.intersect1d(np.setdiff1d(newaccepted,oldaccepted),ko))),lost_official_accepted=int(len(np.intersect1d(np.setdiff1d(oldaccepted,newaccepted),ko))),models={})
            for name in ('B','C'):
                u=relative(a[name+'_los_mm'][:,ia]);v=relative(b[name+'_los_mm'][:,ib]);req(u.shape==v.shape==truth.shape,'series shape mismatch')
                def score(z):return dict(los_mm=stats(z),rate_mm_yr=stats(x@z/(x@x)))
                row['models'][name]=dict(old=score(u-truth),new=score(v-truth),new_minus_old=score(v-u))
            report[str(t)]=row;emit('FIXED_COMMON',support=t,**row)
    savejson(out/'fixed_common_evaluation.json',report)

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'c.npz';old=np.array([[2,3],[5,7]],'i4');sp=np.array([[2,3],[1,1]],'i4');es=np.array([.6,.5],'f4');avg=np.zeros((8,8),'f4');avg[sp[:,1],sp[:,0]]=es
        npz(p,radar_xy=sp,score=es,union_xy=np.array([[1,1],[2,3],[5,7]],'i4'))
        _,_,add=frozen_candidates(p,old,avg);assert np.array_equal(add,[False,True]);assert stats([3.,4.])['rmse']==np.sqrt(12.5)
    emit('PASS S16D SELFTEST',frozen_union=True,score_identity=True,coordinate_identity=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--source',type=Path,default=HOME/'aletsch_s15b_rslc_v1');ap.add_argument('--work',type=Path,default=HOME/'aletsch_s16d_amplitude_v1');ap.add_argument('--driver',type=Path,default=Path('/mnt/e/download/pystamps_s15b_rslc_pipeline.py'));ap.add_argument('--kernel',type=Path,default=Path('/mnt/e/download/audit_aletsch_s14d_census.py'));ap.add_argument('--threads',type=int,default=8);ap.add_argument('--selection',type=Path,default=HOME/'aletsch_s16c_patent_selection_v1');ap.add_argument('--max-new',type=int,default=150000);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--no-evaluation',action='store_true');ap.add_argument('--selftest',action='store_true');a=ap.parse_args();selftest()
    if a.selftest:return
    req(a.threads>0 and a.max_new>0,'bad arguments');src=a.source.resolve();out=a.work.resolve();root=a.root.resolve();req(out!=src and src not in out.parents and root not in out.parents and out!=root,'unsafe work directory');out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((src/'config.json').read_text());req(cfg['driver_sha256']==sha(a.driver),'S15B driver hash differs from successful cache');req(cfg['kernel_sha256']==sha(a.kernel),'S14D kernel hash differs');req(all(sig(Path(x[0]))==x for x in cfg['source']+cfg['executables']),'original input or GAMMA executable changed');m=module(a.driver)
    dates=cfg['dates'];pairs=np.array(cfg['pairs']);rs=root/'input_files_rslc/rslc';rr=root/'results';slcs=[rs/(d+'.rslc') for d in dates];pars=[rs/(d+'.rslc.par') for d in dates];req(all(str(p.resolve()) in {x[0] for x in cfg['source']} for p in slcs+pars),'root differs from S15B');ref=pars[dates.index('20190809')]
    selection=a.selection.resolve();req(out!=selection and selection not in out.parents,'unsafe selection output');obs=src/'observations.h5';ab=src/'type_1_ab.npz'
    sel=selection/'amplitude16_candidates.npz';avgpath=selection/'amplitude16_average.npy';sm=selection/'manifest.json';sfrozen=selection/'selection_frozen.json';sc=json.loads(sm.read_text());fr=json.loads(sfrozen.read_text())['amplitude16']
    req(sc['schema']=='s16c.patent.v1' and sc['threshold']==.42 and sc['band_method']=='S16A central 98% energy, rectangular, equal area noise normalization','unexpected spectral configuration')
    req(all(sig(Path(x[0]))==x for x in sc['inputs']) and sig(obs) in sc['inputs'],'selection input changed or wrong S15B source')
    meta=dict(schema='s16d.amplitude.v1',driver=sha(a.driver),kernel=sha(a.kernel),self=sha(__file__),original_obs=sig(obs),original_multi_ab=sig(ab),config=cfg,selection_files={p.name:sha(p) for p in (sel,avgpath,sm,sfrozen)},method='amplitude16',threshold=.42)
    mp=out/'spectral_manifest.json'
    if mp.exists():req(json.loads(mp.read_text())==meta,'S16D source/settings changed; choose new --work')
    else:savejson(mp,meta)
    env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(label,argv):
        p=out/(label+'.log')
        with p.open('w') as f:r=subprocess.run(list(map(str,argv)),cwd=out,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        req(r.returncode==0,f'{label} exit={r.returncode}\n'+p.read_text(errors='replace')[-3500:])
    emit('S16D_CONFIG',method='amplitude16',score=.42,source=str(src),selection=str(selection),work=str(out),note='frozen S16C selection; no FFT replay')
    newobs=out/'observations.h5'
    if not newobs.exists():
        with h5py.File(obs,'r') as f:
            pt=f['radar_xy'][:];types=f['support_type'][:];n0=int((types==0).sum());n1=int((types==1).sum());req(np.array_equal(types,np.r_[np.zeros(n0),np.ones(n1)]) and np.array_equal(f['point_id'][:],np.arange(len(pt))) and np.array_equal(f['ifg_pairs'][:],pairs),'unexpected source layout');req(f['raw_complex'].shape==(len(pairs),len(pt)),'bad obs shape')
        # Preserve the same DEM and mask policy as S15B.
        h1,hm,valid=m.heights(np.array(mm(rr/'20190809.hgt','>f4',(1500,900)),dtype='f4'),m.binary_mask(rr/'20190809.ls_map_rdc_mask.bmp',not cfg['mask_black_valid']));del hm
        avg=np.load(avgpath,mmap_mode='r');req(avg.shape==SH,'bad amplitude cache shape');sp,es,add=frozen_candidates(sel,pt[:n0],avg);extra=sp[add];n=len(extra)
        req(len(sp)==fr['spectral_complete'] and n==fr['new'] and n0+n==fr['union'],'selection counts differ from frozen result')
        req(n<=a.max_new,'too many new points');ex,ey=extra.T;h=h1[ey,ex];req(np.all(valid[ey,ex]) and np.all(np.isfinite(h)&(h>0)),'new points fail S15B geometry');es_new=es[add]
        emit('FROZEN_SELECTION',power_existing=n0,spectral=len(sp),overlap=int((~add).sum()),new=n,union=n0+n,multi=n1)
        npz(out/'spectral_candidates.npz',radar_xy=sp,score=es,new=add);es=es_new;del avg,valid
        ph=out/'height_1x1.f32';h1.astype('>f4').tofile(ph);del h1
        pdir=out/'new_pairs';pdir.mkdir(exist_ok=True);cs={Path(x[0]).name:x[0] for x in cfg['executables']};rslc=[mm(p,'>c8',SH) for p in slcs]
        if n:
            for q,(i,j) in enumerate(pairs):
                label=f'{q+1:03d}';cache=pdir/(label+'.npy');start=time.monotonic()
                if cache.exists():req(np.load(cache,mmap_mode='r').shape==(n,),f'bad {cache}');continue
                off=pdir/(label+'.off');sim=pdir/(label+'.sim');run(label+'_off',[cs['create_offset'],pars[i],pars[j],off,1,1,1,0]);run(label+'_sim',[cs['phase_sim_orb'],pars[i],pars[j],off,ph,sim,ref,'-','-',1,1]);g=mm(sim,'>f4',SH);v=(np.asarray(rslc[i][ey,ex],dtype='c16')*np.asarray(rslc[j][ey,ex],dtype='c16').conj()*np.exp(-1j*np.asarray(g[ey,ex],dtype='f8'))).astype('c8');req(np.all(np.isfinite(v)&(abs(v)>0)),f'invalid added phase record {label}');del g;sim.unlink();t=cache.with_suffix('.tmp.npy');np.save(t,v);t.replace(cache);emit('NEW_SINGLE_PAIR',record=q+1,total=len(pairs),seconds=round(time.monotonic()-start,2))
        tmp=newobs.with_suffix('.tmp.h5')
        with h5py.File(obs,'r') as f,h5py.File(tmp,'w') as g:
            for key,val in f.attrs.items():g.attrs[key]=val
            g.attrs['role']='RSLC power and spectral union; source multi observations retained';g.attrs['spectral_method']='amplitude16'
            for key,val in [('point_id',np.arange(n0+n+n1)),('radar_xy',np.concatenate([pt[:n0],extra,pt[n0:]])),('support_type',np.r_[np.zeros(n0+n,'u1'),np.ones(n1,'u1')]),('initial_height_m',np.r_[f['initial_height_m'][:n0],h,f['initial_height_m'][n0:]]),('selection_score',np.r_[f['selection_score'][:n0],es,f['selection_score'][n0:]]),('selection_method',np.r_[np.zeros(n0,'u1'),np.ones(n,'u1'),np.full(n1,2,'u1')]),('ifg_pairs',pairs),('dates',f['dates'][:])]:g.create_dataset(key,data=val)
            dst=g.create_dataset('raw_complex',shape=(len(pairs),n0+n+n1),dtype='c8',chunks=(1,n0+n+n1))
            for q in range(len(pairs)):
                old=f['raw_complex'][q];v=np.load(pdir/f'{q+1:03d}.npy') if n else np.empty(0,'c8');dst[q]=np.r_[old[:n0],v,old[n0:]]
        tmp.replace(newobs);emit('OBSERVATIONS_READY',path=str(newobs),single=n0+n,multi=n1,total=n0+n+n1)
    # Remap only multi observation IDs. All geometric/phase results remain exactly unchanged.
    with h5py.File(obs,'r') as f,h5py.File(newobs,'r') as g:
        n0=int((f['support_type'][:]==0).sum());n2=int((g['support_type'][:]==0).sum());n=n2-n0;req(n>=0 and np.array_equal(f['radar_xy'][n0:],g['radar_xy'][n2:]),'multi identity mismatch');req(np.array_equal(f['radar_xy'][:n0],g['radar_xy'][:n0]),'original single identity mismatch');
        for q in range(len(pairs)):req(np.array_equal(f['raw_complex'][q,n0:],g['raw_complex'][q,n2:]) and np.array_equal(f['raw_complex'][q,:n0],g['raw_complex'][q,:n0]),f'cached phase mismatch {q+1}')
    dest=out/'type_1_ab.npz'
    if not dest.exists():
        with np.load(ab,allow_pickle=False) as f:
            d={key:f[key] for key in f.files};req(np.all(d['ids']>=n0),'bad cached multi ids');d['ids']=d['ids']+n;npz(dest,**d)
    with np.load(ab,allow_pickle=False) as f,np.load(dest,allow_pickle=False) as g:
        req(np.array_equal(f['ids']+n,g['ids']),'cached multi remap mismatch');req(all(np.array_equal(f[k],g[k],equal_nan=True) for k in f.files if k!='ids'),'multi AB values changed')
    bdir=out/'baselines';bdir.mkdir(exist_ok=True)
    for q in range(len(pairs)):
        p=src/'baselines'/f'{q+1:03d}.base';d=bdir/p.name
        if not d.exists():shutil.copy2(p,d)
        req(sha(p)==sha(d),'baseline mismatch')
    conf=out/'config.json'
    if conf.exists():req(json.loads(conf.read_text())==cfg,'driver config mismatch')
    else:savejson(conf,cfg)
    emit('REUSE_CHECK',old_single=n0,new_single=n,multi_ab_unchanged=True,original_phase_exact=True,all_66_baselines=True)
    if a.prepare_only:return
    cmd=[sys.executable,'-u',str(a.driver),'--root',str(root),'--work',str(out),'--kernel',str(a.kernel),'--threads',str(a.threads),'--reference-radar',*map(str,cfg['reference']),'--msr',str(cfg['msr']),'--relative-power',str(cfg['relative_power']),'--mean-coherence',str(cfg['mean_coherence'])]
    if cfg['mask_black_valid']:cmd+=['--mask-black-valid']
    if a.no_evaluation:cmd+=['--no-evaluation']
    subprocess.run(cmd,env=env,check=True)
    if not a.no_evaluation:fixed_eval(src,out,root,cfg['reference'])
if __name__=='__main__':main()
