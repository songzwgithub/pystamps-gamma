#!/usr/bin/env python3
"""Add spectral candidates to frozen S15B; reuse all multilook and original PS observations.
Native licensed sp_stat if explicitly selected, or independent Fourier sublook score.
No archive final products are used before the inherited S15B evaluation.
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

def bands(power,n=4):
    """Split occupied bandwidth (central 98% spectral energy) in shifted FFT coordinates."""
    power=np.asarray(power,dtype='f8');req(np.isfinite(power).all() and power.sum()>0,'bad spectral energy')
    c=np.cumsum(power)/power.sum();a=int(np.searchsorted(c,.01));b=int(np.searchsorted(c,.99))+1
    req(b-a>=n,'too narrow spectrum');return np.linspace(a,b,n+1).round().astype(int)
def score(z,workers=1):
    """Independent 4x4 non-overlapping rectangular subbands. Coherent power
    fraction at the original pixel; equal-noise normalization by band area.
    Not the proprietary GAMMA spectral correlation kernel."""
    valid=np.isfinite(z)&(abs(z)>0);z=np.where(valid,z,0).astype('c8');F=fft.fftshift(fft.fft2(z,workers=workers));del z
    p=np.abs(F)**2;yy=bands(p.sum(1,dtype='f8'));xx=bands(p.sum(0,dtype='f8'));del p
    accum=np.zeros(F.shape,'c8');energy=np.zeros(F.shape,'f4');tmp=np.zeros(F.shape,'c8')
    for i in range(4):
        for j in range(4):
            sl=np.s_[yy[i]:yy[i+1],xx[j]:xx[j+1]]
            tmp[sl]=F[sl];look=fft.ifft2(fft.ifftshift(tmp),workers=workers)/np.sqrt((yy[i+1]-yy[i])*(xx[j+1]-xx[j]))
            accum+=look;energy+=abs(look)**2;tmp[sl]=0
    out=np.divide(abs(accum)**2,16*energy,out=np.zeros_like(energy),where=energy>0);out=np.clip(out,0,1);out[~valid]=np.nan
    return out,dict(range_bins=xx.tolist(),azimuth_bins=yy.tolist())
def selftest():
    z=np.zeros((128,128),'c8');z[53,47]=1+1j
    a,_=score(z);assert a[53,47]>.99
    rng=np.random.default_rng(42);n=(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)).astype('c8');b,_=score(n)
    assert np.isfinite(b).all() and np.mean(b)<.15 and np.max(b)<=1
    # Candidate-key mapping preserves the original two observation classes.
    old=np.array([[2,3],[5,7],[2,3]]);typ=np.array([0,0,1]);k=(typ*1500+old[:,1])*8100+old[:,0];assert len(np.unique(k))==3
    emit('PASS S16A SELFTEST',point_target=True,distributed_noise=True,support_identity=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--source',type=Path,default=HOME/'aletsch_s15b_rslc_v1');ap.add_argument('--work',type=Path,default=HOME/'aletsch_s16a_spectral_v1');ap.add_argument('--driver',type=Path,default=Path('/mnt/e/download/pystamps_s15b_rslc_pipeline.py'));ap.add_argument('--kernel',type=Path,default=Path('/mnt/e/download/audit_aletsch_s14d_census.py'));ap.add_argument('--threads',type=int,default=8);ap.add_argument('--method',choices=['fourier','native'],default='fourier');ap.add_argument('--sp-stat',default='sp_stat');ap.add_argument('--score',type=float,default=.42);ap.add_argument('--max-new',type=int,default=150000);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--no-evaluation',action='store_true');ap.add_argument('--selftest',action='store_true');a=ap.parse_args();selftest()
    if a.selftest:return
    req(0<a.score<=1 and a.threads>0 and a.max_new>0,'bad arguments');src=a.source.resolve();out=a.work.resolve();root=a.root.resolve();req(out!=src and src not in out.parents and root not in out.parents and out!=root,'unsafe work directory');out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((src/'config.json').read_text());req(cfg['driver_sha256']==sha(a.driver),'S15B driver hash differs from successful cache');req(cfg['kernel_sha256']==sha(a.kernel),'S14D kernel hash differs');req(all(sig(Path(x[0]))==x for x in cfg['source']+cfg['executables']),'original input or GAMMA executable changed');m=module(a.driver)
    dates=cfg['dates'];pairs=np.array(cfg['pairs']);rs=root/'input_files_rslc/rslc';rr=root/'results';slcs=[rs/(d+'.rslc') for d in dates];pars=[rs/(d+'.rslc.par') for d in dates];req(all(str(p.resolve()) in {x[0] for x in cfg['source']} for p in slcs+pars),'root differs from S15B');ref=pars[dates.index('20190809')]
    native=None
    if a.method=='native':
        native=shutil.which(a.sp_stat);req(native is not None,'licensed sp_stat not executable; supply --sp-stat /path/to/sp_stat or use --method fourier in a new directory')
    obs=src/'observations.h5';ab=src/'type_1_ab.npz';meta=dict(schema='s16a.v1',driver=sha(a.driver),kernel=sha(a.kernel),self=sha(__file__),original_obs=sig(obs),original_multi_ab=sig(ab),config=cfg,method=a.method,score=a.score,native=sig(native) if native else None)
    mp=out/'spectral_manifest.json'
    if mp.exists():req(json.loads(mp.read_text())==meta,'S16A source/settings changed; choose new --work')
    else:savejson(mp,meta)
    env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(label,argv):
        p=out/(label+'.log')
        with p.open('w') as f:r=subprocess.run(list(map(str,argv)),cwd=out,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        req(r.returncode==0,f'{label} exit={r.returncode}\n'+p.read_text(errors='replace')[-3500:])
    emit('S16A_CONFIG',method=a.method,score=a.score,source=str(src),work=str(out),note='Fourier score is not calibrated to GAMMA CC' if not native else 'native spectral statistics; averaging implementation explicit')
    newobs=out/'observations.h5'
    if not newobs.exists():
        with h5py.File(obs,'r') as f:
            pt=f['radar_xy'][:];types=f['support_type'][:];n0=int((types==0).sum());n1=int((types==1).sum());req(np.array_equal(types,np.r_[np.zeros(n0),np.ones(n1)]) and np.array_equal(f['point_id'][:],np.arange(len(pt))) and np.array_equal(f['ifg_pairs'][:],pairs),'unexpected source layout');req(f['raw_complex'].shape==(len(pairs),len(pt)),'bad obs shape')
        # Preserve the same DEM and mask policy as S15B.
        h1,hm,valid=m.heights(np.array(mm(rr/'20190809.hgt','>f4',(1500,900)),dtype='f4'),m.binary_mask(rr/'20190809.ls_map_rdc_mask.bmp',not cfg['mask_black_valid']));del hm
        sdir=out/'spectral';sdir.mkdir(exist_ok=True);total=np.zeros(SH,'f4');count=np.zeros(SH,'u1');complete=valid.copy();del valid
        for i,(d,p) in enumerate(zip(dates,slcs)):
            z=mm(p,'>c8',SH);complete&=np.isfinite(z)&(abs(z)>0);sp=sdir/(d+'.npy');start=time.monotonic()
            if not sp.exists():
                if native:
                    cc=sdir/(d+'.cc');run('spectral_'+d,[native,p,'-',cc,'-','-',SH[1],0,.42,.5,4,4,'-','-','-','-','-','-',0,2,1]);v=np.array(mm(cc,'>f4',SH),dtype='f4');cc.unlink();v[~np.isfinite(z)|(abs(z)==0)]=np.nan;req(np.all((v[np.isfinite(v)]>=0)&(v[np.isfinite(v)]<=1.0001)),'native score outside [0,1]');diag={}
                else:v,diag=score(z,a.threads)
                t=sp.with_suffix('.tmp.npy');np.save(t,v);t.replace(sp)
            else:v=np.load(sp,mmap_mode='r');diag={};req(v.shape==SH and v.dtype==np.float32,'bad spectral cache')
            ok=np.isfinite(v);total+=np.where(ok,v,0);count+=ok
            emit('SPECTRAL_DATE',date=d,index=i+1,total=len(dates),seconds=round(time.monotonic()-start,2),**diag);del z,v,ok
        avg=total/np.maximum(count,1);chosen=complete&(count>=int(np.ceil(.75*len(dates))))&(avg>=a.score)
        sy,sx=np.nonzero(chosen);sp=np.column_stack((sx,sy)).astype('i4');keys=sp[:,1].astype('i8')*SH[1]+sp[:,0];old=pt[:n0,1].astype('i8')*SH[1]+pt[:n0,0];add=~np.isin(keys,old);extra=sp[add];n=len(extra);emit('SPECTRAL_SELECTION',power_existing=n0,spectral=len(sp),overlap=int((~add).sum()),new=n,union=n0+n,multi=n1)
        npz(out/'spectral_candidates.npz',radar_xy=sp,score=avg[sy,sx],new=add)
        req(n<=a.max_new,f'{n} new spectral candidates exceeds resource guard {a.max_new}; no automatic threshold adjustment. Review selection before increasing --max-new.')
        ex,ey=extra.T;h=h1[ey,ex];req(np.all(np.isfinite(h)&(h>0)),'bad new heights');es=avg[ey,ex];del total,count,complete,chosen,avg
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
            g.attrs['role']='RSLC power and spectral union; source multi observations retained';g.attrs['spectral_method']=a.method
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
if __name__=='__main__':main()
