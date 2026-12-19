#!/usr/bin/env python3
"""Independent Aletsch RSLC -> point observations -> frozen S14D inversion.
Uses prepared DEM/lookup/layover mask, NOT archived candidate points or pdiff.
Power selection is an independent implementation, not GAMMA pwr_stat/sp_stat.
GAMMA ISP/DIFF executable programs are required; IPTA is not required.
No repository changes. Official output is opened only for optional evaluation.
"""
import argparse, datetime as dt, hashlib, importlib.util, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc')
WORK=Path.home()/'software/pystamps-v2-validation/aletsch_s15b_rslc_v1'
SH=(1500,8100); ML=(500,300)

def req(c,m):
    if not c: raise RuntimeError(m)
def emit(k,**v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)
def read(p,typ,shape):
    req(p.is_file() and p.stat().st_size==int(np.prod(shape))*np.dtype(typ).itemsize,f'wrong size: {p}')
    return np.memmap(p,mode='r',dtype=typ,shape=shape)
def par(p):
    return {k.strip():v.strip().split()[0] for l in p.read_text(errors='replace').splitlines() if ':' in l for k,v in [l.split(':',1)] if v.strip()}
def save_npz(p,**kwargs):
    temp=p.with_name(p.name+'.tmp.npz');np.savez(temp,**kwargs);temp.replace(p)
def save_json(p,data):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(p)
def ident(p):
    p=p.resolve();s=p.stat();return [str(p),s.st_size,s.st_mtime_ns]
def load_kernel(p):
    req(p.is_file(),f'missing S14D kernel: {p}');spec=importlib.util.spec_from_file_location('frozen_s14d',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def heights(h9,mask):
    # Coarse DEM centers at x=4+9*k, y integer. Linear interpolation along range;
    # do not bridge invalid DEM or extrapolate beyond outer coarse pixel centers.
    x=(np.arange(SH[1])-4)/9;lo=np.floor(x).astype(int);alpha=x-lo;hi=lo+1
    valid=(lo>=0)&(hi<h9.shape[1]);lo=np.clip(lo,0,h9.shape[1]-1);hi=np.clip(hi,0,h9.shape[1]-1)
    a=h9[:,lo];b=h9[:,hi];h=(a*(1-alpha)+b*alpha).astype('f4')
    good=valid[None,:]&np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
    h[~good]=0
    # 3x3 of original 9x1 grid. Retain all nine valid elevations only.
    z=h9.reshape(500,3,300,3);valid9=np.isfinite(z)&(z>0);hm=np.where(valid9,z,0).mean((1,3));hm[~valid9.all((1,3))]=0
    return h,hm.astype('f4'),good&np.repeat(mask,9,axis=1)

def binary_mask(p,white_valid):
    from PIL import Image
    a=np.asarray(Image.open(p).convert('RGB'));req(a.shape==(1500,900,3),f'bad layover mask shape {a.shape}')
    col,cnt=np.unique(a.reshape(-1,3),axis=0,return_counts=True)
    emit('LAYOVER_MASK',colors=col.tolist()[:16],counts=cnt.tolist()[:16],white_valid=white_valid)
    req(len(col)==2 and np.array_equal(col[0],[0,0,0]) and np.any(col[1]>0),'expected black/nonblack binary mask; inspect mask before proceeding')
    m=np.any(a>0,axis=2);return m if white_valid else ~m

def power_stats(slcs,scales,valid):
    # Streaming by strips. All dates valid for subsequent all-IFG solver.
    avg=np.zeros(SH,'f4');msr=np.zeros(SH,'f4');complete=np.zeros(SH,bool)
    for r in range(0,SH[0],64):
        s=slice(r,min(r+64,SH[0]));n=np.zeros(avg[s].shape,'i2');total=np.zeros(avg[s].shape,'f8');square=total.copy()
        for f,g in zip(slcs,scales):
            v=np.asarray(f[s]);p=(v.real.astype('f8')**2+v.imag.astype('f8')**2)*g;ok=np.isfinite(p)&(p>0);p=np.where(ok,p,0);n+=ok;total+=p;square+=p*p
        mean=total/np.maximum(n,1);var=np.maximum(square/np.maximum(n,1)-mean*mean,0);ratio=mean/np.maximum(np.sqrt(var),np.maximum(mean*1e-8,1e-30));ok=(n==len(slcs))&valid[s]
        avg[s]=np.where(ok,mean,0);msr[s]=np.where(ok,ratio,0);complete[s]=ok
    return avg,msr,complete

def select_power(slcs,valid,msr_threshold,power_threshold):
    avg,msr,good=power_stats(slcs,np.ones(len(slcs)),valid);req(good.any(),'no complete single-look pixels')
    mean=float(avg[good].mean(dtype='f8'));cal=good&(msr>=1.5)&(avg>=mean)
    yy,xx=np.nonzero(cal);req(len(xx)>=100,'too few intensity calibration candidates')
    # Independent mode-2-like calibration with deterministic subsample of bright stable points.
    idx=np.linspace(0,len(xx)-1,min(200000,len(xx)),dtype=int);yy=yy[idx];xx=xx[idx]
    gains=np.array([np.mean(np.abs(np.asarray(z[yy,xx],dtype='c16'))**2) for z in slcs]);req(np.isfinite(gains).all() and (gains>0).all(),'invalid radiometric scale')
    scale=np.mean(gains)/gains;del avg,msr,good,cal
    avg,msr,good=power_stats(slcs,scale,valid);mean=float(avg[good].mean(dtype='f8'));chosen=good&(msr>=msr_threshold)&(avg>=power_threshold*mean)
    y,x=np.nonzero(chosen);emit('SINGLE_SELECTION',method='power MSR with point-target equalization; no spectral classifier',calibration_points=len(xx),power_scales=scale.tolist(),complete_pixels=int(good.sum()),candidates=len(x),msr=msr_threshold,relative_power=power_threshold)
    return np.column_stack((x,y)).astype('i4'),msr[y,x],avg[y,x]

def pair_list(dates,max_days):
    dd=np.array(dates,dtype='datetime64[D]') if '-' in dates[0] else np.array([dt.datetime.strptime(d,'%Y%m%d').date() for d in dates],dtype='datetime64[D]')
    return dd,np.array([(i,j) for i in range(len(dd)) for j in range(i+1,len(dd)) if 0<(dd[j]-dd[i]).astype(int)<=max_days],dtype='i4')

def ref_index(pt,ref):
    d=(pt-np.asarray(ref))*[1.164781/np.sin(np.deg2rad(40.7838)),13.91013];return int(np.argmin(np.sum(d*d,axis=1)))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--work',type=Path,default=WORK);ap.add_argument('--kernel',type=Path,default=Path('/mnt/e/download/audit_aletsch_s14d_census.py'));ap.add_argument('--threads',type=int,default=8);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--no-evaluation',action='store_true');ap.add_argument('--reference-radar',type=int,nargs=2,default=[3127,761]);ap.add_argument('--msr',type=float,default=2.2);ap.add_argument('--relative-power',type=float,default=.5);ap.add_argument('--mean-coherence',type=float,default=.1);ap.add_argument('--mask-black-valid',action='store_true');ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    selftest()
    if a.selftest:return
    req(a.threads>=1 and a.msr>0 and a.relative_power>=0 and 0<=a.mean_coherence<=1,'invalid arguments')
    k=load_kernel(a.kernel);root=a.root.resolve();rr=root/'results';rs=root/'input_files_rslc/rslc';out=a.work.resolve();req(root!=out and root not in out.parents,'work inside input not allowed');out.mkdir(parents=True,exist_ok=True)
    dates=sorted(p.name.split('.')[0] for p in rs.glob('*.rslc'));dd,pairs=pair_list(dates,20);req(len(dates)==25 and len(pairs)==66 and '20190809' in dates,'unexpected official scene date axis')
    sf=[rs/(d+'.rslc') for d in dates];sp=[rs/(d+'.rslc.par') for d in dates];rp=sp[dates.index('20190809')]
    for p in sp:
        m=par(p);req((int(m['azimuth_lines']),int(m['range_samples']))==SH and m['image_format']=='FCOMPLEX',f'bad RSLC geometry {p}')
    files=[rr/n for n in ('20190809.hgt','20190809.ls_map_rdc_mask.bmp','EQA.dem_par','EQA.20190809.lt_fine')]
    names=('create_offset','phase_sim_orb','SLC_diff_intf','multi_look','cc_ad','base_orbit');commands={n:shutil.which(n) for n in names};req(all(commands.values()),f'missing GAMMA commands: {commands}')
    config=dict(schema='pystamps.s15b.rslc.v1',source=[ident(p) for p in sf+sp+files],executables=[ident(Path(commands[n])) for n in names],kernel_sha256=hashlib.sha256(a.kernel.read_bytes()).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),reference=a.reference_radar,msr=a.msr,relative_power=a.relative_power,mean_coherence=a.mean_coherence,mask_black_valid=a.mask_black_valid,dates=dates,pairs=pairs.tolist())
    manifest=out/'config.json'
    if manifest.exists():req(json.loads(manifest.read_text())==config,'configuration/input changed: choose new --work directory')
    else:save_json(manifest,config)
    emit('S15B_CONFIG',work=str(out),dates=len(dates),ifgs=len(pairs),commands=commands,source='RSLC and initial geometry only; no official pt/pdiff input')
    def run(label,argv):
        log=out/(label+'.log');env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with log.open('w') as f: r=subprocess.run(list(map(str,argv)),cwd=out,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'{label} exit={r.returncode}; {log}\n'+log.read_text(errors='replace')[-3000:])
    import h5py
    from pystamps.prep.gamma_geometry import build_radar_geometry,calculate_candidate_geometry,read_baseline_model,calculate_bperp_column
    from pystamps.io.gamma.geodetic_geometry import height_phase_coefficient
    from pystamps.phase.point_aps import shared_epoch_aps
    obs=out/'observations.h5'
    if not obs.exists():
        mask=binary_mask(files[1],not a.mask_black_valid);h9=np.array(read(files[0],'>f4',(1500,900)),dtype='f4');h1,hm,valid=heights(h9,mask)
        ph1=out/'height_1x1.f32';phm=out/'height_27x3.f32';h1.astype('>f4').tofile(ph1);hm.astype('>f4').tofile(phm)
        slcs=[read(f,'>c8',SH) for f in sf];psfile=out/'single_candidates.npz'
        if psfile.exists():
            with np.load(psfile,allow_pickle=False) as f:ps=f['radar_xy'];ps_msr=f['msr'];ps_power=f['power']
        else:
            ps,ps_msr,ps_power=select_power(slcs,valid,a.msr,a.relative_power);save_npz(psfile,radar_xy=ps,msr=ps_msr,power=ps_power)
        req(len(ps)>=100,'too few single-look candidates');sx,sy=ps.T
        del valid,h9
        bas=out/'baselines';bas.mkdir(exist_ok=True);pdir=out/'pairs';pdir.mkdir(exist_ok=True);mlidir=out/'mli';mlidir.mkdir(exist_ok=True)
        for i,d in enumerate(dates):
            mli=mlidir/(d+'.rmli');mp=mlidir/(d+'.rmli.par');done=mlidir/(d+'.done')
            if not done.exists():
                run('mli_'+d,[commands['multi_look'],sf[i],sp[i],mli,mp,27,3]);read(mli,'>f4',ML);req(mp.is_file(),'missing MLI par');done.touch()
            read(mli,'>f4',ML)
        for q,(i,j) in enumerate(pairs):
            label=f'{q+1:03d}';cache=pdir/(label+'.npz');base=bas/(label+'.base');start=time.monotonic()
            if cache.exists():req(base.is_file(),f'cache without baseline {label}');continue
            run(label+'_base',[commands['base_orbit'],sp[i],sp[j],base]);read_baseline_model(base)
            # Exact same command form tested in A02. Do not mix the official
            # archived point heights into the independent radar DEM.
            off=pdir/(label+'_1.off');sim=pdir/(label+'_1.sim')
            run(label+'_off1',[commands['create_offset'],sp[i],sp[j],off,1,1,1,0]);run(label+'_sim1',[commands['phase_sim_orb'],sp[i],sp[j],off,ph1,sim,rp,'-','-',1,1]);m=read(sim,'>f4',SH)
            z=np.asarray(slcs[i][sy,sx],dtype='c16')*np.asarray(slcs[j][sy,sx],dtype='c16').conj()*np.exp(-1j*np.asarray(m[sy,sx],dtype='f8'));del m;sim.unlink()
            off=pdir/(label+'_27.off');sim=pdir/(label+'_27.sim');di=pdir/(label+'.diff');cc=pdir/(label+'.cc')
            run(label+'_off27',[commands['create_offset'],sp[i],sp[j],off,1,27,3,0]);run(label+'_sim27',[commands['phase_sim_orb'],sp[i],sp[j],off,phm,sim,rp,'-','-',1,1]);read(sim,'>f4',ML)
            run(label+'_diff',[commands['SLC_diff_intf'],sf[i],sf[j],sp[i],sp[j],off,sim,di,27,3,0,0]);zm=np.array(read(di,'>c8',ML),dtype='c8')
            run(label+'_cc',[commands['cc_ad'],di,mlidir/(dates[i]+'.rmli'),mlidir/(dates[j]+'.rmli'),'-','-',cc,300]);cm=np.array(read(cc,'>f4',ML),dtype='f4');req(np.all((cm[np.isfinite(cm)]>=-1e-4)&(cm[np.isfinite(cm)]<=1.0001)),'invalid coherence raster')
            save_npz(cache,single=z.astype('c8'),multi=zm,cc=cm);sim.unlink();di.unlink();cc.unlink();emit('PAIR_READY',record=q+1,total=len(pairs),pair=[dates[i],dates[j]],seconds=round(time.monotonic()-start,2))
        # Multi-look candidates independent of the archived point mask. Mean
        # coherence is computed on all valid pairs; all IFGs must be nonzero.
        cc_sum=np.zeros(ML,'f8');cc_count=np.zeros(ML,'i2');multi_valid=np.ones(ML,bool);single_valid=np.ones(len(ps),bool)
        for q in range(len(pairs)):
            with np.load(pdir/f'{q+1:03d}.npz',allow_pickle=False) as f:
                c=f['cc'];z=f['multi'];s=f['single'];ok=np.isfinite(c);cc_sum+=np.where(ok,c,0);cc_count+=ok;multi_valid&=np.isfinite(z)&(abs(z)>0);single_valid&=np.isfinite(s)&(abs(s)>0)
        cm=cc_sum/np.maximum(cc_count,1);good=(cc_count==len(pairs))&multi_valid&(hm>0)&mask[1::3,1::3]&(cm>=a.mean_coherence);my,mx=np.nonzero(good);mp=np.column_stack((27*mx+13,3*my+1)).astype('i4');req(len(mp)>=100,'too few multilook candidates')
        ps=ps[single_valid];sx,sy=ps.T;pt=np.concatenate((ps,mp));types=np.r_[np.zeros(len(ps),'u1'),np.ones(len(mp),'u1')];h=np.r_[h1[sy,sx],hm[my,mx]];req(np.isfinite(h).all() and (h>0).all(),'invalid point height')
        emit('MULTI_SELECTION',candidates=len(mp),mean_coherence=a.mean_coherence,valid_all_ifg=int(multi_valid.sum()),single_valid=len(ps),same_coordinate_records=int(len(np.intersect1d(ps[:,1]*8100+ps[:,0],mp[:,1]*8100+mp[:,0]))))
        tmp=obs.with_suffix('.tmp.h5')
        with h5py.File(tmp,'w') as f:
            f.attrs.update(schema='pystamps.point_observations.v1',role='independent RSLC observations',geometry_epoch='20190809',phase_orientation='master*conj(slave)',reference_radar=a.reference_radar)
            for name,val in [('point_id',np.arange(len(pt))),('radar_xy',pt),('support_type',types),('initial_height_m',h),('ifg_pairs',pairs),('dates',np.asarray(dates,dtype='S8')),('selection_score',np.r_[ps_msr[single_valid],cm[my,mx]])]:f.create_dataset(name,data=val)
            d=f.create_dataset('raw_complex',shape=(len(pairs),len(pt)),dtype='c8',chunks=(1,len(pt)))
            for q in range(len(pairs)):
                with np.load(pdir/f'{q+1:03d}.npz',allow_pickle=False) as g:d[q]=np.r_[g['single'][single_valid],g['multi'][my,mx]]
        tmp.replace(obs);emit('OBSERVATIONS_READY',path=str(obs),single=len(ps),multi=len(mp),total=len(pt))
    if a.prepare_only:return
    radar=build_radar_geometry(rp,multilook_width=8100,multilook_length=1500,range_looks=1,azimuth_looks=1);wave=float(radar.wavelength);A,D,I,P,t,x,v=k.design(pairs,dd)
    m=par(rr/'EQA.dem_par');pixel=abs(float(m['post_lon']))*111320*np.cos(np.deg2rad(float(m['corner_lat'])+float(m['post_lat'])*int(m['nlines'])/2));radii=np.array([20,50,75])*pixel
    with h5py.File(obs,'r') as f:
        req(f.attrs['schema']=='pystamps.point_observations.v1','wrong observation schema');pt=f['radar_xy'][:];types=f['support_type'][:];h0=f['initial_height_m'][:];req(np.array_equal(f['ifg_pairs'][:],pairs) and np.array_equal(f['dates'][:].astype('U8'),dates),'observation dates changed');xy,good=k.initial_xy(rr,pt);solutions=[]
        for typ in (0,1):
            path=out/f'type_{typ}_ab.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as z:s={name:z[name] for name in z.files};s['ref']=int(s['ref']);solutions.append(s);continue
            ids=np.flatnonzero(good&(types==typ));coords=xy[ids];_,keep=np.unique(coords,axis=0,return_index=True);ids=ids[np.sort(keep)];coords=xy[ids];req(len(ids)>=100,'too few mapped observations');ref=ref_index(pt[ids],a.reference_radar)
            zz=np.array(f['raw_complex'][:][:,ids],dtype='c16');raw=np.angle(zz*zz[:,ref,None].conj());raw[:,ref]=0;del zz
            g=calculate_candidate_geometry(pt[ids,1],pt[ids,0],radar);hc=np.stack([height_phase_coefficient(calculate_bperp_column(g,radar,read_baseline_model(out/'baselines'/f'{i+1:03d}.base')),g.slant_range,g.incidence_angle,wave,sign=-1) for i in range(len(pairs))])
            emit('SOLVE_INPUT',support=typ,points=len(ids),reference_id=int(ids[ref]),reference_radar=pt[ids[ref]].tolist())
            base,res=k.solve(raw,coords,h0[ids],hc,A,D,I,P,t,x,v,wave,ref,2);q0=k.quality(base);q1=k.quality(res);corr,ok,stable,counts,_,yes=k.predict_slope(coords,res['velocity'],q1,ref,radii,wave)
            B=res['los']-t[:,None]*corr;series=res['los']+k.ifg_mm(res['aps'],I,wave);series-=series[0].copy();series-=series[:,ref,None].copy()
            s=dict(ids=ids,xy=coords,ref=ref,base=base['los'],iter=res['los'],B=B,series=series,h=h0[ids]+res['height'],q0=q0,q1=q1,stable=stable&q1,ok=ok,iter_unwrapped=res['unwrapped'],iter_height=res['height'],iter_aps=res['aps'],iter_rms=res['rms'],iter_local_coherence=res['local_coherence'])
            save_npz(path,**s);solutions.append(s);emit('SOLVE_AB',support=typ,accepted=int(q1.sum()),gates=k.gate_counts(res),slope_supported=int(ok.sum()),reference_supported=yes);del raw,hc,base,res
    try:
        fields,support,diag=shared_epoch_aps([s['xy'] for s in solutions],[s['h'] for s in solutions],[s['series'] for s in solutions],[s['stable'] for s in solutions],[s['ids'] for s in solutions],[s['ref'] for s in solutions],pixel);emit('SHARED_APS',overlap=diag['overlap'],supported=[int(z.sum()) for z in support])
    except ValueError as exc:
        fields=[np.full_like(s['B'],np.nan) for s in solutions];support=[np.zeros(len(s['ids']),bool) for s in solutions];emit('SHARED_UNAVAILABLE',reason=str(exc))
    for typ,s in enumerate(solutions):
        C=s['B'].copy();ok=support[typ];C[:,ok]=s['series'][:,ok]-fields[typ][:,ok];req(np.max(abs(C[:,s['ref']]))<1e-7,'reference datum changed');s['C']=C;s['shared']=ok;ids=s['ids']
        save_npz(out/f'type_{typ}_final.npz',point_id=ids,radar_xy=pt[ids],xy_initial_m=s['xy'],height_m=s['h'],reference_id=ids[s['ref']],dates=np.asarray(dates,dtype='S8'),quality=s['q1'],B_los_mm=s['B'],C_los_mm=C,B_velocity_mm_yr=x@s['B']/(x@x),C_velocity_mm_yr=x@C/(x@x),slope_support=s['ok'],shared_support=ok)
    emit('INDEPENDENT_COMPLETE',work=str(out),accepted=[int(s['q1'].sum()) for s in solutions],separate_support_datums=True)
    if a.no_evaluation:return
    # Evaluation only, after outputs are immutable. Match coordinate AND support.
    ff=rr/'Aletsch_final_result';N=183308;op=np.array(read(ff/'pt','>i4',(N,2)),int);ot=np.array(read(rr/'pmask_multilook','u1',(N,)),int);gt=np.array(read(ff/'pmask_070A','u1',(N,)),bool);gd=read(ff/'pdisp_ts2','>f4',(25,N))
    keys=(ot*1500+op[:,1])*8100+op[:,0];req(len(np.unique(keys))==N,'duplicate archive support-coordinate keys');order=np.argsort(keys);sk=keys[order];report={}
    for typ,s in enumerate(solutions):
        ids=s['ids'];p=pt[ids];kk=(typ*1500+p[:,1])*8100+p[:,0];loc=np.searchsorted(sk,kk);match=(loc<N)&(sk[np.minimum(loc,N-1)]==kk);oi=np.full(len(ids),-1,int);oi[match]=order[loc[match]];official=np.zeros(len(ids),bool);official[match]=gt[oi[match]];common=official&s['q1'];selected_keys=(typ*1500+pt[types==typ,1])*8100+pt[types==typ,0];official_candidates=int(np.sum((ot==typ)&gt&np.isin(keys,selected_keys)));r=dict(independent_selected=int(np.sum(types==typ)),mapped=len(ids),accepted=int(s['q1'].sum()),archive_final=int(np.sum(gt&(ot==typ))),archive_final_candidate_overlap=official_candidates,archive_candidate_overlap=int(match.sum()),common=int(common.sum()))
        if common.any():
            jj=np.flatnonzero(common);ref=jj[ref_index(p[jj],a.reference_radar)];truth=np.array(gd[:,oi[jj]],float)*1000;truth-=truth[0].copy();truth-=np.asarray(gd[:,oi[ref]],float)[:,None]*1000;truth+=float(gd[0,oi[ref]])*1000
            r['evaluation_reference']=p[ref].tolist();r['models']={}
            for name in ('B','C'):
                diff=s[name][:,jj]-s[name][:,ref,None]-truth;rate=x@diff/(x@x);r['models'][name]=dict(los_mm=k.stats(diff),rate_mm_yr=k.stats(rate))
        report[str(typ)]=r;emit('INDEPENDENT_EVALUATION',support=typ,**r)
    save_json(out/'evaluation.json',report)

def selftest():
    dates=['20190604','20190610','20190622','20190716'];d,p=pair_list(dates,20);np.testing.assert_array_equal(p,[[0,1],[0,2],[1,2]])
    p=np.array([[1,0],[1,1],[7,2]]);assert ref_index(p,[1,1])==1
    # Key identity preserves colocated single- and multi-look observations.
    xy=np.array([[13,1],[13,1]]);t=np.array([0,1]);assert len(np.unique((t*1500+xy[:,1])*8100+xy[:,0]))==2
    global SH
    old=SH
    try:
        SH=(12,16);rng=np.random.default_rng(42);stack=[(np.sqrt(np.full(SH,2.)+rng.uniform(-.1,.1,SH))*np.exp(1j*rng.uniform(-np.pi,np.pi,SH))).astype('c8') for _ in range(25)]
        mask=np.ones(SH,bool);mask[0,0]=False;stack[0][0,1]=0
        mean,ratio,valid=power_stats(stack,np.ones(25),mask)
        truth=np.stack([abs(z.astype('c16'))**2 for z in stack]);np.testing.assert_allclose(mean[valid],truth.mean(0)[valid],rtol=1e-6);np.testing.assert_allclose(ratio[valid],(truth.mean(0)/truth.std(0))[valid],rtol=1e-5);assert not valid[0,0] and not valid[0,1]
        # Two-pixel temporal power cannot be mistaken for an all-valid series.
    finally: SH=old
    emit('PASS S15B SELFTEST',date_network=True,reference=True,support_identity=True,streamed_power_statistics=True,missing_observations=True)
if __name__=='__main__':main()
