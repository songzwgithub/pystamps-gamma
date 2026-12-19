"""Bounded independent first-stack DS benchmark from coregistered RSLC.
No external InSAR packages or archived observations. Radar DEM supplied explicitly.
"""
import argparse,json,time,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rslc-dir',type=Path,required=True);p.add_argument('--dem',type=Path,required=True);p.add_argument('--reference',required=True);p.add_argument('--dates',nargs='+',required=True);p.add_argument('--window',type=int,nargs=4,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','gpu'],default='cpu');p.add_argument('--batch',type=int,default=128);a=p.parse_args()
    if a.device=='gpu':
        import jax,jax.numpy as jnp
        jax.config.update('jax_default_matmul_precision','highest');gpu=jax.devices('gpu')[0]
        with jax.default_device(gpu): q=(jnp.ones((32,32))@jnp.ones((32,32))).block_until_ready()
        if gpu not in q.devices(): raise RuntimeError('GPU initialization failed')
    import numpy as np
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ds import amplitude_power,centers,support,BatchEMI
    from pystamps.scatterers.emi import link_emi
    def emit(tag,**d):print('['+tag+']',json.dumps(d,allow_nan=False),flush=True)
    def req(c,m):
        if not c:raise RuntimeError(m)
    def stats(x):
        x=np.asarray(x);x=x[np.isfinite(x)];return dict(n=int(x.size),rmse=float(np.sqrt(np.mean(x.astype('f8')**2))),max_abs=float(np.max(abs(x)))) if x.size else dict(n=0)
    def parse(d):return {k.strip():v.strip() for line in (a.rslc_dir/(d+'.rslc.par')).read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
    req(2<=len(a.dates)<=25 and a.dates==sorted(set(a.dates)),'require 2..25 chronological unique dates');x,y,w,h=a.window;req(w<=320 and h<=256 and w>=60 and h>=40 and x%10==0 and y%2==0 and w%10==0 and h%2==0,'bounded aligned tile required');req(not a.out.exists(),'use new output folder');t0=time.perf_counter();t=t0
    files=[a.rslc_dir/(d+'.rslc') for d in a.dates]; readers=[GammaRasterReader.open(f,parameter_file=str(f)+'.par') for f in files];refreader=GammaRasterReader.open(a.rslc_dir/(a.reference+'.rslc'),parameter_file=a.rslc_dir/(a.reference+'.rslc.par'));shape=refreader.shape;req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'inconsistent RSLC grid or format');window=RasterWindow(x,y,w,h);window.validate(shape);z=np.stack([r.read(window) for r in readers]);emit('S39_READ',shape=list(z.shape),bytes=z.nbytes,seconds=time.perf_counter()-t)
    t=time.perf_counter();pars=[parse(d) for d in [a.reference]+a.dates];p0=pars[0];wave=o.C/o.scalar(p0,'radar_frequency');req(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 for q in pars),'frequency mismatch');req(all(q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'unsupported deskew');req(a.dem.stat().st_size==int(np.prod(shape))*4,'DEM size mismatch');dem=np.memmap(a.dem,mode='r',dtype='>f4',shape=shape);heights=np.array(dem[y:y+h,x:x+w],dtype='f8').ravel();del dem;req(np.isfinite(heights).all() and np.all((heights>-1000)&(heights<9000)),'invalid heights');yy,xx=np.indices((h,w));pt=np.column_stack((xx.ravel()+x,yy.ravel()+y));diag=[];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);rr,xyz,_=fast.sim_points(pt,heights,pars,[fast.CachedOrbit.load(q) for q in pars],0,scene,'poly8',diagnostics=diag);z*=np.exp(1j*4*np.pi/wave*(rr[1:]-rr[:1])).reshape(z.shape).astype('c8');emit('S39_GEOMETRY',seconds=time.perf_counter()-t,diagnostics=diag)
    t=time.perf_counter();power=amplitude_power(z);pts=centers(z.shape[1:]);idx,mask=support(power,pts,len(z));emit('S39_SHP',points=len(pts),median_looks=float(np.median(mask.sum(1))),seconds=time.perf_counter()-t,statistics='current real stack intensity only',alpha=.001)
    cpu=BatchEMI();t=time.perf_counter();c=cpu.run(z,idx,mask,batch=a.batch,covariance=True);cpu_seconds=time.perf_counter()-t;emit('S39_CPU',seconds=cpu_seconds,valid=int(c[2].sum()),total=len(pts));req(c[2].any(),'no valid phase solutions')
    # Independent existing scalar double-precision EMI, deterministic sample, no official files.
    ids=np.linspace(0,len(pts)-1,min(128,len(pts)),dtype=int); dif=[];cm=[];mismatch=0
    for k in ids:
        v=z.reshape(len(z),-1)[:,idx[k,mask[k]]].astype('c16');v=v[:,np.all(np.isfinite(v)&(abs(v)>0),axis=0)];n=v.shape[1]
        if n<20: mismatch+=int(c[2][k]);continue
        G=v@v.conj().T;d=G.diagonal().real;C=G/np.sqrt(d[:,None]*d[None,:]);cm.append(abs(C-c[-1][k]).ravel());r=link_emi(C,regularization=.1);ok=r.status==0;mismatch+=int(ok!=c[2][k]);
        if ok and c[2][k]:dif.extend(np.angle(c[0][k]*r.phasor.conj()))
    scalar=stats(dif);cov=stats(np.concatenate(cm) if cm else []);passed=bool(mismatch==0 and scalar.get('n',0)>0 and scalar['rmse']<=1e-4 and scalar['max_abs']<=.002 and cov.get('max_abs',1)<2e-6);emit('S39_SCALAR',sample=len(ids),status_mismatch=mismatch,phase_rad=scalar,covariance_abs=cov,passed=passed)
    result=c; gpu_report=None
    if a.device=='gpu':
        kernel=BatchEMI(device='gpu');t=time.perf_counter();g=kernel.run(z,idx,mask,batch=a.batch,covariance=True);cold=time.perf_counter()-t;times=[]
        for _ in range(2):
            t=time.perf_counter();g=kernel.run(z,idx,mask,batch=a.batch,covariance=True);times.append(time.perf_counter()-t)
        common=g[2]&c[2];phase=stats(np.angle(g[0][common]*c[0][common].conj()));cv=stats(abs(g[-1]-c[-1]));mismatch=int(np.count_nonzero(g[2]!=c[2]));ok=bool(mismatch==0 and phase.get('n',0)>0 and phase['rmse']<=1e-4 and phase['max_abs']<=.002 and cv['max_abs']<=2e-6);gpu_report=dict(cold_seconds=cold,warm_seconds=times,speedup=cpu_seconds/float(np.median(times)),mask_mismatch=mismatch,phase_rad=phase,covariance_abs=cv,passed=ok);emit('S39_GPU',**gpu_report);passed=passed and ok;result=g if ok else c
    a.out.mkdir(parents=True);np.savez_compressed(a.out/'phase.npz',dates=np.array(a.dates),radar_yx=pts+[y,x],phase=result[0],looks=result[1],valid=result[2],eigen_gap=result[3],model_score=result[4],reference_index=0);emit('S39_DONE',passed=passed,seconds=time.perf_counter()-t0,output=str(a.out),status='independent_first_stack_candidate',device=a.device,phase_reference=a.dates[0]);
    if not passed:raise SystemExit(2)
if __name__=='__main__':main()
