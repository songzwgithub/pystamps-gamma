"""Independent bounded sequential-vs-full DS pilot from RSLC.
No external InSAR runtime or archived compressed SLC. Uses the same reader and
geometric correction as S39, fixed real-acquisition support, and CPU EMI.
"""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rslc-dir',type=Path,required=True)
    p.add_argument('--dem',type=Path,required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--dates',nargs='+',required=True)
    p.add_argument('--window',type=int,nargs=4,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--groups',type=int,nargs='+',default=[5,5,5])
    a=p.parse_args()
    import numpy as np
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ds import amplitude_power,centers,support,BatchEMI
    from pystamps.scatterers.native_sequence import sequence
    def emit(tag,**d):print('['+tag+']',json.dumps(d,allow_nan=False),flush=True)
    def req(c,m):
        if not c:raise RuntimeError(m)
    def stats(x):
        x=np.asarray(x);x=x[np.isfinite(x)].astype('f8');return dict(n=int(x.size),median=float(np.median(x)),rmse=float(np.sqrt(np.mean(x*x))),p95_abs=float(np.quantile(abs(x),.95)),max_abs=float(np.max(abs(x)))) if x.size else dict(n=0)
    def parse(d):return {k.strip():v.strip() for line in (a.rslc_dir/(d+'.rslc.par')).read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
    req(2<=len(a.dates)<=25 and a.dates==sorted(set(a.dates)),'require 2..25 chronological unique dates');req(len(a.groups)>=2 and min(a.groups)>=2 and sum(a.groups)==len(a.dates) and a.batch>0,'group sizes must partition real dates');x,y,w,h=a.window;req(w<=320 and h<=256 and w>=60 and h>=40 and x%10==0 and y%2==0 and w%10==0 and h%2==0,'bounded aligned tile required');req(not a.out.exists(),'use new output folder');t0=time.perf_counter();t=t0
    files=[a.rslc_dir/(d+'.rslc') for d in a.dates]; readers=[GammaRasterReader.open(f,parameter_file=str(f)+'.par') for f in files];refreader=GammaRasterReader.open(a.rslc_dir/(a.reference+'.rslc'),parameter_file=a.rslc_dir/(a.reference+'.rslc.par'));shape=refreader.shape;req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'inconsistent RSLC grid or format');window=RasterWindow(x,y,w,h);window.validate(shape);z=np.stack([r.read(window) for r in readers]);emit('S40_READ',shape=list(z.shape),bytes=z.nbytes,seconds=time.perf_counter()-t)
    t=time.perf_counter();pars=[parse(d) for d in [a.reference]+a.dates];p0=pars[0];wave=o.C/o.scalar(p0,'radar_frequency');req(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 for q in pars),'frequency mismatch');req(all(q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'unsupported deskew');req(a.dem.stat().st_size==int(np.prod(shape))*4,'DEM size mismatch');dem=np.memmap(a.dem,mode='r',dtype='>f4',shape=shape);heights=np.array(dem[y:y+h,x:x+w],dtype='f8').ravel();del dem;req(np.isfinite(heights).all() and np.all((heights>-1000)&(heights<9000)),'invalid heights');yy,xx=np.indices((h,w));pt=np.column_stack((xx.ravel()+x,yy.ravel()+y));diag=[];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);rr,xyz,_=fast.sim_points(pt,heights,pars,[fast.CachedOrbit.load(q) for q in pars],0,scene,'poly8',diagnostics=diag);z*=np.exp(1j*4*np.pi/wave*(rr[1:]-rr[:1])).reshape(z.shape).astype('c8');emit('S40_GEOMETRY',seconds=time.perf_counter()-t,diagnostics=diag)
    t=time.perf_counter();power=amplitude_power(z);pts=centers(z.shape[1:]);idx,mask=support(power,pts,len(z));emit('S40_SHP',points=len(pts),median_looks=float(np.median(mask.sum(1))),seconds=time.perf_counter()-t,statistics='current real stack intensity only',alpha=.001)

    # Full stack on the same samples is an internal diagnostic, not truth.
    t=time.perf_counter();full=BatchEMI().run(z,idx,mask,batch=a.batch,covariance=True);full_seconds=time.perf_counter()-t
    emit('S40_FULL',seconds=full_seconds,valid=int(full[2].sum()),total=len(pts))
    t=time.perf_counter();ph,valid,stages,looks,state=sequence(z,idx,mask,a.groups,batch=a.batch);seq_seconds=time.perf_counter()-t
    common=valid&full[2];req(common.any(),'no common valid solutions')
    req(np.all(np.isfinite(ph[valid])) and np.all(ph[valid,0]==1+0j) and np.max(np.abs(abs(ph[valid])-1))<2e-6,'phase reference or unit modulus failure')
    req(np.all(state.total[~state.mask]==0) and np.isfinite(state.total).all() and state.epochs==len(z),'compressed state inconsistency')
    group_reports=[];start=0
    for k,g in enumerate(a.groups):
        end=start+g;d=np.angle(ph[common,start:end]*full[0][common,start:end].conj());report=dict(group=k+1,dates=a.dates[start:end],valid=int(stages[:,k].sum()),median_looks=float(np.median(looks[stages[:,k],k])) if stages[:,k].any() else 0.,common_phase_rad=stats(d));group_reports.append(report);emit('S40_GROUP',**report);start=end
    C=full[-1][common];u,v=np.triu_indices(len(z),1);w=abs(C[:,u,v]);den=w.sum(1)
    def score(p):return np.sum(np.real(C[:,u,v]*p[:,u].conj()*p[:,v]),axis=1)/np.maximum(den,1e-12)
    old=score(full[0][common]);new=score(ph[common]);delta=np.angle(ph[common]*full[0][common].conj())
    compare=dict(common=int(common.sum()),full_only=int((full[2]&~valid).sum()),sequence_only=int((valid&~full[2]).sum()),phase_rad=stats(delta),full_score_mean=float(old.mean()),sequence_score_mean=float(new.mean()),score_difference=stats(new-old));emit('S40_COMPARE',**compare)
    a.out.mkdir(parents=True)
    np.savez_compressed(a.out/'phase.npz',dates=np.array(a.dates),radar_yx=pts+[y,x],phase=ph,valid=valid,group_valid=stages,group_looks=looks,full_phase=full[0],full_valid=full[2],reference_index=0,group_sizes=np.array(a.groups))
    # A checkpoint is tied to exact support ordering and this radar window.
    np.savez(a.out/'compressed_state.npz',total=state.total,mask=state.mask,epochs=state.epochs,idx=idx,initial_mask=mask,radar_yx=pts+[y,x],window=np.array(a.window),dates=np.array(a.dates),reference=a.reference,phase_reference=a.dates[0],group_sizes=np.array(a.groups))
    report=dict(status='independent_sequential_pilot_not_production',phase_reference=a.dates[0],full_valid=int(full[2].sum()),sequence_valid=int(valid.sum()),full_seconds=full_seconds,sequence_seconds=seq_seconds,wall_seconds=time.perf_counter()-t0,state_bytes=state.total.nbytes+state.mask.nbytes,raw_tile_bytes=z.nbytes,compare=compare,groups=group_reports,output=str(a.out))
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False));emit('S40_DONE',**report)


if __name__=='__main__':main()
