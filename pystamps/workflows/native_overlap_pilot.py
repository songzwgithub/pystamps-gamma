"""Independent overlap-vs-compressed DS pilot from RSLC.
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
    p.add_argument('--overlap-window',type=int,default=10)
    p.add_argument('--overlap',type=int,default=5)
    p.add_argument('--tie-threshold',type=float,default=.8)
    a=p.parse_args()
    import numpy as np
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ds import amplitude_power,centers,support,BatchEMI
    from pystamps.scatterers.native_sequence import sequence
    from pystamps.scatterers.native_overlap import sequence_overlap
    def emit(tag,**d):print('['+tag+']',json.dumps(d,allow_nan=False),flush=True)
    def req(c,m):
        if not c:raise RuntimeError(m)
    def stats(x):
        x=np.asarray(x);x=x[np.isfinite(x)].astype('f8');return dict(n=int(x.size),median=float(np.median(x)),rmse=float(np.sqrt(np.mean(x*x))),p95_abs=float(np.quantile(abs(x),.95)),max_abs=float(np.max(abs(x)))) if x.size else dict(n=0)
    def parse(d):return {k.strip():v.strip() for line in (a.rslc_dir/(d+'.rslc.par')).read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
    req(2<=len(a.dates)<=25 and a.dates==sorted(set(a.dates)),'require 2..25 chronological unique dates');req(len(a.dates)==15 and 2<=a.overlap<a.overlap_window<len(a.dates) and a.batch>0 and 0<a.tie_threshold<=1,'15 real epochs and valid overlap required');x,y,w,h=a.window;req(w<=320 and h<=256 and w>=60 and h>=40 and x%10==0 and y%2==0 and w%10==0 and h%2==0,'bounded aligned tile required');req(not a.out.exists(),'use new output folder');t0=time.perf_counter();t=t0
    files=[a.rslc_dir/(d+'.rslc') for d in a.dates]; readers=[GammaRasterReader.open(f,parameter_file=str(f)+'.par') for f in files];refreader=GammaRasterReader.open(a.rslc_dir/(a.reference+'.rslc'),parameter_file=a.rslc_dir/(a.reference+'.rslc.par'));shape=refreader.shape;req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'inconsistent RSLC grid or format');window=RasterWindow(x,y,w,h);window.validate(shape);z=np.stack([r.read(window) for r in readers]);emit('S41_READ',shape=list(z.shape),bytes=z.nbytes,seconds=time.perf_counter()-t)
    t=time.perf_counter();pars=[parse(d) for d in [a.reference]+a.dates];p0=pars[0];wave=o.C/o.scalar(p0,'radar_frequency');req(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 for q in pars),'frequency mismatch');req(all(q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'unsupported deskew');req(a.dem.stat().st_size==int(np.prod(shape))*4,'DEM size mismatch');dem=np.memmap(a.dem,mode='r',dtype='>f4',shape=shape);heights=np.array(dem[y:y+h,x:x+w],dtype='f8').ravel();del dem;req(np.isfinite(heights).all() and np.all((heights>-1000)&(heights<9000)),'invalid heights');yy,xx=np.indices((h,w));pt=np.column_stack((xx.ravel()+x,yy.ravel()+y));diag=[];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);rr,xyz,_=fast.sim_points(pt,heights,pars,[fast.CachedOrbit.load(q) for q in pars],0,scene,'poly8',diagnostics=diag);z*=np.exp(1j*4*np.pi/wave*(rr[1:]-rr[:1])).reshape(z.shape).astype('c8');emit('S41_GEOMETRY',seconds=time.perf_counter()-t,diagnostics=diag)
    t=time.perf_counter();power=amplitude_power(z);pts=centers(z.shape[1:]);idx,mask=support(power,pts,len(z));emit('S41_SHP',points=len(pts),median_looks=float(np.median(mask.sum(1))),seconds=time.perf_counter()-t,statistics='current real stack intensity only',alpha=.001)

    # All estimators see identical fixed complete-case SHP support.
    t=time.perf_counter();full=BatchEMI().run(z,idx,mask,batch=a.batch,covariance=True);tf=time.perf_counter()-t
    t=time.perf_counter();old=sequence(z,idx,mask,[5,5,5],batch=a.batch);ts=time.perf_counter()-t
    t=time.perf_counter();new=sequence_overlap(z,idx,mask,window=a.overlap_window,overlap=a.overlap,batch=a.batch,tie_threshold=a.tie_threshold);to=time.perf_counter()-t
    common=full[2]&old[1]&new[1];req(common.any(),'no common numerical solutions')
    emit('S41_TIMING',full=tf,s40=ts,overlap=to,common=int(common.sum()),full_valid=int(full[2].sum()),s40_valid=int(old[1].sum()),overlap_valid=int(new[1].sum()),overlap_reliable=int(new[2].sum()),s40_state_bytes=old[-1].total.nbytes+old[-1].mask.nbytes,overlap_state_bytes=new[-1].nbytes,raw_tile_bytes=z.nbytes)
    iu,ju=np.triu_indices(len(z),1);seen=np.zeros(len(iu),bool)
    for r in new[3]:
        start=max(0,r['start']-a.overlap) if r['start'] else 0;end=r['end'];seen|=(iu>=start)&(ju<end)
        emit('S41_WINDOW',start=start,end=end,valid=int(r['valid'].sum()),reliable=int(r['reliable'].sum()),resultant=stats(r['resultant']),phase_vs_full=stats(np.angle(new[0][common,r['start']:end]*full[0][common,r['start']:end].conj())))
    C=full[-1];w=abs(C[:,iu,ju]);allpairs=np.ones(len(iu),bool)
    def measure(p,m,edges):
        x=C[m][:,iu[edges],ju[edges]];ww=w[m][:,edges];r=p[m][:,iu[edges]].conj()*p[m][:,ju[edges]];score=np.sum(np.real(x*r),axis=1)/np.maximum(ww.sum(1),1e-12)
        return dict(n=int(m.sum()),pairs=int(edges.sum()),mean_score=float(score.mean()),phase_vs_full=stats(np.angle(p[m]*full[0][m].conj())),pair_phase_vs_full=stats(np.angle((p[m][:,iu[edges]]*p[m][:,ju[edges]].conj())*(full[0][m][:,iu[edges]].conj()*full[0][m][:,ju[edges]]))))
    req((~seen).any(),'overlap plan must leave some unevaluated cross-window pairs')
    reports={}
    for name,m in [('all_common',common),('tie_reliable',common&new[2])]:
        if not m.any():continue
        reports[name]={}
        for method,p in [('full',full[0]),('s40',old[0]),('overlap',new[0])]:
            reports[name][method]={'all':measure(p,m,allpairs),'cross_window_pairs':measure(p,m,~seen)}
        emit('S41_COMPARE',category=name,methods=reports[name])
    # Remove one best-fit constant phase per first block, to distinguish gauge
    # disagreement from within-block relative-phase disagreement (diagnostic only).
    p=old[0][common,:5];f=full[0][common,:5];delta=p*f.conj();g=delta.mean(1);good=abs(g)>1e-8
    emit('S41_FIRST_BLOCK',raw=stats(np.angle(delta)),gauge_removed=stats(np.angle(delta[good]*(g[good]/abs(g[good])).conj()[:,None])),resultant=stats(abs(g)))
    a.out.mkdir(parents=True);state=new[-1]
    np.savez_compressed(a.out/'phase.npz',dates=np.array(a.dates),radar_yx=pts+[y,x],phase=new[0],valid=new[1],reliable=new[2],full_phase=full[0],full_valid=full[2],s40_phase=old[0],s40_valid=old[1],reference_index=0)
    np.savez(a.out/'overlap_state.npz',real=state.real,phase=state.phase,valid=state.valid,reliable=state.reliable,epochs=state.epochs,idx=idx,mask=mask,dates=np.array(a.dates),window=np.array(a.window),reference=a.reference,overlap=a.overlap,overlap_window=a.overlap_window,tie_threshold=a.tie_threshold)
    report=dict(status='overlap_candidate_not_production',wall_seconds=time.perf_counter()-t0,timing_seconds=dict(full=tf,s40=ts,overlap=to),state_bytes=state.nbytes,s40_state_bytes=old[-1].total.nbytes+old[-1].mask.nbytes,common=int(common.sum()),reliable=int((common&new[2]).sum()),reports=reports,output=str(a.out));(a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False));emit('S41_DONE',**report)

if __name__=='__main__':main()
