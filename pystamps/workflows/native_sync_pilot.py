"""Independent sparse temporal synchronization pilot from RSLC.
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
    a=p.parse_args()
    import numpy as np
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ds import amplitude_power,centers,support,BatchEMI
    from pystamps.scatterers.native_sequence import sequence
    from pystamps.scatterers.native_overlap import sequence_overlap
    from pystamps.scatterers.native_sync import link_sparse,score
    def emit(tag,**d):print('['+tag+']',json.dumps(d,allow_nan=False),flush=True)
    def req(c,m):
        if not c:raise RuntimeError(m)
    def stats(x):
        x=np.asarray(x);x=x[np.isfinite(x)].astype('f8');return dict(n=int(x.size),median=float(np.median(x)),rmse=float(np.sqrt(np.mean(x*x))),p95_abs=float(np.quantile(abs(x),.95)),max_abs=float(np.max(abs(x)))) if x.size else dict(n=0)
    def parse(d):return {k.strip():v.strip() for line in (a.rslc_dir/(d+'.rslc.par')).read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
    req(2<=len(a.dates)<=25 and a.dates==sorted(set(a.dates)),'require 2..25 chronological unique dates');req(len(a.dates)==15 and a.batch>0,'15 real epochs and positive batch required');x,y,w,h=a.window;req(w<=320 and h<=256 and w>=60 and h>=40 and x%10==0 and y%2==0 and w%10==0 and h%2==0,'bounded aligned tile required');req(not a.out.exists(),'use new output folder');t0=time.perf_counter();t=t0
    files=[a.rslc_dir/(d+'.rslc') for d in a.dates]; readers=[GammaRasterReader.open(f,parameter_file=str(f)+'.par') for f in files];refreader=GammaRasterReader.open(a.rslc_dir/(a.reference+'.rslc'),parameter_file=a.rslc_dir/(a.reference+'.rslc.par'));shape=refreader.shape;req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'inconsistent RSLC grid or format');window=RasterWindow(x,y,w,h);window.validate(shape);z=np.stack([r.read(window) for r in readers]);emit('S42_READ',shape=list(z.shape),bytes=z.nbytes,seconds=time.perf_counter()-t)
    t=time.perf_counter();pars=[parse(d) for d in [a.reference]+a.dates];p0=pars[0];wave=o.C/o.scalar(p0,'radar_frequency');req(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 for q in pars),'frequency mismatch');req(all(q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'unsupported deskew');req(a.dem.stat().st_size==int(np.prod(shape))*4,'DEM size mismatch');dem=np.memmap(a.dem,mode='r',dtype='>f4',shape=shape);heights=np.array(dem[y:y+h,x:x+w],dtype='f8').ravel();del dem;req(np.isfinite(heights).all() and np.all((heights>-1000)&(heights<9000)),'invalid heights');yy,xx=np.indices((h,w));pt=np.column_stack((xx.ravel()+x,yy.ravel()+y));diag=[];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);rr,xyz,_=fast.sim_points(pt,heights,pars,[fast.CachedOrbit.load(q) for q in pars],0,scene,'poly8',diagnostics=diag);z*=np.exp(1j*4*np.pi/wave*(rr[1:]-rr[:1])).reshape(z.shape).astype('c8');emit('S42_GEOMETRY',seconds=time.perf_counter()-t,diagnostics=diag)
    t=time.perf_counter();power=amplitude_power(z);pts=centers(z.shape[1:]);idx,mask=support(power,pts,len(z));emit('S42_SHP',points=len(pts),median_looks=float(np.median(mask.sum(1))),seconds=time.perf_counter()-t,statistics='current real stack intensity only',alpha=.001)

    # Fixed design before observing data: lags 1..5 plus lag 10.
    # For 15 epochs this uses 65 edges, including five of the 25 cross-window pairs.
    t=time.perf_counter();syn,e,c,count=link_sparse(z,idx,mask,batch=a.batch);tg=time.perf_counter()-t
    t=time.perf_counter();full=BatchEMI().run(z,idx,mask,batch=a.batch,covariance=True);tf=time.perf_counter()-t
    t=time.perf_counter();old=sequence(z,idx,mask,[5,5,5],batch=a.batch);ts=time.perf_counter()-t
    t=time.perf_counter();over=sequence_overlap(z,idx,mask,window=10,overlap=5,batch=a.batch);to=time.perf_counter()-t
    common=full[2]&syn.valid&old[1]&over[1];req(common.any(),'no common solutions')
    n=len(z);iu,ju=np.triu_indices(n,1);pairs=np.column_stack((iu,ju));train=np.isin(iu*n+ju,e[:,0]*n+e[:,1]);cross=(iu<5)&(ju>=10);held=cross&~train
    req(train.sum()==65 and (cross&train).sum()==5 and held.sum()==20,'unexpected predeclared graph split')
    C=full[-1];delta=abs(c[common]-C[common][:,e[:,0],e[:,1]])
    parity=bool(np.max(delta)<=2e-6 and np.array_equal(count,full[1]));req(parity,'direct edge coherence or support parity failed')
    emit('S42_NETWORK',epochs=n,edges=len(e),cross_train=int((cross&train).sum()),cross_holdout=int(held.sum()),valid=int(syn.valid.sum()),common=int(common.sum()),edge_coherence_error=stats(delta),covariance_parity=parity,training_initial=stats(syn.score_initial),training_final=stats(syn.score_final),stationarity_rad=stats(syn.stationarity_rad),min_cut_weight=stats(syn.min_cut_weight),spectral_gap=stats(syn.spectral_gap))
    def measure(p,m,edges):
        x=C[m][:,iu[edges],ju[edges]];r=p[m][:,iu[edges]].conj()*p[m][:,ju[edges]];s=np.real(x*r).sum(1)/np.maximum(abs(x).sum(1),1e-12);f=full[0][m];q=p[m];d=(q[:,iu[edges]]*q[:,ju[edges]].conj())*(f[:,iu[edges]].conj()*f[:,ju[edges]])
        return dict(n=int(m.sum()),pairs=int(edges.sum()),mean_score=float(s.mean()),phase_vs_full=stats(np.angle(q*f.conj())),pair_phase_vs_full=stats(np.angle(d)))
    reports={}
    for name,p in [('full',full[0]),('s40',old[0]),('s41',over[0]),('s42',syn.phase)]:
        reports[name]={k:measure(p,common,m) for k,m in [('all',np.ones(len(iu),bool)),('train',train),('cross_all',cross),('cross_holdout',held)]}
    emit('S42_COMPARE',methods=reports)
    # No production promotion even if this one tile meets the predeclared pilot goals.
    q=reports['s42'];base=reports['s41'];oldq=reports['s40'];gate=dict(coverage=bool(common.sum()>=.99*full[2].sum()),phase_rmse=bool(q['all']['phase_vs_full']['rmse']<=base['all']['phase_vs_full']['rmse']),heldout_score=bool(q['cross_holdout']['mean_score']>max(base['cross_holdout']['mean_score'],oldq['cross_holdout']['mean_score'])))
    emit('S42_GATE',**gate,passed=all(gate.values()))
    a.out.mkdir(parents=True);np.savez_compressed(a.out/'phase.npz',dates=np.array(a.dates),radar_yx=pts+[y,x],phase=syn.phase,valid=syn.valid,full_phase=full[0],full_valid=full[2],edge_pairs=e,edge_coherence=c,looks=count,stationarity_rad=syn.stationarity_rad,min_cut_weight=syn.min_cut_weight,spectral_gap=syn.spectral_gap)
    report=dict(status='sparse_temporal_candidate_not_production',wall_seconds=time.perf_counter()-t0,timing_seconds=dict(full=tf,s40=ts,s41=to,s42=tg),graph_coherence_bytes=c.nbytes,full_coherence_bytes=C.nbytes,common=int(common.sum()),gate=gate,reports=reports,output=str(a.out));(a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False));emit('S42_DONE',**report)

if __name__=='__main__':main()
