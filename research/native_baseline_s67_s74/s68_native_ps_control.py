#!/usr/bin/env python3
"""Dense native PS control pilots on the S67 acquisition/network axis.
Only registered RSLC, native orbit/DEM and existing package kernels enter estimation.
Two independent local datums; never infer a regional or inter-site integer datum.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ.setdefault(k,'2')
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
BASE=Path('/home/s/software/pystamps-v2-validation')
RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc')
ARCH='hengshui_s67_native_obs_20261217_224148/native_observations.npz'
WAVE=.055465759531382094

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),p05=float(np.percentile(a,5)),median=float(np.median(a)),p95=float(np.percentile(a,95)),rms=float(np.sqrt(np.mean(a*a)))) if a.size else dict(n=0)
def parse(p):return {k.strip():v.strip() for line in p.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
def wrap(a):return np.angle(np.exp(1j*a))
def design(pairs,T):
    return np.eye(T)[pairs[:,1]]-np.eye(T)[pairs[:,0]]
def split(pairs,T):
    # Hold out all lag-2 observations, keep lag-1 and other measured edges.
    lag=pairs[:,1]-pairs[:,0];tr=lag!=2;te=~tr
    req(te.sum()>0 and np.linalg.matrix_rank(design(pairs[tr],T)[:,1:])==T-1,'training temporal graph disconnected')
    return tr,te

def window(center,shape,width,height):
    H,W=shape;req(10<=width<=W and 10<=height<=H,'invalid window')
    x=int(np.clip(np.rint(center[0]-(width-1)/2),0,W-width));y=int(np.clip(np.rint(center[1]-(height-1)/2),0,H-height));return x,y,width,height

def phase_obs(z,r,rp,rm,pairs,wave):
    # z and all ranges are aligned date x point, ranges referred to fixed radar DEM.
    k=4*np.pi/wave;i,j=pairs.T
    ph=(z/abs(z))*np.exp(1j*k*(r-r[:1]));obs=ph[i]*ph[j].conj()
    hc=k*((rp[j]-rp[i])-(rm[j]-rm[i]))/2
    return obs,hc

def pick_reference(xy,adi,radius=100.):
    # Retain largest component of a strictly local geometric graph, not long jumps.
    tree=cKDTree(xy);edges=tree.query_pairs(radius,output_type='ndarray')
    req(len(edges)>0,'no short spatial arcs')
    a,b=edges.T;n=len(xy);mat=coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr();_,lab=connected_components(mat,directed=False);counts=np.bincount(lab);ix=np.flatnonzero(lab==np.argmax(counts));degree=np.asarray(mat.sum(1)).ravel();
    req(len(ix)>=20,'insufficient connected PS candidates')
    # Rank by local support, then ADI and stable input order.
    ref=int(ix[np.lexsort((ix,adi[ix],-degree[ix]))[0]])
    return ix,ref,dict(components=int(len(counts)),largest=int(len(ix)),arcs=int(len(edges)),reference_neighbors=int(degree[ref]),radius_m=radius)

def predicted(result,hc,Atrain,Aall,pinv,wave):
    f=-wave*1000/(4*np.pi)
    a=np.vstack((np.zeros(result['aps'].shape[1]),pinv@result['aps']))
    return hc*result['height']+Aall@(result['los']/f+a)

def selftest():
    rng=np.random.default_rng(68);T=8;N=30;p=np.array([(i,j) for i in range(T) for j in range(i+1,min(T,i+4))]);tr,te=split(p,T);A=design(p,T);d=rng.normal(size=(T,N));d-=d[:1];dh=rng.normal(size=N);h=rng.normal(scale=.02,size=(T,N));r=rng.uniform(8e5,9e5,(T,N));rp=r+h;rm=r-h;f=-WAVE*1000/(4*np.pi)
    z=np.exp(-1j*(4*np.pi/WAVE)*(r+d*.001));obs,hc=phase_obs(z,r,rp,rm,p,WAVE);np.testing.assert_allclose(wrap(np.angle(obs)-A@(d/(-f))),0,atol=2e-7)
    # Model sign: LOS series -> phase via negative wavelength factor.
    aps=A[tr]@rng.normal(size=(T,N));I=np.linalg.pinv(A[tr,1:]);res=dict(aps=aps,height=dh,los=d);pred=predicted(res,hc,A[tr],A,I,WAVE);np.testing.assert_allclose(pred[tr],hc[tr]*dh+A[tr]@(d/f)+aps,atol=1e-10)
    xy=np.column_stack((np.arange(N)*5.,np.arange(N)%2*4.));ix,ref,info=pick_reference(xy,np.linspace(.1,.3,N));req(len(ix)==N and ref in ix,'reference test');req(window((0,0),(100,200),80,40)==(0,0,80,40),'window test');emit('S68_SELFTEST',passed=True,checks=['heldout edge connectivity','phase sign','prediction including APS and height','connected control selection','window bounds'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--archive',type=Path);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--dem',type=Path);p.add_argument('--out',type=Path);p.add_argument('--width',type=int,default=320);p.add_argument('--height',type=int,default=128);p.add_argument('--cap',type=int,default=1200);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ps import amplitude_dispersion,select_candidates
    from pystamps.phase import point_inversion as k
    req(100<=a.cap<=2000 and a.width*a.height<=250000,'bounded dense pilot configuration')
    archive=a.archive or a.base/ARCH;dp=a.dem or a.base/'20210111_fullres.hgt';out=a.out or a.base/('hengshui_s68_native_control_'+time.strftime('%Y%m%d_%H%M%S'));req(not out.exists(),'use new output dir')
    with np.load(archive,allow_pickle=False) as q:
        dates=q['dates'].astype('U8');pairs=q['pairs'].astype(int);rad=q['requested_radar_xy'];reference=str(q['reference'].item());wave=float(q['wavelength_m']);req(rad.shape==(2911,2),'unexpected S67 support')
    dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates]);req(np.all(np.diff(dt).astype(int)>0) and len(dates)==84 and reference=='20210111' and abs(wave-WAVE)<1e-8,'S67 date/geometry contract');tr,te=split(pairs,len(dt));Aall=design(pairs,len(dt));A,D,I,P,t,x,v=k.design(pairs[tr],dt)
    pars=[parse(a.rslc_dir/(s+'.rslc.par')) for s in [reference,*dates.tolist()]];p0=pars[0];orbs=[fast.CachedOrbit.load(q) for q in pars];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));req(dp.stat().st_size==4*int(np.prod(shape)),'DEM size mismatch');dem=np.memmap(dp,mode='r',dtype='>f4',shape=shape);scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.)
    readers=[GammaRasterReader.open(a.rslc_dir/(s+'.rslc'),parameter_file=a.rslc_dir/(s+'.rslc.par')) for s in dates];req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC grid mismatch');out.mkdir(parents=True);(out/'INCOMPLETE').touch();start=time.monotonic();reports={}
    emit('S68_INPUT',dates=len(dt),train_edges=int(tr.sum()),holdout_edges=int(te.sum()),archive=str(archive),point_kernel=str(k.__file__),policy='separate local datums; lag-2 wrapped holdout; no external phase or GNSS data in solve')
    for site,sl in [('HS01',slice(2561,2735)),('HS02',slice(2735,2911))]:
        tic=time.monotonic();win=window(np.median(rad[sl],axis=0),shape,a.width,a.height);wx,wy,w,h=win;rw=RasterWindow(*win);z=np.stack([r.read(rw) for r in readers]);read_s=time.monotonic()-tic
        adi,amp,gain,complete=amplitude_dispersion(z);loc,total=select_candidates(adi,amp,threshold=.32,cap=a.cap,block=16)
        if len(loc)<20:
            reports[site]=dict(status='insufficient_ps',eligible_ps=int(total),window=list(win));emit('S68_REJECT',site=site,**reports[site]);continue
        pt=loc+np.array([wx,wy]);cols,rows=pt.T;he=dem[rows,cols].astype(float);req(np.isfinite(he).all() and np.all((he>-500)&(he<3000)),'invalid heights');samples=z[:,loc[:,1],loc[:,0]].astype('c16');del z;req(np.isfinite(samples).all() and np.all(abs(samples)>0),'invalid PS samples')
        diag=[];r,xyz,_=fast.sim_points(pt.astype(float),he,pars,orbs,0,scene,'poly8',diagnostics=diag);rp,_,_=fast.sim_points(pt.astype(float),he+1,pars,orbs,0,scene,'poly8',diagnostics=diag);rm,_,_=fast.sim_points(pt.astype(float),he-1,pars,orbs,0,scene,'poly8',diagnostics=diag)
        # True local east/north metric via ECEF tangent plane at scene subset.
        from pyproj import Transformer
        lon,lat,_=Transformer.from_crs(4978,4979,always_xy=True).transform(*xyz.T);l,b=np.deg2rad([np.median(lon),np.median(lat)]);E=np.array([-np.sin(l),np.cos(l),0.]);N=np.array([-np.sin(b)*np.cos(l),-np.sin(b)*np.sin(l),np.cos(b)]);xy=(xyz-xyz.mean(0))@np.column_stack((E,N));ad=adi[loc[:,1],loc[:,0]]
        try:
            sel,ref0,graph=pick_reference(xy,ad)
        except ValueError as e:
            reports[site]=dict(status='insufficient_connected_control',reason=str(e),eligible_ps=int(total),window=list(win));emit('S68_REJECT',site=site,**reports[site]);continue
        ref=int(np.flatnonzero(sel==ref0)[0]);obs,hc=phase_obs(samples[:,sel],r[1:,sel],rp[1:,sel],rm[1:,sel],pairs,wave);raw=np.angle(obs*obs[:,ref,None].conj());raw[:,ref]=0.;xy=xy[sel];he=he[sel];pt=pt[sel];ad=ad[sel];lon,lat=lon[sel],lat[sel];nn=cKDTree(xy).query(xy,k=2)[0][:,1];emit('S68_CONTROL',site=site,window=list(win),complete_pixels=int(complete.sum()),eligible_ps=int(total),capped_ps=int(len(loc)),selected_ps=len(sel),reference_xy=pt[ref].tolist(),nearest_m=stat(nn),adi=stat(ad),graph=graph,read_seconds=read_s,geometry_fallbacks=sum(int(q['fallback']) for q in diag))
        folder=out/site;folder.mkdir();np.savez_compressed(folder/'observations.npz',dates=dates,pairs=pairs,train_mask=tr,radar_xy=pt,xy_m=xy,lon_lat=np.column_stack((lon,lat)),initial_height_m=he,adi=ad,reference_index=ref,raw_complex=obs,raw_relative_rad=raw,height_coefficient_rad_per_m=hc,wavelength_m=wave)
        try:
            base,result=k.solve(raw[tr],xy,he,hc[tr],A,D,I,P,t,x,v,wave,ref,2)
        except (ValueError,RuntimeError) as e:
            reports[site]=dict(status='solver_rejected',reason=str(e));emit('S68_REJECT',site=site,**reports[site]);continue
        qb=k.quality(base);qr=k.quality(result);both=qb&qr;summary={}
        for name,obj,qmask in [('raw_mcf',base,qb),('iterative',result,qr)]:
            pred=predicted(obj,hc,A,Aall,I,wave);res=wrap(raw[te]-pred[te]);summary[name]=dict(accepted=int(qmask.sum()),reference_accepted=bool(qmask[ref]),closure_rad=stat(obj['rms']),local_coherence=stat(obj['local_coherence']),holdout_all_rad=stat(res),holdout_common_rad=stat(res[:,both]),relative_rate_mm_yr=stat(obj['velocity'][qmask]),congruence_max_rad=float(np.max(abs(wrap(obj['unwrapped']-raw[tr])))))
            np.savez_compressed(folder/(name+'.npz'),dates=dates,radar_xy=pt,reference_index=ref,quality=qmask,**obj)
        cycles=np.rint((result['unwrapped']-base['unwrapped'])/(2*np.pi)).astype('i8');req(np.max(abs(result['unwrapped']-base['unwrapped']-cycles*2*np.pi))<1e-5,'noninteger change in raw unwrapping');comparison=dict(changed_integer_observations=int(np.count_nonzero(cycles)),changed_points=int(np.count_nonzero(np.any(cycles!=0,axis=0))),common_los_difference_mm=stat((result['los']-base['los'])[:,both]),common_rate_difference_mm_yr=stat((result['velocity']-base['velocity'])[both]));reports[site]=dict(status='local_candidate_only',common_quality=int(both.sum()),methods=summary,comparison=comparison,seconds=time.monotonic()-tic);emit('S68_SOLVE',site=site,**reports[site])
    (out/'summary.json').write_text(json.dumps(reports,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S68_DONE',output=str(out),status='local_control_diagnostic',seconds=time.monotonic()-start,reports=reports,limitations=['separate reference datums; no HS01-HS02 differential or absolute GNSS comparison','heldout edges share acquisitions; cannot certify integer correctness','existing local MCF heuristic, not global integer least squares','PS-only; DS remains subsequent stage'])
if __name__=='__main__':main()
