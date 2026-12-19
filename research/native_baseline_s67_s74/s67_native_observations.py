#!/usr/bin/env python3
"""S67 sparse native regional measurement cache, not a displacement solver.
Use verified S65 geometry positions; read aligned GAMMA RSLC, native orbit and
full-res radar DEM only for measurement construction. Historical edge dates
are the fixed evaluation network; its phase values enter only post-save QC.
Fixed 10x2 support is a direct multilook observation, NOT SHP/EMI/DS acceptance.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ.setdefault(k,'2')
import argparse, csv, json, time
from pathlib import Path
import numpy as np
BASE=Path('/home/s/software/pystamps-v2-validation')
RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc')
WAVE=.055465759531382094

def require(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d): print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),p05=float(np.percentile(a,5)),median=float(np.median(a)),p95=float(np.percentile(a,95)),rms=float(np.sqrt(np.mean(a*a)))) if a.size else dict(n=0)
def d8(d):return np.char.replace(np.asarray(d).astype('U10'),'-','')
def parse(p):
    require(p.is_file(),f'missing parameter file {p}')
    return {k.strip():v.strip() for line in p.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
def footprints(xy,shape):
    """Disjoint aligned full-resolution 10x2 blocks; retain original mapping."""
    xy=np.asarray(xy,float);require(xy.ndim==2 and xy.shape[1]==2 and np.isfinite(xy).all(),'invalid radar xy')
    b=np.floor((xy+.5)/np.array([10,2])).astype('i8');key=b[:,1]*((shape[1]+9)//10)+b[:,0]
    require(np.all(b>=0) and np.all(b[:,0]*10+9<shape[1]) and np.all(b[:,1]*2+1<shape[0]),'incomplete native footprint at scene boundary')
    _,idx,inv=np.unique(key,return_index=True,return_inverse=True);orig=b[idx]*np.array([10,2]);yy,xx=np.indices((2,10));pts=orig[:,None,:]+np.column_stack((xx.ravel(),yy.ravel()))[None,:,:]
    return orig,inv,pts

def flatten_slc(z,r,wave):
    require(z.shape==r.shape and np.isfinite(r).all() and wave>0,'native correction dimensions')
    return (z*np.exp((4j*np.pi/wave)*r)).astype('c8')

def direct_edges(z,pairs):
    """Physical master*conj(slave), amplitude-weighted complex coherence.
    Fixed common all-epoch support; missing observations are NaN, not zero.
    """
    T,N,L=z.shape;valid=np.all(np.isfinite(z)&(abs(z)>0),axis=0);n=valid.sum(1);out=np.full((len(pairs),N),np.nan+1j*np.nan,'c8');keep=n>=10
    zz=np.where(valid[None],z,0).astype('c16');power=np.sum(abs(zz)**2,axis=-1)
    for i,(u,v) in enumerate(pairs):
        num=np.sum(zz[u]*zz[v].conj(),axis=-1);den=np.sqrt(power[u]*power[v]);good=keep&(den>0);out[i,good]=(num[good]/den[good]).astype('c8')
    require(np.all(abs(out[np.isfinite(out)])<=1.00001),'coherence exceeds 1')
    return out,valid,n

def phase_quality(z,adi,valid,pairs):
    # All original samples retained; select one ADI candidate per unique block
    # for the comparison only, not for the subsequent production point list.
    eligible=valid&np.isfinite(adi)&(adi<=.32);score=np.where(eligible,adi,np.inf);k=np.argmin(score,axis=1);keep=np.any(eligible,axis=1);ps=np.full((len(z),len(k)),np.nan+1j*np.nan,'c8');v=z[:,np.arange(len(k)),k];ps[:,keep]=v[:,keep]/abs(v[:,keep]);q=ps[pairs[:,0]]*ps[pairs[:,1]].conj()
    return ps,q,k,keep

def circular_qc(native,raw,train,test,threshold,sign):
    """Estimate one edge phase constant on train only, never modify cache."""
    good=np.isfinite(native)&np.isfinite(raw)&(abs(native)>=threshold)&(abs(native)>0)
    with np.errstate(divide='ignore',invalid='ignore'):
        ratio=native/abs(native)*np.exp(-1j*sign*raw)
    rows=[];res=[]
    for i in range(len(raw)):
        a=good[i]&train;b=good[i]&test
        if a.sum()<30 or b.sum()<10:rows.append(None);continue
        m=ratio[i,a].mean();delta=np.angle(ratio[i,b]*np.exp(-1j*np.angle(m)));res.append(delta)
        rows.append(dict(train=int(a.sum()),test=int(b.sum()),train_resultant=float(abs(m)),test_resultant=float(abs(ratio[i,b].mean())),test_phase_rms_rad=float(np.sqrt(np.mean(delta**2)))))
    return dict(edges=sum(r is not None for r in rows),holdout=stat(np.concatenate(res) if res else []),edge_resultant=stat([r['test_resultant'] for r in rows if r is not None])),rows

def selftest():
    x=np.array([[4.5,.5],[3.1,.2],[14.5,2.5]]);b,inv,pt=footprints(x,(12,40));require(len(b)==2 and inv.tolist()==[0,0,1] and pt.shape==(2,20,2),'footprint identity')
    rng=np.random.default_rng(67);phase=rng.uniform(-np.pi,np.pi,5);r=rng.uniform(-200,200,(5,2,20));amp=rng.uniform(.1,10,(2,20));z=amp[None]*np.exp(1j*phase[:,None,None]-4j*np.pi*r/WAVE);f=flatten_slc(z,r,WAVE);pairs=np.array([[0,1],[1,2],[0,2],[3,4]]);c,v,n=direct_edges(f,pairs);truth=np.exp(1j*(phase[pairs[:,0]]-phase[pairs[:,1]]));np.testing.assert_allclose(c,np.broadcast_to(truth[:,None],c.shape),atol=2e-6);require(np.all(n==20),'support count')
    f[:,0,:11]=0;c,v,n=direct_edges(f,pairs);require(np.isnan(c[:,0]).all() and np.isfinite(c[:,1]).all(),'missing support')
    q=np.tile(truth[:,None],(1,60));raw=np.angle(q)+np.arange(len(q))[:,None]*.37;tr=np.arange(60)<40;te=~tr;report,_=circular_qc(q,raw,tr,te,.7,1);require(report['edges']==4 and report['holdout']['rms']<1e-12,'heldout datum parity')
    emit('S67_SELFTEST',passed=True,checks=['unique footprint mapping','native phase sign and range correction','direct coherence normalization','insufficient support rejection','heldout circular datum comparison'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--dem',type=Path);p.add_argument('--jacobian',type=Path);p.add_argument('--out',type=Path);p.add_argument('--geometry-batch',type=int,default=4096);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ps import amplitude_dispersion
    root=a.base;out=a.out or root/('hengshui_s67_native_obs_'+time.strftime('%Y%m%d_%H%M%S'));require(not out.exists(),'use new output directory');require(128<=a.geometry_batch<=32768,'invalid geometry batch')
    g=a.jacobian or root/'hengshui_s65_dem_integer_v3_20261217_223056/native_height_jacobian.npz';dem_path=a.dem or root/'20210111_fullres.hgt';cohort=root/'hengshui_s54c_internal_aps_v1/fixed_cohort.npz';edge=root/'hengshui_s54b_internal_aps_v1/raw_edge_samples.npz';cov=root/'hengshui_s63_gacos_prior_v1/gacos_covariate.npz'
    with np.load(g,allow_pickle=False) as z:
        ll=z['lon_lat'];xy=z['radar_xy'];hh=z['height_m'];reference=str(z['reference'].item());gd=z['dates'];inc=z['incidence_deg']
    with np.load(cohort,allow_pickle=False) as z:
        pm=z['point_mask'];dm=z['date_mask'];n=len(z['xy_m']);cd=z['dates'];region=z['xy_m']
    with np.load(cov,allow_pickle=False) as z:np.testing.assert_array_equal(ll,z['lon_lat']);np.testing.assert_array_equal(region,z['regional_xy_m'])
    # Edge identities only; raw phase values not read until native archive written.
    with np.load(edge,allow_pickle=False) as z:dates=z['dates'].astype('U8');historical_pairs=z['pairs'].astype('U8');exy=z['xy'];counts=[int(z[k]) for k in ('n','n1','n2')]
    require(pm.dtype.kind=='b' and dm.dtype.kind=='b' and pm.sum()==len(xy)==len(ll)==len(hh)==len(inc) and len(dates)==len(dm) and len(exy)==len(pm),'cohort dimensions')
    np.testing.assert_array_equal(d8(gd),dates[dm]);np.testing.assert_array_equal(d8(cd),dates[dm]);np.testing.assert_array_equal(exy[:counts[0]][pm[:counts[0]]],region)
    require(reference=='20210111' and reference not in dates and len(set(dates))==len(dates) and np.all(dates[1:]>dates[:-1]),'reference/date convention')
    # Preserve the fixed old graph and add native short-lag 1..3 direct observations.
    ix={s:i for i,s in enumerate(dates)};old=np.array([(ix[u],ix[v]) for u,v in historical_pairs]);require(np.all(old[:,0]<old[:,1]),'unexpected directed edge order')
    pairs=np.unique(np.vstack((old,np.array([(i,j) for i in range(len(dates)) for j in range(i+1,min(i+4,len(dates)))]))),axis=0);lookup={tuple(v):i for i,v in enumerate(pairs)};oi=np.array([lookup[tuple(v)] for v in old]);require(len(np.unique(oi))==len(old),'duplicate edge identities')
    pars=[parse(a.rslc_dir/(s+'.rslc.par')) for s in [reference,*dates.tolist()]];p0=pars[0];orbs=[fast.CachedOrbit.load(q) for q in pars];wave=o.C/o.scalar(p0,'radar_frequency');require(abs(wave-WAVE)<1e-8,'wavelength mismatch');shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));require(dem_path.stat().st_size==4*int(np.prod(shape)),'full-resolution radar DEM size mismatch')
    readers=[GammaRasterReader.open(a.rslc_dir/(s+'.rslc'),parameter_file=a.rslc_dir/(s+'.rslc.par')) for s in dates];require(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC grid mismatch')
    require(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 and q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'unsupported wavelength/deskew convention')
    orig,point_to_block,pt=footprints(xy,shape);flat=pt.reshape(-1,2);cols,rows=flat.T;dem=np.memmap(dem_path,mode='r',dtype='>f4',shape=shape);h=dem[rows,cols].astype('f8');require(np.isfinite(h).all() and np.all((h>-500)&(h<3000)),'invalid DEM height samples');del dem
    # Coordinate bound check on actual aligned support; duplicates are explicit.
    out.mkdir(parents=True);(out/'INCOMPLETE').touch();start=time.monotonic();emit('S67_INPUT',dates=len(dates),cohort_dates=int(dm.sum()),regional_points=n,points=len(xy),unique_blocks=len(orig),raw_pixels=len(flat),historical_edges=len(old),native_direct_edges=len(pairs),reference=reference,dem=str(dem_path),native_geometry=str(g),shape=list(shape),height_m=stat(h),policy='fixed 10x2 direct observations; not SHP/EMI; no GNSS or old phase in estimation')
    # One sampled read per acquisition. Sort by file offset to limit page seeks.
    order=np.argsort(rows.astype('i8')*shape[1]+cols);rev=np.argsort(order);z=np.empty((len(dates),len(flat)),'c8');t=time.monotonic()
    for i,r in enumerate(readers):
        z[i]=r.sample(rows[order],cols[order])[rev]
        if (i+1)%10==0 or i+1==len(dates):emit('S67_READ',completed=i+1,total=len(dates),seconds=round(time.monotonic()-t,2))
    read_sec=time.monotonic()-t;complete=np.all(np.isfinite(z)&(abs(z)>0),axis=0);require(complete.sum()>=10,'no usable complete-case native samples')
    # Existing calibrated ADI kernel: (date, block, pixel) is an equivalent
    # spatial layout because its gain estimator is spatial-order invariant.
    adi,amp,gain,valid=amplitude_dispersion(z.reshape(len(dates),len(orig),20));np.testing.assert_array_equal(valid.ravel(),complete)
    # Correct EVERY pixel before multilooking, not a centre-pixel approximation.
    scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);near=o.scalar(p0,'near_range_slc');dr=o.scalar(p0,'range_pixel_spacing');diag=[];t=time.monotonic();max_range_error=0.
    for i in range(0,len(flat),a.geometry_batch):
        j=min(i+a.geometry_batch,len(flat));r,xyz,tt=fast.sim_points(flat[i:j].astype(float),h[i:j],pars,orbs,0,scene,'poly8',diagnostics=diag);max_range_error=max(max_range_error,float(np.max(abs(r[0]-(near+dr*flat[i:j,0])))));z[:,i:j]=flatten_slc(z[:,i:j],r[1:]-r[0],wave)
    geometry_sec=time.monotonic()-t;require(max_range_error<.003,'native reference range recovery failed');emit('S67_GEOMETRY',seconds=round(geometry_sec,2),reference_range_max_error_m=max_range_error,fallback=sum(int(q['fallback']) for q in diag))
    z=z.reshape(len(dates),len(orig),20);c,v,looks=direct_edges(z,pairs);ps,pc,k,keep=phase_quality(z,adi,v,pairs);require(np.any(keep),'no ADI PS candidates');psxy=pt[np.arange(len(pt)),k];emit('S67_MEASUREMENT',full_case_pixels=int(complete.sum()),ps_candidate_blocks=int(keep.sum()),ps_candidate_pixels=int(np.sum(v&np.isfinite(adi)&(adi<=.32))),supported_direct_blocks=int(np.sum(looks>=10)),direct_coherence=stat(abs(c)),support_pixels=stat(looks),adi=stat(adi),native_complex_bytes=z.nbytes)
    # Native cache complete before opening the historical phase array.
    np.savez_compressed(out/'native_observations.npz',dates=dates,pairs=pairs,edge_dates=dates[pairs],historical_edge_indices=oi,cohort_date_mask=dm,original_point_index=np.flatnonzero(pm),lon_lat=ll,requested_radar_xy=xy,point_to_block=point_to_block,block_origin_xy=orig,pixel_xy=pt,pixel_height_m=h.reshape(len(orig),20),corrected_slc=z,complete_support=v,looks=looks,adi=adi,mean_calibrated_amplitude=amp,gain=gain,ps_radar_xy=psxy,ps_valid=keep,ps_phase=ps,ps_edge_complex=pc,direct_edge_coherence=c,reference=reference,wavelength_m=wave,phase_convention='master*conj(slave); LOS positive toward sensor = -lambda/(4*pi)*phase',policy='direct 10x2; ADI candidate only; not DS/SHP or unwrapped product')
    # Same S55 outer spatial partition, implemented without any GNSS time series.
    st=np.array([[4298.346497484092,-333.39600000001263],[20614.518916502515,-56232.79200000002]]);blocks=np.floor(region/5000).astype(int);far=np.min(np.linalg.norm(region[:,None]-st[None],axis=-1),axis=1)>5000;outer=(blocks[:,0]+2*blocks[:,1])%4==0;train=np.zeros(len(xy),bool);test=train.copy();train[:n]=~outer&far;test[:n]=outer&far
    require(train.sum()==1903 and test.sum()==628,'historical spatial split mismatch')
    with np.load(edge,allow_pickle=False) as q:raw=q['raw'][:,pm].astype(float)
    with np.load(root/'hengshui_s54c_internal_aps_v1/component_inversion.npz',allow_pickle=False) as q:sg=float(q['sign'])
    require(raw.shape==(len(old),len(xy)) and sg in (-1.,1.),'historical comparison schema');native_sign=-sg
    report={};rows_out=[]
    for name,value,threshold in [('direct_035',c,.35),('direct_070',c,.7),('ps_adi',pc,.99)]:
        vv=value[oi][:,point_to_block];r,rr=circular_qc(vv,raw,train,test,threshold,native_sign);opp,_=circular_qc(vv,raw,train,test,threshold,-native_sign);report[name]=dict(expected_sign=r,opposite_sign_diagnostic=opp);emit('S67_HOLDOUT',method=name,**report[name]);rows_out.extend((name,*pair,*(r[k] for k in ('train','test','train_resultant','test_resultant','test_phase_rms_rad'))) for pair,r in zip(historical_pairs,rr) if r is not None)
    with (out/'edge_comparison.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['method','date1','date2','train_points','holdout_points','train_resultant','holdout_resultant','holdout_phase_rms_rad']);w.writerows(rows_out)
    # Report real per-edge coherence (before any datum alignment), including
    # suspicious acquisitions. No integer selection or deformation estimate.
    dates_interest={'20180807','20190709','20200715'};interest=[]
    for i,pair in enumerate(historical_pairs):
        if dates_interest.intersection(pair):interest.append(dict(pair=pair.tolist(),direct_coherence=stat(abs(c[oi[i],point_to_block[:n]])),ps_blocks=int(np.isfinite(pc[oi[i],point_to_block[:n]]).sum())))
    emit('S67_SUSPECT_EDGES',edges=interest)
    result=dict(status='native_observation_cache_only',native_archive=str(out/'native_observations.npz'),read_seconds=read_sec,geometry_seconds=geometry_sec,total_seconds=time.monotonic()-start,read_calls=len(readers),unique_blocks=len(orig),points=len(xy),comparisons=report,suspect_edges=interest,limitations=['historical location support differs; not a same-pixel parity test','native direct fixed support is not EMI or statistically selected DS','wrapped comparison cannot identify integer shifts','2 km regional sample spacing not sufficient for autonomous spatial unwrapping']);(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S67_DONE',**{k:v for k,v in result.items() if k not in ('comparisons','suspect_edges')})
if __name__=='__main__':main()
