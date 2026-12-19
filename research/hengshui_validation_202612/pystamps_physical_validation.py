#!/usr/bin/env python3
"""Physical zenith delay mapping and fixed-cohort validation for native Hengshui.
No RSLC reads, no estimated scale, no integer changes, no cross-component datum.
External LOS prior is a candidate; missing dates remain missing. Optional independent
LOS CSV must be support-matched at actual PS radar identities, not nearest GNSS.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial import cKDTree
BASE=Path('/home/s/software/pystamps-v2-validation')
REPO=Path('/home/s/software/pystamps-gamma-v2')
SOLUTION='pystamps_rebuild_r2_20261218_112710/solutions.h5'
RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc')
GACOS=Path('/mnt/g/hengshui-gamma/sbas/dolphin/mintpy/GACOS')
SITES=np.array([[115.549,37.997],[115.735,37.494]])

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),rms=float(np.sqrt(np.mean(a*a))),median=float(np.median(a)),p95_abs=float(np.quantile(abs(a),.95))) if a.size else dict(n=0)
def time_axis(d):
    dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in np.asarray(d).astype('U8')]);t=(dt-dt[0]).astype(float)/365.2425;req(len(t)>=10 and np.all(np.diff(t)>0),'insufficient or invalid dates');x=t-t.mean();return t,x/(x@x)
def read_solution(path):
    req(path.is_file() and not (path.parent/'INCOMPLETE').exists(),'missing/incomplete R2 solution')
    with h5py.File(path,'r') as h:
        req(h.attrs['schema']=='pystamps.measurement.r2.v1' and h.attrs['status']=='complete_candidate_adjustment','R2 schema/status');g=h['linked'];q=dict(d=h['axis/dates'][:].astype('U8'),rad=h['catalog/rad'][:],xy=h['catalog/xy'][:],kind=h['catalog/kind'][:],ok=g['candidate'][:].astype(bool),comp=g['component'][:],ref=g['reference_index'][:],total=g['total_los_mm'][:],cond=g['conditional_height_corrected_los_mm'][:],f=float(h.attrs['los_factor_mm_per_rad']))
    n=len(q['rad']);m=q['ok'];r=q['ref'][m];req(q['total'].shape==q['cond'].shape==(n,2,len(q['d'])) and q['xy'].shape==q['rad'].shape==(n,2),'R2 axes');req(np.all((r>=0)&(r<n)) and m[r].all() and np.array_equal(q['comp'][m],q['comp'][r]) and np.allclose(q['total'][r],0,atol=1e-6),'component references');return q

def geometry(q,par,dem):
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pyproj import Transformer
    p={k.strip():v.strip() for line in par.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()};width=int(o.scalar(p,'range_samples'));length=int(o.scalar(p,'azimuth_lines'));req(dem.stat().st_size==width*length*4,'reference DEM byte size');wave=o.C/o.scalar(p,'radar_frequency');req(abs(q['f']+wave*1000/(4*np.pi))<1e-8,'wavelength differs')
    ids=np.flatnonzero(q['ok']);x,y=q['rad'][ids].T;req(np.all((x>=0)&(x<width)&(y>=0)&(y<length)),'radar index out of bounds');h=np.asarray(np.memmap(dem,mode='r',dtype='>f4',shape=(length,width))[y,x],float);req(np.isfinite(h).all() and np.all((h>-500)&(h<3000)),'invalid DEM height');orb=fast.CachedOrbit.load(p);t=o.scalar(p,'start_time')+y*o.scalar(p,'azimuth_line_time');r=o.scalar(p,'near_range_slc')+x*o.scalar(p,'range_pixel_spacing');scene=o.xyz(o.scalar(p,'center_longitude'),o.scalar(p,'center_latitude'),0.);diag=[];xyz=fast.rdr2xyz(orb,t,r,h,scene,'poly8',diagnostics=diag);lo,la,hh=Transformer.from_crs(4978,4979,always_xy=True).transform(*xyz.T);ll=np.column_stack((lo,la));ve=orb.eval(t,'poly8')-xyz;rr=np.linalg.norm(ve,axis=1);ve/=rr[:,None];lo,la=np.deg2rad(lo),np.deg2rad(la);up=np.column_stack((np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)));inc=np.rad2deg(np.arccos(np.clip(np.sum(up*ve,axis=1),-1,1)));utm=np.column_stack(Transformer.from_crs(4326,32650,always_xy=True).transform(*ll.T));err=np.linalg.norm(utm-q['xy'][ids],axis=1);req(np.max(abs(rr-r))<.003 and np.max(err)<.1 and np.all((inc>25)&(inc<50)),'native reference geometry mismatch');rep=dict(points=len(ids),incidence_deg=stat(inc),archive_xy_difference_m=stat(err),range_max_error_m=float(np.max(abs(rr-r))),fallbacks=sum(int(v['fallback']) for v in diag),policy='fixed reference incidence; DS represented by native center; no ground control fitted');emit('PHYSICAL_GEOMETRY',**rep);return ids,ll,inc,rep

def sample_tiff(path,ll):
    import rasterio
    from rasterio.windows import Window
    from pyproj import Transformer
    with rasterio.open(path) as src:
        req(src.count==1 and src.crs is not None,'missing georeferencing: '+str(path));x,y=Transformer.from_crs(4326,src.crs,always_xy=True).transform(*ll.T);c,r=(~src.transform)*(x,y);c=np.asarray(c)-.5;r=np.asarray(r)-.5;i=np.floor(c).astype(int);j=np.floor(r).astype(int);fc=c-i;fr=r-j;inside=(i>=0)&(j>=0)&(i+1<src.width)&(j+1<src.height);out=np.full(len(ll),np.nan);sel=np.flatnonzero(inside)
        if len(sel):
            c0,c1=int(i[sel].min()),int(i[sel].max())+2;r0,r1=int(j[sel].min()),int(j[sel].max())+2;a=src.read(1,window=Window(c0,r0,c1-c0,r1-r0),masked=True).astype('f8').filled(np.nan);a0=i[sel]-c0;b0=j[sel]-r0;v=(1-fc[sel])*(1-fr[sel])*a[b0,a0]+fc[sel]*(1-fr[sel])*a[b0,a0+1]+(1-fc[sel])*fr[sel]*a[b0+1,a0]+fc[sel]*fr[sel]*a[b0+1,a0+1];v[(v<.5)|(v>5.)]=np.nan;out[sel]=v
        return out

def map_ztd(z,inc):
    z=np.asarray(z,float);inc=np.asarray(inc,float);req(z.ndim==2 and z.shape[0]==len(inc) and np.all(np.isfinite(inc)&(inc>0)&(inc<90)),'ZTD dimensions/angles');return -1000*z/np.cos(np.deg2rad(inc))[:,None]

def candidates(q,err,ix):
    # Exact same temporal and spatial gauges for all variants. No extrapolation.
    raw=q['total'][:,:,ix].copy();cond=q['cond'][:,:,ix].copy();raw-=raw[:,:,:1];cond-=cond[:,:,:1];e=err[:,ix].copy();cor=np.full_like(e,np.nan);valid=q['ok'].copy();j=np.flatnonzero(valid);r=q['ref'][j];valid[j]&=np.isfinite(e[j]).all(1)&np.isfinite(e[r]).all(1);j=np.flatnonzero(valid);r=q['ref'][j];cor[j]=e[j]-e[r];cor[j]-=cor[j,:1].copy();req(np.allclose(cor[r],0,atol=1e-9) and np.allclose(cor[j,0],0,atol=1e-9),'prior gauge');return valid,cor,{'total':raw,'conditional_height':cond,'physical':raw-cor[:,None,:],'physical_plus_conditional_height':cond-cor[:,None,:]}

def spatial_pairs(q,valid):
    # Freeze one PS per 100m cell, then choose nearest distinct cell within
    # 200-2000m. No use of deformation residual or weather to select pairs.
    pairs=set()
    for comp in np.unique(q['comp'][valid]):
        ids=np.flatnonzero(valid&(q['kind']==0)&(q['comp']==comp));
        if len(ids)<2:continue
        ids=ids[np.lexsort((q['rad'][ids,1],q['rad'][ids,0]))];_,j=np.unique(np.floor(q['xy'][ids]/100).astype('i8'),axis=0,return_index=True);ids=ids[j];xy=q['xy'][ids];tree=cKDTree(xy)
        for i,ls in enumerate(tree.query_ball_point(xy,2000.)):
            ls=np.asarray(ls,int);d=np.linalg.norm(xy[ls]-xy[i],axis=1);ls=ls[d>=200];
            if len(ls):
                k=ls[np.argmin(np.linalg.norm(xy[ls]-xy[i],axis=1))];pairs.add(tuple(sorted((int(ids[i]),int(ids[k])))))
    return np.array(sorted(pairs),int).reshape(-1,2)

def contrast(q,d,stages,pairs):
    t,w=time_axis(d);x=(t-t.mean())/np.ptp(t);X=[np.ones(len(t)),x,x*x]
    if t[-1]>=2:
        for k in (1,2):X.extend([np.sin(2*np.pi*k*t),np.cos(2*np.pi*k*t)])
    Q=np.linalg.qr(np.column_stack(X))[0];u,v=pairs.T;reports={}
    for name,y in stages.items():
        a=(y[v,0]-y[u,0]);r=a-(a@Q)@Q.T;reports[name]=dict(los_mm=stat(a),rate_mm_yr=stat(a@w),protected_residual_mm=stat(r))
    return dict(pairs=len(pairs),points=len(np.unique(pairs)),distance_m=stat(np.linalg.norm(q['xy'][v]-q['xy'][u],axis=1)),methods=reports,note='cross-cell residual contrast diagnostic; not independent geodetic error or correction selection')

def gnss_support(q,valid):
    from pyproj import Transformer
    xy=np.column_stack(Transformer.from_crs(4326,32650,always_xy=True).transform(*SITES.T));out=[];sets=[]
    for name,p in zip(('HS01','HS02'),xy):
        d=np.linalg.norm(q['xy']-p,axis=1);ids=np.flatnonzero(valid&(q['kind']==0));near=ids[d[ids]<=500];comps=sorted(set(map(int,q['comp'][near])));sets.append(set(comps));out.append(dict(site=name,ps_within_500m=len(near),nearest_ps_m=float(d[ids].min()) if len(ids) else None,components=comps))
    return dict(sites=out,shared_components=sorted(sets[0]&sets[1]),status='requires_support_matched_independent_LOS_and_shared_datum',note='site coordinates approximate; 500m is feasibility radius only, not a validation match')

def put(h,k,v):
    a=np.asarray(v);a=a.astype('S') if a.dtype.kind=='U' else a;h.create_dataset(k,data=a,compression='lzf' if a.ndim and a.size else None)

def run(a,out):
    from pystamps.measurement.acceptance import truth_pairs
    start=time.monotonic();q=read_solution(a.solution or a.base/SOLUTION);ids,ll,inc,geom=geometry(q,a.rslc_dir/'20210111.rslc.par',a.dem or a.base/'20210111_fullres.hgt');d=q['d'];z=np.full((len(ids),len(d)),np.nan);found=[];missing=[]
    for i,day in enumerate(d):
        p=a.gacos_dir/(day+'.ztd.tif')
        if p.is_file():z[:,i]=sample_tiff(p,ll);found.append(i)
        else:missing.append(str(day))
    ix=np.asarray(found,int);req(len(ix)>=10,'insufficient GACOS dates; no temporal interpolation');err=np.full((len(q['rad']),len(d)),np.nan);err[ids]=map_ztd(z,inc);valid,cor,stages=candidates(q,err,ix);emit('PHYSICAL_COVERAGE',observed_dates=len(d),available_dates=len(ix),missing_dates=missing,complete_spatial_points=int(valid.sum()),valid_nodes=int(q['ok'].sum()),start=str(d[ix[0]]),end=str(d[ix[-1]]),prior_mm=stat(cor),policy='fixed unit mapping, subset only, no interpolation or scale tuning')
    req(valid.any(),'no complete GACOS coverage for any reference-consistent node');p=spatial_pairs(q,valid);cv=contrast(q,d[ix],stages,p);emit('PHYSICAL_CONTRAST',**cv);gn=gnss_support(q,valid);emit('PHYSICAL_GNSS_SUPPORT',**gn)
    # Absolute mapped delay on original dates/identities for R3 external_correction.
    np.savez_compressed(out/'physical_prior.npz',dates=d,radar_xy=q['rad'],kind=q['kind'],los_error_mm=err)
    with h5py.File(out/'physical_candidates.h5','x') as h:
        h.attrs.update(schema='pystamps.measurement.physical_candidate.v1',publication_allowed=False,reference='independent physical components',source=str(a.solution or a.base/SOLUTION),mapping='negative zenith delay / cos(reference incidence); DS center approximation')
        for k,v in dict(dates=d[ix],original_date_index=ix,radar_xy=q['rad'],xy_m=q['xy'],kind=q['kind'],component=q['comp'],reference_index=q['ref'],candidate=valid,los_error_mm=cor,contrast_pairs=p,geometry_index=ids,lon_lat=ll,incidence_deg=inc).items():put(h,k,v)
        for name,y in stages.items():put(h,name+'_los_mm',y)
    # Exact same masks and time axes for all comparisons, no fit to truth.
    common=valid.copy()
    for y in stages.values():common&=np.isfinite(y).all((1,2))
    truth={name:truth_pairs(a.truth,d[ix],q['rad'],q['kind'],q['comp'],common,y[:,0]) for name,y in stages.items()} if a.truth else {'status':'not_supplied_support_matched_LOS_csv'};emit('PHYSICAL_VALIDATION',**truth)
    report=dict(geometry=geom,dates=len(ix),missing_dates=missing,valid=int(valid.sum()),contrast=cv,gnss_support=gn,independent_validation=truth,seconds=time.monotonic()-start,production_solver_changed=False,publication_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));emit('PHYSICAL_DONE',output=str(out),seconds=report['seconds'],publication_allowed=False,sar_raster_reads=0)

def selftest():
    import tempfile
    n=4;T=12;d=np.array(['2020%02d01'%i for i in range(1,13)]);inc=np.array([30.,40.,35.,38.]);z=2.3+np.arange(T)[None,:]*.001+np.arange(n)[:,None]*.01;err=map_ztd(z,inc);ref=np.array([0,0,2,2]);comp=np.array([0,0,1,1]);a=err-err[ref];a-=a[:,:1];true=np.arange(T)[None,:]*np.array([0,1,0,2])[:,None];y=np.repeat((true+a)[:,None,:],2,axis=1);q=dict(rad=np.column_stack((np.arange(n),np.zeros(n,int))),xy=np.column_stack((np.arange(n)*300.,np.zeros(n))),kind=np.zeros(n,int),ok=np.ones(n,bool),ref=ref,comp=comp,total=y,cond=y);valid,cor,st=candidates(q,err,np.arange(T));np.testing.assert_allclose(st['physical'][:,0],true,atol=1e-10);assert valid.all();err[0,2]=np.nan;valid,_,_=candidates(q,err,np.arange(T));np.testing.assert_array_equal(valid,[False,False,True,True]);pairs=spatial_pairs(q,np.ones(n,bool));np.testing.assert_array_equal(pairs,[[0,1],[2,3]]);contrast(q,d,st,pairs)
    import rasterio
    from rasterio.transform import from_origin
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'ztd.tif';v=np.arange(16).reshape(4,4)*.01+2.
        with rasterio.open(p,'w',driver='GTiff',width=4,height=4,count=1,dtype='float64',crs='EPSG:4326',transform=from_origin(115,38,.01,.01)) as h:h.write(v,1)
        sample=sample_tiff(p,np.array([[115.01,37.99],[115.005,37.995],[100,30]]));np.testing.assert_allclose(sample[:2],[2.025,2.],atol=1e-10);assert np.isnan(sample[2])
    emit('PHYSICAL_SELFTEST',passed=True,checks=['zenith-to-LOS sign','independent component gauges','known true signal recovery','missing reference rejection','cross-cell pairs','GeoTIFF pixel-center interpolation'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--solution',type=Path);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--gacos-dir',type=Path,default=GACOS);p.add_argument('--dem',type=Path);p.add_argument('--truth',type=Path);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    sys.path.insert(0,str(a.repo.resolve()));dest=a.repo/'pystamps/measurement/physical_validation.py';req((dest.parent/'acceptance.py').is_file(),'R3 package missing');data=Path(__file__).read_bytes()
    if dest.exists():req(dest.read_bytes()==data,'installed source differs')
    else:
        with dest.open('xb') as f:f.write(data)
    out=a.out or a.base/('pystamps_physical_validation_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();emit('PHYSICAL_INSTALL',module=str(dest),sha256=hashlib.sha256(data).hexdigest(),output=str(out));run(a,out);(out/'INCOMPLETE').unlink()
if __name__=='__main__':main()
