"""Bounded autonomous PS pilot. Input coregistered RSLC + orbit parameters + radar DEM.
No external candidate inventory, phase, baseline, LUT, or InSAR runtime.
Single support local solution; not the full S38 PS/DS backend."""
import argparse,json,time,resource
from pathlib import Path
import numpy as np
import h5py
from scipy.spatial import cKDTree
from pystamps.scatterers.native_ps import amplitude_dispersion,select_candidates,sample_radar_dem,network,observations


def emit(tag,**d):print('['+tag+']',json.dumps(d,allow_nan=False),flush=True)
def req(c,m):
    if not c:raise ValueError(m)
def parse(path):return {k.strip():v.strip() for line in path.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
def stats(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];return dict(n=int(x.size),median=float(np.median(x)),rmse=float(np.sqrt(np.mean(x*x))),p95_abs=float(np.quantile(abs(x),.95)),max_abs=float(np.max(abs(x)))) if x.size else dict(n=0)
def key(xy,width):return xy[:,1].astype('i8')*width+xy[:,0]
def compare(path,dates,pt,los,quality,ref,width):
    """Regression only, after output. Use exact same local reference if present;
    otherwise do not infer deformation datum from the comparison sample."""
    with h5py.File(path,'r') as f:
        np.testing.assert_array_equal(f['dates'][:].astype('U8'),dates.astype('U8'))
        ty=f['support_type'][:];p=f['radar_xy'][:];q=f['quality'][:].astype(bool);j=np.flatnonzero((ty==0)&q);ids=key(p[j],width);r=key(pt,width);_,i,b=np.intersect1d(r,ids,return_indices=True);keep=quality[i];i=i[keep];b=j[b[keep]]
        rr=np.flatnonzero(ids==r[ref]);res=dict(common=len(i),accepted=int(quality.sum()),reference_common=bool(len(rr)==1))
        if len(rr)==1 and len(i):
            yy=f['los_mm'][:];d=los[:,i]-yy[:,b]+yy[:,j[rr[0]],None];t=(np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates])-np.datetime64(dates[0][:4]+'-'+dates[0][4:6]+'-'+dates[0][6:])).astype(float)/365.2425;t-=t.mean();res.update(rate_mm_yr=stats(t@d/(t@t)),los_mm=stats(d))
    return res


def tile_identity(dates, files, win):
    return (tuple(dates),tuple(str(Path(p).resolve()) for p in files),(win.x,win.y,win.width,win.height))


def read_stack(readers,win,dates,files,shared=None):
    if shared is None:
        return np.stack([r.read(win) for r in readers])
    identity,stack=shared
    req(identity==tile_identity(dates,files,win),'shared tile identity mismatch')
    req(stack.shape==(len(dates),win.height,win.width) and stack.dtype.kind=='c','shared tile layout mismatch')
    return stack


def run(a, *, shared=None, observations_only=False):
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.phase import point_inversion as k
    from pyproj import Transformer
    t0=time.perf_counter();req(not a.out.exists(),'use new output folder');dates=a.dates or sorted(f.stem for f in a.rslc_dir.glob('????????.rslc') if f.stem.isdigit());req(3<=len(dates)<=30 and dates==sorted(set(dates)) and a.reference in dates,'require chronological unique 3..30 dates including geometry reference');x,y,w,h=a.window;req(w*h<=250000 and 100<=a.max_points<=6000,'bounded pilot');win=RasterWindow(x,y,w,h)
    files=[a.rslc_dir/(s+'.rslc') for s in dates];pars=[parse(Path(str(s)+'.par')) for s in files];gi=dates.index(a.reference);readers=[GammaRasterReader.open(s,parameter_file=str(s)+'.par') for s in files];shape=readers[gi].shape;win.validate(shape);req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC grid mismatch');p0=pars[gi];freq=o.scalar(p0,'radar_frequency');wave=o.C/freq;req(all(abs(o.scalar(q,'radar_frequency')-freq)<1000 and q.get('azimuth_deskew','').upper().split()==['ON'] for q in pars),'frequency or deskew unsupported')
    t=time.perf_counter();stack=read_stack(readers,win,dates,files,shared);emit('S43_READ',shape=list(stack.shape),bytes=stack.nbytes,shared=shared is not None,seconds=time.perf_counter()-t)
    t=time.perf_counter();adi,amp,gain,valid=amplitude_dispersion(stack);loc,total=select_candidates(adi,amp,threshold=a.adi,cap=a.max_points,margin=12);pt=loc+[x,y];req(len(pt)>=100,'too few candidates');ds=shape[0],shape[1]//a.dem_range_looks;req(shape[1]%a.dem_range_looks==0 and a.dem.stat().st_size==4*int(np.prod(ds)),'DEM grid mismatch');dem=np.memmap(a.dem,mode='r',dtype='>f4',shape=ds);hh,good=sample_radar_dem(dem,pt,a.dem_range_looks);del dem;loc,pt,hh=loc[good],pt[good],hh[good];req(len(pt)>=100,'too few DEM-supported points');score=adi[loc[:,1],loc[:,0]];mean=amp[loc[:,1],loc[:,0]];ids=key(pt,shape[1]);slc=stack[:,loc[:,1],loc[:,0]];del stack;emit('S43_SELECTION',eligible=total,selected_before_dem=int(len(good)),selected=len(pt),dem_rejected=int((~good).sum()),budget_limited=total>a.max_points,adi=stats(score),gains=gain.tolist(),seconds=time.perf_counter()-t)
    t=time.perf_counter();orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);diag=[];r,xyz,_=fast.sim_points(pt,hh,pars,orbs,gi,scene,'poly8',diagnostics=diag);rp,_,_=fast.sim_points(pt,hh+1.,pars,orbs,gi,scene,'poly8',diagnostics=diag);rm,_,_=fast.sim_points(pt,hh-1.,pars,orbs,gi,scene,'poly8',diagnostics=diag);pairs=network(len(dates),a.lag);z,hc=observations(slc,r,rp,rm,pairs,wave,gi)
    # Metric coordinates in a local azimuthal equidistant map. No LUT.
    geo=Transformer.from_crs(4978,4979,always_xy=True);lon,lat,_=geo.transform(*xyz.T);lon0,lat0=float(np.median(lon)),float(np.median(lat));projection=f'+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs';maptr=Transformer.from_crs(4326,projection,always_xy=True);xy=np.column_stack(maptr.transform(lon,lat));req(np.isfinite(xy).all() and len(np.unique(xy,axis=0))==len(xy),'invalid projected geometry')
    date64=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates]);A,D,I,P,tt,xx,v=k.design(pairs,date64);den=np.sum((hc-v[:,None]*(v@hc/(v@v)))**2,axis=0);req(np.min(den)>1e-10,'degenerate height model')
    if observations_only:
        req(a.compare is None and a.inventory_compare is None,'observation-only stage cannot compare solution')
        emit('S43_GEOMETRY',points=len(pt),edges=len(pairs),reference_id=None,height_sensitivity_rad_m=stats(hc),fallback=sum(int(d['fallback']) for d in diag),seconds=time.perf_counter()-t)
    else:
        # Original standalone reference selection.
        d,_=cKDTree(xy).query(xy,k=16);eligible=(d[:,-1]<=100)&(loc[:,0]>w*.2)&(loc[:,0]<w*.8)&(loc[:,1]>h*.2)&(loc[:,1]<h*.8);req(eligible.any(),'no supported interior reference');j=np.flatnonzero(eligible);ref=int(j[np.lexsort((ids[j],-mean[j],score[j]))[0]]);raw=np.angle(z.astype('c16')*z[:,ref,None].conj());raw[:,ref]=0.
        emit('S43_GEOMETRY',points=len(pt),edges=len(pairs),reference_id=int(ids[ref]),reference_xy=pt[ref].tolist(),height_sensitivity_rad_m=stats(hc),fallback=sum(int(d['fallback']) for d in diag),seconds=time.perf_counter()-t)
    a.out.mkdir(parents=True);dt=np.asarray(dates,dtype='S8')
    with h5py.File(a.out/'observations.h5','x') as f:
        f.attrs.update(schema='pystamps.point_observations.v1',phase_orientation='master*conj(slave)',geometry_epoch=a.reference,role='independent PS pilot; candidate selection only');
        for name,value in dict(point_id=ids,radar_xy=pt,support_type=np.zeros(len(pt),'u1'),initial_height_m=hh,dates=dt,ifg_pairs=pairs,raw_complex=z,amplitude_dispersion=score,mean_normalized_amplitude=mean).items():f[name]=value
    np.savez(a.out/'geometry.npz',point_id=ids,xy_m=xy,valid=np.ones(len(pt),bool),height_coefficient_rad_per_m=hc,wavelength_m=wave)
    if observations_only:
        emit('S48_PS_PREPARED',points=len(pt),seconds=time.perf_counter()-t0)
        return
    t=time.perf_counter();_,r=k.solve(raw,xy,hh,hc,A,D,I,P,tt,xx,v,wave,ref,2);quality=k.quality(r);req(quality[ref],'independently selected reference failed quality; do not force acceptance');los=r['los'];vel=r['velocity'];np.testing.assert_allclose(xx@los/(xx@xx),vel,atol=1e-6);np.testing.assert_allclose(los[:,ref],0,atol=1e-6);np.testing.assert_allclose(los[0],0,atol=1e-6);height=hh+r['height'];emit('S43_SOLVE',accepted=int(quality.sum()),candidates=len(pt),seconds=time.perf_counter()-t,closure_rad=stats(r['rms']))
    # Recompute range-Doppler intersection at estimated height. This is native
    # geolocation, not independently surveyed geodetic accuracy.
    t=time.perf_counter();sel=np.flatnonzero(quality);p=pt[sel];ts=o.scalar(p0,'start_time')+p[:,1]*o.scalar(p0,'azimuth_line_time');rs=o.scalar(p0,'near_range_slc')+p[:,0]*o.scalar(p0,'range_pixel_spacing');xyz2=fast.rdr2xyz(orbs[gi],ts,rs,height[sel],scene,'poly8');ll=np.column_stack(geo.transform(*xyz2.T)[:2]);req(np.isfinite(ll).all(),'invalid native geocode');emit('S43_GEOCODE',points=len(sel),seconds=time.perf_counter()-t)
    with h5py.File(a.out/'point_deformation.h5','x') as f:
        f.attrs.update(schema='pystamps.native_ps.pilot.v1',datum='local PS reference',crs='EPSG:4326',status='local_candidate_not_full_S38');
        for name,value in dict(point_id=ids[sel],radar_xy=pt[sel],support_type=np.zeros(len(sel),'u1'),quality=np.ones(len(sel),bool),reference_ids=np.array([ids[ref]]),dates=dt,los_mm=los[:,sel],velocity_mm_yr=vel[sel],height_m=height[sel],lon_lat=ll,amplitude_dispersion=score[sel]).items():f[name]=value
    # Open previous outputs only after candidate selection, inversion and product.
    if a.inventory_compare:
        with h5py.File(a.inventory_compare,'r') as f:
            np.testing.assert_array_equal(f['dates'][:].astype('U8'),dt.astype('U8'));old=key(f['radar_xy'][:][f['support_type'][:]==0],shape[1]);new=~np.isin(ids,old);emit('S43_INVENTORY',new_candidates=int(new.sum()),new_accepted=int((new&quality).sum()),existing_accepted=int((~new&quality).sum()))
    if a.compare:emit('S43_COMPARE',**compare(a.compare,np.array(dates),pt,los,quality,ref,shape[1]))
    report=dict(status='independent_ps_local_candidate',eligible=total,candidates=len(pt),accepted=int(quality.sum()),reference_id=int(ids[ref]),seconds=time.perf_counter()-t0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,output=str(a.out));(a.out/'metrics.json').write_text(json.dumps(report,indent=2));emit('S43_DONE',**report)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rslc-dir',type=Path,required=True);p.add_argument('--dem',type=Path,required=True);p.add_argument('--dem-range-looks',type=int,default=1);p.add_argument('--reference',required=True);p.add_argument('--dates',nargs='+');p.add_argument('--window',type=int,nargs=4,required=True);p.add_argument('--max-points',type=int,default=4000);p.add_argument('--adi',type=float,default=.4);p.add_argument('--lag',type=int,default=3);p.add_argument('--out',type=Path,required=True);p.add_argument('--inventory-compare',type=Path);p.add_argument('--compare',type=Path);a=p.parse_args()
    run(a)

if __name__=='__main__':main()
