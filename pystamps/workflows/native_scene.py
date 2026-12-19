"""Bounded autonomous RSLC-to-point workflow. No external InSAR runtime.
Uses the frozen S45 local seed and S46 mixed arc estimators. S38 and long-wave
alternatives are not selected here. Quality tiers are not independent accuracy.
"""
import argparse
import csv
import json
import resource
import time
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
from pystamps.workflows import native_ps_pilot as ps, native_ps_network as pn, native_mixed_pilot as ds
from pystamps.phase import native_ps_network as n


def emit(tag, **kw):
    print('['+tag+']',json.dumps(kw,allow_nan=False),flush=True)


def read_product(path):
    with h5py.File(path,'r') as q:
        return {k:q[k][:] for k in ('point_id','radar_xy','dates','reference_ids','support_type','quality_tier','quality','quality_candidate','los_mm','velocity_mm_yr','height_m')},q.attrs.get('schema')


def merge_products(pspath, dspath):
    """Keep every accepted primary and candidate once, no datum adjustment."""
    a,sa=read_product(pspath); b,sb=read_product(dspath)
    n.req(sa=='pystamps.native_ps_network.pilot.v1' and sb=='pystamps.native_mixed.pilot.v1','unexpected stage schema')
    for key in ('dates','reference_ids'):np.testing.assert_array_equal(a[key],b[key])
    n.req(len(a['reference_ids'])==1,'one PS reference required')
    _,w=n.time_axis(a['dates']);T=len(w)
    for z in (a,b):
        N=len(z['point_id']);tier=z['quality_tier'];ty=z['support_type'];y=z['los_mm'];active=tier>0
        n.req(len(np.unique(z['point_id']))==N and z['radar_xy'].shape==(N,2) and y.shape==(T,N),'bad point layout')
        n.req(np.all(np.isin(tier,[0,1,2])) and np.all(np.isin(ty,[0,1])),'bad tiers or support')
        np.testing.assert_array_equal(z['quality'],tier==1);np.testing.assert_array_equal(z['quality_candidate'],tier==2)
        n.req(np.isfinite(y[:,active]).all() and np.isfinite(z['height_m'][active]).all(),'nonfinite accepted values')
        np.testing.assert_allclose(y[0,active],0,atol=1e-7)
        np.testing.assert_allclose(w@y[:,active],z['velocity_mm_yr'][active],atol=1e-6,rtol=1e-9)
        r=np.flatnonzero(z['point_id']==a['reference_ids'][0]);n.req(len(r)==1 and tier[r[0]]==1 and ty[r[0]]==0,'missing primary PS reference');np.testing.assert_allclose(y[:,r[0]],0,atol=1e-7)
    n.req(np.all(a['support_type']==0),'PS stage contains non-PS')
    p=np.flatnonzero(a['quality_tier']==1); c=np.flatnonzero(a['quality_tier']==2);bp=np.flatnonzero(b['support_type']==0);d=np.flatnonzero(b['support_type']==1)
    n.req(len(p)>0 and np.all(b['quality_tier'][bp]==1) and np.all(b['quality_tier'][d]==2),'mixed stage roles mismatch')
    i,j=n.match(a['point_id'][p],b['point_id'][bp]);n.req(len(i)==len(p)==len(bp),'mixed stage lost PS primary')
    for key in ('radar_xy','height_m','velocity_mm_yr'):
        np.testing.assert_array_equal(a[key][p[i]],b[key][bp[j]]) if key=='radar_xy' else np.testing.assert_allclose(a[key][p[i]],b[key][bp[j]],atol=1e-7,rtol=1e-9)
    np.testing.assert_allclose(a['los_mm'][:,p[i]],b['los_mm'][:,bp[j]],atol=1e-7,rtol=0)
    out={key:np.concatenate((a[key][np.r_[p,c]],b[key][d]),axis=0) for key in ('point_id','radar_xy','support_type','quality_tier','quality','quality_candidate','velocity_mm_yr','height_m')}
    out.update(dates=a['dates'],reference_ids=a['reference_ids'],los_mm=np.concatenate((a['los_mm'][:,np.r_[p,c]],b['los_mm'][:,d]),axis=1))
    n.req(len(np.unique(out['point_id']))==len(out['point_id']),'combined ID collision')
    for typ in (0,1):
        q=out['support_type']==typ;n.req(len(np.unique(n.key(out['radar_xy'][q])))==int(q.sum()),'duplicate coordinate within support')
    return out,dict(ps_primary=len(p),ps_candidate=len(c),ds_candidate=len(d))


def geocode(data,parameter_file):
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pyproj import Transformer
    p=ps.parse(parameter_file);orb=fast.CachedOrbit.load(p);scene=o.xyz(o.scalar(p,'center_longitude'),o.scalar(p,'center_latitude'),0.)
    radar=data['radar_xy'];ts=o.scalar(p,'start_time')+radar[:,1]*o.scalar(p,'azimuth_line_time');rs=o.scalar(p,'near_range_slc')+radar[:,0]*o.scalar(p,'range_pixel_spacing');xyz=fast.rdr2xyz(orb,ts,rs,data['height_m'],scene,'poly8')
    ll=np.column_stack(Transformer.from_crs(4978,4979,always_xy=True).transform(*xyz.T)[:2]);n.req(np.isfinite(ll).all() and np.all(abs(ll[:,0])<=180) and np.all(abs(ll[:,1])<=90),'invalid geolocation');return ll


def write_product(out,data):
    tmp=out/'point_deformation.tmp.h5';dest=out/'point_deformation.h5'
    with h5py.File(tmp,'x') as q:
        q.attrs.update(schema='pystamps.native_scene.v1',status='bounded_autonomous_candidate',datum='one native PS reference; linear trend protected',crs='EPSG:4326',coordinate_order='longitude,latitude',quality_tier_codes='1 PS primary; 2 PS/DS candidate only',ds_estimator='direct 27x3 mixed arcs',s38_applied=False)
        for k,b in data.items():q[k]=b
    tmp.replace(dest)
    with (out/'points.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['point_id','support_type','quality_tier','radar_x','radar_y','lon','lat','height_m','velocity_mm_yr'])
        for i in range(len(data['point_id'])):wr.writerow([int(data['point_id'][i]),int(data['support_type'][i]),int(data['quality_tier'][i]),*data['radar_xy'][i].tolist(),*data['lon_lat'][i].tolist(),float(data['height_m'][i]),float(data['velocity_mm_yr'][i])])
    return dest


def compare(path,data):
    with h5py.File(path,'r') as q:
        np.testing.assert_array_equal(q['dates'][:].astype('U8'),data['dates'].astype('U8'));pt=q['radar_xy'][:];ty=q['support_type'][:];ok=q['quality'][:].astype(bool);old=q['los_mm'][:].T
    r=np.flatnonzero(data['point_id']==data['reference_ids'][0])[0];refpt=data['radar_xy'][r];rr=np.flatnonzero((ty==0)&ok&np.all(pt==refpt,axis=1));out=dict(reference_common=len(rr)==1,reference_xy=refpt.tolist())
    if len(rr)!=1:return out
    _,w=n.time_axis(data['dates'])
    for label,typ,tier in [('ps_primary',0,1),('ps_candidate',0,2),('ds_candidate',1,2)]:
        i=np.flatnonzero((data['support_type']==typ)&(data['quality_tier']==tier));j=np.flatnonzero((ty==typ)&ok);ii,jj=n.match(n.key(data['radar_xy'][i]),n.key(pt[j]));delta=data['los_mm'][:,i[ii]].T-old[j[jj]]+old[rr[0]];out[label]=dict(common=len(ii),rate_mm_yr=n.stats(delta@w),los_mm=n.stats(delta))
    return out


def run(a):
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    start=time.perf_counter();n.req(not a.out.exists(),'use new output directory');n.req(0<a.min_coherence<1 and 100<=a.max_points<=6000 and 1<=a.cap<=2000,'invalid bounded configuration')
    dates=a.dates or sorted(f.stem for f in a.rslc_dir.glob('????????.rslc') if f.stem.isdigit());n.req(3<=len(dates)<=30 and dates==sorted(set(dates)) and a.reference in dates,'require chronological unique 3..30 dates including geometry reference');win=RasterWindow(*a.window);n.req(win.width*win.height<=250000,'bounded spatial block')
    files=[a.rslc_dir/(s+'.rslc') for s in dates];readers=[GammaRasterReader.open(s,parameter_file=str(s)+'.par') for s in files];shape=readers[dates.index(a.reference)].shape;win.validate(shape);n.req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC grid mismatch')
    a.out.mkdir(parents=True);(a.out/'INCOMPLETE').write_text('Remove only after all stages succeed.\n');s=time.perf_counter();stack=ps.read_stack(readers,win,dates,files);stack.setflags(write=False);shared=(ps.tile_identity(dates,files,win),stack);timing={'read':time.perf_counter()-s};emit('S48_READ',epochs=len(dates),shape=list(stack.shape),bytes=stack.nbytes,read_calls=len(readers),seconds=timing['read'])
    common=dict(rslc_dir=a.rslc_dir,dem=a.dem,reference=a.reference,dates=dates,window=a.window,compare=None)
    prep=a.out/'ps_observations';seed=a.out/'ps_network';mixed=a.out/'mixed_network'
    s=time.perf_counter();ps.run(SimpleNamespace(**common,dem_range_looks=9,max_points=a.max_points,adi=a.adi,lag=a.lag,out=prep,inventory_compare=None),shared=shared,observations_only=True);timing['ps_prepare']=time.perf_counter()-s
    s=time.perf_counter();pn.run(SimpleNamespace(observations=prep/'observations.h5',geometry=prep/'geometry.npz',out=seed,compare=None,cap=a.cap,adi_max=a.adi_max,arc_min=a.arc_min));timing['ps_network']=time.perf_counter()-s
    s=time.perf_counter();ds.run(SimpleNamespace(**common,ps_observations=prep/'observations.h5',ps_geometry=prep/'geometry.npz',ps_solution=seed/'point_deformation.h5',out=mixed,ps_local_compare=None,min_coherence=a.min_coherence),shared=shared);timing['ds_network']=time.perf_counter()-s
    del stack,shared
    s=time.perf_counter();data,counts=merge_products(seed/'point_deformation.h5',mixed/'point_deformation.h5');data['lon_lat']=geocode(data,a.rslc_dir/(a.reference+'.rslc.par'));timing['merge_geocode']=time.perf_counter()-s;emit('S48_MERGE',**counts,points=len(data['point_id']),reference_id=int(data['reference_ids'][0]),seconds=timing['merge_geocode'])
    dest=write_product(a.out,data);rep=dict(status='bounded_autonomous_candidate',**counts,reference_id=int(data['reference_ids'][0]),s38_applied=False,timing_seconds=timing,wall_seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,output=str(dest));(a.out/'metrics.json').write_text(json.dumps(rep,indent=2,allow_nan=False));(a.out/'INCOMPLETE').unlink();emit('S48_DONE',**rep)
    if a.compare:emit('S48_COMPARE',**compare(a.compare,data))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rslc-dir',type=Path,required=True);p.add_argument('--dem',type=Path,required=True,help='9x1 radar-grid DEM');p.add_argument('--reference',required=True);p.add_argument('--dates',nargs='+');p.add_argument('--window',type=int,nargs=4,required=True);p.add_argument('--max-points',type=int,default=4000);p.add_argument('--cap',type=int,default=1400);p.add_argument('--adi',type=float,default=.4);p.add_argument('--adi-max',type=float,default=.32);p.add_argument('--arc-min',type=float,default=.55);p.add_argument('--lag',type=int,default=3);p.add_argument('--min-coherence',type=float,default=.35);p.add_argument('--out',type=Path,required=True);p.add_argument('--compare',type=Path);run(p.parse_args())

if __name__=='__main__':main()
