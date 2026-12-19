"""Autonomous mixed PS/DS cross-arc pilot: fixed native S45 PS network,
independently generated 27x3 direct DS observations from coregistered RSLC.
No external candidates, baseline or LUT. Not a simultaneous joint adjustment.
"""
import argparse,json,time,resource
from pathlib import Path
import h5py
import numpy as np
from pystamps.phase import native_ps_network as n
from pystamps.phase.native_mixed_arcs import densify_ds,edge_axis


def emit(tag,**kw):print('['+tag+']',json.dumps(kw,allow_nan=False),flush=True)


def compare(path,dates,pspt,pslos,refpt,dspt,dslos,ok):
    # Old product opened ONLY after writing candidate. Same PS reference for both types.
    with h5py.File(path,'r') as q:
        np.testing.assert_array_equal(q['dates'][:].astype('U8'),dates.astype('U8'));pt=q['radar_xy'][:];ty=q['support_type'][:];quality=q['quality'][:];iy=np.flatnonzero((ty==0)&quality&np.all(pt==refpt,axis=1));out=dict(reference_common=len(iy)==1)
        if len(iy)!=1:return out
        old=q['los_mm'][:].T;ref=old[iy[0]];_,w=n.time_axis(dates)
        for typ,p,y,mask,name in [(0,pspt,pslos,np.ones(len(pspt),bool),'ps'),(1,dspt,dslos,ok,'ds')]:
            j=np.flatnonzero((ty==typ)&quality);i,jj=n.match(n.key(p),n.key(pt[j]));keep=mask[i];d=y[i[keep]]-(old[j[jj[keep]]]-ref);out[name]=dict(common=int(keep.sum()),rate_mm_yr=n.stats(d@w),los_mm=n.stats(d))
    return out


def compare_ps_triple(local,reference,dates,pspt,pslos,refpt):
    """Strict S43/S45/S34 common primary points and one exact shared reference."""
    def read(path):
        with h5py.File(path,'r') as q:
            np.testing.assert_array_equal(q['dates'][:].astype('U8'),dates.astype('U8'))
            mask=(q['support_type'][:]==0)&q['quality'][:]
            return q['radar_xy'][:][mask],q['los_mm'][:].T[mask]
    p43,y43=read(local);p34,y34=read(reference)
    common=np.intersect1d(n.key(pspt),np.intersect1d(n.key(p43),n.key(p34)))
    if not len(common):return dict(common=0)
    def take(pt,y):
        k=n.key(pt);order=np.argsort(k);ix=order[np.searchsorted(k[order],common)];return pt[ix],y[ix]
    p,b=take(pspt,pslos);_,a=take(p43,y43);_,c=take(p34,y34)
    r=np.flatnonzero(np.all(p==refpt,axis=1));j=int(r[0]) if len(r) else 0
    _,w=n.time_axis(dates);out=dict(common=len(p),reference_xy=p[j].tolist(),same_as_internal_reference=bool(len(r)))
    for name,y in [('s43',a),('s45',b)]:
        d=(y-y[j])-(c-c[j]);out[name]=dict(rate_mm_yr=n.stats(d@w),los_mm=n.stats(d))
    return out


def run(a, *, shared=None):
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast,native_observations as no
    from pystamps.workflows.native_ps_network import load
    from pystamps.workflows.native_ps_pilot import parse,read_stack
    from pyproj import Transformer
    start=time.perf_counter();n.req(not a.out.exists(),'use new output directory');n.req(0<a.min_coherence<1,'invalid coherence threshold');x,y,w,h=a.window;n.req(w*h<=250000,'bounded pilot');win=RasterWindow(x,y,w,h)
    data=load(a.ps_observations,a.ps_geometry);ids=data['point_id'];dates=data['dates'];pairs=data['ifg_pairs'];t,tw=n.time_axis(dates);wave=data['wave'];f=-wave*1000/(4*np.pi);edge_axis(pairs,t)
    with h5py.File(a.ps_observations,'r') as q:ge=q.attrs['geometry_epoch']
    with h5py.File(a.ps_solution,'r') as q:
        n.req(q.attrs.get('schema')=='pystamps.native_ps_network.pilot.v1','unexpected PS solution');np.testing.assert_array_equal(q['point_id'][:],ids);np.testing.assert_array_equal(q['dates'][:],dates);np.testing.assert_array_equal(q['radar_xy'][:],data['radar_xy']);np.testing.assert_array_equal(q['quality'][:],q['quality_tier'][:]==1);mask=q['quality'][:];pslos=q['los_mm'][:].T[mask];psheight=q['height_m'][:][mask];refid=int(q['reference_ids'][0])
    psidx=np.flatnonzero(mask);n.req(len(psidx)>=20 and np.isfinite(pslos).all() and np.isfinite(psheight).all(),'invalid PS controls');ref=np.flatnonzero(ids[psidx]==refid);n.req(len(ref)==1,'PS reference not accepted');np.testing.assert_allclose(pslos[ref],0,atol=1e-6);np.testing.assert_allclose(pslos[:,0],0,atol=1e-6);pspt=data['radar_xy'][psidx];refpt=pspt[ref[0]]
    dates_u=dates.astype('U8').tolist();n.req(ge in dates_u,'missing geometry epoch');gi=dates_u.index(ge);files=[a.rslc_dir/(s+'.rslc') for s in dates_u];pars=[parse(Path(str(s)+'.par')) for s in files];readers=[GammaRasterReader.open(s,parameter_file=str(s)+'.par') for s in files];shape=readers[gi].shape;win.validate(shape);n.req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC grid mismatch');p0=pars[gi];freq=o.scalar(p0,'radar_frequency');n.req(abs(o.C/freq-wave)<1e-10 and all(abs(o.scalar(q,'radar_frequency')-freq)<1000 and q.get('azimuth_deskew','').upper().split()==['ON'] for q in pars),'frequency/deskew mismatch');orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);geo=Transformer.from_crs(4978,4979,always_xy=True)
    s=time.perf_counter();stack=read_stack(readers,win,dates_u,files,shared);emit('S46_READ',shape=list(stack.shape),shared=shared is not None,seconds=time.perf_counter()-s)
    s=time.perf_counter();n.req(shape[0]%3==0 and shape[1]%27==0 and a.dem.stat().st_size==4*shape[0]*(shape[1]//9),'expected 9x1 radar DEM and 27x3 grid');dem=np.memmap(a.dem,mode='r',dtype='>f4',shape=(shape[0],shape[1]//9))
    # Entire full footprints inside the ROI; no historical DS candidate inventory.
    cx=np.arange((x+26)//27,(x+w)//27);cy=np.arange((y+2)//3,(y+h)//3);n.req(len(cx)>=4 and len(cy)>=4,'small DS grid');xx,yy=np.meshgrid(cx,cy);pt=np.column_stack(((xx.ravel()*27+13),(yy.ravel()*3+1)));x0=max(0,int(cx.min())-2);x1=min(shape[1]//27,int(cx.max())+3);y0=max(0,int(cy.min())-2);y1=min(shape[0]//3,int(cy.max())+3);coarse=no.reduce_dem_3x3(dem[3*y0:3*y1,3*x0:3*x1]);del dem;n.req(np.isfinite(coarse).all() and np.all((coarse>-1000)&(coarse<9000)),'invalid DEM halo');yy,xx=np.mgrid[y0:y1,x0:x1];grid=np.column_stack(((xx.ravel()*27+13),(yy.ravel()*3+1)));diag=[];R,xyz,_=fast.sim_points(grid,coarse.ravel(),pars,orbs,gi,scene,'poly8',diagnostics=diag);K=4*np.pi/wave;star=(K*(R-R[gi])).reshape(len(t),*coarse.shape);gidx=(pt[:,1]//3-y0)*coarse.shape[1]+pt[:,0]//27-x0;h0=coarse.ravel()[gidx];u,v=pairs.T;rp,_,_=fast.sim_points(pt,h0+1,pars,orbs,gi,scene,'poly8',diagnostics=diag);rm,_,_=fast.sim_points(pt,h0-1,pars,orbs,gi,scene,'poly8',diagnostics=diag);hc=K*((rp[v]-rp[u])-(rm[v]-rm[u]))/2
    # Recover S43 local projection deterministically from the original native PS inputs.
    pts=data['radar_xy'];hps=data['initial_height_m'];ts=o.scalar(p0,'start_time')+pts[:,1]*o.scalar(p0,'azimuth_line_time');rs=o.scalar(p0,'near_range_slc')+pts[:,0]*o.scalar(p0,'range_pixel_spacing');xyzps=fast.rdr2xyz(orbs[gi],ts,rs,hps,scene,'poly8');lon,lat,_=geo.transform(*xyzps.T);proj=f'+proj=aeqd +lat_0={float(np.median(lat))} +lon_0={float(np.median(lon))} +datum=WGS84 +units=m +no_defs';tr=Transformer.from_crs(4326,proj,always_xy=True);psxy=np.column_stack(tr.transform(lon,lat));err=np.max(np.linalg.norm(psxy-data['xy'],axis=1));n.req(err<.1,'native PS metric projection mismatch');lon,lat,_=geo.transform(*xyz[gidx].T);xy=np.column_stack(tr.transform(lon,lat));emit('S46_GEOMETRY',points=len(pt),ps_projection_max_m=float(err),fallback=sum(int(d['fallback']) for d in diag),seconds=time.perf_counter()-s)
    s=time.perf_counter();fy,fx=no.footprint27(pt);sl=stack[:,fy-y,fx-x];z=np.empty((len(pairs),len(pt)),'c8');local=pt-[27*x0,3*y0]
    for i,(u,v) in enumerate(pairs):z[i]=no.coherent_look(sl[u],sl[v],no.phase_footprint27(star[v]-star[u],local))
    del sl,stack;good=np.all(np.isfinite(z)&(abs(z)>0),axis=0)&np.isfinite(hc).all(0);coh=np.median(abs(z),axis=0);sel=np.flatnonzero(good&(coh>=a.min_coherence));emit('S46_OBSERVATIONS',grid=len(pt),valid=int(good.sum()),selected=len(sel),median_coherence=n.stats(coh[good]),seconds=time.perf_counter()-s);n.req(len(sel)>0,'no DS candidates pass coherence gate');pt,xy,h0,hc,z,coh=pt[sel],xy[sel],h0[sel],hc[:,sel],z[:,sel],coh[sel]
    s=time.perf_counter();d=densify_ds(xy,z.T,hc.T,h0,psxy[psidx],ids[psidx],data['amplitude_dispersion'][psidx],data['raw_complex'][:,psidx].T,data['hc'][:,psidx].T,data['initial_height_m'][psidx],psheight,pslos,t,f,pairs);ok=d['accepted'];both=d['panel_pass'].all(0);rep=dict(ps_primary=len(psidx),ds_candidates=len(pt),ds_accepted=int(ok.sum()),panel_counts=d['panel_counts'].tolist(),supported=d['supported'].sum(1).tolist(),panel_pass=d['panel_pass'].sum(1).tolist(),both_pass=int(both.sum()),panel_los_rms_mm=n.stats(d['panel_los_rms_mm'][both]),panel_rate_diff_mm_yr=n.stats(d['panel_rate_diff_mm_yr'][both]),heldout_prediction_rad=n.stats(d['holdout_prediction_rad'][:,ok]),closure_rad=n.stats(d['closure_rad'][:,ok]),seconds=time.perf_counter()-s);emit('S46_MIXED_ARCS',**rep)
    a.out.mkdir(parents=True);# Separate support identity: DS ID offset by full raster size.
    dsids=shape[0]*shape[1]+pt[:,1].astype('i8')*shape[1]+pt[:,0];n.req(not np.intersect1d(dsids,ids).size,'PS/DS ID collision')
    with h5py.File(a.out/'ds_observations.h5','x') as q:
        q.attrs.update(schema='pystamps.point_observations.v1',phase_orientation='master*conj(slave)',geometry_epoch=ge,role='independent direct 27x3 DS');
        for k,b in dict(point_id=dsids,radar_xy=pt,dates=dates,ifg_pairs=pairs,raw_complex=z,initial_height_m=h0,support_type=np.ones(len(pt),'u1'),median_coherence=coh).items():q[k]=b
    np.savez(a.out/'ds_geometry.npz',point_id=dsids,xy_m=xy,valid=np.ones(len(pt),bool),height_coefficient_rad_per_m=hc,wavelength_m=wave)
    with h5py.File(a.out/'mixed_diagnostics.h5','x') as q:
        q['point_id']=dsids
        for k,b in d.items():q[k]=b
    los=np.concatenate((pslos,d['los_mm'][ok]),axis=0);radar=np.concatenate((pspt,pt[ok]));heights=np.r_[psheight,d['height_m'][ok]];ts=o.scalar(p0,'start_time')+radar[:,1]*o.scalar(p0,'azimuth_line_time');rs=o.scalar(p0,'near_range_slc')+radar[:,0]*o.scalar(p0,'range_pixel_spacing');xyz2=fast.rdr2xyz(orbs[gi],ts,rs,heights,scene,'poly8');ll=np.column_stack(geo.transform(*xyz2.T)[:2]);n.req(np.isfinite(ll).all(),'invalid native geocode');tier=np.r_[np.ones(len(psidx),'u1'),np.full(ok.sum(),2,'u1')]
    with h5py.File(a.out/'point_deformation.h5','x') as q:
        q.attrs.update(schema='pystamps.native_mixed.pilot.v1',status='fixed_PS_mixed_arc_DS_candidate',datum='one internal PS reference; no fitted DS offset',crs='EPSG:4326',quality_tier_codes='1 PS primary; 2 DS candidate only');
        for k,b in dict(point_id=np.r_[ids[psidx],dsids[ok]],radar_xy=radar,dates=dates,reference_ids=np.array([refid]),support_type=(tier-1),quality=tier==1,quality_candidate=tier==2,quality_tier=tier,los_mm=los.T,velocity_mm_yr=los@tw,height_m=heights,lon_lat=ll).items():q[k]=b
    if a.compare:emit('S46_COMPARE',**compare(a.compare,dates,pspt,pslos,refpt,pt,d['los_mm'],ok))
    if a.compare and a.ps_local_compare:emit('S46_PS_FIXED_COMMON',**compare_ps_triple(a.ps_local_compare,a.compare,dates,pspt,pslos,refpt))
    rep.update(status='fixed_PS_mixed_arc_DS_candidate_not_joint_adjustment',wall_seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,output=str(a.out));(a.out/'metrics.json').write_text(json.dumps(rep,indent=2,allow_nan=False));emit('S46_DONE',**rep)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ps-observations',type=Path,required=True);p.add_argument('--ps-geometry',type=Path,required=True);p.add_argument('--ps-solution',type=Path,required=True);p.add_argument('--rslc-dir',type=Path,required=True);p.add_argument('--dem',type=Path,required=True);p.add_argument('--window',type=int,nargs=4,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--compare',type=Path);p.add_argument('--ps-local-compare',type=Path);p.add_argument('--min-coherence',type=float,default=.35);a=p.parse_args()
    run(a)

if __name__=='__main__':main()
