#!/usr/bin/env python3
"""S71: native regional PS/direct-look bridge reconnaissance.
Build a bounded corridor sample and graph feasibility report, not a phase
unwrapper. GNSS/historical LOS never read. Geometry-only paths are proposals;
fixed 10x2 looks are not SHP DS. Full-SHP and integer validation follow only
on supported paths. Reuses the validated S67 native measurement functions.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ.setdefault(k,'2')
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from s67_native_observations import direct_edges,phase_quality,flatten_slc,parse
BASE=Path('/home/s/software/pystamps-v2-validation')
S67='hengshui_s67_native_obs_20261217_224148/native_observations.npz'
S68='hengshui_s68_native_control_20261217_224843'
RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc')

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)),p95=float(np.quantile(a,.95)),rms=float(np.sqrt(np.mean(a*a)))) if a.size else dict(n=0)
def affine(radar,metric):
    radar=np.asarray(radar,float);metric=np.asarray(metric,float);origin=radar.mean(0)
    mat=np.linalg.lstsq(np.c_[radar-origin,np.ones(len(radar))],metric,rcond=None)[0]
    req(np.linalg.matrix_rank(mat[:2])==2,'degenerate radar planning affine')
    return origin,mat

def project(p,origin,mat):return (np.asarray(p,float)-origin)@mat[:2]+mat[2]
def polynomial_design(radar,center,scale):
    x,y=((np.asarray(radar,float)-center)/scale).T
    return np.column_stack((np.ones(len(x)),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3))
def polynomial_map(radar,metric):
    center=np.mean(radar,axis=0);scale=np.std(radar,axis=0);req(np.all(scale>0),'degenerate planning axes');X=polynomial_design(radar,center,scale)
    hold=np.arange(len(X))%5==0;req(np.linalg.matrix_rank(X[~hold])==10,'degenerate cubic planning model')
    testcoef=np.linalg.lstsq(X[~hold],metric[~hold],rcond=None)[0];cv=np.linalg.norm(X[hold]@testcoef-metric[hold],axis=1);coef=np.linalg.lstsq(X,metric,rcond=None)[0]
    return center,scale,coef,cv

def corridor(a,b,shape,origin,mat,spacing,half_width,cap,mapper=None):
    # Planning mapping used ONLY to select raster samples; graph uses native ECEF->UTM.
    a=np.asarray(a,float);b=np.asarray(b,float);m=mat[:2];scale=np.linalg.norm(m,axis=1)
    step=np.maximum(1,np.rint(spacing/(scale*np.array([10,2]))).astype(int))*np.array([10,2])
    mapping=(lambda p:project(p,origin,mat)) if mapper is None else mapper
    pa,pb=mapping(np.vstack((a,b)));v=pb-pa;L=float(np.linalg.norm(v));req(L>0,'coincident bridge endpoints')
    # Inverse Jacobian bounds a metric buffer conservatively in radar pixels.
    pad=np.ceil((half_width+spacing+(1000 if mapper is not None else 0))*np.linalg.norm(np.linalg.inv(m),axis=0)).astype(int)+np.array([10,2])
    lo=np.maximum(0,np.floor(np.minimum(a,b)-pad).astype(int));hi=np.minimum(np.array([shape[1]-10,shape[0]-2]),np.ceil(np.maximum(a,b)+pad).astype(int))
    lo=(lo+step-1)//step*step
    xx=np.arange(lo[0],hi[0]+1,step[0]);yy=np.arange(lo[1],hi[1]+1,step[1]);req(len(xx)*len(yy)<=4_000_000,'planning grid too large')
    X,Y=np.meshgrid(xx,yy);p=np.column_stack((X.ravel(),Y.ravel()));q=mapping(p+np.array([4.5,.5]));s=(q-pa)@v/(L*L);d=np.linalg.norm(q-(pa+np.clip(s,0,1)[:,None]*v),axis=1);keep=d<=half_width;p=p[keep];req(len(p)>0,'empty corridor');req(len(p)*20<=cap,f'planned raw samples {len(p)*20} exceed cap {cap}; increase --spacing-m or reduce --half-width-m')
    return p,step,L

def direct_quality(c,tr):
    g=abs(c[tr]);finite=np.isfinite(g);med=np.nanmedian(np.where(finite,g,np.nan),axis=0)
    # Predeclared scout eligibility, NOT a calibrated DS quality threshold.
    return (finite.mean(0)>=.99)&(med>=.55)&((finite&(g>=.35)).mean(0)>=.70),med

def reps(x,adi,cell=50.):
    grid=np.floor(x/cell).astype(np.int64);_,inv=np.unique(grid,axis=0,return_inverse=True);j=np.lexsort((np.arange(len(x)),adi,inv));return j[np.r_[True,inv[j][1:]!=inv[j][:-1]]]

def paths(x,site,radius):
    """Two greedily vertex-disjoint geometric routes, not exhaustive max-flow.
    Local quality PS controls are endpoint sets, not assumed zero LOS.
    """
    n=len(x);req(x.shape==(n,2) and len(site)==n and np.isfinite(x).all(),'invalid graph nodes')
    ii=cKDTree(x).query_pairs(radius,output_type='ndarray').reshape(-1,2)
    # Local endpoint sets are represented by virtual nodes, not dense clique edges.
    if len(ii):ii=ii[~((site[ii[:,0]]==site[ii[:,1]])&(site[ii[:,0]]>0))]
    dd=np.maximum(np.linalg.norm(x[ii[:,0]]-x[ii[:,1]],axis=1),.001);start=np.flatnonzero(site==1);end=np.flatnonzero(site==2)
    req(len(start)>0 and len(end)>0,'missing endpoint controls');u=np.r_[ii[:,0],np.full(len(start),n),np.full(len(end),n+1)];v=np.r_[ii[:,1],start,end];w=np.r_[dd,np.full(len(start)+len(end),.001)]
    blocked=np.zeros(n+2,bool);routes=[]
    def solve():
        keep=~blocked[u]&~blocked[v];a=u[keep];b=v[keep];c=w[keep];g=coo_matrix((np.r_[c,c],(np.r_[a,b],np.r_[b,a])),shape=(n+2,n+2)).tocsr();dist,pred=dijkstra(g,indices=n,return_predecessors=True)
        if not np.isfinite(dist[n+1]):return None,dist
        j=n+1;route=[]
        while j!=n:
            j=int(pred[j]);req(j>=0,'broken predecessor');
            if j<n:route.append(j)
        return np.array(route[::-1],int),dist
    first,dist=solve();reachable=np.flatnonzero(np.isfinite(dist[:n]));gap=None
    if first is not None:
        routes.append(first);blocked[first]=True;second,_=solve()
        if second is not None:routes.append(second)
    else:
        other=np.flatnonzero(~np.isfinite(dist[:n]));
        if len(reachable) and len(other):
            d,j=cKDTree(x[other]).query(x[reachable]);k=int(np.argmin(d));gap=dict(distance_m=float(d[k]),from_node=int(reachable[k]),to_node=int(other[j[k]]))
    report=dict(radius_m=radius,nodes=n,arcs=len(ii),reachable_nodes=len(reachable),connected=bool(routes),greedy_disjoint_paths=len(routes),routes=[dict(nodes=len(p),length_m=float(np.linalg.norm(np.diff(x[p],axis=0),axis=1).sum()),max_arc_m=float(np.linalg.norm(np.diff(x[p],axis=0),axis=1).max(initial=0))) for p in routes],nearest_reachable_boundary_gap=gap)
    return report,routes

def graph_report(tag,x,radar,typ,site,out):
    # PS-only vs PS plus direct-look scouts; DS scouts must be rebuilt with SHP.
    allrep={}
    for mode in ('ps','mixed'):
        ix=np.flatnonzero((typ!=1) if mode=='ps' else np.ones(len(x),bool));reports=[]
        for r in (100.,200.,350.,600.):
            rep,rr=paths(x[ix],site[ix],r);reports.append(rep)
            if rr:
                with (out/f'{tag.lower()}_{mode}_{int(r)}m_paths.csv').open('w',newline='') as f:
                    wr=csv.writer(f);wr.writerow(['route','order','range_pixel','azimuth_pixel','utm_e','utm_n','kind','site'])
                    for k,p in enumerate(rr):
                        for j,i in enumerate(ix[p]):wr.writerow([k+1,j,*radar[i],*x[i],int(typ[i]),int(site[i])])
            if rep['nearest_reachable_boundary_gap']:
                gap=rep['nearest_reachable_boundary_gap'];a,b=ix[[gap['from_node'],gap['to_node']]];gap.update(from_radar_xy=radar[a].tolist(),to_radar_xy=radar[b].tolist())
            emit(tag,mode=mode,**rep)
        allrep[mode]=reports
    return allrep

def selftest():
    # Two distinct 100m routes; too short a radius cannot bridge.
    x=np.array([[0,0],[0,200],[100,0],[200,0],[300,0],[100,200],[200,200],[300,200],[400,0],[400,200]],float);site=np.array([1,1,0,0,0,0,0,0,2,2]);r,p=paths(x,site,101.);req(r['connected'] and len(p)==2 and not np.intersect1d(*p).size,'disjoint paths');r,p=paths(x,site,99.);req(not r['connected'] and r['nearest_reachable_boundary_gap']['distance_m']==100,'gap diagnostic')
    origin=np.zeros(2);m=np.array([[4.,0.],[0.,14.],[0.,0.]]);p,step,L=corridor([100,100],[500,1000],(2000,1000),origin,m,100,300,100000);req(len(p)>0 and np.all(p%[10,2]==0) and np.all(p+np.array([9,1])<np.array([1000,2000])),'aligned corridor');c=np.array([[.7,.3],[.6,.8],[.8,.4]],complex);q,_=direct_quality(c,np.ones(3,bool));req(q.tolist()==[True,False],'scout quality gate')
    rng=np.random.default_rng(71);r=rng.uniform(-100,100,(200,2));y=np.column_stack((r[:,0]*4+.001*r[:,1]**2,r[:,1]*14+.001*r[:,0]**2));pc,ps,coef,cv=polynomial_map(r,y);req(cv.max()<1e-8,'cubic planning recovery');np.testing.assert_allclose(polynomial_design(r,pc,ps)@coef,y,atol=1e-8)
    emit('S71_SELFTEST',passed=True,checks=['two disjoint geometric routes','disconnected gap diagnostic','aligned bounded corridor','direct coherence eligibility','cubic planning holdout recovery'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--archive',type=Path);p.add_argument('--control',type=Path);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--dem',type=Path);p.add_argument('--out',type=Path);p.add_argument('--spacing-m',type=float,default=100.);p.add_argument('--half-width-m',type=float,default=600.);p.add_argument('--max-raw-pixels',type=int,default=200000);p.add_argument('--plan-only',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    req(50<=a.spacing_m<=300 and 200<=a.half_width_m<=2000 and 1000<=a.max_raw_pixels<=400000,'invalid survey limits')
    from pyproj import Transformer
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.scatterers.native_ps import amplitude_dispersion
    start=time.monotonic();arc=a.archive or a.base/S67;control=a.control or a.base/S68;out=a.out or a.base/('hengshui_s71_bridge_scout_'+time.strftime('%Y%m%d_%H%M%S'));dempath=a.dem or a.base/'20210111_fullres.hgt';req(not out.exists() and not (control/'INCOMPLETE').exists(),'invalid output or incomplete control');out.mkdir(parents=True);(out/'INCOMPLETE').touch()
    z=load(arc);dates=z['dates'].astype('U8');pairs=z['pairs'].astype(int);wave=float(z['wavelength_m']);ref=str(z['reference'].item());req(len(dates)==84 and ref=='20210111','unexpected date/reference contract');tr=pairs[:,1]-pairs[:,0]!=2;req(tr.sum()==164,'unexpected training edge split');utm=Transformer.from_crs(4326,32650,always_xy=True);geo=Transformer.from_crs(4978,4979,always_xy=True)
    def metric(ll):return np.column_stack(utm.transform(ll[:,0],ll[:,1]))
    anchorx=[];anchorr=[];anchors=[];ends=[]
    for k,name in enumerate(('HS01','HS02'),1):
        q=load(control/name/'observations.npz');r=load(control/name/'iterative.npz');np.testing.assert_array_equal(q['dates'].astype('U8'),dates);np.testing.assert_array_equal(q['pairs'],pairs);np.testing.assert_array_equal(q['radar_xy'],r['radar_xy']);i=int(q['reference_index']);req(r['quality'][i] and i==int(r['reference_index']),'invalid local datum');xy=metric(q['lon_lat']);keep=np.flatnonzero(r['quality']);j=keep[reps(xy[keep],q['adi'][keep])];j=np.unique(np.r_[j,i]);anchorx.append(xy[j]);anchorr.append(q['radar_xy'][j]);anchors.append(np.full(len(j),k,int));ends.append(q['radar_xy'][i]);emit('S71_ENDPOINT',site=name,quality_points=len(keep),representatives=len(j),reference_radar_xy=q['radar_xy'][i].tolist())
    ax=np.vstack(anchorx);ar=np.vstack(anchorr);ss=np.concatenate(anchors);ends=np.array(ends);ll=z['lon_lat'];xy=metric(ll);origin,mat=affine(z['requested_radar_xy'],xy);pc,pscale,pcoef,cv=polynomial_map(z['requested_radar_xy'],xy);mapper=lambda r:polynomial_design(r,pc,pscale)@pcoef;err=np.linalg.norm(mapper(z['requested_radar_xy'])-xy,axis=1);enderr=[]
    for i,r in enumerate(ends):enderr.append(float(np.min(np.linalg.norm(mapper(r[None])-ax[ss==i+1],axis=1))))
    # Local endpoint coordinates are exact UTM; cubic planning errors are
    # checked on withheld positions and exact endpoint coordinates.
    req(np.max(enderr)<a.half_width_m/2,'planning mapping mismatch at endpoint');req(np.quantile(cv,.95)<a.half_width_m/2,'planning mapping too inaccurate for selected corridor')
    pars=[parse(a.rslc_dir/(s+'.rslc.par')) for s in [ref,*dates.tolist()]];p0=pars[0];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));req(abs(wave-o.C/o.scalar(p0,'radar_frequency'))<1e-8,'wavelength mismatch');req(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 and q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'unsupported wavelength/deskew');orig,step,L=corridor(*ends,shape,origin,mat,a.spacing_m,a.half_width_m,a.max_raw_pixels,mapper=mapper)
    emit('S71_PLAN',length_m=L,half_width_m=a.half_width_m,block_count=len(orig),raw_pixels=len(orig)*20,radar_step=step.tolist(),requested_spacing_m=a.spacing_m,planning_fit_error_m=stat(err),planning_holdout_error_m=stat(cv),endpoint_planning_error_m=enderr,complex_cache_uncompressed_mib=len(dates)*len(orig)*20*8/2**20,policy='cubic planning only; exact geometry for new graph')
    # Audit old sparse archive first. It is not used to select any deformation.
    inv=z['point_to_block'];_,u=np.unique(inv,return_index=True);req(len(u)==len(z['block_origin_xy']),'incomplete old block mapping');oldxy=xy[u];oldrad=z['block_origin_xy']+np.array([4.5,.5]);oldps=z['ps_valid'];oldq,_=direct_quality(z['direct_edge_coherence'],tr);oldsel=oldps|oldq;oldtype=np.where(oldps,0,1);oldrep=graph_report('S71_EXISTING_GRAPH',np.vstack((ax,oldxy[oldsel])),np.vstack((ar,oldrad[oldsel])),np.r_[np.full(len(ax),2),oldtype[oldsel]],np.r_[ss,np.zeros(oldsel.sum(),int)],out)
    np.savez_compressed(out/'corridor_plan.npz',dates=dates,pairs=pairs,block_origin_xy=orig,radar_step=step,reference=ref,endpoint_radar_xy=ends,endpoint_anchor_radar_xy=ar,endpoint_anchor_utm=ax,endpoint_anchor_site=ss,planning_origin=origin,planning_matrix=mat,planning_polynomial_center=pc,planning_polynomial_scale=pscale,planning_polynomial_coefficients=pcoef)
    if a.plan_only:
        (out/'summary.json').write_text(json.dumps(dict(status='plan_only',existing=oldrep),indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S71_DONE',status='plan_only',output=str(out));return
    del z
    readers=[GammaRasterReader.open(a.rslc_dir/(s+'.rslc'),parameter_file=a.rslc_dir/(s+'.rslc.par')) for s in dates];req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC grid mismatch');req(dempath.stat().st_size==4*int(np.prod(shape)),'full-resolution radar DEM size mismatch');orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);dy,dx=np.indices((2,10));pt=orig[:,None,:]+np.column_stack((dx.ravel(),dy.ravel()))[None];flat=pt.reshape(-1,2);cols,rows=flat.T;dem=np.memmap(dempath,mode='r',dtype='>f4',shape=shape);he=dem[rows,cols].astype('f8');del dem;req(np.isfinite(he).all() and np.all((he>-500)&(he<3000)),'invalid DEM sample')
    order=np.argsort(rows.astype(np.int64)*shape[1]+cols);rev=np.argsort(order);slc=np.empty((len(dates),len(flat)),'c8');tic=time.monotonic()
    for i,r in enumerate(readers):
        slc[i]=r.sample(rows[order],cols[order])[rev]
        if (i+1)%10==0 or i+1==len(readers):emit('S71_READ',completed=i+1,total=len(readers),seconds=round(time.monotonic()-tic,2))
    read_s=time.monotonic()-tic;adi,amp,gain,valid=amplitude_dispersion(slc.reshape(len(dates),len(orig),20));utmxy=np.empty((len(flat),2));diag=[];range_err=0.;tic=time.monotonic();near=o.scalar(p0,'near_range_slc');dr=o.scalar(p0,'range_pixel_spacing')
    for i in range(0,len(flat),8192):
        j=min(i+8192,len(flat));r,xyz,_=fast.sim_points(flat[i:j].astype(float),he[i:j],pars,orbs,0,scene,'poly8',diagnostics=diag);range_err=max(range_err,float(np.max(abs(r[0]-(near+dr*flat[i:j,0])))));slc[:,i:j]=flatten_slc(slc[:,i:j],r[1:]-r[0],wave);lon,lat,_=geo.transform(*xyz.T);utmxy[i:j]=metric(np.column_stack((lon,lat)))
    req(range_err<.003 and np.isfinite(utmxy).all(),'native geometry failure');geom_s=time.monotonic()-tic;slc=slc.reshape(len(dates),len(orig),20);c,v,looks=direct_edges(slc,pairs);ps,pc,k,keep=phase_quality(slc,adi,v,pairs);dq,med=direct_quality(c,tr);sel=keep|dq;typ=np.where(keep,0,1);px=utmxy.reshape(len(orig),20,2);blockxy=px.mean(1);psxy=px[np.arange(len(orig)),k];node=np.where(keep[:,None],psxy,blockxy);rad=np.where(keep[:,None],pt[np.arange(len(orig)),k],orig+np.array([4.5,.5]));emit('S71_MEASUREMENT',ps_candidate_blocks=int(keep.sum()),direct_eligible_blocks=int(dq.sum()),mixed_scout_blocks=int(sel.sum()),complete_pixels=int(v.sum()),looks=stat(looks),median_train_coherence=stat(med),native_range_error_m=range_err,geometry_fallbacks=sum(int(q['fallback']) for q in diag),geometry_seconds=geom_s,read_seconds=read_s)
    # Save native observations before route diagnostics. Raw selected phase
    # and support identities allow subsequent exact geometry/arc estimation.
    np.savez_compressed(out/'bridge_observations.npz',dates=dates,pairs=pairs,train_mask=tr,reference=ref,wavelength_m=wave,block_origin_xy=orig,pixel_xy=pt,pixel_height_m=he.reshape(len(orig),20),pixel_utm=px,corrected_slc=slc,complete_support=v,adi=adi,looks=looks,gain=gain,ps_valid=keep,ps_radar_xy=pt[np.arange(len(orig)),k],ps_phase=ps,ps_edge_complex=pc,direct_edge_coherence=c,direct_eligible=dq,block_utm=blockxy,scout_type=typ,scout_eligible=sel)
    newrep=graph_report('S71_SCOUT_GRAPH',np.vstack((ax,node[sel])),np.vstack((ar,rad[sel])),np.r_[np.full(len(ax),2),typ[sel]],np.r_[ss,np.zeros(sel.sum(),int)],out)
    status='geometric_mixed_bridge_candidate' if newrep['mixed'][1]['connected'] else 'bridge_not_connected_at_200m';summary=dict(status=status,existing=oldrep,scout=newrep,read_seconds=read_s,geometry_seconds=geom_s,raw_pixels=len(flat),read_calls=len(readers),seconds=time.monotonic()-start,limitations=['geometric connectivity only; no integer or phase-quality arc solve','direct 10x2 scouts are not SHP DS','greedy alternative path search is not an exhaustive disjoint-path certificate','no GNSS data or historical LOS used']);(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S71_DONE',status=status,output=str(out),seconds=summary['seconds'],read_calls=len(readers),connected_200m_ps=newrep['ps'][1]['connected'],connected_200m_mixed=newrep['mixed'][1]['connected'],mixed_greedy_paths_200m=newrep['mixed'][1]['greedy_disjoint_paths'])
if __name__=='__main__':main()
