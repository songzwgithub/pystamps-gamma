#!/usr/bin/env python3
"""S74: cached regional observation and short-arc graph diagnostic.
No RSLC reads, no GNSS or external deformation, no production promotion.
Separate geometry reachability from actual dual-support candidate arc estimates.
Reuses S70 weighted bounded grid and temporal inversion, not a global ILS.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree,Delaunay,QhullError
from s70_weighted_mixed_arcs import panel_fit, time_axis, weights, wrap
from s72_bridge_gap_audit import Graph
BASE=Path('/home/s/software/pystamps-v2-validation')
TILES='hengshui_s73_regional_tiles_v1'
CONTROL='hengshui_s68_native_control_20261217_224843'
SCOUT='hengshui_s71_bridge_scout_20261218_085918'
PLAN='hengshui_s72_gap_audit_20261218_091920'

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)),p95=float(np.quantile(a,.95)),rms=float(np.sqrt(np.mean(a*a)))) if a.size else dict(n=0)
def read(p,keys):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in keys}
def identity(rad,kind):
    r=np.asarray(rad);req(np.all(r==np.rint(r)) and np.all(r>=0) and np.all(r<2**30),'integer radar coordinates required');r=r.astype('i8');return ((r[:,1]<<32)|(r[:,0]<<1)|kind)
def unique_best(key,rank):
    j=np.lexsort((np.arange(len(key)),-rank,key));k=key[j];return j[np.r_[True,k[1:]!=k[:-1]]] if len(j) else j

def make_nodes(tiles,control,scout):
    from pyproj import Transformer
    plan=read(scout/'corridor_plan.npz',['dates','pairs','endpoint_anchor_radar_xy','endpoint_anchor_utm','endpoint_anchor_site'])
    dates=plan['dates'].astype('U8');p=plan['pairs'].astype(int);T=len(dates);E=len(p);tr=p[:,1]-p[:,0]!=2
    req(T==84 and E==246 and tr.sum()==164,'unexpected dates or edge axis')
    trans=Transformer.from_crs(4326,32650,always_xy=True);parts=[];wave=None
    def contract(z):
        nonlocal wave
        np.testing.assert_array_equal(z['dates'].astype('U8'),dates);np.testing.assert_array_equal(z['pairs'],p)
        w=float(z['wavelength_m']);req(np.isfinite(w) and w>0,'invalid wavelength')
        if wave is None:wave=w
        else:req(abs(w-wave)<1e-8,'wavelength mismatch')
    def add(rad,xy,kind,site,ca,cb,ha,hb,rank,old,cross,strict,geom,source,index,total=None):
        N=len(rad);req(xy.shape==rad.shape==(N,2) and ca.shape==cb.shape==ha.shape==hb.shape==(N,E),'node dimensions')
        valid=np.isfinite(ca).all(1)&np.isfinite(cb).all(1)&(abs(ca)>0).all(1)&(abs(cb)>0).all(1)&np.isfinite(ha).all(1)&np.isfinite(hb).all(1)&np.isfinite(xy).all(1)&np.isfinite(geom)&(geom<=.3)
        req(np.all(valid) if site else True,'invalid endpoint')
        d=dict(rad=rad,xy=xy,kind=np.full(N,kind,'i1'),site=np.full(N,site,'i1'),ca=ca.astype('c8'),cb=cb.astype('c8'),ha=ha.astype('f4'),hb=hb.astype('f4'),rank=np.asarray(rank,float),old=np.broadcast_to(old,(N,)),cross=np.broadcast_to(cross,(N,)),strict=np.broadcast_to(strict,(N,)),geom=np.asarray(geom,float),source=np.full(N,source,int),index=index,total=np.full((N,T),np.nan,'f4') if total is None else total.astype('f4'))
        parts.append({k:v[valid] for k,v in d.items()})
    for i,site in enumerate(('HS01','HS02'),1):
        z=read(control/site/'observations.npz',['dates','pairs','wavelength_m','radar_xy','lon_lat','adi','raw_complex','height_coefficient_rad_per_m']);contract(z)
        r=read(control/site/'iterative.npz',['dates','radar_xy','quality','los','aps']);np.testing.assert_array_equal(r['dates'].astype('U8'),dates);np.testing.assert_array_equal(z['radar_xy'],r['radar_xy']);xy=np.column_stack(trans.transform(*z['lon_lat'].T));q=np.flatnonzero(r['quality']);lookup={tuple(z['radar_xy'][j]):j for j in q};ar=plan['endpoint_anchor_radar_xy'][plan['endpoint_anchor_site']==i];j=np.array([lookup[tuple(k)] for k in ar]);np.testing.assert_allclose(xy[j],plan['endpoint_anchor_utm'][plan['endpoint_anchor_site']==i],atol=1e-5,rtol=0)
        A=np.eye(T)[p[:,1]]-np.eye(T)[p[:,0]];D=A[tr,1:];f=-wave*1000/(4*np.pi);total=(r['los']+f*np.vstack((np.zeros(r['los'].shape[1]),np.linalg.pinv(D)@r['aps']))).T
        c=z['raw_complex'][:,j].T;h=z['height_coefficient_rad_per_m'][:,j].T
        add(z['radar_xy'][j],xy[j],0,i,c,c,h,h,10-z['adi'][j],True,True,True,np.zeros(len(j)),-i,j,total[j])
    keys=['dates','pairs','wavelength_m','ps_radar_xy','ps_utm','ps_adi','ps_edge','ps_height_coefficient','ds_radar_xy','ds_utm','ds_direct_a','ds_direct_b','ds_height_coefficient_a','ds_height_coefficient_b','direct_eligible','cross_support_eligible','strict_eligible','split_holdout_rms','split_holdout_n']
    for i in range(1,43):
        path=tiles/f'tile_{i:03}.npz';z=read(path,keys);contract(z);N=len(z['ps_utm']);c=z['ps_edge'];h=z['ps_height_coefficient'];add(z['ps_radar_xy'],z['ps_utm'],0,0,c,c,h,h,2-z['ps_adi'],True,True,True,np.zeros(N),i,np.arange(N));N=len(z['ds_utm'])
        if N:
            ca,cb=z['ds_direct_a'],z['ds_direct_b'];ga=np.minimum(abs(ca[:,tr]),abs(cb[:,tr]));rank=np.nan_to_num(np.median(ga,axis=1),nan=-1.);g=read(path,['ds_geometry_bound_a','ds_geometry_bound_b']);geom=np.maximum(g['ds_geometry_bound_a'],g['ds_geometry_bound_b']);add(z['ds_radar_xy'],z['ds_utm'],1,0,ca,cb,z['ds_height_coefficient_a'],z['ds_height_coefficient_b'],rank,z['direct_eligible'],z['cross_support_eligible'],z['strict_eligible'],geom,i,np.arange(N))
        if i%7==0:emit('S74_LOAD',tiles=i,total=42)
    q={k:np.concatenate([a[k] for a in parts]) for k in parts[0]};n=len(q['rad']);j=unique_best(identity(q['rad'],q['kind']),q['rank']);q={k:v[j] for k,v in q.items()};emit('S74_NODES',before_dedup=n,unique=len(j),ps=int((q['kind']==0).sum()),ds=int((q['kind']==1).sum()),endpoint=int((q['site']>0).sum()),policy='exact radar/type identity; prefer endpoint, otherwise training-only rank');return q,dates,p,tr,wave

def geo_report(q,plan):
    # Unthinned exact radius graph, with existing scout geometry separately.
    x=q['xy'];s=q['site'];old=read(plan/'gap_diagnostics.npz',['graph_utm','graph_site','original_eligible']);k=old['graph_site']==0;req(len(old['original_eligible'])==int(k.sum()),'S72 scout layout');sx=old['graph_utm'][k][old['original_eligible']];allrep={}
    for name,m in [('ps',q['kind']==0),('original',q['old']),('cross',q['cross']),('strict',q['strict']),('all_finite_support',np.ones(len(x),bool))]:
        y=x[m];ss=s[m];g=Graph(y,ss,200.);route,nr=g.route(np.ones(len(y),bool),200.);rep=dict(nodes=len(y),reachable=nr,connected=bool(len(route)),route_nodes=len(route));allrep[name]=rep;emit('S74_FULL_GRAPH',mode=name,radius_m=200,**rep)
        if name in ('original','all_finite_support'):
            xx=np.vstack((y,sx));site=np.r_[ss,np.zeros(len(sx),int)];gg=Graph(xx,site,200.);r,nr=gg.route(np.ones(len(xx),bool),200.);emit('S74_FULL_GRAPH',mode=name+'_plus_old_scout_geometry_only',radius_m=200,nodes=len(xx),reachable=nr,connected=bool(len(r)),route_nodes=len(r))
    return allrep

def representative(q):
    # Keep one PS AND one DS per 50-m metric cell, plus all local anchor reps.
    sel=q['site']==0;k=np.flatnonzero(sel);cell=np.floor(q['xy'][k]/50).astype('i8');key=np.column_stack((cell,q['kind'][k]));_,inv=np.unique(key,axis=0,return_inverse=True);j=k[unique_best(inv,q['rank'][k])];return np.r_[np.flatnonzero(~sel),j]

def arcs_for(x,site,radius=200.):
    # Delaunay contains Euclidean MST: radius connectivity is retained on
    # distinct positions. Add up to 12 nearest candidates for redundancy.
    req(len(x)>=3,'too few graph nodes');tree=cKDTree(x);d,j=tree.query(x,k=min(13,len(x)));u=np.repeat(np.arange(len(x)),j.shape[1]);v=j.ravel();ok=(u!=v)&(d.ravel()<=radius);a=np.sort(np.column_stack((u[ok],v[ok])),axis=1)
    try:
        tri=Delaunay(x).simplices;b=np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[0,2]])),axis=1);a=np.vstack((a,b))
    except QhullError:pass
    a=np.unique(a,axis=0);u,v=a.T;dd=np.linalg.norm(x[u]-x[v],axis=1);keep=(dd<=radius)&(dd>.001)&~((site[u]>0)&(site[u]==site[v]));return a[keep]

def graph_from_edges(n,site,edges,mask):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    u,v=edges[mask].T;a=np.flatnonzero(site==1);b=np.flatnonzero(site==2);u=np.r_[u,a,b];v=np.r_[v,np.full(len(a),n),np.full(len(b),n+1)];g=coo_matrix((np.ones(2*len(u)),(np.r_[u,v],np.r_[v,u])),shape=(n+2,n+2)).tocsr();_,l=connected_components(g,directed=False);return dict(connected=bool(l[n]==l[n+1]),reachable=int(np.count_nonzero(l[:n]==l[n])),components=int(len(np.unique(l[:n]))))

def fit_one(a,b,ha,hb,ga,gb,D,t,f,tr):
    # Var(phase_v-phase_u) approximately sum of proxy marginal variances.
    # Same S70 capped relative weights, no calibrated covariance claim.
    w1=weights(ga,'coherence');w2=weights(gb,'coherence');w=w1*w2/(w1+w2);g=np.sqrt(w/(1+w));rel=(b/abs(b))*np.conj(a/abs(a));h=(ha+hb)/2
    q=panel_fit(rel[None],h,g,0.,D,t,f,tr,'coherence');return q,rel,h

def estimate(q,edges,D,t,tw,f,tr,progress=True):
    M=len(edges);ok=np.zeros(M,bool);ga=np.zeros((M,2,7),bool);geom=np.full(M,np.nan);height=np.full((M,2),np.nan);los=np.full((M,2,len(t)),np.nan,'f4');hold=np.full((M,2),np.nan);strong=np.zeros(M,int);diff=np.full((M,3),np.nan);reason=np.zeros(M,'u1')
    for k,(u,v) in enumerate(edges):
        if progress and k%2000==0:emit('S74_ARC_PROGRESS',completed=k,total=M,accepted=int(ok.sum()))
        h1=q['ha'];h2=q['hb'];a=q['ca'];b=q['cb'];# Height difference model neglects common-height term; bound under |mean height error|<=50 m.
        geom[k]=50*max(np.max(abs(h1[u]-h1[v])),np.max(abs(h2[u]-h2[v])))+q['geom'][u]+q['geom'][v]
        if geom[k]>.3:reason[k]=1;continue
        # A/B share acquisitions and PS data; cross-support tests on strong
        # edges are conditional, not independent proof of correct integers.
        m=(~tr)&(np.minimum.reduce([abs(a[u]),abs(a[v]),abs(b[u]),abs(b[v])])>=.35);strong[k]=int(m.sum())
        if strong[k]<20:reason[k]=2;continue
        qa,ra,ha=fit_one(a[u],a[v],h1[u],h1[v],abs(a[u]),abs(a[v]),D,t,f,tr);ga[k,0]=qa['gates']
        if q['kind'][u]==q['kind'][v]==0:qb,rb,hb=qa,ra,ha
        else:qb,rb,hb=fit_one(b[u],b[v],h2[u],h2[v],abs(b[u]),abs(b[v]),D,t,f,tr)
        ga[k,1]=qb['gates'];height[k]=qa['dh'],qb['dh'];los[k]=qa['los'],qb['los'];delta=qa['los']-qb['los'];diff[k]=np.sqrt(np.mean(delta**2)),abs(delta@tw),np.max(abs(delta))
        pred_a=D@qa['los'][1:]/f+hb*qa['dh'];pred_b=D@qb['los'][1:]/f+ha*qb['dh'];hold[k]=np.sqrt(np.mean(wrap(np.angle(rb[m])-pred_a[m])**2)),np.sqrt(np.mean(wrap(np.angle(ra[m])-pred_b[m])**2))
        ok[k]=qa['ok'] and qb['ok'] and diff[k,0]<=3 and diff[k,1]<=2 and diff[k,2]<np.pi*abs(f) and abs(height[k,0]-height[k,1])<=10 and np.max(hold[k])<=.45
        reason[k]=0 if ok[k] else 3
    return dict(accepted=ok,gates=ga,geometry_bound_rad=geom,relative_height_m=height,relative_total_los_mm=los,cross_holdout_rad=hold,strong_holdout_edges=strong,split_difference=diff,reason=reason)

def selftest():
    rng=np.random.default_rng(74);T=30;t=np.arange(T)*12/365.2425;tw=t-t.mean();tw/=tw@tw;p=np.array([(i,j) for i in range(T) for j in range(i+1,min(i+4,T))]);D=(np.eye(T)[p[:,1]]-np.eye(T)[p[:,0]])[:,1:];tr=p[:,1]-p[:,0]!=2;f=-4.4;h=D@rng.normal(0,.15,T-1);m=h*12+D@t[1:]*20/f;c=np.ones((2,len(p)),'c16')*.85;c[1]*=np.exp(1j*m);q=dict(ca=c,cb=c.copy(),ha=np.tile(h,(2,1)),hb=np.tile(h,(2,1)),kind=np.array([1,1]),geom=np.zeros(2));r=estimate(q,np.array([[0,1]]),D,t,tw,f,tr,False);req(r['accepted'][0],'synthetic short arc rejected');np.testing.assert_allclose(r['relative_total_los_mm'][0,0],20*t,atol=.25);req(abs(r['relative_height_m'][0,0]-12)<.5,'height recovery');bad=c.copy();bad[1,~tr]*=np.exp(2j);q['cb']=bad;r=estimate(q,np.array([[0,1]]),D,t,tw,f,tr,False);req(not r['accepted'][0],'bad opposite support accepted');q['cb']=c.copy();q['hb'][1]+=1;req(estimate(q,np.array([[0,1]]),D,t,tw,f,tr,False)['reason'][0]==1,'geometry bound failure');xy=np.array([[0,0],[100,1],[190,0],[290,1.]]);site=np.array([1,0,0,2]);e=arcs_for(xy,site,110.);req(graph_from_edges(4,site,e,np.ones(len(e),bool))['connected'],'arc graph failed');req(not graph_from_edges(4,site,e,np.zeros(len(e),bool))['connected'],'false connectivity');emit('S74_SELFTEST',passed=True,checks=['weighted height/rate arc recovery','opposite-support rejection','geometry envelope rejection','accepted-edge connectivity'])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=BASE);ap.add_argument('--out',type=Path);ap.add_argument('--max-arcs',type=int,default=100000);ap.add_argument('--selftest',action='store_true');a=ap.parse_args();selftest()
    if a.selftest:return
    out=a.out or a.base/('hengshui_s74_arc_graph_'+time.strftime('%Y%m%d_%H%M%S'));tiles=a.base/TILES;control=a.base/CONTROL;scout=a.base/SCOUT;plan=a.base/PLAN;req(not out.exists() and all(not (d/'INCOMPLETE').exists() for d in (tiles,control,scout,plan)),'incomplete inputs or existing output');req(json.loads((tiles/'summary.json').read_text())['tiles_completed']==42,'S73 must be complete');out.mkdir(parents=True);(out/'INCOMPLETE').touch();start=time.monotonic();q,dates,p,tr,wave=make_nodes(tiles,control,scout);geo=geo_report(q,plan);ix=representative(q);q={k:v[ix] for k,v in q.items()};n=len(ix);e=arcs_for(q['xy'],q['site']);req(len(e)<=a.max_arcs,'arc count exceeds budget; increase --max-arcs explicitly');t,tw=time_axis(dates);D=(np.eye(len(t))[p[:,1]]-np.eye(len(t))[p[:,0]])[:,1:];f=-wave*1000/(4*np.pi);emit('S74_ARC_PLAN',nodes=n,arcs=len(e),geometry=graph_from_edges(n,q['site'],e,np.ones(len(e),bool)),policy='one PS and one DS per 50m cell plus endpoints; Delaunay and 12-neighbor graph; radius 200m')
    r=estimate(q,e,D,t,tw,f,tr);ok=r['accepted'];reports={}
    for name,m in [('PS_PS',(q['kind'][e[:,0]]+q['kind'][e[:,1]])==0),('PS_DS',(q['kind'][e[:,0]]+q['kind'][e[:,1]])==1),('DS_DS',(q['kind'][e[:,0]]+q['kind'][e[:,1]])==2)]:
        rep=dict(arcs=int(m.sum()),accepted=int((m&ok).sum()),geometry_rejected=int((m&(r['reason']==1)).sum()),insufficient_strong_holdout=int((m&(r['reason']==2)).sum()),model_or_consensus_rejected=int((m&(r['reason']==3)).sum()),accepted_cross_holdout_rad=stat(r['cross_holdout_rad'][m&ok]),accepted_split_los_mm=stat(r['split_difference'][m&ok,0]));reports[name]=rep;emit('S74_ARCS',mode=name,**rep)
    # Check same-site PS arcs against S68 full relative LOS (including APS),
    # not independent truth. These arcs are NOT used in the region graph.
    for i in (1,2):
        j=np.flatnonzero(q['site']==i);tree=cKDTree(q['xy'][j]);d,k=tree.query(q['xy'][j],k=2);v=np.unique(np.sort(np.column_stack((j,j[k[:,1]])),axis=1),axis=0);v=v[np.linalg.norm(q['xy'][v[:,0]]-q['xy'][v[:,1]],axis=1)<=200];v=v[np.linspace(0,len(v)-1,min(100,len(v)),dtype=int)] if len(v) else v;rr=estimate(q,v,D,t,tw,f,tr,False);z=rr['accepted'];delta=rr['relative_total_los_mm'][z,0]-(q['total'][v[z,1]]-q['total'][v[z,0]]);emit('S74_CONTROL_ARCS',site=i,tested=len(v),accepted=int(z.sum()),relative_total_los_difference_mm=stat(delta),rate_difference_mm_yr=stat(delta@tw))
    results=graph_from_edges(n,q['site'],e,ok);np.savez_compressed(out/'arc_candidates.npz',dates=dates,pairs=p,train_mask=tr,radar_xy=q['rad'],utm=q['xy'],kind=q['kind'],site=q['site'],tile_source=q['source'],source_index=q['index'],edges=e,**r);report=dict(status='candidate_arc_graph_only',seconds=time.monotonic()-start,raster_read_calls=0,full_graph=geo,arc_graph=results,arc_reports=reports,limitations=['geometry and candidate arc agreement only; endpoint virtual links are connectivity aids, not deformation constraints','PS-PS shares same observations; DS support sets correlated','bounded local grid, relative weight proxy and support-mean height approximation; no global integer synchronization','no deformation publication or GNSS validation']);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S74_DONE',output=str(out),**report)
if __name__=='__main__':main()
