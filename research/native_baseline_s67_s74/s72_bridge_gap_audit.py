#!/usr/bin/env python3
"""S72 read-only native corridor audit. No RSLC, GNSS, integer changes or production promotion.
Exact spatial/temporal graph connectivity; alternative per-edge support is a scout,
not a calibrated quality gate. Split fixed looks are diagnostic, not SHP.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ.setdefault(k,'1')
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
BASE=Path('/home/s/software/pystamps-v2-validation')
SRC='hengshui_s71_bridge_scout_20261218_085918'

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)),p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)),rms=float(np.sqrt(np.mean(a*a)))) if a.size else dict(n=0)
def load(p,keys):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in keys}

def temporal_bottleneck(pairs,coh,T):
    """For each point, maximum threshold retaining all T dates connected.
    Descending Kruskal, vectorized across points; -1 if finite graph disconnected.
    """
    E,N=coh.shape;req(pairs.shape==(E,2),'temporal shape mismatch')
    g=np.where(np.isfinite(coh),coh,-1).T;order=np.argsort(-g,axis=1,kind='stable')
    par=np.broadcast_to(np.arange(T,dtype=np.int32),(N,T)).copy();cnt=np.full(N,T,dtype=np.int32);out=np.full(N,-1.);i=np.arange(N)
    def root(a):
        while True:
            b=par[i,a]
            if np.array_equal(a,b):return a
            par[i,a]=par[i,b];a=par[i,a]
    for k in range(E):
        e=order[:,k];w=g[i,e];u=root(pairs[e,0].copy());v=root(pairs[e,1].copy());ok=(u!=v)&(w>=0)
        par[i[ok],u[ok]]=v[ok];cnt[ok]-=1;new=ok&(cnt==1);out[new]=w[new]
        if np.all(cnt==1):break
    return out

def split_holdout(z,pairs,valid,hold):
    """Checkerboard 10+10 raw pixels, not independent samples. Unweighted RMS
    across ALL finite holdout edges, including weak ones, without fitting.
    """
    T,N,L=z.shape;req(L==20 and valid.shape==(N,L),'split support layout')
    y,x=np.indices((2,10));a=(x+y).ravel()%2==0
    out=[]
    for m in (a,~a):
        use=valid[:,m];v=np.where(use[None],z[:,:,m],0).astype('c16');power=np.sum(abs(v)**2,axis=-1)
        c=np.full((int(hold.sum()),N),np.nan+1j*np.nan)
        for k,(u,w) in enumerate(pairs[hold]):
            den=np.sqrt(power[u]*power[w]);ok=(use.sum(1)>=8)&(den>0)
            c[k,ok]=np.sum(v[u,ok]*v[w,ok].conj(),axis=-1)/den[ok]
        out.append(c)
    a,b=out;ok=np.isfinite(a)&np.isfinite(b)&(abs(a)>0)&(abs(b)>0);d=np.where(ok,np.angle(a*b.conj()),0.);n=ok.sum(0)
    rms=np.sqrt(np.divide(np.sum(d*d,axis=0),n,out=np.full(N,np.nan),where=n>0));return rms,n

class Graph:
    def __init__(self,x,site,rmax):
        self.x=x;self.site=site;self.n=len(x);self.rmax=rmax
        ij=cKDTree(x).query_pairs(rmax,output_type='ndarray').reshape(-1,2)
        ij=ij[~((site[ij[:,0]]==site[ij[:,1]])&(site[ij[:,0]]>0))]
        self.ij=ij;self.d=np.linalg.norm(x[ij[:,0]]-x[ij[:,1]],axis=1)
    def matrix(self,mask,r,weak=None):
        n=self.n;req(r<=self.rmax,'radius outside graph');ij=self.ij;d=self.d;k=(d<=r)&mask[ij[:,0]]&mask[ij[:,1]];u,v=ij[k].T;w=np.maximum(d[k],.001)
        if weak is not None:w=w+1.e8*(weak[u].astype(float)+weak[v].astype(float))/2
        a=np.flatnonzero((self.site==1)&mask);b=np.flatnonzero((self.site==2)&mask)
        u=np.r_[u,np.full(len(a),n),np.full(len(b),n+1)];v=np.r_[v,a,b];w=np.r_[w,np.full(len(a)+len(b),.001)]
        return coo_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n+2,n+2)).tocsr()
    def connected(self,mask,r):
        _,l=connected_components(self.matrix(mask,r),directed=False);return bool(l[self.n]==l[self.n+1])
    def route(self,mask,r,weak=None):
        n=self.n;d,p=dijkstra(self.matrix(mask,r,weak),indices=n,return_predecessors=True);reachable=int(np.count_nonzero(np.isfinite(d[:n])&mask));route=[]
        if np.isfinite(d[n+1]):
            k=n+1
            while k!=n:
                k=int(p[k]);req(k>=0,'broken route predecessor')
                if k<n:route.append(k)
        return np.array(route[::-1],int),reachable
    def critical_radius(self,mask):
        if not self.connected(mask,self.rmax):return None
        keep=mask[self.ij[:,0]]&mask[self.ij[:,1]];v=np.unique(np.r_[0.,self.d[keep]])
        lo,hi=0,len(v)-1
        while lo<hi:
            k=(lo+hi)//2
            if self.connected(mask,float(v[k])):hi=k
            else:lo=k+1
        return float(v[lo])
    def critical_quality(self,mask,q,r):
        if not self.connected(mask,r):return None
        v=np.unique(q[mask]);lo,hi=0,len(v)-1
        while lo<hi:
            k=(lo+hi+1)//2
            if self.connected(mask&(q>=v[k]),r):lo=k
            else:hi=k-1
        return float(v[lo])

def tile_plan(radar,need,shape=(12700,45394),w=320,h=128):
    """Greedy cover of route positions only; no raster reads. Windows same
    size as S68, aligned to 10x2, clipped to raster extent.
    """
    r=np.asarray(radar,float)[need];remain=np.ones(len(r),bool);out=[]
    while remain.any():
        idx=np.flatnonzero(remain);p=r[idx];x=np.clip(np.floor((p[:,0]-w/2)/10)*10,0,(shape[1]-w)//10*10).astype(int);y=np.clip(np.floor((p[:,1]-h/2)/2)*2,0,(shape[0]-h)//2*2).astype(int)
        # Reserve a 15-pixel range and 8-pixel azimuth SHP halo inside tile.
        inside=(r[None,:,0]>=x[:,None]+15)&(r[None,:,0]<x[:,None]+w-15)&(r[None,:,1]>=y[:,None]+8)&(r[None,:,1]<y[:,None]+h-8)&remain[None,:]
        i=int(np.argmax(inside.sum(1)));k=inside[i];req(k.any(),'route point outside halo-safe tiles');out.append((int(x[i]),int(y[i]),w,h,int(k.sum())));remain[k]=False
    return out

def selftest():
    p=np.array([[0,1],[1,2],[0,2],[2,3]]);c=np.array([[.9,.8],[.4,.7],[.6,.1],[.3,np.nan]])
    np.testing.assert_allclose(temporal_bottleneck(p,c,4),[.3,-1]);np.testing.assert_allclose(temporal_bottleneck(p[:3],c[:3],3),[.6,.7])
    x=np.array([[0,0],[100,0],[200,0],[300,0]],float);s=np.array([1,0,0,2]);g=Graph(x,s,350);m=np.ones(4,bool);q=np.array([1.,.4,.8,1.]);assert g.critical_radius(m)==100 and g.critical_quality(m,q,100)==.4 and g.critical_quality(m,q,200)==.8
    r,_=g.route(m,200,weak=q<.5);assert r.tolist()==[0,2,3]
    z=np.exp(1j*np.arange(4))[:,None,None]*np.ones((4,2,20));e,n=split_holdout(z,p,np.ones((2,20),bool),np.ones(4,bool));np.testing.assert_allclose(e,0,atol=1e-14);assert np.all(n==4)
    tiles=tile_plan(np.array([[1000,1000],[1100,1000],[5000,5000]]),np.ones(3,bool));assert sum(t[-1] for t in tiles)==3 and len(tiles)==2
    emit('S72_SELFTEST',passed=True,checks=['maximum temporal bottleneck and disconnected rejection','critical spatial radius','maximin quality path','weak-node avoidance','split-look known phase','bounded halo-safe tile plan'])

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--base',type=Path,default=BASE);a.add_argument('--source',type=Path);a.add_argument('--out',type=Path);a.add_argument('--selftest',action='store_true');a=a.parse_args();selftest()
    if a.selftest:return
    start=time.monotonic();src=a.source or a.base/SRC;out=a.out or a.base/('hengshui_s72_gap_audit_'+time.strftime('%Y%m%d_%H%M%S'));req(not (src/'INCOMPLETE').exists() and not out.exists(),'incomplete source or existing output');out.mkdir(parents=True);(out/'INCOMPLETE').touch()
    plan=load(src/'corridor_plan.npz',['dates','pairs','block_origin_xy','endpoint_anchor_radar_xy','endpoint_anchor_utm','endpoint_anchor_site','endpoint_radar_xy']);z=load(src/'bridge_observations.npz',['dates','pairs','train_mask','block_origin_xy','pixel_xy','pixel_utm','corrected_slc','complete_support','looks','ps_valid','ps_radar_xy','direct_edge_coherence','direct_eligible','block_utm','scout_eligible'])
    for k in ('dates','pairs','block_origin_xy'):np.testing.assert_array_equal(plan[k],z[k])
    pairs=z['pairs'].astype(int);tr=z['train_mask'].astype(bool);T=len(z['dates']);N=len(z['block_origin_xy']);ps=z['ps_valid'].astype(bool);C=abs(z['direct_edge_coherence']);req(T==84 and C.shape==(246,N) and tr.sum()==164 and np.array_equal(tr,pairs[:,1]-pairs[:,0]!=2),'unexpected edge contract');dates=z['dates'].astype('U8');req(np.array_equal(dates,np.unique(dates)),'bad dates')
    g=C[tr];finite=np.isfinite(g);med=np.nanmedian(np.where(finite,g,np.nan),axis=0);frac=(finite&(g>=.35)).mean(0);direct=(finite.mean(0)>=.99)&(med>=.55)&(frac>=.70);np.testing.assert_array_equal(direct,z['direct_eligible']);old=ps|direct;np.testing.assert_array_equal(old,z['scout_eligible'])
    tb=temporal_bottleneck(pairs[tr],g,T);strong=(finite&(g>=.35)).sum(0);redundancy=strong-(T-1);temporal=(tb>=.35)&(redundancy>=20)&(finite.mean(0)>=.99);alt=ps|temporal
    # Geometry: exact PS location or support centroid, identical to S71 graph.
    match=np.all(z['pixel_xy']==z['ps_radar_xy'][:,None,:],axis=-1);req(np.all(match.sum(1)==1),'PS pixel identity mismatch');ix=np.argmax(match,axis=1);xy=np.where(ps[:,None],z['pixel_utm'][np.arange(N),ix],z['block_utm']);rad=np.where(ps[:,None],z['ps_radar_xy'],z['block_origin_xy']+[4.5,.5]);ax=plan['endpoint_anchor_utm'];ar=plan['endpoint_anchor_radar_xy'];na=len(ax);site=np.r_[plan['endpoint_anchor_site'],np.zeros(N,int)];x=np.vstack((ax,xy));radar=np.vstack((ar,rad));req(np.isfinite(x).all(),'invalid native coordinates')
    eligible=ps|((z['looks']>=10)&(tb>=0));allmask=np.r_[np.ones(na,bool),eligible];oldmask=np.r_[np.ones(na,bool),old];altmask=np.r_[np.ones(na,bool),alt];psmask=np.r_[np.ones(na,bool),ps]
    q=np.minimum(np.nan_to_num(med/.55,nan=0.),frac/.70);q=np.minimum(q,finite.mean(0)/.99);q=np.where(ps,1.,np.clip(q,0,1));q=np.r_[np.ones(na),q]
    split,n=split_holdout(z['corrected_slc'],pairs,z['complete_support'].astype(bool),~tr);del z['corrected_slc'];emit('S72_TEMPORAL',blocks=N,ps=int(ps.sum()),original_direct=int(direct.sum()),temporal_direct=int(temporal.sum()),temporal_only=int((temporal&~old).sum()),temporal_bottleneck=stat(tb[tb>=0]),connected_at_035=int((tb>=.35).sum()),original_mixed=int(old.sum()),alternative_mixed=int(alt.sum()),holdout_split_original_rad=stat(split[old&~ps]),holdout_split_alternative_only_rad=stat(split[alt&~old]),note='alternative support: all 84 dates connected on training edges gamma>=.35 and >=20 redundant edges; no calibrated quality claim')
    G=Graph(x,site,600.);reports={};route=None;chosen=None
    for r in (100.,200.,350.,600.):
        d={'radius_m':r}
        for name,mask in [('original_ps',psmask),('original_mixed',oldmask),('temporal_mixed',altmask),('all_supported',allmask)]:
            p,nr=G.route(mask,r);d[name]={'connected':bool(len(p)),'reachable':nr}
        b=G.critical_quality(allmask,q,r);d['maximin_original_quality_ratio']=b
        if b is not None:
            p,_=G.route(allmask,r,weak=~altmask);d['min_weak_path']={'nodes':int(len(p)),'below_alternative_gate':int((~altmask[p]).sum()),'below_original_gate':int((~oldmask[p]).sum()),'length_m':float(np.linalg.norm(np.diff(x[p],axis=0),axis=1).sum())}
            if route is None and r>=200:route=p;chosen=r
        emit('S72_GRAPH',**d);reports[str(int(r))]=d
    # Exact minimum geometric radius among existing qualified nodes, within 2 km.
    critical={}
    for name,mask in [('original_mixed',oldmask),('temporal_mixed',altmask)]:
        ix=np.flatnonzero(mask);g2=Graph(x[ix],site[ix],2000.);rr=g2.critical_radius(np.ones(len(ix),bool));critical[name]=rr;emit('S72_CRITICAL_RADIUS',mode=name,radius_m=rr,search_limit_m=2000.,note='null means no route within 2 km; diagnostic only')
    nt=0
    if route is not None:
        weak=~altmask[route];origweak=~oldmask[route];need=weak|origweak;nt=int(need.sum());tiles=tile_plan(radar[route],need);path=out/'candidate_route.csv'
        with path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['order','radar_x','radar_y','utm_e','utm_n','site','ps_candidate','original_pass','temporal_pass','temporal_bottleneck','split_holdout_rms_rad','holdout_edges'])
            for k,j in enumerate(route):
                i=j-na;w.writerow([k,*radar[j],*x[j],site[j],int(ps[i]) if i>=0 else 1,int(oldmask[j]),int(altmask[j]),float(tb[i]) if i>=0 else '',float(split[i]) if i>=0 and np.isfinite(split[i]) else '',int(n[i]) if i>=0 else ''])
        with (out/'priority_tiles.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['priority','x','y','width','height','new_weak_route_positions']);w.writerows((i+1,*v) for i,v in enumerate(tiles))
        emit('S72_TILE_PLAN',route_radius_m=chosen,route_nodes=len(route),weak_positions=nt,tiles=len(tiles),total_tile_pixels=sum(v[2]*v[3] for v in tiles),first_eight=[list(v) for v in tiles[:8]],note='plan only; all fixed-look/PS scouts still require arc and integer validation; windows target weak route positions, not complete regional coverage')
    np.savez_compressed(out/'gap_diagnostics.npz',dates=z['dates'],pairs=pairs,block_origin_xy=z['block_origin_xy'],temporal_bottleneck=tb,strong_train_edges=strong,original_eligible=old,temporal_eligible=alt,split_holdout_rms_rad=split,split_holdout_n=n,route_nodes=route if route is not None else np.empty(0,int),route_radius_m=chosen if chosen is not None else np.nan,graph_radar_xy=radar,graph_utm=x,graph_site=site)
    status='route_plan_only' if route is not None else 'no_geometric_route_with_available_samples';(out/'summary.json').write_text(json.dumps(dict(status=status,graphs=reports,critical_radius_m=critical,route_radius_m=chosen,weak_positions=nt,raster_read_calls=0),indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S72_DONE',status=status,seconds=time.monotonic()-start,raster_read_calls=0,output=str(out))
if __name__=='__main__':main()
