#!/usr/bin/env python3
"""Native cross-component integer ties; conservative exact cycle consistency."""
import argparse,json,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import h5py
from scipy.spatial import cKDTree

def emit(tag,**kw): print('['+tag+'] '+json.dumps(kw),flush=True)
def consensus(edges,ks):
    groups=defaultdict(list)
    for i,k in enumerate(ks): groups[k.tobytes()].append(i)
    best=[]
    for ix in groups.values():
        used=set(); keep=[]
        for i in ix:
            u,v=edges[i]
            if u not in used and v not in used: keep.append(i);used.update((u,v))
        if len(keep)>len(best):best=keep
    return best if len(best)>=3 and len(best)>len(edges)/2 else []
def sync(n,ties,T):
    adj=[[] for _ in range(n)]; rejected=0
    for u,v,k,w in sorted(ties,key=lambda z:-z[3]):
        adj[u].append((v,k));adj[v].append((u,-k))
    group=np.full(n,-1,int);p=np.zeros((n,2,T),np.int64);bad=set()
    for root in range(n):
        if group[root]>=0:continue
        group[root]=root; stack=[root]
        while stack:
            u=stack.pop()
            for v,k in adj[u]:
                z=p[u]+k
                if group[v]<0:group[v]=root;p[v]=z;stack.append(v)
                elif not np.array_equal(p[v],z):bad.add(root)
    # Reject entire inconsistent connected groups, rather than arbitrary cycle cuts.
    for root in bad:
        j=np.flatnonzero(group==root);group[j]=j;p[j]=0
    return group,p,len(bad)
def selftest():
    k=np.ones((2,4),np.int64);e=np.arange(8).reshape(4,2);assert len(consensus(e,np.stack([k,k,k,-k])))==3
    g,p,b=sync(3,[(0,1,k,3),(1,2,k,3),(0,2,2*k,3)],4);assert np.all(g==0) and np.array_equal(p[2],2*k) and b==0
    g,p,b=sync(3,[(0,1,k,3),(1,2,k,3),(0,2,k,3)],4);assert np.array_equal(g,np.arange(3)) and b==1
    emit('PASS DATUM SELFTEST')
def main():
    ap=argparse.ArgumentParser()
    for k in ('project','backbone','final','out'):ap.add_argument('--'+k,type=Path)
    ap.add_argument('--radius',type=float,default=500);ap.add_argument('--selftest',action='store_true');a=ap.parse_args();selftest()
    if a.selftest:return
    from regional_backbone_integer import load
    from pystamps.measurement import solver
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
    with h5py.File(a.final/'timeseries.h5') as h:
        ids=h['catalog_ids'][:];xy=h['xy_m'][:];lab=h['component'][:];refs=h['reference_catalog_id'][:];total=h['total_los_mm'][:].astype('f8');screen=h['screen_mm'][:];dates=h['dates'][:].astype('U8');factor=float(h.attrs['factor_mm']);kind=h['kind'][:]
    labels,inv=np.unique(lab,return_inverse=True);T=len(dates);order=np.argsort(ids);ri=order[np.searchsorted(ids[order],refs)];assert np.array_equal(ids[ri],refs)
    # PS only, nearest cross-component candidates, cap each component pair spatially.
    ps=np.flatnonzero((kind==0)&(c['adi'][ids]<=.3));tree=cKDTree(xy[ps]);pairs=defaultdict(set)
    for lo in range(0,len(ps),2048):
        u=ps[lo:lo+2048];d,j=tree.query(xy[u],k=min(64,len(ps)),distance_upper_bound=a.radius)
        for i,uu in enumerate(u):
            vv=ps[j[i,j[i]<len(ps)]];vv=vv[inv[vv]!=inv[uu]]
            for v in vv[:4]:
                x,y=(uu,v) if inv[uu]<inv[v] else (v,uu);pairs[(inv[x],inv[y])].add((x,y))
    edges=[];keys=[]
    for key,es in sorted(pairs.items()):
        es=sorted(es,key=lambda e:np.linalg.norm(xy[e[0]]-xy[e[1]]));used=set();keep=[]
        for u,v in es:
            if u in used or v in used:continue
            keep.append((u,v));used.update((u,v))
            if len(keep)>=64:break
        if len(keep)>=3:edges.extend(keep);keys.extend([key]*len(keep))
    edges=np.asarray(edges,int).reshape(-1,2);emit('DATUM_INPUT',points=len(ids),components=len(labels),candidate_arcs=len(edges),component_pairs=len(set(keys)))
    candidates=defaultdict(list);reasons=Counter();root_phase={};geom_all=None
    # Load only final points once; geometry is needed to re-estimate conditional heights in merged gauge.
    ax,q=load(a.project,c,ids);assert np.array_equal(ax.dates.astype('U8'),dates) and abs(ax.factor_mm-factor)<1e-10
    he,geom=ax.height_epoch(q['H']);he*=factor;tr=ax.train;adj=np.flatnonzero(np.diff(ax.pairs[tr],axis=1).ravel()==1);assert len(adj)==T-1
    phi=np.angle(ax.edges_from_epoch(q['ep']))[:,:,tr];rootphi=phi[ri];local=np.diff(total,axis=-1)/factor
    # Local integer potentials relative to each reference, in raw phase-difference convention.
    z=(local-(phi[:,:,adj]-rootphi[:,:,adj]))/(2*np.pi);localK=np.rint(z).astype(np.int64);assert np.max(abs(z-localK))<1e-3
    for lo in range(0,len(edges),2000):
        e=edges[lo:lo+2000];nodes,ii=np.unique(e,return_inverse=True);qq={k:v[nodes] for k,v in q.items()};qq['e']=ii.reshape(-1,2);qq['old']=np.zeros(len(e),bool)
        r=solver.estimate_arcs(ax,qq,'linked',progress=False,exact_temporal_propagation=True);reasons.update(map(int,r['reason']))
        for j,i in enumerate(r['ids']):
            u,v=e[i];k=r['K'][j][:,adj]+localK[u]-localK[v];candidates[keys[lo+i]].append((u,v,k))
    ties=[];report=[]
    for (u,v),rows in candidates.items():
        es=np.array([(r[0],r[1]) for r in rows]);ks=np.stack([r[2] for r in rows]);ix=consensus(es,ks)
        if not ix:continue
        k=ks[ix[0]];ties.append((u,v,k,len(ix)));report.append(dict(a=int(labels[u]),b=int(labels[v]),accepted=len(rows),agree=len(ix)))
    g,p,bad=sync(len(labels),ties,T-1);root_by_comp=np.array([ri[np.flatnonzero(inv==j)[0]] for j in range(len(labels))]);root=root_by_comp[g[inv]]
    # Reference-to-reference total phase = raw root phase difference plus synchronized integer difference.
    off=factor*np.concatenate([np.zeros((len(ids),2,1)),np.cumsum(phi[ri][:,:,adj]-phi[root][:,:,adj]+2*np.pi*p[inv],axis=-1)],axis=-1)
    merged=total+off;days=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates]);t=(days-days[0]).astype(float)/365.2425;tc=t-t.mean();hc=he-he.mean(-1,keepdims=True);hp=hc-(hc@tc)[...,None]*tc/(tc@tc);den=np.sum(hp*hp,axis=-1);height=np.divide(np.sum(hp*merged,axis=-1),den,out=np.full_like(den,np.nan),where=den>1e-8);height[root_by_comp[np.unique(g)]]=0
    valid=np.isfinite(height).all(1)&(abs(height)<=50).all(1)&(geom<.01).all(1);Y=merged-he*height[...,None]-screen[:,None,:];rate=Y.mean(1)@tc/(tc@tc)
    # Existing screens are local; unknown reference APS remains in group-relative time series.
    with h5py.File(a.out/'timeseries.h5','w') as h:
        h.attrs.update(status='group_relative_conditional',factor_mm=factor,datum='native integer ties; zero residual height at group root; local APS screens retained; LOS sign unchanged')
        for k,v in dict(catalog_ids=ids,xy_m=xy,component=lab,datum_group=labels[g[inv]],reference_catalog_id=ids[root],dates=dates.astype('S8'),total_los_mm=merged,corrected_los_mm=Y,height_m=height,rate_mm_yr=rate,valid=valid,kind=kind).items():h.create_dataset(k,data=v,compression='lzf')
    np.savetxt(a.out/'velocity.csv',np.column_stack([ids,xy,lab,labels[g[inv]],rate,valid]),delimiter=',',header='catalog_id,easting,northing,component,datum_group,rate_mm_yr,valid',comments='',fmt=['%d','%.3f','%.3f','%d','%d','%.6f','%d'])
    _,counts=np.unique(g[inv],return_counts=True);result=dict(points=len(ids),valid=int(valid.sum()),original_components=len(labels),datum_groups=len(counts),largest_group=int(counts.max()),accepted_ties=len(ties),inconsistent_groups=bad,reasons=dict(reasons),seconds=time.monotonic()-start,datum='group_relative_conditional');(a.out/'summary.json').write_text(json.dumps(dict(result=result,ties=report),indent=2));emit('REG_DATUM',**result)
if __name__=='__main__':main()
