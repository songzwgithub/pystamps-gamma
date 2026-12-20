#!/usr/bin/env python3
"""REG-05A/B: geometry-only backbone audit from complete native catalog."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import h5py
from scipy.spatial import Delaunay, cKDTree, QhullError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def signature(idx,a,b,w):
    x,y,n,h=map(int,w)
    def digest(m):
        z=idx[m].astype('int64'); assert len(z) and np.all((z>=0)&(z<n*h))
        return hashlib.sha256(np.sort(((z//n+y)<<32)+(z%n+x)).astype('<i8').tobytes()).digest()
    return tuple(sorted((digest(a),digest(b))))

def scan(p,plan):
    best={}; count=0; axis=None
    for t in range(plan['tiles']):
        d=p/'frontend'/f'tile_{t:05d}'; assert (d/'done.json').is_file(),d
        with h5py.File(d/'native/observations.h5') as h:
            ax=tuple(h['axis/'+k][:].tobytes() for k in ('dates','pairs','train_mask'))+(float(h.attrs['wavelength_m']),)
            if axis is None: axis=ax
            assert ax==axis,d
            tr=h['axis/train_mask'][:].astype(bool); pa=h['axis/pairs'][:]; cat=h['catalog']; rad=cat['radar_xy'][:]; xy=cat['xy_m'][:]; kind=cat['kind'][:]; src=cat['source_id'][:]; ix=cat['source_index'][:]; occ=h['legacy_arcs/catalog_occurrence_index'][:]; inold=np.zeros(len(rad),bool);inold[occ]=True
            bounds=plan['bounds_m']; inside=np.isfinite(xy).all(1)&(xy[:,0]>=bounds[0])&(xy[:,0]<=bounds[2])&(xy[:,1]>=bounds[1])&(xy[:,1]<=bounds[3]);count+=int(inside.sum())
            for (sid,k),path in zip(cat['source_group_ids'][:],cat['source_group_paths'][:]):
                g=h[path.decode() if isinstance(path,bytes) else path]; j=np.flatnonzero(inside&(src==sid)&(kind==k)); a=ix[j];
                if not len(j):continue
                if k==0:
                    adi=g['quality/adi'][:][a]; valid=g['epoch_valid'][:][a]; score=1-adi; coh=np.ones(len(j)); residual=np.zeros(len(j)); geom=np.zeros(len(j)); looks=np.ones(len(j)); ok=valid.reshape(len(j),-1).all(1)&np.isfinite(adi)
                else:
                    idx=g['look_indices'][:]; ma=g['look_mask_a'][:]; mb=g['look_mask_b'][:]; w=g.parent['window'][:]; cc=[]; rr=[]; gg=[]; ll=[]; vv=[]
                    for s in ('a','b'):
                        b=g[s]; c=b['direct_complex'][:][a]; ep=b['epoch_phasor'][:][a]; v=b['epoch_valid'][:][a].reshape(len(j),-1).all(1); pred=ep[:,pa[:,1]]*ep[:,pa[:,0]].conj(); r=np.angle(c*pred.conj()); hold=~tr; assert hold.any(); cc.append(np.median(abs(c[:,tr]),axis=1));rr.append(np.sqrt(np.mean(r[:,hold]**2,axis=1)));gg.append(b['quality/geometry_bound_rad_50m'][:][a]);ll.append(b['quality/looks_count'][:][a]);vv.append(v)
                    coh=np.minimum(*cc); residual=np.maximum(*rr);geom=np.maximum(*gg);looks=np.minimum(*ll);adi=np.full(len(j),np.nan);score=coh;ok=vv[0]&vv[1]&np.isfinite(coh)&np.isfinite(residual)&np.isfinite(geom)
                for z,i in enumerate(j):
                    if not ok[z]:continue
                    key=tuple(map(int,rad[i]))+(int(k),)
                    if k: key+=signature(idx[a[z]],ma[a[z]],mb[a[z]],w)
                    row=(float(score[z]),float(residual[z]),float(geom[z]),int(looks[z]),float(adi[z]),float(coh[z]),t,int(i),int(k),*map(int,rad[i]),*map(float,xy[i]),bool(inold[i]))
                    old=best.get(key)
                    if old is None or (row[0],-row[1],-row[2])>(old[0],-old[1],-old[2]):best[key]=row
        if (t+1)%100==0:print('[SCAN]',t+1,plan['tiles'],len(best),flush=True)
    return np.array(list(best.values()),dtype=float),count

def edges(x):
    n=len(x)
    if n<2:return np.empty((0,2),int)
    parts=[]
    if n>=3:
        try:
            s=Delaunay(x).simplices;parts.extend([s[:,[0,1]],s[:,[1,2]],s[:,[0,2]]])
        except QhullError:pass
    dist,idx=cKDTree(x).query(x,k=min(n,33)); u=np.broadcast_to(np.arange(n)[:,None],idx.shape); mask=(u!=idx)&(dist<=5000); u=u[mask];v=idx[mask];d=dist[mask];delta=x[v]-x[u];sector=np.floor((np.arctan2(delta[:,1],delta[:,0])+np.pi)/(2*np.pi)*8).astype(int)%8; key=u*8+sector; order=np.lexsort((v,d,key)); q=order[np.r_[True,np.diff(key[order])!=0]] if len(order) else order;parts.append(np.column_stack((u[q],v[q])))
    return np.unique(np.sort(np.concatenate(parts),axis=1),axis=0)

def audit(x,e,stations):
    n=len(x); mat=coo_matrix((np.ones(len(e),np.uint8),(e[:,0],e[:,1])),shape=(n,n)).tocsr(); nc,lab=connected_components(mat,directed=False); sizes=np.bincount(lab); largest=int(sizes.argmax()) if n else -1; deg=np.bincount(e.ravel(),minlength=n); near={}
    for name,s in stations.items():
        if n:
            d,i=cKDTree(x).query(s['utm']);near[name]=dict(distance_m=float(d),component=int(lab[i]),component_size=int(sizes[lab[i]]),largest=bool(lab[i]==largest))
    return dict(nodes=n,edges=len(e),components=nc,largest=int(sizes.max()) if n else 0,largest_fraction=float(sizes.max()/n) if n else 0,isolated=int((deg==0).sum()),degree_lt2=int((deg<2).sum()),cycle_rank=int(len(e)-n+nc),stations=near),lab

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();x=np.array([[0.,0.],[100.,0.],[0.,100.],[2000.,0.]]);e=edges(x);r,_=audit(x,e[np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1)<=200],{});assert r['largest']==3 and r['isolated']==1;assert signature(np.array([1,2]),np.array([True,False]),np.array([False,True]),[0,0,10,10])==signature(np.array([1,2]),np.array([False,True]),np.array([True,False]),[0,0,10,10]);print('[PASS BACKBONE SELFTEST]',flush=True)
    if a.selftest:return
    plan=json.loads((a.project/'plan.json').read_text());a.out.mkdir(parents=True,exist_ok=False);z,count=scan(a.project,plan);assert len(z);names='score residual geom looks adi coherence tile catalog_index kind radar_x radar_y x y legacy_node'.split();np.savez_compressed(a.out/'catalog.npz',**dict(zip(names,z.T)));ps=z[:,8]==0;ds=~ps;reports=[]
    for tier,mask in [('strict',(ps&(z[:,4]<=.20))|(ds&(z[:,5]>=.65)&(z[:,1]<=.45)&(z[:,2]<=.3)&(z[:,3]>=8))),('medium',(ps&(z[:,4]<=.30))|(ds&(z[:,5]>=.45)&(z[:,1]<=.8)&(z[:,2]<=.3)&(z[:,3]>=5))),('all_valid',np.ones(len(z),bool))]:
        # One representative per 100 m cell for topology only; retain full catalog.
        ids=np.flatnonzero(mask); cell=np.floor(z[ids,11:13]/100).astype('int64');order=np.lexsort((ids,z[ids,1],-z[ids,0],z[ids,8],cell[:,1],cell[:,0])); c=cell[order]; take=np.r_[True,np.any(np.diff(c,axis=0)!=0,axis=1)] if len(c) else np.empty(0,bool);ids=ids[order[take]];x=z[ids,11:13];e=edges(x);dist=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1)
        for radius in (200,500,1000,2000,5000):
            ee=e[dist<=radius];r,lab=audit(x,ee,plan['stations']);r.update(tier=tier,radius_m=radius,eligible=int(mask.sum()),ps=int(ps[ids].sum()),ds=int(ds[ids].sum()));reports.append(r);np.savez_compressed(a.out/f'{tier}_{radius}.npz',catalog_ids=ids,edges=ee,component=lab);print('[BACKBONE]',json.dumps(r),flush=True)
    report=dict(occurrences_in_roi=count,unique_valid=len(z),ps=int(ps.sum()),ds=int(ds.sum()),legacy_representatives=int(z[:,13].sum()),status='geometry_only_not_integer_solution',networks=reports);(a.out/'summary.json').write_text(json.dumps(report,indent=2));print('[REG_BACKBONE]',json.dumps({k:v for k,v in report.items() if k!='networks'}),flush=True)
if __name__=='__main__':main()
