#!/usr/bin/env python3
"""REG-05C3B pilot: cross-component intermediate nodes, frozen integer solver."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from regional_backbone_integer import load
from regional_full_integer import estimate,save,emit,digest
from regional_robust_sync import core,report

def propose(x,ids,pool,lab,cell,radius,limit):
    # Select intermediates touching two supported components; retain two witnesses per component.
    size=np.bincount(lab); supported=np.flatnonzero(size[lab]>1)
    if not len(supported) or not len(pool): return np.empty(0,int),np.empty((0,2),int)
    tree=cKDTree(x[ids[supported]]); ds,nn=tree.query(x[pool],k=min(32,len(supported)),distance_upper_bound=radius)
    ds=ds.reshape(len(pool),-1);nn=nn.reshape(len(pool),-1); candidates=[]
    for i in range(len(pool)):
        groups={}
        for d,j in zip(ds[i],nn[i]):
            if not np.isfinite(d):break
            u=int(supported[j]); g=groups.setdefault(int(lab[u]),[])
            if len(g)<2:g.append((float(d),u))
        if len(groups)<2:continue
        g=sorted(groups.values(),key=lambda a:a[0][0])[:4]; links=[u for a in g for d,u in a]; cost=g[0][0][0]+g[1][0][0];candidates.append((cost,int(pool[i]),links))
    used=set();new=[];edges=[]
    for cost,j,links in sorted(candidates):
        key=tuple(np.floor(x[j]/cell).astype(int))
        if key in used:continue
        used.add(key);v=len(ids)+len(new);new.append(j);edges.extend((u,v) for u in links)
        if len(new)>=limit:break
    return np.asarray(new,int),np.asarray(edges,int).reshape(-1,2)

def test():
    x=np.array([[0,0],[0,10],[100,0],[100,10],[50,0],[500,0]],float);n,e=propose(x,np.arange(4),np.array([4,5]),np.array([0,0,1,1]),25,80,10);assert n.tolist()==[4] and len(e)==4;emit('PASS ADAPTIVE SELFTEST',{})

def main():
    p=argparse.ArgumentParser();
    for s in ('project','backbone','full','robust','out'):p.add_argument('--'+s,type=Path)
    p.add_argument('--limit',type=int,default=20000);p.add_argument('--selftest',action='store_true');a=p.parse_args();test()
    if a.selftest:return
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
    x=np.column_stack((c['x'],c['y']));ps=c['kind']==0;medium=(ps&(c['adi']<=.30))|(~ps&(c['coherence']>=.45)&(c['residual']<=.8)&(c['geom']<=.3)&(c['looks']>=5))
    with np.load(a.robust/'linked_quality.npz') as z:ids=z['catalog_ids'];lab=z['component'];old_e=z['edges']
    pool=np.setdiff1d(np.flatnonzero(medium),ids);assert medium[ids].all();new,e=propose(x,ids,pool,lab,50,200,a.limit);allids=np.r_[ids,new];emit('DENSIFY_PLAN',dict(old=len(ids),pool=len(pool),new=len(new),arcs=len(e),radius=200,cell=50))
    if not len(e):return
    nodes,inv=np.unique(e,return_inverse=True);ax,q=load(a.project,c,allids[nodes]);stations=json.loads((a.project/'plan.json').read_text())['stations'];results=[]
    for rep in ('linked','direct'):
        with np.load(a.full/f'{rep}_network.npz') as z:
            assert np.array_equal(z['catalog_ids'],ids) and np.array_equal(z['edges'],old_e) and np.array_equal(z['dates'],ax.dates) and np.array_equal(z['pairs'],ax.pairs) and np.array_equal(z['train_mask'],ax.train);ix=z['candidate_index'];oe=old_e[ix];ok=z['K'];oq=z['quality'];legacy=z['keep'][ix]
        with np.load(a.robust/f'{rep}_quality.npz') as z:assert np.array_equal(z['catalog_ids'],ids) and np.array_equal(z['candidate_index'],ix);prior=z['keep_candidate']
        ne=[];nk=[];nq=[];reasons=[]
        for lo in range(0,len(e),10000):
            hi=min(lo+10000,len(e));qq=dict(q,e=inv.reshape(-1,2)[lo:hi],old=np.zeros(hi-lo,bool));r=estimate(ax,qq,rep);ne.append(e[lo:hi][r['ids']]);nk.append(r['K']);nq.append(r['quality']);reasons.append(r['reason']);save(a.out/f'{rep}_{lo:07d}.npz',**r,edges=e[lo:hi]);emit('DENSIFY_BATCH',dict(rep=rep,completed=hi,total=len(e),accepted=len(r['ids'])))
        ee=np.concatenate([oe,*ne]);k=np.concatenate([ok,*nk]);quality=np.concatenate([oq,*nq]);n=len(allids);old=np.r_[prior,np.zeros(len(ee)-len(oe),bool)];rng=np.random.default_rng(20261219);audit=np.r_[rng.random(len(old_e))[ix]<.2,rng.random(len(ee)-len(oe))<.2];
        for mode,tr in [('holdout',~audit),('full',np.ones(len(ee),bool))]:
            keep,_=core(n,ee,k,quality,tr,quality);r,labels,pot=report(n,ee,k,quality,keep,audit if mode=='holdout' else np.zeros(len(ee),bool),x[allids],stations,old);counts=np.bincount(labels[:len(ids)],minlength=n);r.update(rep=rep,mode=mode,original_largest=int(counts.max()),original_fraction=float(counts.max()/len(ids)),new_nodes=len(new),new_candidates=len(ee)-len(oe),new_kept=int(keep[len(oe):].sum()));results.append(r);emit('DENSIFY_NETWORK',r)
            if mode=='full':save(a.out/f'{rep}_network.npz',catalog_ids=allids,edges=ee,K=k,quality=quality,keep=keep,component=labels,potential=pot,dates=ax.dates,pairs=ax.pairs,train_mask=ax.train)
    result=dict(status='single_stage_boundary_pilot_not_physical_solution',seconds=time.monotonic()-start,results=results);(a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_ADAPTIVE_DENSIFY',result)
if __name__=='__main__':main()
