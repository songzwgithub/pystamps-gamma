#!/usr/bin/env python3
"""Incremental multi-source boundary paths; geometry proposes, integer core decides."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from regional_backbone_integer import load
from regional_full_integer import estimate,save,emit
from regional_robust_sync import core,report

def graph(x,radius):
    d,j=cKDTree(x).query(x,k=min(17,len(x)),distance_upper_bound=radius)
    u=np.broadcast_to(np.arange(len(x))[:,None],j.shape);m=np.isfinite(d)&(u!=j)
    e=np.unique(np.sort(np.column_stack((u[m],j[m])),axis=1),axis=0)
    return e

def paths(x,e,lab,supported,blocked,seen,limit):
    n=len(x);key=e[:,0].astype('int64')*n+e[:,1];e=e[~np.isin(key,blocked)];key=e[:,0].astype('int64')*n+e[:,1]
    if not len(e) or not len(supported):return np.empty((0,2),int)
    d=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1);w=1+(d/200)**2
    g=csr_matrix((np.r_[w,w],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n))
    dist,pred,src=dijkstra(g,indices=supported,min_only=True,return_predecessors=True)
    u,v=e.T;m=(src[u]>=0)&(src[v]>=0);ix=np.flatnonzero(m);ix=ix[lab[src[u[ix]]]!=lab[src[v[ix]]]]
    ix=ix[np.argsort(dist[u[ix]]+dist[v[ix]]+w[ix],kind='stable')];chosen=set();pairs={}
    for i in ix:
        a,b=map(int,e[i]);p=tuple(sorted((int(lab[src[a]]),int(lab[src[b]]))))
        if pairs.get(p,0)>=8:continue
        chain=[(a,b)]
        for t in (a,b):
            while pred[t]>=0:
                z=int(pred[t]);chain.append(tuple(sorted((t,z))));t=z
        fresh={min(a,b)*n+max(a,b) for a,b in chain}-seen
        if not fresh:continue
        if len(chosen|fresh)>limit:continue
        chosen.update(fresh);pairs[p]=pairs.get(p,0)+1
        if len(chosen)>=limit:break
    k=np.array(sorted(chosen),dtype='int64');return np.column_stack((k//n,k%n))

def test():
    x=np.column_stack((np.arange(8)*90,np.zeros(8)));e=graph(x,100);lab=np.arange(8);lab[1]=0;lab[7]=6
    z=paths(x,e,lab,np.array([0,1,6,7]),[],set(),100);assert len(z)==5 and np.array_equal(z,np.column_stack((np.arange(1,6),np.arange(2,7))))
    emit('PASS MULTIHOP SELFTEST',{})

def main():
    p=argparse.ArgumentParser()
    for s in ('project','backbone','full','adaptive','out'):p.add_argument('--'+s,type=Path)
    p.add_argument('--rounds',type=int,default=4);p.add_argument('--limit',type=int,default=20000);p.add_argument('--selftest',action='store_true');a=p.parse_args();test()
    if a.selftest:return
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
    ps=c['kind']==0;medium=(ps&(c['adi']<=.30))|(~ps&(c['coherence']>=.45)&(c['residual']<=.8)&(c['geom']<=.3)&(c['looks']>=5))
    with np.load(a.adaptive/'linked_network.npz') as z:base=z['catalog_ids']
    ids=np.r_[base,np.setdiff1d(np.flatnonzero(medium),base)];n=len(ids);x=np.column_stack((c['x'][ids],c['y'][ids]));assert medium[ids].all()
    stations=json.loads((a.project/'plan.json').read_text())['stations'];states={};seen=set();blocked=set()
    def keys(e):return np.min(e,axis=1).astype('int64')*n+np.max(e,axis=1)
    for rep in ('linked','direct'):
        with np.load(a.full/f'{rep}_network.npz') as z:
            orig=z['catalog_ids'];assert np.array_equal(orig,base[:len(orig)]);all_e=z['edges'];ix=z['candidate_index'];audit0=np.random.default_rng(20261219).random(len(all_e))[ix]<.2;seen.update(keys(all_e));oldcount=len(ix)
            if rep=='linked':blocked.update(keys(all_e[z['reason']!=0]))
        with np.load(a.adaptive/f'{rep}_network.npz') as z:
            assert np.array_equal(z['catalog_ids'],base);s={k:z[k] for k in ('edges','K','quality','keep','component','dates','pairs','train_mask')};assert np.array_equal(s['edges'][:oldcount],all_e[ix]);s['audit']=np.r_[audit0,np.random.default_rng(20261220).random(len(s['edges'])-oldcount)<.2];s['oldcount']=oldcount;states[rep]=s
        for f in sorted(a.adaptive.glob(f'{rep}_[0-9]*.npz')):
            with np.load(f) as z:
                seen.update(keys(z['edges']))
                if rep=='linked':blocked.update(keys(z['edges'][z['reason']!=0]))
    # Planning uses training-only network, never the full-data component labels.
    def sync(rep,mode,roundno):
        s=states[rep];e=s['edges'];k=s['K'];q=s['quality'];audit=s['audit'];tr=~audit if mode=='holdout' else np.ones(len(e),bool)
        keep,_=core(n,e,k,q,tr,q);old=np.r_[s['keep'],np.zeros(len(e)-len(s['keep']),bool)];r,lab,pot=report(n,e,k,q,keep,audit if mode=='holdout' else np.zeros(len(e),bool),x,stations,old)
        counts=np.bincount(lab[:len(orig)],minlength=n);r.update(rep=rep,mode=mode,round=roundno,original_largest=int(counts.max()),original_fraction=float(counts.max()/len(orig)))
        if mode=='holdout':
            from regional_robust_sync import agree
            m=audit[:s['oldcount']];oe=e[:s['oldcount']];conn=lab[oe[:,0]]==lab[oe[:,1]];ok=agree(pot,oe,k[:s['oldcount']]);r['fixed_original_audit']=dict(total=int(m.sum()),connected=int((m&conn).sum()),agree=int((m&conn&ok).sum()))
        emit('MULTIHOP_NETWORK',r)
        if mode=='full':save(a.out/f'{rep}_round{roundno}.npz',catalog_ids=ids,edges=e,K=k,quality=q,keep=keep,component=lab,potential=pot,audit=audit,dates=s['dates'],pairs=s['pairs'],train_mask=s['train_mask'])
        return lab,keep,r
    results=[]
    for rnd in range(a.rounds+1):
        lab,keep,r=sync('linked','holdout',rnd);results.append(r)
        for rep,mode in [('linked','full'),('direct','holdout'),('direct','full')]:results.append(sync(rep,mode,rnd)[2])
        if rnd==a.rounds:break
        radius=200 if rnd<2 else 300;ge=graph(x,radius);size=np.bincount(lab);supported=np.flatnonzero(size[lab]>1)
        e=paths(x,ge,lab,supported,np.array(sorted(blocked),dtype='int64'),seen,a.limit)
        emit('MULTIHOP_PLAN',dict(round=rnd+1,pool=n,geometry_arcs=len(ge),new_arcs=len(e),radius=radius))
        if not len(e):
            if rnd<2:continue
            break
        seen.update(keys(e));nodes,inv=np.unique(e,return_inverse=True);ax,q=load(a.project,c,ids[nodes]);inv=inv.reshape(-1,2)
        # Split proposed edges before estimation, with same split for both branches.
        audit=np.random.default_rng(20261221+rnd).random(len(e))<.2
        for rep,s in states.items():
            assert np.array_equal(s['dates'],ax.dates) and np.array_equal(s['pairs'],ax.pairs) and np.array_equal(s['train_mask'],ax.train)
            for lo in range(0,len(e),10000):
                hi=min(lo+10000,len(e));r=estimate(ax,dict(q,e=inv[lo:hi],old=np.zeros(hi-lo,bool)),rep);ee=e[lo:hi];j=r['ids'];save(a.out/f'{rep}_new_{rnd+1}_{lo}.npz',edges=ee,audit=audit[lo:hi],**r)
                for key,val in [('edges',ee[j]),('K',r['K']),('quality',r['quality']),('audit',audit[lo:hi][j])]:s[key]=np.concatenate((s[key],val))
                if rep=='linked':blocked.update(keys(ee[(r['reason']!=0)&~audit[lo:hi]]))
                emit('MULTIHOP_BATCH',dict(rep=rep,round=rnd+1,completed=hi,total=len(e),accepted=len(j)))
    result=dict(status='multihop_integer_network_not_physical_solution',seconds=time.monotonic()-start,results=results);(a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_MULTIHOP',dict(seconds=result['seconds'],rounds=rnd,status=result['status']))
if __name__=='__main__':main()
