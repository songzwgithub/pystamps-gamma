#!/usr/bin/env python3
"""REG-05C3A: alternative integer forests; exact cycle core and held-out edge audit.
No phase reread, no cross-representation integer mixing, no physical inversion.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pystamps.measurement.integer_graph import forest,mark_path,synchronize
from pystamps.measurement.graph import components

def emit(tag,r): print('['+tag+'] '+json.dumps(r,allow_nan=False),flush=True)
def agree(p,e,k):
    out=np.empty(len(e),bool)
    for lo in range(0,len(e),4096):
        u,v=e[lo:lo+4096].T;out[lo:lo+4096]=np.all((p[v]-p[u])==k[lo:lo+4096],axis=tuple(range(1,k.ndim)))
    return out

def core(n,e,k,q,train,priority):
    p,t,*_=forest(n,e,k,priority,train)
    good=train&agree(p,e,k)
    p,t,par,pe,dep=forest(n,e,k,q,good)
    keep=np.zeros(len(e),bool)
    for i in np.flatnonzero(good&~t):
        u,v=e[i];keep[i]=True;mark_path(u,v,par,pe,dep,keep)
    assert np.all(agree(p,e[keep],k[keep]))
    return keep,good

def methods(n,e,k,q,d,train):
    ix=np.flatnonzero(train);old=synchronize(n,e[ix],k[ix],q[ix]);m=np.zeros(len(e),bool);m[ix]=old['keep'];yield 'legacy',m
    priorities=[q,q-.025*np.log1p(d/200),q-.075*np.log1p(d/200)]
    votes=np.zeros(len(e),float)
    for j,pr in enumerate(priorities):
        m,g=core(n,e,k,q,train,pr);votes+=g;yield ['quality','short_mild','short_strong'][j],m
    m,g=core(n,e,k,q,train,q+.15*votes/3);yield 'consensus',m

def report(n,e,k,q,keep,audit,x,stations,old):
    lab,size,_,red=components(n,e,keep);p,*_=forest(n,e,k,q,keep);u,v=e.T;connected=(lab[u]==lab[v]);test=audit&connected;ok=agree(p,e,k);near={}
    for name,s in stations.items():
        d,i=cKDTree(x).query(s['utm']);near[name]=dict(node=int(i),distance_m=float(d),component=int(lab[i]),size=int(size[lab[i]]))
    return dict(kept=int(keep.sum()),largest=int(size.max()),largest_fraction=float(size.max()/n),supported_nodes=int((size[lab]>1).sum()),components=len(size),cycle_rank=int(red.sum()),old_retained=int((keep&old).sum()),new_edges=int((keep&~old).sum()),audit_total=int(audit.sum()),audit_connected=int(test.sum()),audit_agree=int((test&ok).sum()),audit_rate=float(ok[test].mean()) if test.any() else None,stations=near),lab,p

def test():
    e=np.array([[0,1],[1,2],[0,2],[2,3],[0,3],[1,3]]);k=np.diff(e,axis=1).astype('int32')[:,None,:];k[-1]+=9;q=np.array([.99,.98,.97,.96,.95,.85]);tr=np.ones(len(e),bool);m,g=core(4,e,k,q,tr,q);assert m.tolist()==[True,True,True,True,True,False];assert not g[-1];emit('PASS ROBUST SYNC SELFTEST',{})

def main():
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path);a.add_argument('--backbone',type=Path);a.add_argument('--full',type=Path);a.add_argument('--out',type=Path);a.add_argument('--selftest',action='store_true');a=a.parse_args();test()
    if a.selftest:return
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False);stations=json.loads((a.project/'plan.json').read_text())['stations'];results=[]
    with np.load(a.backbone/'catalog.npz') as c: xy=np.column_stack((c['x'],c['y']))
    for rep in ('linked','direct'):
        with np.load(a.full/f'{rep}_network.npz') as z:
            ids=z['catalog_ids'];all_e=z['edges'];ix=z['candidate_index'];e=all_e[ix];k=z['K'];q=z['quality'];old=z['keep'][ix];assert np.array_equal(ix,np.flatnonzero(z['reason']==0))
        n=len(ids);x=xy[ids];d=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1);assert k.dtype.kind in 'iu' and len(k)==len(q)==len(e)
        # Identical global edge split across representations; held-out edges never enter forest or voting.
        rng=np.random.default_rng(20261219);audit=rng.random(len(all_e))[ix]<.2
        for mode,tr in [('holdout',~audit),('full',np.ones(len(e),bool))]:
            for name,keep in methods(n,e,k,q,d,tr):
                assert not np.any(keep&~tr)
                r,lab,p=report(n,e,k,q,keep,audit if mode=='holdout' else np.zeros(len(e),bool),x,stations,old);r.update(rep=rep,mode=mode,method=name);results.append(r);emit('ROBUST_SYNC',r)
                if mode=='full':np.savez_compressed(a.out/f'{rep}_{name}.npz',catalog_ids=ids,edges=all_e,candidate_index=ix,keep_candidate=keep,component=lab,potential=p)
    result=dict(status='alternative_integer_cycle_cores_not_physical_solution',seconds=time.monotonic()-start,results=results);(a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_ROBUST_SYNC',dict(status=result['status'],seconds=result['seconds']))
if __name__=='__main__':main()
