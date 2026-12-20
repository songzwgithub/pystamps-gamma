#!/usr/bin/env python3
"""REG-04C1: native cross-tile integer candidates, not a synchronized solution."""
import argparse,json,itertools
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from pystamps.measurement import solver

def pairs(a,b,radius=200,k=3):
    if not len(a['xy']) or not len(b['xy']):return np.empty((0,2),int)
    result=set()
    for flip,(x,y) in enumerate(((a,b),(b,a))):
        tree=cKDTree(y['xy'])
        for i,js in enumerate(tree.query_ball_point(x['xy'],radius)):
            js=[j for j in js if not np.array_equal(x['rad'][i],y['rad'][j])]
            js=sorted(js,key=lambda j:(np.linalg.norm(x['xy'][i]-y['xy'][j]),j))[:k]
            result.update((j,i) if flip else (i,j) for j in js)
    return np.asarray(sorted(result),int).reshape(-1,2)

def neighbors(w):
    for i,a in enumerate(w):
        for j in range(i+1,len(w)):
            b=w[j]
            if max(a[0],b[0])<min(a[0]+a[2],b[0]+b[2]) and max(a[1],b[1])<min(a[1]+a[3],b[1]+b[3]):yield i,j

def test():
    a=dict(xy=np.array([[0.,0.],[100.,0.]]),rad=np.array([[0,0],[1,0]]));b=dict(xy=np.array([[0.,0.],[150.,0.],[500.,0.]]),rad=np.array([[0,0],[2,0],[3,0]]))
    assert set(map(tuple,pairs(a,b)))=={(0,1),(1,0),(1,1)}
    assert list(neighbors([[0,0,10,10],[9,9,10,10],[30,30,10,10]]))==[(0,1)]
    print('[PASS CROSS ARC SEARCH SELFTEST]',flush=True)

def run(p,out,limit,k):
    plan=json.loads((p/'plan.json').read_text());w=plan['windows'];assert len(w)==plan['tiles'];out.mkdir(parents=True,exist_ok=True)
    @lru_cache(maxsize=8)
    def load(i):
        d=p/'frontend'/f'tile_{i:05d}';assert (d/'done.json').is_file();return solver.load_nodes(d/'native/observations.h5')
    jobs=list(neighbors(w));jobs=jobs[:limit] if limit else jobs;counts=Counter();reasons=Counter()
    for z,(i,j) in enumerate(jobs):
        dest=out/f'{i:05d}_{j:05d}.npz'
        if dest.exists():raise FileExistsError(dest)
        ax,a=load(i);bx,b=load(j);ax.match(bx);e=pairs(a,b,k=k);n=len(a['kind']);q={s:np.concatenate((a[s],b[s])) for s in ('c','H','ep','geom','kind','rad','xy','rank')};q['e']=e+np.array([0,n]);q['old']=np.zeros(len(e),bool)
        data=dict(tile_pair=[i,j],edges=e,dates=ax.dates,pairs=ax.pairs,train_mask=ax.train)
        counts['proposed']+=len(e)
        for rep in ('direct','linked'):
            r=solver.estimate_arcs(ax,q,rep,progress=False,exact_temporal_propagation=True)
            for key in ('ids','K','quality','params','gaps','reason'):data[rep+'_'+key]=r[key]
            counts[rep]+=len(r['ids']);reasons.update({rep+':'+s:v for s,v in r['report']['reasons'].items()})
        tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(dest)
        print('[CROSS_PAIR]',z+1,len(jobs),i,j,len(e),counts['direct'],counts['linked'],flush=True)
    report=dict(jobs=len(jobs),counts=dict(counts),reasons=dict(reasons),radius_m=200,nearest_per_direction=k,status='integer_candidates_not_synchronized');(out/'summary.json').write_text(json.dumps(report,indent=2));print('[REG_CROSS_ARCS]',json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--out',type=Path);p.add_argument('--limit',type=int,default=0);p.add_argument('--nearest',type=int,default=3);p.add_argument('--selftest',action='store_true');a=p.parse_args();test();
    if not a.selftest:run(a.project,a.out,a.limit,a.nearest)
