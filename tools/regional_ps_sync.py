#!/usr/bin/env python3
"""First regional PS gauge synchronization; no RSLC reads or DS identity assumptions."""
import argparse,json,itertools
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import h5py
from pystamps.measurement import local_gauge as g

def graph(edges,vertices,T):
    vs=sorted(vertices); ids={v:i for i,v in enumerate(vs)}; n=len(vs)
    parent=np.arange(n); size=np.ones(n,int); delta=np.zeros((n,2,T))
    def find(i):
        if parent[i]!=i:
            j=parent[i]; r=find(j); delta[i]+=delta[j];parent[i]=r
        return parent[i]
    kept=[]
    for e in sorted(edges,key=lambda e:(-e['n'],e['u'],e['v'])):
        i,j=ids[e['u']],ids[e['v']];a,b=find(i),find(j);d=np.stack([e['off'][m] for m in g.MODES]);z=d+delta[i]-delta[j]
        if a!=b:
            if size[a]<size[b]:parent[a]=b;delta[a]=-z;size[b]+=size[a]
            else:parent[b]=a;delta[b]=z;size[a]+=size[b]
            e['rec']['status']='tree';kept.append(e)
        else:
            r={m:g.stats(z[k]) for k,m in enumerate(g.MODES)};e['rec']['closure_mm']=r
            ok=r['total']['rms']<=.25 and r['total']['max_abs']<=1 and r['corrected']['rms']<=.5 and r['corrected']['max_abs']<=2
            e['rec']['status']='redundant' if ok else 'closure_conflict'
            if ok:kept.append(e)
    roots={};lab={};off={};base={}
    for i,v in enumerate(vs):
        r=find(i)
        if r not in roots:roots[r]=len(roots);base[r]=delta[i].copy()
        lab[v]=roots[r];off[v]={m:delta[i,k]-base[r][k] for k,m in enumerate(g.MODES)}
    return lab,off,kept

def selftest():
    vs=[('direct',i,0) for i in range(4)]; es=[]
    for i,j in [(0,1),(2,3),(1,2),(0,3)]:
        d=np.arange(5.)*(j-i);es.append(dict(u=vs[i],v=vs[j],n=20,off={m:d for m in g.MODES},rec={}))
    a,b,k=graph(es,vs,5);assert len(set(a.values()))==1 and len(k)==4
    for i,v in enumerate(vs):assert np.allclose(b[v]['total'],np.arange(5.)*i)
    print('[PASS REGIONAL GRAPH SELFTEST]',flush=True)

def run(project,out):
    plan=json.loads((project/'plan.json').read_text());cfg=sorted((project/'tiles').glob('tile_*.json'));assert len(cfg)==plan['tiles'];out.mkdir(parents=True,exist_ok=False)
    obs=defaultdict(list);vertices=set();counts=Counter();stations=defaultdict(dict);dates=None;cycle=None;pairs=None
    for j,c in enumerate(cfg):
        t=int(c.stem.split('_')[-1]);p=project/'frontend'/c.stem
        assert (p/'done.json').is_file(),p
        with h5py.File(p/'physical.h5') as h,h5py.File(p/'native/observations.h5') as a:
            d=h['dates'][:].astype('S8');cy=abs(float(h.attrs['los_factor_mm_per_rad']))*2*np.pi;pa=h['pairs'][:]
            if dates is None:dates=d;cycle=cy;pairs=pa
            assert np.array_equal(d,dates) and np.array_equal(pa,pairs) and np.isclose(cy,cycle)
            rad=h['radar_xy'][:];occ=a['legacy_arcs/catalog_occurrence_index'][:];xy=a['catalog/xy_m'][:][occ];kind=a['catalog/kind'][:][occ];assert np.array_equal(rad,a['catalog/radar_xy'][:][occ]);assert np.isfinite(xy).all()
            for rep in ('direct','linked'):
                b=h[rep];ref=b['reference_index'][:];assert np.array_equal(kind,b['kind'][:]);total=b['total_los_mm'][:];corr=b['M1/conditional_height_corrected_los_mm'][:]
                valid=b['candidate'][:].astype(bool)&(ref>=0)&(ref!=np.arange(len(ref)))&np.isfinite(total).all((1,2))&np.isfinite(corr).all((1,2));assert np.all(ref[valid]<len(rad))
                for r in np.unique(ref[valid]):
                    v=(rep,t,int(r));vertices.add(v);ii=np.flatnonzero(valid&(ref==r));counts[v]+=len(ii)
                    for name,s in plan['stations'].items():
                        dist=np.linalg.norm(xy[ii]-s['utm'],axis=1);stations[name][v]=float(dist.min())
                for i in np.flatnonzero(valid&(kind==0)):
                    key=tuple(map(int,rad[i]))+(0,);obs[key].append(dict(v=(rep,t,int(ref[i])),i=int(i),total=total[i].copy(),corrected=corr[i].copy()))
        if (j+1)%200==0:print('[REG_LOAD]',j+1,len(obs),len(vertices),flush=True)
    groups=g.groups({k:v for k,v in obs.items() if len(v)>1});accepted,records=g.fit_edges(groups,cycle);lab,off,kept=graph(accepted,vertices,len(dates));sizes=Counter(lab.values());points=Counter()
    for v,n in counts.items():points[lab[v]]+=n
    for e in records:
        if lab[e['u']]==lab[e['v']]:e['rec']['graph_audit']=g.evaluate(e['audit'],{m:off[e['v']][m]-off[e['u']][m] for m in g.MODES},cycle)
    vs=sorted(lab);np.savez_compressed(out/'gauge.npz',dates=dates,vertex_rep=np.array([v[0] for v in vs]),vertex_tile=np.array([v[1] for v in vs]),vertex_ref=np.array([v[2] for v in vs]),gauge_component=np.array([lab[v] for v in vs]),**{m+'_offset_mm':np.array([off[v][m] for v in vs]) for m in g.MODES})
    with (out/'edges.jsonl').open('w') as f:
        for e in records:f.write(json.dumps(e['rec'],allow_nan=False)+'\n')
    near={s:{str(k):min(d for v,d in dd.items() if lab[v]==k) for k in {lab[v] for v,d in dd.items() if d<=300}} for s,dd in stations.items()};summary=dict(tiles=len(cfg),vertices=len(vs),ps_keys=len(obs),components=len(sizes),largest=sizes.most_common(10),occurrences=points.most_common(10),edges=dict(Counter(e['rec']['status'] for e in records)),station_components_300m=near,status='PS_only_gauge_forest_not_final')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('[REG_PS_SYNC]',json.dumps(summary),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest();
    if not a.selftest:run(a.project,a.out)
