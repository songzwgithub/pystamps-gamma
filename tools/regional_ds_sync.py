#!/usr/bin/env python3
"""REG-04B1: exact DS support identity, frozen PS forest, no RSLC reads."""
import argparse, hashlib, json, itertools
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import h5py
from pystamps.measurement import local_gauge as g
from regional_ps_sync import graph

def signature(idx,ma,mb,win):
    x,y,w,h=map(int,win)
    def digest(m):
        z=idx[m].astype('int64'); assert np.all((z>=0)&(z<w*h))
        a=np.sort(((z//w+y)<<32)+(z%w+x)).astype('<i8')
        return hashlib.sha256(a.tobytes()).digest()
    a,b=digest(ma),digest(mb)
    return tuple(sorted((a,b))),a>b

def test():
    a=np.array([11,12,21,22]); m=np.array([1,0,0,1],bool)
    s,f=signature(a,m,~m,[100,200,10,10]); t,k=signature(a-1,~m,m,[101,200,10,10]); assert s==t and f!=k
    assert signature(a,m,~m,[102,200,10,10])[0]!=s
    print('[PASS DS IDENTITY SELFTEST]',flush=True)

def run(p,ps,out):
    out.mkdir(parents=True,exist_ok=False); plan=json.loads((p/'plan.json').read_text()); cfg=sorted((p/'tiles').glob('tile_*.json')); assert len(cfg)==plan['tiles']
    with np.load(ps/'gauge.npz') as z:
        dates=z['dates']; vs=list(zip(z['vertex_rep'].astype(str),z['vertex_tile'].astype(int),z['vertex_ref'].astype(int))); lab=z['gauge_component']; offsets={m:z[m+'_offset_mm'] for m in g.MODES}
    vertices=set(vs); old=dict(zip(vs,lab)); roots={}; frozen=[]
    for i,v in enumerate(vs):
        j=roots.setdefault(int(lab[i]),i)
        if i!=j:frozen.append(dict(u=vs[j],v=v,n=10**9,off={m:offsets[m][i]-offsets[m][j] for m in g.MODES},rec={'status':'frozen_ps'}))
    # Two passes: compact identity inventory, then only repeated identities' time series.
    inventory=defaultdict(list); counts=Counter(); near=defaultdict(dict); cycle=None
    for n,c in enumerate(cfg):
        t=int(c.stem.split('_')[-1]); d=p/'frontend'/c.stem; assert (d/'done.json').is_file()
        with h5py.File(d/'native/observations.h5') as a,h5py.File(d/'physical.h5') as h:
            assert np.array_equal(h['dates'][:].astype('S8'),dates.astype('S8'))
            cy=abs(float(h.attrs['los_factor_mm_per_rad']))*2*np.pi
            if cycle is None:cycle=cy
            assert np.isclose(cycle,cy)
            occ=a['legacy_arcs/catalog_occurrence_index'][:]; cat=a['catalog']; rad=cat['radar_xy'][:][occ]; xy=cat['xy_m'][:][occ]; kind=cat['kind'][:][occ]; src=cat['source_id'][:][occ]; ix=cat['source_index'][:][occ]; assert np.array_equal(rad,h['radar_xy'][:]); paths={tuple(k):v.decode() if isinstance(v,bytes) else str(v) for k,v in zip(cat['source_group_ids'][:],cat['source_group_paths'][:])}
            valid={}; refs={}
            for rep in ('direct','linked'):
                b=h[rep]; r=b['reference_index'][:]; refs[rep]=r; valid[rep]=b['candidate'][:].astype(bool)&(r>=0)&(r!=np.arange(len(r)))&np.isfinite(b['total_los_mm'][:]).all((1,2))&np.isfinite(b['M1/conditional_height_corrected_los_mm'][:]).all((1,2))
                for rr in np.unique(r[valid[rep]]):
                    v=(rep,t,int(rr)); assert v in vertices; ii=np.flatnonzero(valid[rep]&(r==rr)); counts[v]+=len(ii)
                    for name,s in plan['stations'].items():near[name][v]=float(np.linalg.norm(xy[ii]-s['utm'],axis=1).min())
            for sid in np.unique(src[kind==1]):
                dg=a[paths[(sid,1)]]; win=dg.parent['window'][:]; idx=dg['look_indices'][:]; ma=dg['look_mask_a'][:]; mb=dg['look_mask_b'][:]
                for i in np.flatnonzero((kind==1)&(src==sid)&(valid['direct']|valid['linked'])):
                    j=ix[i]; sig,flip=signature(idx[j],ma[j],mb[j],win); key=tuple(map(int,rad[i]))+sig
                    for rep in ('direct','linked'):
                        if valid[rep][i]:inventory[key].append((t,rep,int(i),int(refs[rep][i]),flip))
        if (n+1)%200==0:print('[DS_SCAN]',n+1,len(inventory),flush=True)
    bytile=defaultdict(list); matched=0
    for key,rows in inventory.items():
        if len({r[0] for r in rows})<2:continue
        matched+=1
        for t,rep,i,r,flip in rows:bytile[t].append((key,rep,i,r,flip))
    unique=len(inventory); del inventory
    obs=defaultdict(list)
    for t,rows in sorted(bytile.items()):
        with h5py.File(p/'frontend'/f'tile_{t:05d}'/'physical.h5') as h:
            for rep in ('direct','linked'):
                b=h[rep]; total=b['total_los_mm'][:]; corr=b['M1/conditional_height_corrected_los_mm'][:]
                for key,rp,i,r,flip in rows:
                    if rp!=rep:continue
                    sl=slice(None,None,-1) if flip else slice(None)
                    obs[key].append(dict(v=(rep,t,r),i=i,total=total[i,sl].copy(),corrected=corr[i,sl].copy()))
    groups=defaultdict(list)
    for key,rows in obs.items():
        for a,b in itertools.combinations(sorted(rows,key=lambda r:r['v']),2):
            if a['v']==b['v'] or a['v'][1]==b['v'][1] or old[a['v']]==old[b['v']]:continue
            groups[a['v'],b['v']].append((key[:2]+(1,),a,b))
    # R66 spatial fit/gate/audit unchanged; additionally require independent audit pass.
    accepted,records=g.fit_edges(groups,cycle); good=[]
    for e in accepted:
        audit=g.evaluate(e['audit'],e['off'],cycle);e['rec']['local_audit']=audit
        if audit['inlier_fraction']>=.9:good.append(e)
        else:e['rec']['status']='audit_conflict'
    labels,off,kept=graph(frozen+good,vertices,len(dates)); sizes=Counter(labels.values()); pts=Counter()
    for v,n in counts.items():pts[labels[v]]+=n
    vv=sorted(vertices);np.savez_compressed(out/'gauge.npz',dates=dates,vertex_rep=np.array([v[0] for v in vv]),vertex_tile=np.array([v[1] for v in vv]),vertex_ref=np.array([v[2] for v in vv]),gauge_component=np.array([labels[v] for v in vv]),**{m+'_offset_mm':np.array([off[v][m] for v in vv]) for m in g.MODES})
    with (out/'edges.jsonl').open('w') as f:
        for e in records:f.write(json.dumps(e['rec'],allow_nan=False)+'\n')
    stations={s:{str(k):min(d for v,d in dd.items() if labels[v]==k) for k in {labels[v] for v,d in dd.items() if d<=300}} for s,dd in near.items()}
    result=dict(tiles=len(cfg),ds_identity_keys=unique,ds_cross_tile_exact_keys=matched,ps_components=len(set(lab)),components=len(sizes),largest=sizes.most_common(10),occurrences=pts.most_common(10),edges=dict(Counter(e['rec']['status'] for e in records)),station_components_300m=stations,status='exact_DS_gauge_forest_not_final')
    (out/'summary.json').write_text(json.dumps(result,indent=2));print('[REG_DS_SYNC]',json.dumps(result),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path);a.add_argument('--ps',type=Path);a.add_argument('--out',type=Path);a.add_argument('--selftest',action='store_true');v=a.parse_args();test()
    if not v.selftest:run(v.project,v.ps,v.out)
