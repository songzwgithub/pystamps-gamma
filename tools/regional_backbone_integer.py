#!/usr/bin/env python3
"""REG-05C1: stratified frozen-solver baseline, no calibrated covariance claim."""
import argparse,json,time
from pathlib import Path
import numpy as np
import h5py
from pystamps.measurement import solver
from pystamps.measurement.store import read_axis
BINS=np.array([0,200,500,1000,2000,5000.])
def select(e,x,k,n,seed=20261219):
    d=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1); b=np.searchsorted(BINS[1:],d,side='left'); typ=k[e].sum(1); rng=np.random.default_rng(seed); out=[]
    for i in range(5):
        for j in range(3):
            ids=np.flatnonzero((b==i)&(typ==j)); out.extend(rng.choice(ids,min(len(ids),n),replace=False))
    return np.sort(np.asarray(out,int)),d,b,typ

def load(project,c,ids):
    n=len(ids); q=None; ax=None; tiles=c['tile'][ids].astype(int)
    for t in np.unique(tiles):
        j=np.flatnonzero(tiles==t); ci=c['catalog_index'][ids[j]].astype(int)
        with h5py.File(project/'frontend'/f'tile_{t:05d}'/'native/observations.h5','r') as h:
            a=read_axis(h)
            if ax is None:
                ax=a;q=dict(c=np.empty((n,2,a.E),'c8'),H=np.empty((n,2,a.E)),ep=np.empty((n,2,a.T),'c8'),geom=np.zeros((n,2)),rank=np.empty(n),kind=c['kind'][ids].astype(int))
            else:ax.match(a)
            cat=h['catalog']; src=cat['source_id'][:][ci]; ix=cat['source_index'][:][ci]; kind=cat['kind'][:][ci]; rad=cat['radar_xy'][:][ci]
            assert np.array_equal(kind,q['kind'][j]);assert np.array_equal(rad,np.column_stack((c['radar_x'][ids[j]],c['radar_y'][ids[j]])))
            filled=np.zeros(len(j),bool)
            for (s,k),p in zip(cat['source_group_ids'][:],cat['source_group_paths'][:]):
                m=np.flatnonzero((src==s)&(kind==k)); aidx=ix[m]; dest=j[m]
                if not len(m):continue
                p=p.decode() if isinstance(p,bytes) else p
                for b in range(2):
                    g=h[p if k==0 else p+'/'+('a' if b==0 else 'b')];assert np.array_equal(g['radar_xy'][:][aidx],rad[m]);q['c'][dest,b]=g['direct_complex'][:][aidx];q['H'][dest,b]=g['height_edge_rad_per_m'][:][aidx];q['ep'][dest,b]=g['epoch_phasor'][:][aidx];q['rank'][dest]=g['rank'][:][aidx]
                    if k:q['geom'][dest,b]=g['quality/geometry_bound_rad_50m'][:][aidx]
                filled[m]=True
            assert filled.all()
    return ax,q

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--backbone',type=Path);p.add_argument('--out',type=Path);p.add_argument('--per-stratum',type=int,default=667);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    x=np.array([[0.,0.],[100.,0.],[600.,0.]]);e=np.array([[0,1],[0,2],[1,2]]);s,d,b,k=select(e,x,np.array([0,1,0]),10);assert len(s)==3 and list(b)==[0,2,1] and list(k)==[1,0,1];print('[PASS STRATIFIED SEARCH SELFTEST]',flush=True)
    if a.selftest:return
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
    with np.load(a.backbone/'medium_5000.npz') as z:ids=z['catalog_ids'];e=z['edges']
    x=np.column_stack((c['x'][ids],c['y'][ids]));k=c['kind'][ids].astype(int);s,d,b,typ=select(e,x,k,a.per_stratum);es=e[s];nodes,inv=np.unique(es,return_inverse=True);ee=inv.reshape(-1,2);ax,q=load(a.project,c,ids[nodes]);q['e']=ee;q['old']=np.zeros(len(ee),bool)
    print('[BASELINE_INPUT]',json.dumps(dict(nodes=len(nodes),arcs=len(s),seconds=time.monotonic()-start)),flush=True)
    reports=[];data=dict(catalog_ids=ids[nodes],edges=ee,source_edge_index=s,distance_m=d[s],distance_bin=b[s],kind_pair=typ[s],dates=ax.dates,pairs=ax.pairs,train_mask=ax.train)
    for rep in ('linked','direct'):
        r=solver.estimate_arcs(ax,q,rep,progress=False,exact_temporal_propagation=True)
        for key in ('ids','K','quality','params','gaps','reason'):data[rep+'_'+key]=r[key]
        for i in range(5):
            for j in range(3):
                m=(b[s]==i)&(typ[s]==j);reason=r['reason'][m]; n=len(reason)
                if not n:continue
                row=dict(rep=rep,range_m=BINS[i:i+2].tolist(),kind_pair=['PS-PS','PS-DS','DS-DS'][j],n=n,available=int(((b==i)&(typ==j)).sum()),accepted=int((reason==0).sum()),rate=float((reason==0).mean()),reasons={str(int(v)):int(w) for v,w in zip(*np.unique(reason,return_counts=True))});reports.append(row);print('[SCALE]',json.dumps(row),flush=True)
        np.savez_compressed(a.out/'candidates.npz',**data)
    report=dict(status='frozen_covariance_baseline_not_synchronized',nodes=len(nodes),arcs=len(s),seconds=time.monotonic()-start,strata=reports);(a.out/'summary.json').write_text(json.dumps(report,indent=2));print('[REG_SCALE_BASELINE]',json.dumps({k:v for k,v in report.items() if k!='strata'}),flush=True)
if __name__=='__main__':main()
