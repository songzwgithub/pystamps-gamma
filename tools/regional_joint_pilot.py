#!/usr/bin/env python3
"""REG-04D: occurrence-level joint integer audit, no datum or physical adjustment."""
import argparse,json
from pathlib import Path
import numpy as np
import h5py
from pystamps.measurement import solver, local_physical
from pystamps.measurement.graph import components
from pystamps.measurement.integer_graph import synchronize

def audit(n,e,k,q,cross):
    # Same conservative cycle requirement as the original integer graph.
    s=synchronize(n,e,k,q)
    base=components(n,e,~cross); lab,size=base[:2]
    keep=s['keep']; join=cross & keep & (lab[e[:,0]]!=lab[e[:,1]])
    final=s['component']; fs=s['size']; active=size[lab]>1
    recovered=(~active)&(fs[final]>1)
    return s,dict(local_components=int(len(size)),joint_components=int(len(fs)),local_largest=int(size.max()),joint_largest=int(fs.max()),local_kept=int((~cross).sum()),local_retained=int((keep&~cross).sum()),cross_candidates=int(cross.sum()),cross_kept=int((cross&keep).sum()),cross_conflict=int((cross&s['conflict']).sum()),cross_bridge=int((cross&s['bridge']).sum()),cross_between_local_components=int(join.sum()),new_cycle_supported_nodes=int(recovered.sum()))

def test():
    e=np.array([[0,1],[1,2],[0,2],[3,4],[4,5],[3,5],[1,3],[2,4]])
    p=np.arange(6)[:,None,None]*np.ones((1,2,3),int); k=p[e[:,1]]-p[e[:,0]]; cross=np.arange(8)>=6
    _,r=audit(6,e,k,np.ones(8),cross);assert r['joint_largest']==6 and r['cross_kept']==2
    _,r=audit(6,e[:-1],k[:-1],np.ones(7),cross[:-1]);assert r['cross_kept']==0
    print('[PASS JOINT INTEGER SELFTEST]',flush=True)

def run(project,pilot,out):
    files=sorted(pilot.glob('[0-9]*_[0-9]*.npz'));assert files
    tiles=sorted({int(t) for f in files for t in f.stem.split('_')});offset={};nodes={};n=0;axis=None
    for t in tiles:
        d=project/'frontend'/f'tile_{t:05d}';ax,q=solver.load_nodes(d/'native/observations.h5')
        if axis is None:axis=ax
        else:axis.match(ax)
        offset[t]=n;nodes[t]=(q['e'],len(q['rad']),q['rad'],q['kind']);n+=len(q['rad'])
    out.mkdir(parents=True,exist_ok=False);report={}
    for rep in ('direct','linked'):
        es=[];ks=[];qs=[];cs=[]
        for t in tiles:
            with h5py.File(project/'frontend'/f'tile_{t:05d}'/'solutions.h5','r') as h:
                g=h[rep]; ids=g['local_arc_index'][:]; keep=g['sync_keep'][:].astype(bool); assert len(ids)==len(keep)
                es.append(nodes[t][0][ids[keep]]+offset[t]);ks.append(g['local_integer_offsets'][:][keep]);qs.append(g['local_model_score'][:][keep]);cs.append(np.zeros(keep.sum(),bool))
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                i,j=map(int,z['tile_pair']);assert np.array_equal(z['dates'],axis.dates) and np.array_equal(z['pairs'],axis.pairs) and np.array_equal(z['train_mask'],axis.train)
                ids=z[rep+'_ids'];e=z['edges'][ids];assert np.all(e>=0) and np.all(e[:,0]<nodes[i][1]) and np.all(e[:,1]<nodes[j][1]);es.append(e+np.array([offset[i],offset[j]]));ks.append(z[rep+'_K']);qs.append(z[rep+'_quality']);cs.append(np.ones(len(ids),bool))
        e,k,q,cross=map(np.concatenate,(es,ks,qs,cs));s,r=audit(n,e,k,q,cross);report[rep]=r
        np.savez_compressed(out/(rep+'.npz'),edges=e,cross=cross,keep=s['keep'],conflict=s['conflict'],bridge=s['bridge'],component=s['component'],tile_ids=tiles,tile_offsets=[offset[t] for t in tiles],tile_counts=[nodes[t][1] for t in tiles])
        print('[JOINT_BRANCH]',rep,json.dumps(r),flush=True)
    result=dict(tiles=len(tiles),pairs=len(files),nodes=n,branches=report,status='occurrence_integer_audit_not_physical_solution');(out/'summary.json').write_text(json.dumps(result,indent=2));print('[REG_JOINT_PILOT]',json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--pilot',type=Path);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();test()
    if not a.selftest:run(a.project,a.pilot,a.out)
