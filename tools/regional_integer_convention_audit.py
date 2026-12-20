#!/usr/bin/env python3
"""Read-only P0 audit of stored Linked integer convention and temporal closure."""
import argparse,json,inspect,hashlib
from pathlib import Path
import numpy as np
from regional_backbone_integer import load
from pystamps.measurement import solver,integer_graph

def emit(tag,d): print('['+tag+'] '+json.dumps(d),flush=True)
def test():
    theta=np.array([2.8,-2.8,0.1]); n=np.array([0,2,-1]); e=np.array([[0,1],[1,2],[0,2]])
    raw=theta[e[:,1]]-theta[e[:,0]]; w=np.angle(np.exp(1j*raw)); lift=raw+2*np.pi*(n[e[:,1]]-n[e[:,0]])
    k=np.rint((lift-raw)/(2*np.pi)).astype(int); kw=np.rint((lift-w)/(2*np.pi)).astype(int)
    p,*_=integer_graph.forest(3,e,k[:,None],np.ones(3),np.ones(3,bool)); assert np.array_equal(p[:,0],n)
    assert kw[0]+kw[1]!=kw[2]; emit('PASS INTEGER CONVENTION SELFTEST',{})
def main():
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--sample',type=int,default=2000);p.add_argument('--batch',type=int,default=250)
    for x in ('project','backbone','dense','out'):p.add_argument('--'+x,type=Path)
    a=p.parse_args();test()
    if a.selftest:return
    a.out.mkdir(parents=True,exist_ok=False)
    src=inspect.getsource(solver.arc_fit); report={'solver_sha256':hashlib.sha256(Path(inspect.getfile(solver)).read_bytes()).hexdigest(),'arc_fit_source':src,'groups':{}}
    with np.load(a.dense/'linked_stage3.npz') as z:
        ids=z['catalog_ids'];e=z['edges'];K=z['K'];keep=z['keep'];lab=z['component'];pot=z['potential'];dates=z['dates'];pairs=z['pairs'];train=z['train_mask']
    assert len(e)==len(K)==len(keep);assert K.shape[1:]==(2,int(train.sum()));assert pot.shape==(len(ids),2,int(train.sum()))
    bad=0;total=0
    for lo in range(0,len(e),4096):
        ee=e[lo:lo+4096][keep[lo:lo+4096]]; kk=K[lo:lo+4096][keep[lo:lo+4096]];bad+=int(np.any(pot[ee[:,1]]-pot[ee[:,0]]!=kk,axis=(1,2)).sum());total+=len(ee)
    report['spatial']={'kept':total,'integer_mismatch':bad};emit('P0_SPATIAL',report['spatial'])
    with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
    rng=np.random.default_rng(20261220)
    for name,mask in [('kept',keep),('rejected_candidate',~keep)]:
        ix=np.flatnonzero(mask);ix=rng.choice(ix,min(a.sample,len(ix)),replace=False); rows=[]
        for lo in range(0,len(ix),a.batch):
            jj=ix[lo:lo+a.batch]; nodes,inv=np.unique(e[jj],return_inverse=True);ax,q=load(a.project,c,ids[nodes]);assert np.array_equal(ax.dates,dates) and np.array_equal(ax.pairs,pairs) and np.array_equal(ax.train,train)
            D=ax.D[train]; adj=np.flatnonzero(np.diff(pairs[train],axis=1).ravel()==1);assert len(adj)==ax.T-1
            R=D[:,1:]@np.linalg.inv(D[adj,1:]); phi=np.angle(ax.edges_from_epoch(q['ep']))[:,:,train];u,v=inv.reshape(-1,2).T;raw=phi[v].astype(float)-phi[u].astype(float);w=np.angle(np.exp(1j*raw)); k=K[jj].astype(float)
            lift=raw+2*np.pi*k; wrong=w+2*np.pi*k
            r=np.max(abs(lift-lift[:,:,adj]@R.T),axis=(1,2));s=np.max(abs(wrong-wrong[:,:,adj]@R.T),axis=(1,2));rows.extend(zip(r.tolist(),s.tolist()))
        rr=np.asarray(rows).reshape(-1,2);rec={'n':len(rr),'raw_convention_pass':int((rr[:,0]<1e-4).sum()),'wrapped_convention_pass':int((rr[:,1]<1e-4).sum()),'raw_max_rad':float(rr[:,0].max()) if len(rr) else None};report['groups'][name]=rec;emit('P0_TEMPORAL',dict(group=name,**rec))
    (a.out/'summary.json').write_text(json.dumps(report,indent=2));emit('P0_DONE',{'output':str(a.out)})
if __name__=='__main__':main()
