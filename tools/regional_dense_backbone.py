#!/usr/bin/env python3
"""REG-05C3B3: nested kNN, incremental Linked integer estimation, cached batches."""
import argparse,json,time,inspect
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from regional_full_integer import estimate,save,emit,digest
from regional_backbone_integer import load
from regional_robust_sync import core,report,agree
from pystamps.measurement import solver
from pystamps.measurement.graph import components

def keys(e,n):
    return np.min(e,axis=1).astype('int64')*n+np.max(e,axis=1)
def graph(x,k,r):
    d,j=cKDTree(x).query(x,k=min(k+1,len(x)),distance_upper_bound=r)
    u=np.broadcast_to(np.arange(len(x))[:,None],j.shape);m=np.isfinite(d)&(u!=j)
    z=np.unique(np.minimum(u[m],j[m]).astype('int64')*len(x)+np.maximum(u[m],j[m]));return np.column_stack((z//len(x),z%len(x)))
def compact(k):
    if k.size and (k.min()<-32768 or k.max()>32767):raise ValueError('integer exceeds int16')
    return k.astype(np.int16)
def test():
    x=np.column_stack((np.arange(20)*40,np.zeros(20)));a=graph(x,2,200);b=graph(x,4,200);assert np.isin(keys(a,20),keys(b,20)).all();assert len(b)>len(a)
    e=np.array([[0,1],[0,2],[1,2],[2,3]]);k=compact(np.diff(e,axis=1)[:,None,:]);q=np.ones(4);m,_=core(4,e,k,q,np.ones(4,bool),q);assert m.tolist()==[True,True,True,False]
    emit('PASS DENSE BACKBONE SELFTEST',{})
def main():
    p=argparse.ArgumentParser()
    for s in ('project','backbone','full','adaptive','multihop','out'):p.add_argument('--'+s,type=Path)
    p.add_argument('--batch',type=int,default=20000);p.add_argument('--resume',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args();test()
    if a.selftest:return
    assert a.batch>0;start=time.monotonic();a.out.mkdir(parents=True,exist_ok=a.resume)
    cat=a.backbone/'catalog.npz';c=dict(np.load(cat));basefile=sorted(a.multihop.glob('linked_round*.npz'),key=lambda f:int(f.stem.split('round')[-1]))[-1]
    with np.load(basefile) as z:
        ids=z['catalog_ids'];e=z['edges'];K=compact(z['K']);q=z['quality'];audit=z['audit'];oldkeep=z['keep'];axis={s:z[s] for s in ('dates','pairs','train_mask')}
    n=len(ids);x=np.column_stack((c['x'][ids],c['y'][ids]));assert len(np.unique(ids))==n
    with np.load(a.full/'linked_network.npz') as z:
        orig=z['catalog_ids'];assert np.array_equal(ids[:len(orig)],orig);oldcount=len(z['candidate_index']);assert np.array_equal(e[:oldcount],z['edges'][z['candidate_index']]);seen=keys(z['edges'],n)
        assert np.array_equal(audit[:oldcount],np.random.default_rng(20261219).random(len(z['edges']))[z['candidate_index']]<.2)
    files=sorted(a.adaptive.glob('linked_[0-9]*.npz'))+sorted(a.multihop.glob('linked_new_*.npz'))
    for f in files:
        with np.load(f) as z:seen=np.union1d(seen,keys(z['edges'],n))
    seen=np.union1d(seen,keys(e,n));assert len(np.unique(keys(e,n)))==len(e)
    sources=[]
    for t in np.unique(c['tile'][ids].astype(int)):
        f=a.project/'frontend'/f'tile_{t:05d}'/'native/observations.h5';st=f.stat();sources.append([int(t),st.st_size,st.st_mtime_ns])
    manifest=dict(project=str(a.project.resolve()),batch=a.batch,inputs={str(f):digest(f) for f in [cat,basefile,a.full/'linked_network.npz',*files,Path(__file__),Path(inspect.getfile(load)),Path(inspect.getfile(estimate)),Path(inspect.getfile(core)),Path(solver.__file__)]},sources=sources)
    mf=a.out/'manifest.json'
    if mf.exists():assert a.resume and json.loads(mf.read_text())==manifest,'resume input mismatch'
    else:mf.write_text(json.dumps(manifest))
    stations=json.loads((a.project/'plan.json').read_text())['stations'];results=[]
    def sync(stage):
        for mode in ('holdout','full'):
            tr=~audit if mode=='holdout' else np.ones(len(e),bool);keep,good=core(n,e,K,q,tr,q);old=np.r_[oldkeep,np.zeros(len(e)-len(oldkeep),bool)]
            r,lab,pot=report(n,e,K,q,keep,audit if mode=='holdout' else np.zeros(len(e),bool),x,stations,old);size=np.bincount(lab);supported=np.flatnonzero(size[lab]>1);counts=np.bincount(lab[:len(orig)],minlength=n)
            r.update(stage=stage,mode=mode,original_largest=int(counts.max()),original_fraction=float(counts.max()/len(orig)),candidate_edges=len(e),inconsistent=int((tr&~good).sum()))
            for name,s in stations.items():
                near=r['stations'][name];near['nearest_supported']=None
                if len(supported):
                    d,i=cKDTree(x[supported]).query(s['utm']);j=supported[i];near['nearest_supported']=dict(node=int(j),distance_m=float(d),component=int(lab[j]),size=int(size[lab[j]]))
                    ds=np.linalg.norm(x[supported]-s['utm'],axis=1);near['supported_counts']={str(rad):int((ds<=rad).sum()) for rad in (100,300,500)}
            if mode=='holdout':
                oe=e[:oldcount];m=audit[:oldcount];conn=lab[oe[:,0]]==lab[oe[:,1]];ok=agree(pot,oe,K[:oldcount]);r['fixed_original_audit']=dict(total=int(m.sum()),connected=int((m&conn).sum()),agree=int((m&conn&ok).sum()))
            else:save(a.out/f'linked_stage{stage}.npz',catalog_ids=ids,edges=e,K=K,quality=q,audit=audit,keep=keep,component=lab,potential=pot,**axis)
            emit('DENSE_NETWORK',r);results.append(r)
    sync(0)
    for stage,(kn,radius) in enumerate(((6,200),(12,200),(16,300)),1):
        ge=graph(x,kn,radius);fresh=ge[~np.isin(keys(ge,n),seen)];seen=np.union1d(seen,keys(fresh,n));mid=(x[fresh[:,0]]+x[fresh[:,1]])/2;order=np.lexsort((mid[:,0],np.floor(mid[:,1]/2000)));fresh=fresh[order]
        emit('DENSE_PLAN',dict(stage=stage,knn=kn,radius=radius,geometry_arcs=len(ge),new_arcs=len(fresh)))
        parts=[(e,K,q,audit)]
        for lo in range(0,len(fresh),a.batch):
            ee=fresh[lo:lo+a.batch];f=a.out/f'linked_new_{stage}_{lo:08d}.npz';au=np.random.default_rng(20261300+stage+lo).random(len(ee))<.2
            if not f.exists():
                nodes,inv=np.unique(ee,return_inverse=True);ax,obs=load(a.project,c,ids[nodes]);assert np.array_equal(ax.dates,axis['dates']) and np.array_equal(ax.pairs,axis['pairs']) and np.array_equal(ax.train,axis['train_mask']);obs.update(e=inv.reshape(-1,2),old=np.zeros(len(ee),bool));z=estimate(ax,obs,'linked');z['K']=compact(z['K']);save(f,edges=ee,audit=au,**z);del obs,z
            with np.load(f) as z:
                assert np.array_equal(z['edges'],ee) and np.array_equal(z['audit'],au);j=z['ids'];assert np.array_equal(j,np.flatnonzero(z['reason']==0));parts.append((ee[j],z['K'],z['quality'],au[j]));accepted=len(j)
            emit('DENSE_BATCH',dict(stage=stage,completed=min(lo+a.batch,len(fresh)),total=len(fresh),accepted=accepted))
        e,K,q,audit=[np.concatenate(v) for v in zip(*parts)];del parts;sync(stage)
    result=dict(status='dense_linked_integer_network_not_physical_solution',seconds=time.monotonic()-start,results=results);(a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_DENSE_BACKBONE',dict(status=result['status'],seconds=result['seconds']))
if __name__=='__main__':main()
