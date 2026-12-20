#!/usr/bin/env python3
"""REG-05C2: frozen regional solver, kernel diagnostics and conservative synchronization."""
import argparse, hashlib, inspect, json, time, os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pystamps.measurement import solver
from pystamps.measurement.integer_graph import synchronize
from pystamps.measurement.graph import components
from pystamps.phase import geodetic_arc
from regional_backbone_integer import load, BINS

def emit(tag, data): print('['+tag+'] '+json.dumps(data,allow_nan=False),flush=True)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def save(p, **kw):
    tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**kw); os.replace(tmp,p)
def estimate(ax,q,rep):
    original=solver.arc_fit; sig=inspect.signature(original); lookup={tuple(e):i for i,e in enumerate(q['e'])}; diag=np.full((len(q['e']),2,7),np.nan)
    def wrapped(*args,**kwargs):
        a=sig.bind(*args,**kwargs); v=a.arguments; i=lookup[(v['u'],v['v'])]; b=v['b']; kernel=v['kernel']
        def capture(*x,**y):
            r=kernel(*x,**y); residual=np.asarray(r.residual); residual=residual[np.isfinite(residual)]; diag[i,b]=[r.status,r.model_score,np.sqrt(np.mean(residual**2)) if len(residual) else np.nan,r.objective,r.objective_gap,*r.parameters]; return r
        v['kernel']=capture
        return original(*a.args,**a.kwargs)
    solver.arc_fit=wrapped
    try: r=solver.estimate_arcs(ax,q,rep,progress=False,exact_temporal_propagation=True)
    finally: solver.arc_fit=original
    return {**{k:r[k] for k in ('ids','K','quality','params','gaps','reason')},'diagnostics':diag}
def summary(n,e,mask,x,stations):
    lab,size,_,red=components(n,e,mask); near={}
    for name,s in stations.items():
        d,i=cKDTree(x).query(s['utm']); near[name]=dict(distance_m=float(d),component=int(lab[i]),size=int(size[lab[i]]))
    return dict(components=len(size),largest=int(size.max()),largest_fraction=float(size.max()/n),supported_nodes=int((size[lab]>1).sum()),cycle_rank=int(red.sum()),stations=near),lab

def test():
    e=np.array([[0,1],[1,2],[0,2],[2,3]]); p=np.arange(4)[:,None,None]*np.ones((1,2,3),int); s=synchronize(4,e,p[e[:,1]]-p[e[:,0]],np.ones(4)); assert s['keep'].tolist()==[True,True,True,False]; assert s['size'].max()==3
    emit('PASS REGIONAL FULL SELFTEST',{})
def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--backbone',type=Path);p.add_argument('--out',type=Path);p.add_argument('--batch',type=int,default=10000);p.add_argument('--resume',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args();test()
    if a.selftest:return
    start=time.monotonic(); assert a.batch>0
    cat=a.backbone/'catalog.npz'; net=a.backbone/'medium_2000.npz'
    with np.load(cat) as z:c={k:z[k] for k in z.files}
    with np.load(net) as z:ids=z['catalog_ids']; e=z['edges'].astype(int)
    x=np.column_stack((c['x'][ids],c['y'][ids])); d=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1); typ=c['kind'][ids][e].sum(1).astype(int); bins=np.searchsorted(BINS[1:],d,side='left'); assert np.all(d<=2000) and len(np.unique(np.sort(e,axis=1),axis=0))==len(e)
    # Freeze observation files by size and mtime, plus code and index hashes.
    tiles=np.unique(c['tile'][ids].astype(int)); sources=[]
    for t in tiles:
        f=a.project/'frontend'/f'tile_{t:05d}'/'native/observations.h5'; st=f.stat();sources.append([int(t),st.st_size,st.st_mtime_ns])
    manifest=dict(project=str(a.project.resolve()),catalog=digest(cat),network=digest(net),batch=a.batch,sources=sources,code={str(f):digest(f) for f in [Path(__file__),Path(inspect.getfile(load)),Path(solver.__file__),Path(geodetic_arc.__file__),Path(inspect.getfile(synchronize))]})
    a.out.mkdir(parents=True,exist_ok=a.resume); mf=a.out/'manifest.json'
    if mf.exists(): assert a.resume and json.loads(mf.read_text())==manifest,'resume inputs changed'
    else: mf.write_text(json.dumps(manifest))
    ax,q=load(a.project,c,ids); emit('FULL_INPUT',dict(nodes=len(ids),arcs=len(e),seconds=time.monotonic()-start)); stations=json.loads((a.project/'plan.json').read_text())['stations']; reports={}
    # Fixed global node identity; batches only partition edges, not phase datum.
    for rep in ('linked','direct'):
        files=[]
        for lo in range(0,len(e),a.batch):
            hi=min(lo+a.batch,len(e)); f=a.out/f'{rep}_{lo:07d}.npz';files.append(f)
            if f.exists():
                with np.load(f) as z: assert np.array_equal(z['edges'],e[lo:hi]) and np.array_equal(z['dates'],ax.dates) and np.array_equal(z['pairs'],ax.pairs) and np.array_equal(z['train_mask'],ax.train)
                continue
            nodes,inv=np.unique(e[lo:hi],return_inverse=True); qq={k:v[nodes] for k,v in q.items()};qq['e']=inv.reshape(-1,2);qq['old']=np.zeros(hi-lo,bool)
            r=estimate(ax,qq,rep);save(f,**r,edges=e[lo:hi],dates=ax.dates,pairs=ax.pairs,train_mask=ax.train)
            emit('FULL_BATCH',dict(rep=rep,completed=hi,total=len(e),accepted=len(r['ids'])))
        idx=[];ks=[];quality=[];reasons=[];diags=[];params=[]
        for f in files:
            lo=int(f.stem.split('_')[-1]);
            with np.load(f) as z:
                idx.append(z['ids']+lo);ks.append(z['K']);quality.append(z['quality']);reasons.append(z['reason']);diags.append(z['diagnostics']);params.append(z['params'])
        idx,k,score,reason,diag,par=map(np.concatenate,(idx,ks,quality,reasons,diags,params));assert np.array_equal(idx,np.flatnonzero(reason==0)); ec=e[idx]
        s=synchronize(len(ids),ec,k,score); keep=np.zeros(len(e),bool);keep[idx]=s['keep']; candidate=reason==0
        before,_=summary(len(ids),e,candidate,x,stations);after,lab=summary(len(ids),e,keep,x,stations)
        report=dict(candidates=len(idx),kept=int(keep.sum()),conflict=int(s['conflict'].sum()),bridge=int(s['bridge'].sum()),candidate_graph=before,reliable_graph=after)
        for i in range(4):
            for j in range(3):
                m=(bins==i)&(typ==j); bad=m&(reason==5); scores=diag[bad,:,1][diag[bad,:,0]==5]; rms=diag[bad,:,2][diag[bad,:,0]==5];
                def quant(v):
                    v=v[np.isfinite(v)];return np.quantile(v,[.05,.5,.95]).tolist() if len(v) else []
                emit('FULL_SCALE',dict(rep=rep,range_m=BINS[i:i+2].tolist(),kind_pair=['PS-PS','PS-DS','DS-DS'][j],n=int(m.sum()),accepted=int((m&candidate).sum()),kept=int((m&keep).sum()),reason5=int(bad.sum()),reason5_score_p05_p50_p95=quant(scores),reason5_rms_p05_p50_p95=quant(rms)))
        save(a.out/f'{rep}_network.npz',catalog_ids=ids,edges=e,candidate_index=idx,K=k,quality=score,params=par,reason=reason,diagnostics=diag,keep=keep,conflict=s['conflict'],bridge=s['bridge'],component=lab,potential=s['potential'],dates=ax.dates,pairs=ax.pairs,train_mask=ax.train)
        reports[rep]=report;emit('FULL_NETWORK',dict(rep=rep,**report))
    result=dict(status='integer_network_not_physical_solution',nodes=len(ids),arcs=len(e),branches=reports,seconds=time.monotonic()-start);(a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_FULL_INTEGER',result)
if __name__=='__main__':main()
