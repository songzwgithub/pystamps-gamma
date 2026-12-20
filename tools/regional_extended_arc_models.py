#!/usr/bin/env python3
"""REG-05D2A exploratory wrapped-phase model comparison, not production ILS."""
import argparse,json,time
from pathlib import Path
import numpy as np
from regional_backbone_integer import load
TAU=2*np.pi
MODELS={'M0':[0,1],'M1':[0,1,2,3],'M2':[0,1,4],'M3':[0,1,2,3,4]}
def wrap(x):return np.angle(np.exp(1j*x))
def emit(tag,x):print('['+tag+'] '+json.dumps(x),flush=True)
def fit(A,y,cols,seeds):
    B=A[:,cols];scale=np.linalg.norm(B,axis=0); C=B/np.maximum(scale,1e-12); cond=np.linalg.cond(C)
    if not np.isfinite(cond) or cond>1e4:return None
    p=np.zeros((len(seeds),len(cols)));p[:,:2]=seeds
    inv=np.linalg.pinv(B)
    for _ in range(20):
        lift=y+TAU*np.rint((p@B.T-y)/TAU);new=lift@inv.T
        if np.max(abs(new-p))<1e-7:p=new;break
        p=new
    bounds=np.array([50,150,40,40,40])[cols];ok=np.all(abs(p)<=bounds,axis=1)
    if not ok.any():return None
    score=np.mean(np.cos(y-p@B.T),axis=1);score[~ok]=-np.inf;j=np.argmax(score);out=np.zeros(5);out[cols]=p[j];return out,float(score[j]),float(cond)
def seeds(A,y):
    h,v=np.meshgrid(np.arange(-50,51,5),np.arange(-150,151,10));p=np.column_stack((h.ravel(),v.ravel()));s=np.mean(np.cos(y-p@A[:,:2].T),axis=1);return p[np.argsort(-s)[:12]]
def match(f,c,xy,kind,n):
    rng=np.random.default_rng(20261219);out=[];used=set();ce=c[:,:2].astype(int);cm=xy[ce].mean(1);ct=kind[ce].sum(1);cd=c[:,5]
    for i in rng.permutation(len(f)):
        e=f[i,:2].astype(int);d=f[i,5];m=xy[e].mean(0);typ=kind[e].sum();ix=np.flatnonzero((ct==typ)&(abs(cd-d)<=max(10,.2*d))&(np.linalg.norm(cm-m,axis=1)<=3000));ix=[j for j in ix if j not in used]
        if not ix:continue
        j=min(ix,key=lambda j:np.linalg.norm(cm[j]-m)/3000+abs(cd[j]-d)/max(10,.2*d));used.add(j);out.append((i,j))
        if len(out)>=n:break
    return np.asarray(out,int).reshape(-1,2)
def test():
    t=np.linspace(0,3,84);A=np.column_stack((np.sin(t*13)*.08,t/4,np.sin(t*6.28)/4,np.cos(t*6.28)/4,t*t/4));p=np.array([5,2,1,-1,.5]);r=fit(A,wrap(A@p),MODELS['M3'],np.array([[5,2]]));assert r and np.max(abs(r[0]-p))<1e-6;emit('PASS EXTENDED MODEL SELFTEST',{})
def main():
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--pairs',type=int,default=1000);p.add_argument('--batch',type=int,default=250)
    for k in ('project','backbone','diagnosis','out'):p.add_argument('--'+k,type=Path)
    a=p.parse_args();test()
    if a.selftest:return
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.diagnosis/'boundary_samples.npz') as z:f=z['failed'];c=z['controls'];ids=z['catalog_ids'];xy=z['xy_m']
    with np.load(a.backbone/'catalog.npz') as z:cat={k:z[k] for k in z.files}
    kind=cat['kind'][ids];m=match(f,c,xy,kind,a.pairs);assert len(m)>0;rows=np.stack((f[m[:,0]],c[m[:,1]]),axis=1).reshape(-1,f.shape[1]);e=rows[:,:2].astype(int);emit('EXTENDED_PLAN',dict(matched_pairs=len(m),arcs=len(e),max_match_distance_m=3000))
    results=[];params=[];integers=[];axis=None
    for lo in range(0,len(e),a.batch):
        ee=e[lo:lo+a.batch];nodes,inv=np.unique(ee,return_inverse=True);ax,q=load(a.project,cat,ids[nodes]);ee=inv.reshape(-1,2)
        if axis is None:axis=ax
        else:axis.match(ax)
        d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in ax.dates]);t=(d-d[0]).astype(float)/365.2425;t=t-t.mean();T=ax.D@np.column_stack((t,np.sin(TAU*t),np.cos(TAU*t),t*t))/ax.factor_mm
        tr=ax.train.copy();audit=~tr;assert audit.sum()>0
        linked=np.angle(ax.edges_from_epoch(q['ep']));raw=np.angle(q['c']);adj=np.flatnonzero((ax.pairs[:,1]-ax.pairs[:,0]==1)&tr);assert len(adj)==ax.T-1
        for j,(u,v) in enumerate(ee):
            rr=np.full((4,2,4),np.nan);pp=np.full((4,2,5),np.nan);kk=np.zeros((4,2,len(adj)),np.int32)
            for b in range(2):
                A=np.column_stack(((q['H'][u,b]+q['H'][v,b])/2,T));y=wrap(linked[v,b]-linked[u,b]);yr=wrap(raw[v,b]-raw[u,b]);good=np.minimum(abs(q['c'][u,b]),abs(q['c'][v,b]))>=.35;train=tr&good;hold=audit&good
                if train.sum()<20 or hold.sum()<8 or not np.isfinite(A).all() or not np.isfinite(y[train]).all() or not np.isfinite(yr[hold]).all():continue
                ss=seeds(A[train],y[train]);
                for k,cols in enumerate(MODELS.values()):
                    r=fit(A[train],y[train],cols,ss)
                    if r is None:continue
                    par,score,cond=r;pred=A@par;pp[k,b]=par;rr[k,b]=[score,np.sqrt(np.mean(wrap(yr[hold]-pred[hold])**2)),cond,hold.sum()];kk[k,b]=np.rint((pred[adj]-(linked[v,b]-linked[u,b])[adj])/TAU).astype(np.int32)
            results.append(rr);params.append(pp);integers.append(kk)
        emit('EXTENDED_BATCH',dict(completed=min(lo+a.batch,len(e)),total=len(e)))
    r=np.array(results);p=np.array(params);k=np.array(integers);np.savez_compressed(a.out/'models.npz',edges=e,catalog_ids=ids,matched_indices=m,metrics=r,parameters=p,adjacent_integer=k,dates=axis.dates,pairs=axis.pairs,train_mask=axis.train)
    reports=[]
    for group in range(2):
        for i,name in enumerate(MODELS):
            z=r[group::2,i];base=r[group::2,0];ok=np.isfinite(z).all((1,2))&np.isfinite(base).all((1,2));score=z[ok,:,0].min(1);rms=z[ok,:,1].mean(1);br=base[ok,:,1].mean(1);rec=dict(group=['failed','control'][group],model=name,n=int(ok.sum()),score_pass=int((score>=.85).sum()),median_audit_rms=float(np.median(rms)) if len(rms) else None,median_baseline_rms=float(np.median(br)) if len(br) else None,improved_10pct=int((rms<=.9*br).sum()),degraded_10pct=int((rms>1.1*br).sum()),same_adjacent_integer=int(np.all(k[group::2,i][ok]==k[group::2,0][ok],axis=(1,2)).sum()));reports.append(rec);emit('EXTENDED_MODEL',rec)
    result=dict(status='exploratory_wrapped_fit_not_certified_integer_solution',matched_pairs=len(m),seconds=time.monotonic()-start,reports=reports);(a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_EXTENDED_MODELS',dict(matched_pairs=len(m),seconds=result['seconds'],status=result['status']))
if __name__=='__main__':main()
