#!/usr/bin/env python3
"""REG-05D2B: direct-training residual structure, not an APS covariance estimator."""
import argparse,json,time,csv
from pathlib import Path
import numpy as np
from regional_backbone_integer import load
from regional_extended_arc_models import fit,seeds,wrap,MODELS
BINS=np.array([0,20,50,100,200,300,500,1000,2000,5000,np.inf])
def emit(t,r):print('['+t+'] '+json.dumps(r,allow_nan=False),flush=True)
def med(x):
 x=np.asarray(x);x=x[np.isfinite(x)];return float(np.median(x)) if len(x) else None
def metrics(r):
 # common/difference only on identical valid observations; circular midpoint
 a,b=r;delta=wrap(a-b);common=wrap(b+delta/2);diff=delta/2
 return [np.sqrt(np.mean(a*a)),np.sqrt(np.mean(b*b)),np.mean(common**2)/2,np.mean(diff**2)/2,float(np.mean(np.cos(delta)))]
def test():
 r=np.array([[.2,.4],[.2,.4]]);m=metrics(r);assert abs(m[2]-.05)<1e-12 and m[3]<1e-12
 assert metrics(np.array([[3.13],[-3.13]]))[3]<.001
 emit('PASS SPATIAL RESIDUAL SELFTEST',{})
def main():
 p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--batch',type=int,default=250)
 for k in ('project','backbone','models','out'):p.add_argument('--'+k,type=Path)
 a=p.parse_args();test()
 if a.selftest:return
 start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
 with np.load(a.models/'models.npz') as z:e=z['edges'];ids=z['catalog_ids'];dates=z['dates'];pairs=z['pairs'];train=z['train_mask'];old=z['parameters'][:,1];oldmetrics=z['metrics'][:,1]
 with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
 xy=np.column_stack((c['x'][ids],c['y'][ids]));kind=c['kind'][ids].astype(int);dist=np.linalg.norm(xy[e[:,0]]-xy[e[:,1]],axis=1);typ=kind[e].sum(1);group=np.arange(len(e))%2
 residual=np.full((len(e),2,len(pairs)),np.nan,np.float32);linked_res=residual.copy();par=np.full((len(e),2,5),np.nan);score=np.full((len(e),2),np.nan)
 for lo in range(0,len(e),a.batch):
  ee=e[lo:lo+a.batch];nodes,inv=np.unique(ee,return_inverse=True);ax,q=load(a.project,c,ids[nodes]);assert np.array_equal(ax.dates,dates) and np.array_equal(ax.pairs,pairs) and np.array_equal(ax.train,train)
  d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in ax.dates]);t=(d-d[0]).astype(float)/365.2425;t-=t.mean();T=ax.D@np.column_stack((t,np.sin(2*np.pi*t),np.cos(2*np.pi*t),t*t))/ax.factor_mm
  for j,(u,v) in enumerate(inv.reshape(-1,2)):
   i=lo+j
   for b in range(2):
    A=np.column_stack(((q['H'][u,b]+q['H'][v,b])/2,T));y=np.angle(q['c'][v,b]*q['c'][u,b].conj());good=(np.minimum(abs(q['c'][u,b]),abs(q['c'][v,b]))>=.35)&np.isfinite(y)&np.isfinite(A).all(1);tr=good&train;au=good&~train
    if tr.sum()<20 or au.sum()<8:continue
    f=fit(A[tr],y[tr],MODELS['M1'],seeds(A[tr],y[tr]))
    if f is not None:
     par[i,b],score[i,b],_=f;residual[i,b,au]=wrap(y[au]-A[au]@par[i,b])
    if np.isfinite(old[i,b]).all():linked_res[i,b,au]=wrap(y[au]-A[au]@old[i,b])
  emit('SPATIAL_BATCH',dict(completed=min(lo+a.batch,len(e)),total=len(e)))
 rows=[]
 for i in range(len(e)):
  ok=np.isfinite(residual[i]).all(0)&np.isfinite(linked_res[i]).all(0)
  if ok.sum()<8:continue
  m=metrics(residual[i][:,ok]);l=metrics(linked_res[i][:,ok]);rows.append(dict(index=i,group=['failed','control'][group[i]],kind=['PS-PS','PS-DS','DS-DS'][typ[i]],distance_m=float(dist[i]),audit_n=int(ok.sum()),direct_rms=float(np.mean(m[:2])),linked_rms=float(np.mean(l[:2])),common_half_square=float(m[2]),diff_half_square=float(m[3]),support_cos=float(m[4]),score=float(score[i].min())))
 if not rows:raise RuntimeError('No common valid audit samples')
 with (a.out/'arc_metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 reports=[]
 for g in ('failed','control'):
  for k in ('PS-PS','PS-DS','DS-DS'):
   for lo,hi in zip(BINS[:-1],BINS[1:]):
    z=[r for r in rows if r['group']==g and r['kind']==k and lo<=r['distance_m']<hi]
    if not z:continue
    rec=dict(group=g,kind=k,range_m=[float(lo),float(hi) if np.isfinite(hi) else None],n=len(z),**{v:med([r[v] for r in z]) for v in ('direct_rms','linked_rms','common_half_square','diff_half_square','support_cos')});reports.append(rec)
  z=[r for r in rows if r['group']==g];emit('SPATIAL_GROUP',dict(group=g,n=len(z),direct_rms=med([r['direct_rms'] for r in z]),linked_rms=med([r['linked_rms'] for r in z]),score_pass=sum(r['score']>=.85 for r in z)))
 # audit epoch-pair spatial common residual concentration, not temporal independence
 epoch=[]
 for j in np.flatnonzero(~train):
  for g in range(2):
   r=residual[group==g,:,j];ok=np.isfinite(r).all(1);r=r[ok];epoch.append(dict(pair_index=int(j),group=['failed','control'][g],n=len(r),rms=float(np.sqrt(np.mean(r*r))) if len(r) else None))
 np.savez_compressed(a.out/'residuals.npz',edges=e,catalog_ids=ids,dates=dates,pairs=pairs,train_mask=train,direct_residual=residual,linked_residual=linked_res,parameters=par,score=score,distance_m=dist,kind_pair=typ)
 result=dict(status='wrapped_residual_diagnostic_not_aps_covariance',n=len(rows),seconds=time.monotonic()-start,strata=reports,audit_pairs=epoch);(a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));emit('REG_SPATIAL_RESIDUAL',dict(n=len(rows),seconds=result['seconds'],strata=len(reports),status=result['status']))
if __name__=='__main__':main()
