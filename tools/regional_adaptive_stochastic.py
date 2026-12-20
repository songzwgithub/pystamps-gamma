#!/usr/bin/env python3
"""REG-05D3A: spatial crossfit, date-block audit, exploratory integer GLS."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import lsq_linear
TAU=2*np.pi

def wrap(x): return np.angle(np.exp(1j*x))
def emit(t,r): print('['+t+'] '+json.dumps(r,allow_nan=False),flush=True)
def fit(A,y,Q,robust=False):
    L=cholesky(Q,lower=True); B=solve_triangular(L,A,lower=True); scale=np.linalg.norm(B,axis=0)
    if np.any(scale<1e-10) or np.linalg.cond(B/scale)>1e4:return None
    h,v=np.meshgrid(np.arange(-50,51,5),np.arange(-150,151,10)); s=np.column_stack((h.ravel(),v.ravel())); p=np.zeros((len(s),A.shape[1]));p[:,:2]=s
    r=wrap(y-p@A.T); obj=np.sum(solve_triangular(L,r.T,lower=True)**2,axis=0);p=p[np.argsort(obj)[:12]]
    inv=np.linalg.pinv(B); yw=solve_triangular(L,y,lower=True)
    for _ in range(20):
        k=np.rint((p@A.T-y)/TAU); z=yw+TAU*solve_triangular(L,k.T,lower=True).T
        if robust:
            rr=z-p@B.T; w=np.minimum(1,1.345/np.maximum(abs(rr),1e-12));new=np.array([np.linalg.lstsq(B*np.sqrt(wi[:,None]),zi*np.sqrt(wi),rcond=None)[0] for wi,zi in zip(w,z)])
        else:new=z@inv.T
        if np.max(abs(new-p))<1e-7:p=new;break
        p=new
    bounds=np.array([50,150,40,40])[:A.shape[1]];ok=np.all(abs(p)<=bounds,axis=1);p=p[ok]
    if not len(p):return None
    k=np.rint((p@A.T-y)/TAU).astype(int);r=solve_triangular(L,(y+TAU*k-p@A.T).T,lower=True).T
    obj=np.sum(np.where(abs(r)<=1.345,r*r,2*1.345*abs(r)-1.345**2) if robust else r*r,axis=1)
    j=np.argmin(obj);other=np.any(k!=k[j],axis=1);gap=float(np.min(obj[other])-obj[j]) if other.any() else np.nan
    return p[j],k[j],gap

def calibrate(D,R):
    # Empirical residual second moments, regularized epoch variance proxy.
    count=np.isfinite(R).sum(0); good=count>=15
    m=np.divide(np.nansum(R**2,axis=0),count,out=np.zeros(len(D)),where=count>0)
    if good.sum()<10:raise RuntimeError('Insufficient calibration arcs')
    X=D[good]**2; base=max(float(np.median(m[good]))/2,.01);n=D.shape[1]
    lam=2.;v=lsq_linear(np.vstack((X,lam*np.eye(n))),np.r_[m[good],np.full(n,lam*base)],bounds=(base*.2,base*5)).x
    return v

def test():
    rng=np.random.default_rng(4);A=rng.normal(size=(40,2))*.05;p=np.array([10.,20.]);y=wrap(A@p);f=fit(A,y,np.eye(40));assert f is not None and np.max(abs(f[0]-p))<1e-6
    D=np.diff(np.eye(20),axis=0);v=calibrate(D,rng.normal(size=(100,19)));assert np.all(v>0);emit('PASS ADAPTIVE STOCHASTIC SELFTEST',{})

def main():
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--batch',type=int,default=250)
    for s in ('project','backbone','models','out'):p.add_argument('--'+s,type=Path)
    a=p.parse_args();test()
    if a.selftest:return
    from regional_backbone_integer import load
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.models/'models.npz') as z:e=z['edges'];ids=z['catalog_ids'];dates=z['dates'];pairs=z['pairs']
    with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
    xy=np.column_stack((c['x'][ids],c['y'][ids]));kind=c['kind'][ids].astype(int);typ=kind[e].sum(1);n=len(e);E=len(pairs)
    # Assign endpoints to spatial folds; discard boundary arcs from calibration and evaluation.
    block=np.floor(xy/5000).astype(int);fold=(block[:,0]+block[:,1])%2;af=fold[e[:,0]];inside=af==fold[e[:,1]]
    Y=np.full((n,2,E),np.nan);G=Y.copy();A=np.full((n,2,E,4),np.nan)
    for lo in range(0,n,a.batch):
        nodes,inv=np.unique(e[lo:lo+a.batch],return_inverse=True);ax,q=load(a.project,c,ids[nodes]);assert np.array_equal(ax.dates,dates) and np.array_equal(ax.pairs,pairs)
        d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in ax.dates]);t=(d-d[0]).astype(float)/365.2425;t-=t.mean();T=ax.D@np.column_stack((t,np.sin(TAU*t),np.cos(TAU*t)))/ax.factor_mm
        u,v=inv.reshape(-1,2).T;sl=slice(lo,lo+len(u));Y[sl]=np.angle(q['c'][v]*q['c'][u].conj());G[sl]=np.minimum(abs(q['c'][u]),abs(q['c'][v]));A[sl,:,:,0]=(q['H'][u]+q['H'][v])/2;A[sl,:,:,1:]=T
    D=np.asarray(ax.D);good=(G>=.35)&np.isfinite(Y)&np.isfinite(A).all(-1)
    # Two complementary date-block splits; no shared acquisition between train and audit.
    datefold=(np.arange(len(dates))//12)%2
    metrics=np.full((2,n,2,4,2,4),np.nan);params=np.full((2,n,2,4,2,4),np.nan);K=np.full((2,n,2,4,2,E),32767,np.int16);variance=np.full((2,2,len(dates)),np.nan)
    for split in range(2):
        tr=np.all(datefold[pairs]==split,axis=1);au=np.all(datefold[pairs]!=split,axis=1);assert not set(pairs[tr].ravel())&set(pairs[au].ravel());emit('STOCHASTIC_SPLIT',dict(split=split,train=int(tr.sum()),audit=int(au.sum()),spatial_inside=int(inside.sum())))
        for f in range(2):
            cal=np.flatnonzero(inside&(af!=f)&(np.arange(n)%2==1)&(typ==0));R=np.full((len(cal),E),np.nan)
            for j,i in enumerate(cal):
                m=tr&good[i,0];B=A[i,0,m];y=Y[i,0,m]
                if m.sum()<20:continue
                F=fit(B,y,.125*(D[m]@D[m].T)+.01*np.eye(m.sum()))
                if F is not None:R[j,m]=wrap(y-B@F[0])
            v=calibrate(D[tr],R[:,tr]);variance[split,f]=v;emit('STOCHASTIC_CAL',dict(split=split,fold=f,controls=len(cal),variance_min=float(v.min()),variance_max=float(v.max())))
            for i in np.flatnonzero(inside&(af==f)):
                for b in range(1 if typ[i]==0 else 2):
                    m=tr&good[i,b];h=au&good[i,b]
                    if m.sum()<20 or h.sum()<8:continue
                    dm=D[m];g=G[i,b,m];q0=.125*(dm@dm.T)+.01*np.eye(m.sum());q1=(dm*v)@dm.T+.01*np.eye(m.sum());noise=.02*np.clip((1-g*g)/np.maximum(g*g,.01),0,8);q2=q1+np.diag(noise)
                    for model,k in enumerate((2,4)):
                        B=A[i,b,m,:k];y=Y[i,b,m]
                        for w,Q in enumerate((q0,q1,q2,q2)):
                            F=fit(B,y,Q,w==3)
                            if F is None:continue
                            par,ki,gap=F;rr=wrap(Y[i,b,h]-A[i,b,h,:k]@par);metrics[split,i,model,w,b]=[np.sqrt(np.mean(rr**2)),np.mean(np.cos(rr)),np.mean(np.cos(y-B@par)),gap];params[split,i,model,w,b,:k]=par;K[split,i,model,w,b,m]=ki
                if typ[i]==0:
                    metrics[split,i,:,: ,1]=metrics[split,i,:,:,0];params[split,i,:,:,1]=params[split,i,:,:,0];K[split,i,:,:,1]=K[split,i,:,:,0]
    reports=[]
    for split in range(2):
        for model in range(2):
            for group in range(2):
                for w in range(4):
                    z=metrics[split,:,model,w];base=metrics[split,:,model,0];ok=(np.arange(n)%2==group)&np.isfinite(z[:,:,:3]).all((1,2))&np.isfinite(base[:,:,:3]).all((1,2));r=z[ok,:,0].mean(1);br=base[ok,:,0].mean(1);same=np.all(K[split,ok,model,w]==K[split,ok,model,0],axis=(1,2));rec=dict(split=split,model='M'+str(model),group=['failed','control'][group],weight='W'+str(w),n=int(ok.sum()),rms=float(np.median(r)) if len(r) else None,baseline_rms=float(np.median(br)) if len(r) else None,audit_pass=int((z[ok,:,1].min(1)>=.85).sum()),same_train_integer=int(same.sum()));reports.append(rec);emit('STOCHASTIC_RESULT',rec)
    np.savez_compressed(a.out/'stochastic.npz',edges=e,catalog_ids=ids,dates=dates,pairs=pairs,datefold=datefold,spatial_fold=af,inside=inside,kind_pair=typ,metrics=metrics,parameters=params,integers=K,epoch_variance=variance)
    result=dict(status='exploratory_gls_not_certified_ils',seconds=time.monotonic()-start,reports=reports);(a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));emit('REG_ADAPTIVE_STOCHASTIC',dict(seconds=result['seconds'],status=result['status']))
if __name__=='__main__':main()
