#!/usr/bin/env python3
"""Component-relative physical inversion and bounded spatial cross-fit APS pilot.
Uses existing synchronized Linked potentials; never changes integer solutions.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import h5py
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from regional_backbone_integer import load

def emit(tag,**kw): print('['+tag+'] '+json.dumps(kw,allow_nan=False),flush=True)
def physical(ax,q,p,ref):
    tr=ax.train; D=ax.D[tr]; adj=np.flatnonzero(np.diff(ax.pairs[tr],axis=1).ravel()==1)
    assert len(adj)==ax.T-1
    R=D[:,1:]@np.linalg.inv(D[adj,1:]); f=ax.factor_mm
    phi=np.angle(ax.edges_from_epoch(q['ep']))[:,:,tr]
    y=phi-phi[ref]+2*np.pi*(p-p[ref]); err=np.max(abs(y-y[:,:,adj]@R.T),axis=(1,2))
    total=np.concatenate([np.zeros((*y.shape[:2],1)),np.cumsum(y[:,:,adj],axis=-1)],axis=-1)*f
    he,geom=ax.height_epoch(q['H']); he*=f
    days=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in ax.dates]); t=(days-days[0]).astype(float)/365.2425
    # Conditional zero residual height at the component reference; epoch covariance proxy.
    tc=t-t.mean(); hc=he-he.mean(-1,keepdims=True); yc=total-total.mean(-1,keepdims=True)
    hp=hc-(hc@tc)[...,None]*tc/(tc@tc); den=np.sum(hp*hp,axis=-1)
    h=np.divide(np.sum(hp*yc,axis=-1),den,out=np.full(den.shape,np.nan),where=den>1e-8)
    h[ref]=0.; valid=(err<1e-4)&np.isfinite(h).all(1)&(abs(h)<=50).all(1)&(geom<.01).all(1)
    cond=total-he*h[...,None]; B=np.column_stack([np.ones(len(t)),t,t*t,np.sin(2*np.pi*t),np.cos(2*np.pi*t)])
    P=np.eye(len(t))-B@np.linalg.pinv(B); K=np.exp(-.5*((t[:,None]-t[None,:])*365.2425/45)**2); K/=K.sum(1,keepdims=True)
    HP=P@(np.eye(len(t))-K.T)@P
    return total,cond,h,valid,B,HP,t

def screen(x,Y,control,weight,ref,cap):
    n=len(x); out=np.zeros_like(Y); done=np.zeros(n,bool); span=float(np.ptp(x,axis=0).max())
    if span<=0:return out,done
    fold=np.minimum(((x-x.min(0))/np.maximum(np.ptp(x,axis=0),1e-6)*3).astype(int),2)@np.array([1,3])
    for k in np.unique(fold):
        te=np.flatnonzero(fold==k); tr=np.flatnonzero(control&(fold!=k))
        if len(tr)<24:continue
        # Spatially distributed deterministic control cap; one representative per cell first.
        cell=np.floor((x[tr]-x.min(0))/max(span/np.sqrt(cap),1)).astype(int)
        order=np.argsort(-weight[tr],kind='stable'); _,ix=np.unique(cell[order],axis=0,return_index=True); tr=tr[order[ix]]
        if len(tr)>cap:tr=tr[np.linspace(0,len(tr)-1,cap,dtype=int)]
        if len(tr)<24:continue
        a=x[tr]; F=np.column_stack([np.ones(len(a)),(a-a.mean(0))/span]); C=np.exp(-cdist(a,a)/(.8*span)); C.flat[::len(a)+1]+=.15/np.maximum(weight[tr],.05)
        cf=cho_factor(C); U=cho_solve(cf,F); M=np.linalg.pinv(F.T@U); beta=M@U.T@Y[tr]; resid=cho_solve(cf,Y[tr]-F@beta)
        def pred(b):return np.column_stack([np.ones(len(b)),(b-a.mean(0))/span])@beta+np.exp(-cdist(b,a)/(.8*span))@resid
        root=pred(x[ref:ref+1]);
        for lo in range(0,len(te),2048):
            j=te[lo:lo+2048];out[j]=.15*(pred(x[j])-root);done[j]=True
    out-=out[:,:1];out[ref]=0
    return out,done

def main():
    p=argparse.ArgumentParser();
    for k in ('project','backbone','dense','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--controls',type=int,default=512);a=p.parse_args();start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    with np.load(a.dense/'linked_stage3.npz') as z:ids=z['catalog_ids'];lab=z['component'];pot=z['potential'];dates=z['dates'];pairs=z['pairs'];train=z['train_mask']
    with np.load(a.backbone/'catalog.npz') as z:c={k:z[k] for k in z.files}
    x=np.column_stack([c['x'][ids],c['y'][ids]]);kind=c['kind'][ids].astype(int);adi=c['adi'][ids];labels,counts=np.unique(lab,return_counts=True); order=np.argsort(lab,kind='stable'); cuts=np.r_[0,np.cumsum(counts)]; reports=[]
    ax,allq=load(a.project,c,ids);assert np.array_equal(ax.dates,dates) and np.array_equal(ax.pairs,pairs) and np.array_equal(ax.train,train)
    emit('PHYSICAL_INPUT',points=len(ids),dates=len(dates))
    with h5py.File(a.out/'regional_physical.h5','w') as h:
        h.attrs['status']='incomplete';h.attrs['datum']='independent component; conditional reference height zero';h.attrs['aps']='R71-inspired bounded crossfit, not original R71 gate';h.create_dataset('dates',data=dates.astype('S8'));h.create_dataset('pairs',data=pairs);h.create_dataset('catalog_ids',data=ids);h.create_dataset('xy_m',data=x);h.create_dataset('component',data=lab);h.create_dataset('kind',data=kind)
        n=len(ids);T=len(dates); ds={k:h.create_dataset(k,shape=shape,dtype=dtype,fillvalue=fill,chunks=True,compression='lzf') for k,shape,dtype,fill in [('total_los_mm',(n,2,T),'f4',np.nan),('conditional_los_mm',(n,2,T),'f4',np.nan),('corrected_los_mm',(n,2,T),'f4',np.nan),('screen_mm',(n,T),'f4',0),('height_m',(n,2),'f4',np.nan),('rate_mm_yr',(n,),'f4',np.nan),('reference_index',(n,),'i8',-1),('valid',(n,),'?',False),('aps_applied',(n,),'?',False)]}
        for j in np.argsort(-counts):
            if counts[j]<2:continue
            ix=np.sort(order[cuts[j]:cuts[j+1]]); ps=(kind[ix]==0)&np.isfinite(adi[ix]); ref=int(np.argmin(np.where(ps,adi[ix],np.inf))) if ps.any() else 0
            q={k:v[ix] for k,v in allq.items()}
            total,Y,hh,valid,B,HP,t=physical(ax,q,pot[ix],ref); h.attrs['factor_mm']=ax.factor_mm
            control=valid&ps&(adi[ix]<=.2); values=np.where(valid[:,None],Y.mean(1)@HP,0); S,done=screen(x[ix],values,control,np.clip(1-adi[ix],.05,1),ref,a.controls) if control.sum()>=24 else (np.zeros_like(values),np.zeros(len(ix),bool))
            # Evaluate spatial crossfit against raw Direct phase relative to same root, after protected physical model.
            raw=np.angle(q['c']*q['c'][ref].conj()); pred=(total-Y+Y@np.linalg.pinv(B).T@B.T)@ax.D.T/ax.factor_mm
            before=np.angle(np.exp(1j*(raw-pred))); after=np.angle(np.exp(1j*(before-(S@ax.D.T/ax.factor_mm)[:,None,:]))); m=valid&done; m[ref]=False
            ratios=[]
            for group in (m,m&(kind[ix]==0),m&(kind[ix]==1)):
                aa=before[group][:,:,~train];bb=after[group][:,:,~train];ok=np.isfinite(aa)&np.isfinite(bb);den=np.sum(aa[ok]**2);ratios.append(float(np.sqrt(np.sum(bb[ok]**2)/den)) if den>0 else None)
            accept=bool(done[valid].all() and m.sum()>=24 and ratios[0] is not None and ratios[0]<=.98 and all(r is None or r<=1.01 for r in ratios[1:])); applied=S if accept else np.zeros_like(S); corrected=Y-applied[:,None,:]; tc=t-t.mean(); rate=corrected.mean(1)@tc/(tc@tc)
            for k,v in [('total_los_mm',total),('conditional_los_mm',Y),('corrected_los_mm',corrected),('height_m',hh),('rate_mm_yr',rate)]:ds[k][ix]=np.where(valid.reshape((-1,)+(1,)*(v.ndim-1)),v,np.nan)
            ds['screen_mm'][ix]=applied;ds['reference_index'][ix]=ix[ref];ds['valid'][ix]=valid;ds['aps_applied'][ix]=valid&accept
            rec=dict(component=int(labels[j]),points=len(ix),valid=int(valid.sum()),controls=int(control.sum()),aps_applied=int(valid.sum()) if accept else 0,raw_holdout_ratio=ratios,reference=int(ix[ref]));reports.append(rec)
            if len(ix)>=1000:emit('PHYSICAL_COMPONENT',**rec)
        h.attrs['status']='complete_component_relative';h.flush()
    result=dict(points=len(ids),valid=sum(r['valid'] for r in reports),aps_applied=sum(r['aps_applied'] for r in reports),components=len(reports),seconds=time.monotonic()-start);(a.out/'summary.json').write_text(json.dumps(dict(result=result,components=reports),indent=2));emit('REG_PHYSICAL_APS',**result)
if __name__=='__main__':main()
