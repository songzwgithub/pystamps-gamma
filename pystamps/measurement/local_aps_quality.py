"""Empirical control weights and internal APS acceptance diagnostics."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

def stat(x):
 x=np.asarray(x); x=x[np.isfinite(x)]; return {'n':int(x.size),'median':float(np.median(x)),'rms':float(np.sqrt(np.mean(x*x)))} if x.size else {'n':0}

def model(r,p,k):
 n,s,a=p; z=r/a
 f={'exp':lambda:1-np.exp(-z),'spherical':lambda:1-1.5*np.maximum(1-z,0)+.5*np.maximum(1-z,0)**3,'matern32':lambda:1-(1+np.sqrt(3)*z)*np.exp(-np.sqrt(3)*z)}[k]()
 return n+s*f

def variogram(xy,y):
 if len(y)<10:return {}
 d=pdist(xy); g=pdist(y,'sqeuclidean')/(2*y.shape[1]); hi=np.quantile(d,.8); edges=np.linspace(0,hi,21); rows=[]
 for l,h in zip(edges[:-1],edges[1:]):
  m=(d>=l)&(d<h)&(d>0)
  if m.sum()>=20:rows.append([float(d[m].mean()),float(g[m].mean()),int(m.sum())])
 if len(rows)<5:return {'bins':rows}
 r,v,c=np.array(rows).T; scale=max(v.max(),1e-12); fits={}
 for k in ('exp','spherical','matern32'):
  q=least_squares(lambda p:(model(r,p,k)-v)/scale,[scale*.1,scale*.9,hi/3],bounds=([0,0,max(hi/1000,1e-6)],[scale*10,scale*10,hi*10]))
  fits[k]={'nugget_mm2':float(q.x[0]),'partial_sill_mm2':float(q.x[1]),'scale_m':float(q.x[2]),'bin_rmse_mm2':float(np.sqrt(np.mean((model(r,q.x,k)-v)**2))),'range_at_bound':bool(q.x[2]>.99*hi*10)}
 return {'bins':rows,'fits':fits}

def diagnostics(Y,xy,kind,dates,phase,sel,eligible):
 days=(dates-dates[0]).astype(float); t=days/365.2425; B=np.column_stack([np.ones(len(t)),t,t*t,np.sin(2*np.pi*t),np.cos(2*np.pi*t)])
 R=Y-(Y@np.linalg.pinv(B).T)@B.T; avg=R.mean(1); diff=(R[:,0]-R[:,1])/2
 groups={}; weights=np.zeros(len(Y)); coverage=np.isfinite(phase[:,:,sel]).mean((1,2)); z=phase[:,:,sel]; count=np.isfinite(z).sum((1,2)); err=np.sqrt(np.divide(np.nansum(z*z,axis=(1,2)),count,out=np.full(len(Y),np.nan),where=count>0))
 for name,k in [('ps',0),('ds',1)]:
  m=kind==k; a=R[m,0]; b=R[m,1]; den=np.sqrt(np.sum(a*a,1)*np.sum(b*b,1)); corr=np.divide(np.sum(a*b,1),den,out=np.full(len(a),np.nan),where=den>0)
  valid=m&eligible&(coverage>=.5)&np.isfinite(err); floor=max(float(np.median(err[valid]))*.5,.1) if valid.any() else .1
  weights[valid]=coverage[valid]/np.maximum(err[valid],floor)**2
  if valid.any():weights[valid]/=np.median(weights[valid]); weights[valid]=np.clip(weights[valid],.1,4)
  lag=[]; ii,jj=np.triu_indices(len(t),1); dt=days[jj]-days[ii]; V=avg[m]; denom=np.mean(V*V)
  for lo,hi in zip([0,15,30,60,90,180],[15,30,60,90,180,365]):
   q=(dt>=lo)&(dt<hi)
   if q.any() and denom>0:lag.append({'days':[lo,hi],'pairs':int(q.sum()),'normalized_covariance':float(np.mean(V[:,ii[q]]*V[:,jj[q]])/denom)})
  groups[name]={'points':int(m.sum()),'support_residual_correlation':stat(corr),'mean_residual_mm':stat(avg[m]),'half_difference_mm':stat(diff[m]),'mean_variogram':variogram(xy[m],avg[m]),'difference_variogram':variogram(xy[m],diff[m]),'temporal_covariance':lag,'controls':int(valid.sum()),'selection_phase_rms_rad':stat(err[m]),'weights':stat(weights[valid])}
 return groups,weights

def pairs(xy,kind,k):
    ids=np.flatnonzero(kind==k) if k in (0,1) else np.arange(len(xy))
    if len(ids)<2:return np.empty((0,2),int)
    dst,idx=cKDTree(xy[ids]).query(xy[ids],k=min(9,len(ids)))
    a=np.broadcast_to(ids[:,None],idx.shape).ravel(); b=ids[idx].ravel(); d=dst.ravel()
    m=(a!=b)&(d>0)&np.isfinite(d)
    if k==2:m &= kind[a]!=kind[b]
    return np.unique(np.sort(np.column_stack([a[m],b[m]]),axis=1),axis=0)

def audit(xy,kind,fold,fields):
    result={}
    for k,name in enumerate(('ps','ds','mixed')):
        a,b=pairs(xy,kind,k).T; dist=np.linalg.norm(xy[a]-xy[b],axis=1); cross=fold[a]!=fold[b]
        vals={key:np.sqrt(np.mean((v[a]-v[b])**2,axis=1)) for key,v in fields.items()}
        def summarize(m):
            return {key:dict(cross=stat(v[m&cross]),within=stat(v[m&~cross])) for key,v in vals.items()}
        bins=[]
        if cross.any():
            edges=np.unique(np.quantile(dist[cross],[0,.25,.5,.75,1]))
            for j in range(len(edges)-1):
                m=(dist>=edges[j])&((dist<=edges[j+1]) if j==len(edges)-2 else (dist<edges[j+1]))
                bins.append(dict(distance_m=[float(edges[j]),float(edges[j+1])],metrics=summarize(m)))
        result[name]=dict(overall=summarize(np.ones(len(a),bool)),bins=bins)
    return result

def evaluate(xy,keys,fold,dates,raw,base,screen,corrected,report):
    n,T=len(xy),len(dates)
    assert raw.shape==corrected.shape==(n,2,T) and base.shape==screen.shape==(n,T)
    assert all(np.isfinite(v).all() for v in (raw,base,screen,corrected,xy))
    identity=float(np.max(abs(raw-screen[:,None,:]-corrected)))
    t=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates.astype('U8')]); t=(t-t[0]).astype(float)/365.2425
    B=np.column_stack([np.ones(T),t,t*t,np.sin(2*np.pi*t),np.cos(2*np.pi*t)]); assert np.linalg.matrix_rank(B)==5; P=np.linalg.pinv(B)
    pre=raw.mean(1); old=pre-base; new=corrected.mean(1)
    w=t-t.mean(); w/=w@w
    protected=float(np.max(abs(screen@P.T)[:,1:])); rate=float(np.max(abs((new-pre)@w))); split=float(np.max(abs((raw[:,0]-raw[:,1])-(corrected[:,0]-corrected[:,1]))))
    fields=dict(r66=pre,r67=old,r71=new,screen67=base,screen71=screen)
    for name,v in list(fields.items())[:3]:fields[name+'_residual']=v-(v@P.T)@B.T
    pair=audit(xy,keys[:,2],fold,fields)
    chosen=report.get('chosen'); accepted=report['status']=='R71_candidate'; groups=('all','ps','ds')
    audit_ratios={k:[report['baseline_audit'][k]['ratio'],report['candidate_audit'][k]['ratio']] for k in groups} if accepted else None
    risks={mode:{k:chosen[mode+'_risk'][k] for k in groups} for mode in ('block','loo')} if accepted else None
    risk_ok=bool(risks and all(v['scenarios']==36 and v['rms_fraction']<=.2 and v['projection_abs_fraction']<=.1 for g in risks.values() for v in g.values()))
    audit_ok=bool(audit_ratios and all(b<=a and b<=1 for a,b in audit_ratios.values()))
    numeric_ok=max(identity,protected,rate,split)<1e-7
    compact={k:{f:[v['cross']['rms'],v['within']['rms']] for f,v in g['overall'].items() if f in ('screen67','screen71','r67_residual','r71_residual')} for k,g in pair.items()}
    return dict(points=n,dates=T,numeric_ok=numeric_ok,identity_mm=identity,protected_max=protected,rate_change_mm_yr=rate,split_change_mm=split,selected=accepted,stored_audit_ok=audit_ok,stored_injection_ok=risk_ok,audit_ratios=audit_ratios,injection=risks,pair_summary=compact,pairs=pair,external_accuracy='not_evaluated',audit_scope='edge residual diagnostic; APS uses full epoch series; not independent temporal holdout',status='internal_checks_pass' if numeric_ok and audit_ok and risk_ok else 'review_required')

def audit_selftest():
    n=24; T=84; xy=np.column_stack([np.arange(n)*10,np.zeros(n)]); keys=np.column_stack([xy,np.arange(n)%2]); fold=np.arange(n)//12
    dates=np.array([s.replace('-','') for s in np.datetime_as_string(np.datetime64('2018-01-01')+np.arange(T)*np.timedelta64(12,'D'),unit='D')],dtype='S8'); raw=np.zeros((n,2,T)); screen=np.zeros((n,T)); report=dict(status='retain_R67')
    r=evaluate(xy,keys,fold,dates,raw,screen,screen,raw,report); assert r['numeric_ok'] and r['status']=='review_required'
    print('[PASS R72 SELFTEST]',flush=True)
