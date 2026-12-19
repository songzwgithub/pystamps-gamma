"""Independent PS seed and two-panel fixed-control densification.
No external InSAR package or historical product is needed.
"""
import numpy as np
from scipy.spatial import cKDTree
LIMITS=dict(margin=.02,coherence=.85,train_rms=.75,holdout_rms=.85,anchor_agreement_mm=3.)
def req(c,m):
    if not c:raise ValueError(m)
def stats(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)),rmse=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a)))) if a.size else dict(n=0)
def key(p):
    p=np.asarray(p,dtype='i8');req(p.ndim==2 and p.shape[1]==2 and np.all(p>=0) and np.all(p<2**31),'bad radar coordinates');return (p[:,1]<<32)|p[:,0]
def match(a,b):
    req(len(np.unique(a))==len(a) and len(np.unique(b))==len(b),'nonunique identity');return np.intersect1d(a,b,return_indices=True)[1:]
def time_axis(dates):
    dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates.astype('U8')]);t=(dt-dt[0]).astype(float)/365.2425;req(np.all(np.diff(t)>0),'date order');w=t-t.mean();return t,w/(w@w)
def epoch(z,h,pairs,n):
    """For single-look master*conj(slave), epoch phasor = first*conj(epoch).
    Adjacent edges are required; all supplied edges check phase consistency."""
    pairs=np.asarray(pairs);req(z.shape==h.shape and z.shape[0]==len(pairs),'shape mismatch');lookup={tuple(map(int,p)):i for i,p in enumerate(pairs)};req(len(lookup)==len(pairs),'duplicate pair');j=[lookup[(i,i+1)] for i in range(n-1)];req(np.all(np.isfinite(z)) and np.all(abs(z)>0) and np.isfinite(h).all(),'invalid observations');ep=np.vstack([np.ones(z.shape[1],complex),np.cumprod((z[j]/abs(z[j])).astype('c16'),axis=0)]);he=np.vstack([np.zeros(z.shape[1]),np.cumsum(h[j],axis=0)]);u,v=pairs.T;phase=np.angle(z*ep[v].conj()*ep[u]);dh=h-(he[v]-he[u]);req(np.max(abs(phase))<1e-4,'PS phase network not single-look closed');req(np.max(abs(dh))<1e-7,'height coefficient network not closed');return ep.T,he.T,stats(phase)
def blocks(xy,block):return np.floor(xy/block).astype('i8')
def reserve(xy,block):
    c=blocks(xy,block);return (c[:,0]+2*c[:,1])%3==0

def representatives(xy,score,block):
    _,g=np.unique(blocks(xy,block),axis=0,return_inverse=True);j=np.lexsort((np.arange(len(xy)),score,g));return j[np.r_[True,np.diff(g[j])!=0]]
def nearest(xy,anchors,block=50.,radius=200.):
    req(len(anchors)>=3,'too few anchors');d,j=cKDTree(anchors).query(xy,k=min(24,len(anchors)),workers=4);own=blocks(xy,block);cell=blocks(anchors[j],block);ok=(d>1e-6)&(d<=radius)&np.any(cell!=own[:,None],axis=-1);order=np.argsort(~ok,axis=1,kind='stable')[:,:3];return np.take_along_axis(j,order,axis=1),np.take_along_axis(ok,order,axis=1).all(1)

def fit(z,h,t,f,center,train,hold,az,ac):
    """S21B-style one model per target, independent three-anchor lift checks.
    Train on selected epochs; held-out epochs share SLC, not independent truth."""
    a=z[:,None,:]*az.conj()*np.exp(1j*ac);obs=a.mean(1);ht=h[:,train];tt=t[train]/f;hs=np.arange(-100.,101.,10.);vs=np.arange(-150.,151.,15.);b=np.exp(-1j*vs[:,None]*tt).astype('c8');aa=np.exp(-1j*ht[:,None,:]*hs[None,:,None]).astype('c8')*(obs[:,train]*np.exp(-1j*center[:,None]*tt))[:,None,:].astype('c8');s=(aa@b.T).real/len(tt);r=np.arange(len(z));i,j=np.unravel_index(s.reshape(len(z),-1).argmax(1),(len(hs),len(vs)));best=s[r,i,j];other=(abs(hs[None,:,None]-hs[i,None,None])>=30)|(abs(vs[None,None,:]-vs[j,None,None])>=45);margin=best-np.where(other,s,-np.inf).max((1,2));boundary=(i==0)|(i==len(hs)-1)|(j==0)|(j==len(vs)-1);hh=hs[i].copy();vv=center+vs[j];
    for dh,dv in ((2.5,3.75),(.5,.75)):
        off=np.arange(-2,3);hg=hh[:,None]+dh*off;vg=vv[:,None]+dv*off;aa=np.exp(-1j*ht[:,None,:]*hg[:,:,None])*obs[:,None,train];bb=np.exp(-1j*vg[:,:,None]*tt);sc=np.einsum('bht,bvt->bhv',aa,bb,optimize=True).real/len(tt);i,j=np.unravel_index(sc.reshape(len(z),-1).argmax(1),(5,5));hh=hg[r,i];vv=vg[r,j]
    boundary|=(abs(hh)>=100)|(abs(vv-center)>=150);model=h*hh[:,None]+t*vv[:,None]/f;e=np.angle(a*np.exp(-1j*model[:,None,:]));rtr=np.sqrt(np.mean(e[:,:,train]**2,axis=2)).max(1);rh=np.sqrt(np.mean(e[:,:,hold]**2,axis=2)).max(1);rho=np.mean(np.cos(e[:,:,train]),axis=2).min(1);los=f*(model[:,None,:]+e-h[:,None,:]*hh[:,None,None]);los-=los[:,:,:1].copy();agree=np.sqrt(np.mean((los-los[:,:1])**2,axis=2)).max(1);ok=(~boundary)&(margin>=LIMITS['margin'])&(rho>=LIMITS['coherence'])&(rtr<=LIMITS['train_rms'])&(rh<=LIMITS['holdout_rms'])&(agree<=LIMITS['anchor_agreement_mm']);return dict(ok=ok,los_mm=los[:,0],height_correction_m=hh,model_rate=vv,coherence=rho,train_rms=rtr,holdout_rms=rh,agreement_mm=agree,margin=margin,boundary=boundary)


def seed_selection(xy,ids,adi,z,pairs,*,adi_max=.32,arc_min=.55,block=50.,cap=1400):
    """Reserve whole spatial blocks BEFORE computing seed scores. Only raw
    adjacent-IFG phase consistency and ADI are used. No deformation labels.
    Score is a heuristic, not a probability; steep gradients may be excluded.
    """
    req(len(xy)==len(ids)==len(adi)==z.shape[1] and cap>=20,'seed dimensions')
    req(np.isfinite(xy).all() and np.isfinite(adi).all() and np.isfinite(z).all() and np.all(abs(z)>0),'invalid seed input')
    withheld=reserve(xy,block);pool=np.flatnonzero(~withheld & (adi<=adi_max));req(len(pool)>=20,'too few amplitude-qualified seed candidates')
    jif=np.flatnonzero(pairs[:,1]-pairs[:,0]==1);req(len(jif)>=3,'too few adjacent edges')
    d,j=cKDTree(xy[pool]).query(xy[pool],k=min(13,len(pool)),workers=4)
    u=z[jif][:,pool].T;u=u/abs(u);sim=abs(np.mean(u[:,None,:]*u[j].conj(),axis=2));ok=(d>1e-6)&(d<=150);sim=np.where(ok,sim,-1.)
    score=np.full(len(xy),np.nan);top=np.sort(sim,axis=1)[:,-4:];valid=(top[:,0]>=0);score[pool[valid]]=np.median(top[valid],axis=1)
    cand=pool[np.isfinite(score[pool])&(score[pool]>=arc_min)];req(len(cand)>=20,'too few phase-consistent seed candidates')
    # Round-robin spatial allocation: at most four per block, stable ties.
    _,g=np.unique(blocks(xy[cand],block),axis=0,return_inverse=True);j=np.lexsort((ids[cand],adi[cand],-score[cand],g));sg=g[j];starts=np.maximum.accumulate(np.where(np.r_[True,np.diff(sg)!=0],np.arange(len(j)),0));rank=np.arange(len(j))-starts;keep=rank<4;j=j[keep];rank=rank[keep];order=np.lexsort((ids[cand[j]],adi[cand[j]],-score[cand[j]],rank));seed=cand[j[order[:cap]]];req(len(seed)>=20,'too few selected seed points')
    # choose a centrally located reference from well-supported seed points.
    dd,_=cKDTree(xy[seed]).query(xy[seed],k=min(8,len(seed)));lo=np.quantile(xy[seed],.15,axis=0);hi=np.quantile(xy[seed],.85,axis=0);r=np.flatnonzero((dd[:,-1]<=150)&np.all((xy[seed]>=lo)&(xy[seed]<=hi),axis=1));req(len(r)>0,'no supported interior seed reference');ref=int(r[np.lexsort((ids[seed[r]],adi[seed[r]],-score[seed[r]]))[0]])
    return seed,ref,withheld,score


def densify(xy,ids,adi,ep,he,t,f,h0,seed,seed_los,seed_dh,seed_quality,*,block=50.,radius=200.,batch=128):
    """Use two disjoint anchor panels from a common solved seed network.
    Agreement is an internal stability check, not an independent accuracy test.
    All nonprimary points remain candidates, even when both panels pass.
    """
    primary=seed[np.flatnonzero(seed_quality)];req(len(primary)>=20,'too few accepted seed points');sel=np.flatnonzero(seed_quality);rep=sel[representatives(xy[primary],adi[primary],block)];cell=blocks(xy[seed[rep]],block);panel=(cell[:,0]+cell[:,1])%2;req(np.count_nonzero(panel==0)>=3 and np.count_nonzero(panel==1)>=3,'insufficient two-panel controls')
    ac=he[seed]*seed_dh[:,None]+seed_los.T/f;av=seed_los.T@((t-t.mean())/np.sum((t-t.mean())**2));tr=np.array([i for i in range(1,len(t)) if i%3]);ho=np.array([i for i in range(1,len(t)) if not i%3]);req(len(tr)>=3 and len(ho)>=2,'insufficient time holdout')
    target=np.flatnonzero(~np.isin(np.arange(len(xy)),primary));n=len(target);q=np.zeros((2,n),bool);supported=q.copy();ll=np.full((2,n,len(t)),np.nan);hh=np.full((2,n),np.nan);anchor_ids=np.full((2,n,3),-1,dtype='i8');diagnostics={k:np.full((2,n),np.nan) for k in ('coherence','train_rms','holdout_rms','agreement_mm','margin','model_rate')}
    for p in (0,1):
        a=rep[panel==p];j,ok=nearest(xy[target],xy[seed[a]],block,radius);supported[p]=ok
        ix=np.flatnonzero(ok)
        for start in range(0,len(ix),batch):
            ii=ix[start:start+batch];aidx=a[j[ii]];r=fit(ep[target[ii]],he[target[ii]],t,f,np.median(av[aidx],axis=1),tr,ho,ep[seed[aidx]],ac[aidx]);q[p,ii]=r['ok'];ll[p,ii]=r['los_mm'];hh[p,ii]=r['height_correction_m'];anchor_ids[p,ii]=ids[seed[aidx]]
            for k in diagnostics:diagnostics[k][p,ii]=r[k]
    both=q.all(0);w=(t-t.mean())/np.sum((t-t.mean())**2);d=ll[0]-ll[1];rms=np.sqrt(np.mean(d*d,axis=1));rate=abs(d@w);height=abs(hh[0]-hh[1]);accepted=both&(rms<=3)&(rate<=5)&(height<=10);los=np.full((n,len(t)),np.nan);los[accepted]=ll[0,accepted];# do not average phases from different integer branches
    dh=np.full(n,np.nan);dh[accepted]=hh[0,accepted]
    return dict(target=target,supported=supported,panel_pass=q,accepted=accepted,los_mm=los,height_m=h0[target]+dh,panel_los_rms_mm=rms,panel_rate_diff_mm_yr=rate,panel_height_diff_m=height,anchor_ids=anchor_ids,panel_counts=np.bincount(panel,minlength=2),**diagnostics)
