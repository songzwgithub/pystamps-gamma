"""Native empirical short-arc estimation and bounded integer repair."""
import os, hashlib, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solve_triangular, cholesky
TAU=2*np.pi

def req(c,m):
    if not c: raise ValueError(m)

def emit(k,**v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)

def wrap(x):return (x+np.pi)%TAU-np.pi

def atomic_npz(p,**d):
    tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**d);os.replace(tmp,p)

def stat(a):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]
    if not a.size: return dict(n=0)
    med=float(np.median(a))
    return dict(n=int(a.size),median=med,rmse=float(np.sqrt(np.mean(a*a))),nmad=float(1.4826*np.median(abs(a-med))),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a))))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def save_json(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));os.replace(t,p)

def resolve_datum(cfg):
    # Identical defaults and overlay to frozen S17 point_workflow.main.
    d=dict(method='separate',block_m=500.,min_per_block=3,min_blocks=8,max_loo_mm=2.,max_loo_rate=2.)
    override=cfg.get('datum',{})
    req(isinstance(override,dict) and set(override)<=set(d),'unknown datum settings')
    d.update(override)
    req(d['method'] in ('separate','colocated_block_median') and d['block_m']>0 and d['min_per_block']>=2 and d['min_blocks']>=4 and d['max_loo_mm']>0 and d['max_loo_rate']>0,'invalid datum settings')
    return d

def keys(x):return np.ascontiguousarray(x,dtype='i8').view([('x','i8'),('y','i8')]).ravel()

def join(a,b):
    req(len(np.unique(a))==len(a) and len(np.unique(b))==len(b),'nonunique ID or coordinate')
    return np.intersect1d(a,b,return_indices=True)[1:]

def align(a,b):
    i,j=join(a,b);req(len(j)==len(b),'missing point IDs');r=np.empty(len(b),int);r[j]=i;return r

def axis(dates):
    d=dates.astype('U8');dt=np.array([np.datetime64(z[:4]+'-'+z[4:6]+'-'+z[6:]) for z in d]);t=(dt-dt[0]).astype(float)/365.2425;req(np.all(np.diff(t)>0),'date order');x=t-t.mean();return x/(x@x)

def read(p,shape,dt):
    req(p.is_file() and p.stat().st_size==int(np.prod(shape))*np.dtype(dt).itemsize,f'wrong size or missing {p}')
    return np.memmap(p,mode='r',dtype=dt,shape=shape)

def metrics(y,w):return dict(velocity_mm_yr=stat(w@y),los_mm=stat(y))

def epoch(I,y):return np.vstack((np.zeros((1,y.shape[1])),I@y))

def phase_gauge(z,r):return z-z[:,r,None].copy()

def reps(xy,mask,quality,block):
    """One observation per block, chosen by lowest closure RMS, deterministic."""
    ii=np.flatnonzero(mask);req(len(ii)>=3,'too few anchors')
    cell=np.floor(xy[ii]/block).astype('i8');_,g=np.unique(cell,axis=0,return_inverse=True)
    order=np.lexsort((ii,quality[ii],g));j=order[np.r_[True,np.diff(g[order])!=0]]
    return ii[j]

def anchor_table(xy,ids,radius,threads):
    d,j=cKDTree(xy[ids]).query(xy,k=min(4,len(ids)),workers=threads)
    req(d.ndim==2 and d.shape[1]>=3,'too few distinct anchor blocks')
    # Exclude own point ID. Also exclude a coincident location (zero-length arc).
    valid=(d>1e-6)&(d<=radius)
    sort=np.argsort(~valid,axis=1,kind='stable')[:,:3]
    jj=ids[np.take_along_axis(j,sort,axis=1)]
    ok=np.take_along_axis(valid,sort,axis=1).all(1)
    return jj,ok

def fit_cov(y,b,xy,anchors,train_mask,radius,threads):
    """Empirical full covariance from disjoint short arcs after linear model.
    Not calibrated measurement covariance: includes residual motion/model error.
    One endpoint per pair, no reuse of any endpoint, robust radial rejection.
    Fixed 20% diagonal shrinkage and 0.05 rad numerical variance floor.
    """
    ids=anchors[train_mask[anchors]]
    req(len(ids)>=40,'insufficient covariance anchor blocks')
    dd,j=cKDTree(xy[ids]).query(xy[ids],k=min(8,len(ids)),workers=threads)
    used=np.zeros(len(ids),bool);i0=[];i1=[]
    for i in range(len(ids)):
        if used[i]:continue
        for d,k in zip(dd[i,1:],j[i,1:]):
            if not used[k] and d<=radius and d>1e-6:
                i0.append(ids[i]);i1.append(ids[k]);used[i]=used[k]=True;break
    req(len(i0)>=max(40,len(b)*2),'insufficient disjoint covariance arcs')
    r=y[:,i0]-y[:,i1];r-=b[:,None]*(b@r/(b@b));rms=np.sqrt(np.mean(r*r,axis=0));med=np.median(rms);mad=1.4826*np.median(abs(rms-med));keep=rms<=med+3*max(mad,.05)
    req(keep.sum()>=max(40,len(b)*2),'insufficient robust covariance arcs')
    r=r[:,keep];Q=np.cov(r,bias=False);Q=.8*Q+.2*np.diag(np.diag(Q))+np.eye(len(b))*.05**2
    eig=np.linalg.eigvalsh(Q);req(eig[0]>0,'covariance not positive definite')
    return Q,dict(arcs=len(i0),used=int(keep.sum()),min_eigen=float(eig[0]),max_eigen=float(eig[-1]),condition=float(eig[-1]/eig[0]),residual_rms=stat(rms),note='Empirical short-arc residual covariance; not formal observation-noise covariance')

def split_edges(D):
    # Deterministic temporal holdout; keep connected training graph.
    m=len(D);train=np.ones(m,bool)
    for i in range(1,m,3):
        trial=train.copy();trial[i]=False
        if np.linalg.matrix_rank(D[trial,1:])==D.shape[1]-1:train=trial
    req((~train).sum()>=3,'too few heldout IFGs');return train

def arc_fit(r,b,train,Q,grid):
    """r: (IFG, arc) corrected unwrapped double differences.
    Grid minimizes circular residual energy on training IFGs only. Then refine
    using GLS on fixed branch. Holdout is scored without refitting.
    """
    tr=np.flatnonzero(train);te=np.flatnonzero(~train)
    z=np.exp(1j*wrap(r[tr])).astype('c8');g=np.exp(-1j*b[tr,None]*grid).astype('c8')
    # Fixed zero phase intercept (physical IFG difference); maximize real part.
    score=(g.T@z).real;ix=np.argmax(score,axis=0);v=grid[ix]
    B=b[tr];Qt=Q[np.ix_(tr,tr)];wb=np.linalg.solve(Qt,B);den=B@wb
    for _ in range(2):
        k=np.rint((r[tr]-B[:,None]*v)/TAU)
        v=np.clip(wb@(r[tr]-TAU*k)/den,grid[0],grid[-1])
    model=b[:,None]*v;k=np.rint((r-model)/TAU).astype('i4');res=r-model-TAU*k
    # Compare zero and proposed integer branches under identical training-only GLS.
    v0=wb@r[tr]/den;old=r-b[:,None]*v0
    L=cholesky(Q,lower=True);a=solve_triangular(L,old,lower=True);c=solve_triangular(L,res,lower=True)
    gain=np.sum(a*a-c*c,axis=0)
    rms_tr=np.sqrt(np.mean(res[tr]**2,axis=0));rms_te=np.sqrt(np.mean(res[te]**2,axis=0))
    # Empirical gates, no formal false-fix probability. Require bounded model
    # fit, heldout prediction and strong improvement over existing branch.
    ok=(rms_tr<=.7)&(rms_te<=.7)&(gain>=25)&(abs(v)<max(abs(grid[0]),abs(grid[-1]))-1e-8)
    return k,ok,rms_tr,rms_te,gain

def repair_arcs(s,base_los,D,I,f,w,threads,chunk,typ,anchor_extra=None):
    # Use frozen effective APS, including post-processing, not the official APS.
    aps=s['series']-base_los
    y=s['unwrapped']-s['height_ifg']-D@(aps/f)
    y=phase_gauge(y,s['ref']);P=np.eye(len(D))-D[:,1:]@I
    np.testing.assert_allclose(f*epoch(I,y),base_los,atol=1e-6,rtol=1e-8)
    rms=np.sqrt(np.mean((P@y)**2,axis=0))
    stable=s['q']&s['stable']&(rms<=.4)
    if anchor_extra is not None:stable &= anchor_extra
    anchors=reps(s['xy'],stable,rms,50.)
    nbr,eligible=anchor_table(s['xy'],anchors,200.,threads)
    # Do not edit controls used to establish the local datum or the reference.
    eligible[anchors]=False;eligible[s['ref']]=False
    t=np.asarray(w,float); # slope row is normalized, recover centered years
    t=t/(t@t);b=D@t/f
    train=split_edges(D);grid=np.arange(-100.,100.01,2.)
    # Opposite checkerboard blocks for covariance training. Entire target
    # block is withheld from covariance estimation, not from anchor search.
    cells=np.floor(s['xy']/1000.).astype('i8');fold=(cells[:,0]+cells[:,1])%2
    correction=np.zeros_like(y,dtype='i2');supported=np.zeros(len(rms),bool);gains=[];counts=[];covariances=[]
    for kf in (0,1):
        try: Q,diag=fit_cov(y,b,s['xy'],anchors,fold!=kf,200.,threads)
        except ValueError as exc:
            emit('ARC_COVARIANCE_BLOCKED',support=typ,fold=kf,reason=str(exc));continue
        covariances.append((kf,Q));emit('ARC_COVARIANCE',support=typ,fold=kf,**diag)
        ix=np.flatnonzero(eligible&(fold==kf));npass=0;nchanged=0
        for start in range(0,len(ix),chunk):
            ii=ix[start:start+chunk];js=nbr[ii];r=(y[:,ii,None]-y[:,js]).reshape(len(D),-1)
            kk,ok,rt,rh,gain=arc_fit(r,b,train,Q,grid)
            kk=kk.reshape(len(D),len(ii),3);ok=ok.reshape(len(ii),3);gain=gain.reshape(len(ii),3)
            same=np.all(kk==kk[:,:,:1],axis=(0,2));change=np.any(kk[:,:,0]!=0,axis=0)
            use=same&change&ok.all(1)&(np.max(abs(kk[:,:,0]),axis=0)<=2)
            # All three independent control blocks must propose exactly the
            # same FULL integer vector. No majority vote, no per-edge mixing.
            if np.any(use):
                correction[:,ii[use]]=kk[:,use,0];gains.extend(np.min(gain[use],axis=1).tolist());supported[ii[use]]=True
            npass+=int((same&ok.all(1)).sum());nchanged+=int(use.sum())
        counts.append(dict(fold=kf,eligible=len(ix),agree_and_pass=npass,changed=nchanged))
    corrected=y-TAU*correction
    req(np.max(abs(wrap(corrected-y)))<1e-8,'integer congruence failure')
    los=f*epoch(I,corrected);los=phase_gauge(los,s['ref'])
    cr=np.sqrt(np.mean((P@corrected)**2,axis=0))
    # Only existing point quality is published; no automatic rejected-point recovery.
    emit('ARC_RESULT',support=typ,anchor_blocks=len(anchors),eligible=int(eligible.sum()),changed=int(supported.sum()),changed_accepted=int((supported&s['q']).sum()),changed_rejected=int((supported&~s['q']).sum()),training_ifgs=int(train.sum()),holdout_ifgs=int((~train).sum()),folds=counts,min_anchor_gain=stat(gains),old_closure=stat(rms),new_closure=stat(cr),delta_accepted=metrics(los[:,s['q']]-base_los[:,s['q']],w))
    return dict(los=los,ok=supported,correction=correction,old_rms=rms,new_rms=cr,anchors=anchors,eligible=eligible,training_ifgs=train,covariance=np.stack([q for _,q in covariances]) if covariances else np.empty((0,len(D),len(D))),covariance_fold=np.array([k for k,_ in covariances],dtype='i1'))

def selftest():
    pairs=np.array([(i,j) for i in range(6) for j in range(i+1,6)])
    D=np.eye(6)[pairs[:,1]]-np.eye(6)[pairs[:,0]];t=np.linspace(0,.4,6);b=D@t/(-4.4);tr=split_edges(D);Q=np.eye(len(D))*.2**2;grid=np.arange(-100.,101.,2.)
    truth=b[:,None]*np.array([12.,-8.,0.]);k=np.zeros_like(truth);k[1,0]=1;k[5,0]=-1;k[3,1]=1
    r=truth+TAU*k;got,ok,*_=arc_fit(r,b,tr,Q,grid);np.testing.assert_array_equal(got,k);req(ok[:2].all() and not ok[2],'integer recovery/unchanged zero')
    bad=truth[:,0:1].copy();bad[~tr,0]+=1.7;bad[1,0]+=TAU;_,ok,*_=arc_fit(bad,b,tr,Q,grid);req(not ok[0],'heldout nonlinear model not rejected')
    # Note: a true epoch integer jump can be mathematically indistinguishable;
    # no test claims it is recoverable without a deformation prior.
    xy=np.array([[0.,0.],[60,0],[0,60],[60,60],[1000,1000]])
    a,good=anchor_table(xy,np.arange(4),100,1);req(good[:4].all() and not good[4],'anchor radius/self exclusion');req(np.all(a[:4]!=np.arange(4)[:,None]),'self anchor')
    req(len(reps(xy,np.ones(5,bool),np.arange(5),50))==5,'block representative')
    # Full covariance estimation with sufficient disjoint anchors.
    rng=np.random.default_rng(42);x=np.column_stack((np.arange(400)*20.,np.zeros(400)));noise=rng.normal(size=(len(D),400));cov,diag=fit_cov(noise,b,x,np.arange(400),np.ones(400,bool),100,1);req(np.linalg.eigvalsh(cov).min()>0 and diag['used']>=40,'covariance test')
    emit('PASS_SELFTEST',checks=['known multi-edge integer injection','clean branch retained','heldout nonlinear residual rejected','distinct short-arc anchors','positive definite empirical full covariance'])
