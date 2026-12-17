"""Native full covariance GLS and quality-tier evaluation."""
import json
import numpy as np
from scipy.linalg import cholesky, solve_triangular, qr
from . import arcs as prev
from .arcs import req, emit, stat, metrics, epoch, phase_gauge

def gls_operator(B,Q):
    """Cholesky-whiten then QR; avoid explicitly inverting Q or normals."""
    L=cholesky(Q,lower=True)
    W=solve_triangular(L,np.eye(len(Q)),lower=True)
    X=W@B
    U,R=qr(X,mode='economic')
    req(np.linalg.matrix_rank(R)==B.shape[1],'rank-deficient whitened design')
    G=solve_triangular(R,U.T@W)
    np.testing.assert_allclose(G@B,np.eye(B.shape[1]),atol=1e-9)
    return G,W

def partitions(B):
    """Complementary holdout groups; retain a spanning training network."""
    out=[]
    for k in range(3):
        train=np.ones(len(B),bool)
        for j in range(k,len(B),3):
            v=train.copy();v[j]=False
            if np.linalg.matrix_rank(B[v])==B.shape[1]:train=v
        if (~train).sum()>=3:out.append(train)
    req(len(out)>=2,'insufficient connected temporal holdout partitions')
    return out

def operators(B,Q,parts):
    G,W=gls_operator(B,Q)
    P=np.eye(len(B))-B@G
    tests=[]
    for train in parts:
        tr=np.flatnonzero(train);te=np.flatnonzero(~train)
        Gt,_=gls_operator(B[tr],Q[np.ix_(tr,tr)])
        H=np.zeros((len(te),len(B)))
        H[:,tr]=-B[te]@Gt;H[:,te]=np.eye(len(te))
        # Includes training prediction error and train-test cross covariance.
        S=H@Q@H.T
        Wp=solve_triangular(cholesky(S,lower=True),np.eye(len(te)),lower=True)
        np.testing.assert_allclose(H@B,0,atol=1e-9)
        tests.append(Wp@H)
    return G,W@P,tests

def temporal_scores(y,B,Q,parts,chunk):
    G,R,tests=operators(B,Q,parts)
    beta=np.empty((B.shape[1],y.shape[1]));z=np.empty(y.shape[1]);hold=np.empty_like(z)
    dof=len(B)-B.shape[1];req(dof>0,'no cycle redundancy')
    for start in range(0,y.shape[1],chunk):
        j=slice(start,start+chunk);v=y[:,j];beta[:,j]=G@v
        z[j]=np.sqrt(np.sum((R@v)**2,axis=0)/dof)
        hold[j]=np.max(np.stack([np.sqrt(np.mean((H@v)**2,axis=0)) for H in tests]),axis=0)
    return beta,z,hold

def spatial_scores(los,xy,anchors,w,threads,chunk):
    """Same-support three distinct anchor blocks. Do not mix PS/DS.
    Measure relative linear speed and detrended residual independently.
    Only used to screen previously rejected points; no smoothing of output.
    """
    nbr,ok=prev.anchor_table(xy,anchors,200.,threads)
    ok[anchors]=False
    t=w/(w@w);n=len(xy);nonlin=np.full(n,np.nan);rate=np.full(n,np.nan)
    ids=np.flatnonzero(ok)
    for start in range(0,len(ids),chunk):
        ix=ids[start:start+chunk];u=los[:,ix,None]-los[:,nbr[ix]]
        u-=u.mean(0,keepdims=True)
        v=np.einsum('t,tij->ij',w,u)
        r=u-t[:,None,None]*v[None]
        # Require all three anchors, not only the closest/favourable one.
        nonlin[ix]=np.max(np.sqrt(np.mean(r*r,axis=0)),axis=1)
        rate[ix]=np.max(abs(v),axis=1)
    return ok,nonlin,rate

def quality_gate(q,spatial,score,hold,nonlin,rate,fold,calibration_mask,quantile=.95):
    """Empirical one-sided reference envelopes; NOT chi-square p values.
    Thresholds calibrated on already accepted non-anchor points in each
    target fold. No official product is used. Retain all original quality.
    """
    vals=np.stack((score,hold,nonlin,rate));valid=spatial&np.isfinite(vals).all(0)
    new=np.zeros(len(q),bool);diag=[]
    for k in (0,1):
        train=valid&q&calibration_mask&(fold==k)
        target=valid&~q&(fold==k)
        if train.sum()<200:
            diag.append(dict(fold=k,calibration=int(train.sum()),eligible_rejected=int(target.sum()),blocked='insufficient reference controls'));continue
        limits=np.quantile(vals[:,train],quantile,axis=1)
        passed=vals<=limits[:,None]
        new|=target&passed.all(0)
        diag.append(dict(fold=k,calibration=int(train.sum()),eligible_rejected=int(target.sum()),limits=dict(zip(('gls_cycle','heldout','arc_nonlinear_mm','arc_rate_mm_yr'),map(float,limits))),gate_counts=[int((target&g).sum()) for g in passed],joint_pass=int((target&passed.all(0)).sum())))
    return new,diag

def one(s,arc,base_los,D,I,f,w,typ,threads,chunk):
    r=s['ref'];B=D[:,1:];parts=partitions(B)
    # Exact same effective APS and integer changes as S19D.
    aps=s['series']-base_los
    y=phase_gauge(s['unwrapped']-s['height_ifg']-D@(aps/f),r)-prev.TAU*arc['correction']
    ols=phase_gauge(f*epoch(I,y),r)
    np.testing.assert_allclose(ols,arc['los'],atol=1e-6,rtol=1e-8)
    req(np.max(abs(prev.wrap(y-(s['unwrapped']-s['height_ifg']-D@(aps/f)))))<1e-7,'corrected phase congruence')
    fold=(np.floor(s['xy']/1000.).astype('i8').sum(1)%2).astype('i1')
    candidate=ols.copy();score=np.full(len(s['id']),np.nan);hold=score.copy();done=np.zeros(len(score),bool)
    covariances=arc['covariance'];labels=arc['covariance_fold'];req(len(covariances)==len(labels) and len(np.unique(labels))==len(labels),'bad S19D covariance labels')
    for k,Q in zip(labels,covariances):
        Q=np.asarray(Q,float);req(Q.shape==(len(D),len(D)) and np.allclose(Q,Q.T,atol=1e-10),'covariance shape or symmetry')
        ix=np.flatnonzero(fold==k)
        beta,z,h=temporal_scores(y[:,ix],B,Q,parts,chunk)
        candidate[:,ix]=f*np.vstack((np.zeros((1,len(ix))),beta));score[ix]=z;hold[ix]=h;done[ix]=True
        emit('GLS_FOLD',support=typ,fold=int(k),points=len(ix),cycle=stat(z),holdout=stat(h),cov_condition=float(np.linalg.cond(Q)))
    # Input reference is zero for every IFG, thus both OLS and GLS are zero.
    np.testing.assert_allclose(candidate[:,r],0,atol=1e-7);np.testing.assert_allclose(candidate[0],0,atol=1e-7)
    anchors=arc['anchors'].astype(int);req(np.all(s['q'][anchors]),'unexpected rejected anchor')
    spatial,nonlin,rate=spatial_scores(candidate,s['xy'],anchors,w,threads,chunk)
    spatial &= done;spatial[r]=False
    new,diag=quality_gate(s['q'],spatial,score,hold,nonlin,rate,fold,done)
    emit('QUALITY_RECOVERY',support=typ,original_accepted=int(s['q'].sum()),rejected=int((~s['q']).sum()),gls_supported=int(done.sum()),spatial_supported=int(spatial.sum()),candidate_new=int(new.sum()),folds=diag,delta_fixed_accepted=metrics(candidate[:,s['q']]-ols[:,s['q']],w),note='Candidate recovery only; all original accepted retained. Empirical gates cannot certify integer correctness.')
    return dict(los=candidate,ols=ols,ok=done,new=new,cycle_score=score,holdout_score=hold,arc_nonlinear_mm=nonlin,arc_rate_mm_yr=rate,spatial_supported=spatial,fold=fold,diag_json=np.array(json.dumps(diag)))

def selftest():
    rng=np.random.default_rng(42);n=7;pairs=np.array([(i,j) for i in range(n) for j in range(i+1,n)])
    D=np.eye(n)[pairs[:,1]]-np.eye(n)[pairs[:,0]];B=D[:,1:];Q=.1*np.eye(len(B))+.02*np.ones((len(B),len(B)))
    beta=rng.normal(size=(n-1,4));y=B@beta;G,W=gls_operator(B,Q)
    np.testing.assert_allclose(G@y,beta,atol=1e-10)
    parts=partitions(B);b,z,h=temporal_scores(y,B,Q,parts,2);np.testing.assert_allclose(b,beta,atol=1e-10);req(max(z.max(),h.max())<1e-10,'exact network scores')
    u=y.copy();u[0,0]+=2*np.pi;_,z,h=temporal_scores(u,B,Q,parts,2);req(z[0]>1 and h[0]>1,'cycle anomaly undetected')
    # Pure epoch integer ramp is unidentifiable from closure alone.
    u=y+B@(np.ones((n-1,4))*2*np.pi);_,z,h=temporal_scores(u,B,Q,parts,2);req(max(z.max(),h.max())<1e-10,'epoch ambiguity null space')
    x=np.arange(501);q=x<500;sp=np.ones(501,bool);f=x%2;s=np.ones(501);s[-1]=.9
    new,_=quality_gate(q,sp,s,s,s,s,f,sp);req(new[-1] and new.sum()==1,'candidate gate')
    s[-1]=2;new,_=quality_gate(q,sp,s,s,s,s,f,sp);req(not new.any(),'reject anomaly')
    # Nonlinear target test: three anchors, large relative slope unaffected by detrending.
    xy=np.array([[0,0],[60,0],[0,60],[60,60],[30,30],[1000,1000]],float);t=np.arange(7)/6;v=t-t.mean();w=v/(v@v);a=np.arange(4);los=t[:,None]*np.array([0,0,0,0,20,0])[None]
    ok,nl,rate=spatial_scores(los,xy,a,w,1,2);req(ok[4] and not ok[5] and nl[4]<1e-10 and abs(rate[4]-20)<1e-10,'spatial score')
    emit('PASS_SELFTEST',checks=['GLS QR exact model','heldout covariance prediction','cycle injection','epoch integer null space','recovery gates','three-anchor detrended score'])
