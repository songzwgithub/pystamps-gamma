"""Conditional Gaussian integer search on a complete acquisition basis.
Exact two-best lattice enumeration when completed; covariance is an explicit prior,
not calibrated measurement noise. No automatic fixing or deformation publication.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
TAU=2*np.pi

def require(c,m):
    if not c: raise ValueError(m)

def wrapped(x): return np.angle(np.exp(1j*np.asarray(x)))

def covariance(t,hu,hv,f,nonlinear=True):
    t=np.asarray(t,float);hu=np.asarray(hu,float);hv=np.asarray(hv,float)
    require(t.ndim==1 and hu.shape==hv.shape==t.shape and np.all(np.diff(t)>0) and np.isfinite(np.r_[t,hu,hv,f]).all() and f!=0,'geometry/time')
    # Proper marginal Gaussian model on total phase (NOT deformation truth).
    # Explicit, uncalibrated scales in mm, m and years.
    a=np.diff(t)/f;u=np.diff(hu);v=np.diff(hv);D=np.diff(np.eye(len(t)),axis=0)
    Q=50.**2*np.outer(a,a)+20.**2*(np.outer(u,u)+np.outer(v,v))+(2./abs(f))**2*(D@D.T)
    if nonlinear:
        d=np.sqrt(3)*abs(t[:,None]-t[None,:])/(90/365.2425);K=(6./abs(f))**2*(1+d)*np.exp(-d);Q+=D@K@D.T
    return (Q+Q.T)*.5

def search(w,Q,max_states=20000):
    """Two-best sphere search using lower Cholesky sequential conditionals.
    No arbitrary integer bounds; finite radius from two feasible seeds. Exhaustion
    certifies two-best for this SPD Q, not a physical truth or fixed probability.
    """
    w=np.asarray(w,float);Q=np.asarray(Q,float);n=len(w)
    require(w.ndim==1 and n>0 and Q.shape==(n,n) and np.isfinite(w).all() and np.isfinite(Q).all() and np.allclose(Q,Q.T,atol=1e-10) and max_states>=1,'invalid lattice problem')
    L=cholesky(Q,lower=True,check_finite=False);k=np.zeros(n,np.int64);z=np.zeros(n);best=[]
    def add(kk,score):
        if any(np.array_equal(kk,x[1]) for x in best):return
        best.append((float(score),kk.copy()));best.sort(key=lambda x:x[0]);del best[2:]
    def greedy(pivot=-1,step=0):
        kk=np.zeros(n,np.int64);zz=np.zeros(n)
        for i in range(n):
            mu=L[i,:i]@zz[:i];kk[i]=int(np.rint((mu-w[i])/TAU))+(step if i==pivot else 0);zz[i]=(w[i]+TAU*kk[i]-mu)/L[i,i]
        return kk,float(zz@zz)
    kk,c=greedy();add(kk,c)
    # A finite second seed; other pivots tighten the initial search sphere.
    for i in range(n):
        for s in (-1,1):
            kk,c=greedy(i,s);add(kk,c)
    visited=0;capped=False
    def recurse(i,partial):
        nonlocal visited,capped
        if capped:return
        if i==n:add(k,partial);return
        mu=L[i,:i]@z[:i];center=(mu-w[i])/TAU;tol=1e-10*max(1.,best[1][0]);remaining=best[1][0]+tol-partial
        if remaining<0:return
        width=np.sqrt(remaining)*L[i,i]/TAU;lo=int(np.ceil(center-width));hi=int(np.floor(center+width));a=int(np.floor(center));b=a+1
        while a>=lo or b<=hi:
            if a>=lo and (b>hi or abs(a-center)<=abs(b-center)):j=a;a-=1
            else:j=b;b+=1
            v=(w[i]+TAU*j-mu)/L[i,i];cost=partial+v*v
            if cost>best[1][0]+1e-10*max(1.,best[1][0]):break
            if visited>=max_states:capped=True;return
            visited+=1;k[i]=j;z[i]=v;recurse(i+1,cost)
            if capped:return
    recurse(0,0.)
    # Independently recompute returned objective values.
    vals=[float(np.sum(solve_triangular(L,w+TAU*x[1],lower=True,check_finite=False)**2)) for x in best];order=np.argsort(vals);vals=np.asarray(vals)[order];ks=np.stack([best[i][1] for i in order]);return dict(k=ks[0],second=ks[1],cost=float(vals[0]),gap=float(vals[1]-vals[0]),complete=not capped,visited=visited,epoch=np.r_[0.,np.cumsum(w+TAU*ks[0])])

def lift_edges(epoch,raw,pairs):
    epoch=np.asarray(epoch);raw=np.asarray(raw);pairs=np.asarray(pairs,int);v=epoch[pairs[:,1]]-epoch[pairs[:,0]];k=np.rint((v-raw)/TAU).astype(np.int32);err=float(np.max(abs(v-raw-TAU*k)));require(err<1e-4,'epoch/edge congruence failed');return k,err

def selftest():
    from itertools import product
    rng=np.random.default_rng(42)
    for _ in range(12):
        n=4;A=rng.normal(size=(n,n));Q=A@A.T+.4*np.eye(n);w=rng.uniform(-np.pi,np.pi,n);r=search(w,Q);grid=np.array(list(product(range(-5,6),repeat=n)));L=cholesky(Q,lower=True);obj=np.sum(solve_triangular(L,(w+TAU*grid).T,lower=True)**2,axis=0);v=np.sort(obj)[:2];assert r['complete'];np.testing.assert_allclose([r['cost'],r['cost']+r['gap']],v,atol=1e-8)
    r=search(np.array([np.pi]),np.eye(1));assert r['complete'] and r['gap']<1e-10
    r=search(np.array([1.,2.,3.]),np.eye(3),1);assert not r['complete']
    ep=np.array([0.,6.9,12.7,-3.]);p=np.array([(i,j) for i in range(4) for j in range(i+1,4)]);raw=wrapped(ep[p[:,1]]-ep[p[:,0]]);k,err=lift_edges(ep,raw,p);assert err<1e-12
    t=np.arange(20)*12/365.2425;h=np.sin(t*5)*.05;Q=covariance(t,h,h,-4.4);cholesky(Q);r=search(wrapped(np.diff(2*t)),Q);assert r['complete'] and np.all(r['k']==0)
    return ['two-best exhaustive parity','exact tie','search cap explicit','redundant edge propagation','proper nonlinear covariance']

def adaptive_basis(Q):
    """Minimum predicted increment variance tree; integer-unimodular change of
    coordinates, not new independent observations. Orient outwards from epoch 0.
    """
    from scipy.sparse.csgraph import minimum_spanning_tree
    n=len(Q)+1;A=np.tril(np.ones((n,n-1)),k=-1);C=A@Q@A.T
    v=np.diag(C);V=np.maximum(v[:,None]+v[None,:]-2*C,0.);np.fill_diagonal(V,0.)
    T=minimum_spanning_tree(V).toarray();G=(T+T.T)>0;seen={0};queue=[0];pairs=[]
    while queue:
        u=queue.pop(0)
        for j in sorted(np.flatnonzero(G[u]),key=lambda j:V[u,j]):
            if int(j) not in seen:seen.add(int(j));queue.append(int(j));pairs.append((u,int(j)))
    require(len(pairs)==n-1,'basis disconnected');pairs=np.array(pairs,int);M=A[pairs[:,1]]-A[pairs[:,0]]
    return pairs,M

def solve(w,Q,max_states=20000,adaptive=True):
    if not adaptive:return search(w,Q,max_states)
    w=np.asarray(w,float);pairs,M=adaptive_basis(Q);wt=wrapped(M@w);r=search(wt,M@Q@M.T,max_states)
    def back(k):
        y=np.zeros(len(w)+1);val=wt+TAU*k
        for i,(u,v) in enumerate(pairs):y[v]=y[u]+val[i]
        kk=np.rint((np.diff(y)-w)/TAU).astype(np.int64);require(np.max(abs(np.diff(y)-w-TAU*kk))<1e-7,'tree integer transform');return kk,y
    k,y=back(r['k']);s,_=back(r['second']);r.update(k=k,second=s,epoch=y,tree=pairs)
    L=cholesky(Q,lower=True,check_finite=False);cost=lambda k:float(np.sum(solve_triangular(L,w+TAU*k,lower=True,check_finite=False)**2));a,b=cost(k),cost(s);require(abs(a-r['cost'])<1e-6*max(1,a) and abs(b-a-r['gap'])<1e-6*max(1,b),'basis objective not invariant');r['cost']=a;r['gap']=max(0.,b-a);return r
