"""Conditional Gaussian phase linking with full support and explicit covariance model.
Native SLC convention: C[i,j] = z[i] conj(z[j]); p has the native epoch sign.
No claim of global ML optimum or independence of spatial looks.
"""
import numpy as np
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.optimize import minimize


def covariance(z):
    z=np.asarray(z,dtype=np.complex128)
    if z.ndim!=2: raise ValueError('expected (epoch, look)')
    valid=np.all(np.isfinite(z)&(np.abs(z)>0),axis=0);z=z[:,valid]
    if z.shape[1]<2: raise ValueError('too few finite complete looks')
    s=z@z.conj().T;d=np.sqrt(s.diagonal().real)
    if np.any(d<=0): raise ValueError('zero epoch power')
    C=s/d[:,None]/d[None,:]
    C=(C+C.conj().T)*.5;np.fill_diagonal(C,1)
    return C,z.shape[1]


def gauge(p):
    p=np.asarray(p); p=np.exp(1j*np.angle(p));return p*p[0].conj()


def phase_model(C,shrink=.1,floor=1e-3):
    C=np.asarray(C,np.complex128);n=len(C)
    if C.shape!=(n,n) or not np.isfinite(C).all() or not np.allclose(C,C.conj().T,atol=1e-8) or not np.allclose(np.diag(C),1):raise ValueError('invalid coherence')
    if not 0<=shrink<1:raise ValueError('invalid shrinkage')
    G=np.abs(C);lam=float(eigh(G,eigvals_only=True,subset_by_index=[0,0])[0]);rho=max(shrink,(floor-lam)/(1-lam) if lam<floor else 0.)
    G=(1-rho)*G+rho*np.eye(n);fac=cho_factor(G);Gi=cho_solve(fac,np.eye(n));M=Gi*C;M=(M+M.conj().T)*.5
    return G,Gi,M,rho


def objective(p,M):return float(np.real(np.vdot(p,M@p)))


def refine(p,M,max_iter=200,tol=1e-7):
    p=gauge(p);hist=[objective(p,M)];B=np.eye(len(p))*np.max(np.sum(abs(M),axis=1))-M
    for _ in range(max_iter):
        x=B@p;new=gauge(np.where(abs(x)>1e-15,x,p));v=objective(new,M)
        if v>hist[-1]+1e-9*max(1,abs(hist[-1])):raise RuntimeError('nonmonotone likelihood')
        hist.append(v);p=new
        grad=np.max(abs(2*np.imag(p.conj()*(M@p))))
        if grad<=tol:break
    # Solve the phase-only nonlinear objective with an analytic gradient.
    # The gauge is fixed at epoch zero; no free modulus or global phase.
    def fun(theta):
        q=np.exp(1j*np.r_[0.,theta]);mq=M@q
        return float(np.real(np.vdot(q,mq))),2*np.imag(q.conj()*mq)[1:]
    result=minimize(fun,np.angle(p[1:]),jac=True,method='L-BFGS-B',options={'maxiter':max_iter,'gtol':tol,'ftol':1e-13,'maxls':40})
    q=np.exp(1j*np.r_[0.,result.x]);v=objective(q,M)
    if np.isfinite(v) and v<=hist[-1]:p=q;hist.append(v)
    grad=np.max(abs(2*np.imag(p.conj()*(M@p))))
    return p,np.array(hist),float(grad)


def fit(C,shrink=.1,initial=None,max_iter=200):
    G,Gi,M,rho=phase_model(C,shrink);n=len(C)
    emi=gauge(eigh(M,subset_by_index=[0,0])[1][:,0]);evd=gauge(eigh(C,subset_by_index=[n-1,n-1])[1][:,0]);starts=[emi,evd]
    if initial is not None and np.isfinite(initial).all() and np.all(abs(initial)>0):starts.append(gauge(initial))
    # EMI is the relaxed initial solution, not itself a unit-modulus optimum.
    candidates=[refine(p,M,max_iter=max_iter) for p in starts];j=int(np.argmin([r[1][-1] for r in candidates]));p,hist,grad=candidates[j]
    F=2*(Gi*G-np.eye(n));F=(F+F.T)*.5 # information per independent proper Gaussian look, conditional on known G
    eig=eigh(F[1:,1:],eigvals_only=True);lo=float(eig[0]);hi=float(eig[-1]);rank=int(np.sum(eig>max(hi,1)*1e-10))
    return dict(p=p,emi=emi,G=G,shrink=rho,objective=objective(p,M),emi_objective=objective(emi,M),initial_objective=hist[0],iterations=len(hist)-1,gradient=grad,information_rank=rank,information_min=lo,information_condition=hi/lo if lo>1e-12 else np.nan)


def score(p,C):
    """Fixed validation score: coherence-weighted chordal error across all off-diagonal entries."""
    u,v=np.triu_indices(len(p),1);w=abs(C[u,v]);r=np.angle(C[u,v]*np.conj(p[u]*p[v].conj()));return float(np.sum(w*(2-2*np.cos(r)))/max(w.sum(),1e-20))


def selftest():
    rng=np.random.default_rng(128);n=18;t=np.arange(n);p=gauge(np.exp(1j*(.3*t+.2*np.sin(t))));G=.85**abs(t[:,None]-t[None,:]);C=G*p[:,None]*p[None,:].conj();r=fit(C,.1,max_iter=300)
    np.testing.assert_allclose(r['p'],p,atol=1e-6);assert r['information_rank']==n-1
    z=np.linalg.cholesky(C)@(rng.normal(size=(n,40))+1j*rng.normal(size=(n,40)))/np.sqrt(2);c,L=covariance(z);r=fit(c,.05);assert r['objective']<=r['emi_objective']+1e-8 and L==40 and abs(r['p'][0]-1)<1e-12
    q=gauge(np.exp(1j*rng.normal(size=n)));rr=fit(c*q[:,None]*q[None,:].conj(),.05);np.testing.assert_allclose(rr['objective'],r['objective'],atol=1e-7)
    c0=np.eye(n,dtype=complex);r0=fit(c0);assert r0['information_rank']==0
    return ['known phase and sign','monotonic unit-modulus likelihood','gauge invariant objective','rank-deficient information flagged']
