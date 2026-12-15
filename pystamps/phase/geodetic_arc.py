"""Per-arc physical periodogram, multiple integer hypotheses and GLS refinement.

Directed differential interferograms have a fixed zero phase model offset.
Search a bounded height/LOS-velocity grid using a diagonal circular score,
then compare distinct locally converged integer hypotheses using full GLS.
This is not a globally certified integer least-squares or MHT solution.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import lsq_linear
from pystamps.estimation.stochastic import whiten

MISSING_INTEGER=np.iinfo(np.int32).min
STATUS={0:'accepted',1:'too few observations',2:'rank/condition failure',3:'geometry approximation exceeds limit',4:'no converged integer hypothesis',5:'low fixed-datum circular fit',6:'ambiguous tested hypotheses',7:'parameter at search bound',8:'incomplete local integer search'}

@dataclass(frozen=True,slots=True)
class ArcFitConfig:
    height_bound_m: float
    height_step_m: float
    velocity_bound_mm_yr: float
    velocity_step_mm_yr: float
    max_abs_node_height_m: float
    max_geometry_error_rad: float=0.3
    min_coherence: float=0.75
    min_objective_gap: float=9.0
    min_observations: int=8
    max_seeds: int=8
    max_iterations: int=12
    max_condition: float=1e4
    max_grid_candidates: int=100_000
    search_policy: str="local"

    def __post_init__(self):
        for v in (self.height_bound_m,self.height_step_m,self.velocity_bound_mm_yr,self.velocity_step_mm_yr,self.max_abs_node_height_m,self.max_geometry_error_rad,self.max_condition):
            if not np.isfinite(v) or v<=0: raise ValueError('positive finite arc search bounds, steps and geometry limit required')
        if not np.isfinite(self.min_objective_gap) or self.min_objective_gap<0 or not 0<=self.min_coherence<=1:
            raise ValueError('invalid arc quality limits')
        if any(type(x) is not int for x in (self.min_observations,self.max_seeds,self.max_iterations,self.max_grid_candidates)) or self.min_observations<3 or self.max_seeds<2 or min(self.max_iterations,self.max_grid_candidates)<1:
            raise ValueError('invalid integer search controls')
        if self.search_policy not in ("local","strict"): raise ValueError("unsupported search policy")
        self.grid_sizes()

    def grid_sizes(self):
        sizes=[]
        for bound,step in ((self.height_bound_m,self.height_step_m),(self.velocity_bound_mm_yr,self.velocity_step_mm_yr)):
            ratio=bound/step
            if not np.isfinite(ratio) or ratio>self.max_grid_candidates: raise ValueError('candidate grid exceeds cap')
            sizes.append(2*max(1,int(np.ceil(ratio)))+1)
        if sizes[0]*sizes[1]>self.max_grid_candidates: raise ValueError('candidate grid exceeds cap')
        return tuple(sizes)

    def axes(self):
        h,v=self.grid_sizes()
        return np.linspace(-self.height_bound_m,self.height_bound_m,h),np.linspace(-self.velocity_bound_mm_yr,self.velocity_bound_mm_yr,v)

@dataclass(frozen=True,slots=True)
class GeodeticArcFit:
    parameters: np.ndarray
    covariance: np.ndarray
    integers: np.ndarray
    unwrapped: np.ndarray
    residual: np.ndarray
    valid: np.ndarray
    status: int
    coherence: float
    model_score: float
    objective: float
    objective_gap: float
    tested_hypotheses: int
    candidate_peaks: int
    geometry_error_bound_rad: float
    condition: float
    dof: int


class ArcVelocityGrid:
    """Immutable velocity phase table shared by arcs on the same IFG axis.

    This is exactly the original separable complex exponential evaluated once.
    Caller reserves bytes separately from concurrent per-arc scratch.
    """
    @staticmethod
    def estimate_bytes(n_ifgs,config):
        nh,nv=config.grid_sizes()
        return 64*n_ifgs*nv+16*(n_ifgs+nh+nv)

    def __init__(self,velocity,config,*,work_bytes):
        v=np.asarray(velocity,dtype=float)
        if v.ndim!=1 or not np.isfinite(v).all(): raise ValueError('finite velocity coefficient vector required')
        if self.estimate_bytes(len(v),config)>work_bytes: raise MemoryError('velocity grid exceeds reserved workspace')
        self.config=config; self.velocity=v.copy(); self.h,self.vel=config.axes()
        self.rhs=np.exp(-1j*self.velocity[:,None]*self.vel[None,:])
        for a in (self.velocity,self.h,self.vel,self.rhs): a.setflags(write=False)

    def values(self,velocity,config,valid):
        if config!=self.config or not np.array_equal(velocity,self.velocity):
            raise ValueError('velocity grid does not match arc config or IFG coefficients')
        return self.h,self.vel,self.rhs if valid.all() else self.rhs[valid]


def fit_geodetic_arc(wrapped, height_u, height_v, velocity, whitening, config, *, work_bytes=64*1024**2, velocity_grid=None):
    y=np.asarray(wrapped,dtype=float); hu=np.asarray(height_u,dtype=float); hv=np.asarray(height_v,dtype=float); v=np.asarray(velocity,dtype=float)
    if y.ndim!=1 or any(x.shape!=y.shape for x in (hu,hv,v)) or not np.isfinite(hu).all() or not np.isfinite(hv).all() or not np.isfinite(v).all():
        raise ValueError('aligned phase and finite geometry vectors required')
    valid=np.isfinite(y)
    if np.any(np.abs(y[valid])>np.pi+1e-6): raise ValueError('wrapped phase outside [-pi,pi]')
    n=int(valid.sum()); dof=n-2
    k_out=np.full(len(y),MISSING_INTEGER,dtype=np.int32); unwrapped=np.full(len(y),np.nan); residual=unwrapped.copy()
    nan_params=np.full(2,np.nan); nan_cov=np.full((2,2),np.nan)
    bound=float(np.max(np.abs(hv[valid]-hu[valid]))*config.max_abs_node_height_m) if n else np.nan
    condition=np.nan
    def failed(code):
        return GeodeticArcFit(nan_params,nan_cov,k_out,unwrapped,residual,valid,code,np.nan,np.nan,np.nan,np.nan,0,0,bound,condition,max(0,dof))
    if n<config.min_observations: return failed(1)
    if bound>config.max_geometry_error_rad: return failed(3)
    # b_v h_v - b_u h_u = mean(b)*(h_v-h_u) + (b_v-b_u)*mean(h).
    # Bound the neglected second term, and export both original node coefficients.
    A=np.column_stack(((hu[valid]+hv[valid])*0.5,v[valid])); phi=y[valid]
    L,w=whitening.factor(valid); Aw=whiten(L,A)
    scale=np.linalg.norm(Aw,axis=0)
    if np.any(scale<=np.finfo(float).tiny): return failed(2)
    U,s,Vt=np.linalg.svd(Aw/scale,full_matrices=False)
    condition=float(s[0]/s[-1]) if s[-1]>0 else np.inf
    if not np.isfinite(condition) or condition>config.max_condition: return failed(2)
    pinv=(Vt.T/s)@U.T/scale[:,None]
    Q=(pinv@pinv.T)
    nh,nv=config.grid_sizes()
    # Separable exact per-arc grid: O(nh*nv*n), without a 3-D candidate tensor.
    need=128*(nh*n+n*nv+nh*nv)+64*n*n
    if need>work_bytes: raise MemoryError('per-arc grid/GLS scratch exceeds working budget')
    if velocity_grid is None:
        h,vel=config.axes(); rhs=np.exp(-1j*A[:,1,None]*vel[None,:])
    else:
        h,vel,rhs=velocity_grid.values(v,config,valid)
    lhs=np.exp(-1j*h[:,None]*A[None,:,0])*(w*np.exp(1j*phi))[None,:]
    score=(lhs@rhs).real
    # Distinct local maxima, with stable tie-breaking. Keep the number of
    # detected peaks so a capped search is visible in the product.
    peaks=np.flatnonzero(score==maximum_filter(score,size=3,mode='nearest'))
    order=peaks[np.argsort(-score.ravel()[peaks],kind='stable')]
    del lhs,rhs,score
    limits=np.array([config.height_bound_m,config.velocity_bound_mm_yr]); cycle=2*np.pi
    solutions={}; converged=0
    for flat in order[:config.max_seeds]:
        i,j=np.unravel_index(flat,(nh,nv)); p=np.array([h[i],vel[j]])
        seen=set()
        for _ in range(config.max_iterations):
            k_float=np.rint((A@p-phi)/cycle)
            if np.any(np.abs(k_float)>=np.iinfo(np.int32).max): raise OverflowError('arc integers exceed int32')
            k=k_float.astype(np.int32); key=k.tobytes()
            if key in seen: break
            seen.add(key)
            obs=phi+cycle*k; yw=whiten(L,obs); pnew=pinv@yw
            if np.any(np.abs(pnew)>limits):
                fit=lsq_linear(Aw,yw,bounds=(-limits,limits),tol=1e-10)
                if not fit.success: break
                pnew=fit.x
            if np.array_equal(np.rint((A@pnew-phi)/cycle),k):
                rw=yw-Aw@pnew; obj=float(rw@rw)
                r=obs-A@pnew
                coh=float(np.abs(np.sum(w*np.exp(1j*r))))
                # same integer hypothesis may be reached from several grid peaks
                converged+=1
                old=solutions.get(key)
                if old is None or obj<old[0]: solutions[key]=(obj,pnew,k,obs,r,coh)
                break
            p=pnew
    if not solutions:
        return GeodeticArcFit(nan_params,nan_cov,k_out,unwrapped,residual,valid,4,np.nan,np.nan,np.nan,np.nan,0,len(peaks),bound,condition,dof)
    ranked=sorted(solutions.values(),key=lambda z:z[0]); obj,p,k,obs,r,coh=ranked[0]
    gap=float(ranked[1][0]-obj) if len(ranked)>1 else np.nan
    at_bound=np.any(np.isclose(np.abs(p),limits,rtol=1e-8,atol=1e-10))
    model_score=float(np.sum(w*np.cos(r)))
    status=7 if at_bound else (5 if model_score<config.min_coherence else (6 if np.isfinite(gap) and gap<config.min_objective_gap else 0))
    if status==0 and config.search_policy=="strict" and (len(order)>config.max_seeds or converged<len(order) or len(ranked)<2): status=8
    # Covariance is conditional on fixed integers and unconstrained interior GLS.
    # At a bound, the unconstrained covariance is not an uncertainty certificate.
    if at_bound: Q=nan_cov
    k_out[valid]=k; unwrapped[valid]=obs; residual[valid]=r
    return GeodeticArcFit(p,Q,k_out,unwrapped,residual,valid,status,coh,model_score,obj,gap,len(ranked),len(peaks),bound,condition,dof)
