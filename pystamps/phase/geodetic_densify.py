"""DS-assisted fixed-integer densification from redundant PS controls.

The default final observation is measured GAMMA DIFF; linked phase proposes
integers. The S07 linked-observation mode passes the linked phase itself as
``raw`` and supplies a compatible covariance and target geometry. In either
case the result is an exact integer lift of the chosen observation, not an
independent combination of both. Shared wrong integer shifts are possible.
"""
from dataclasses import dataclass
import numpy as np
from pystamps.phase.geodetic_arc import fit_geodetic_arc
from pystamps.estimation.stochastic import whiten

CYCLE=2*np.pi


def wrap(x): return (np.asarray(x)+np.pi)%CYCLE-np.pi


@dataclass(frozen=True,slots=True)
class DensificationFit:
    relative_ifg: np.ndarray
    height_corrected_ifg: np.ndarray
    parameters: np.ndarray
    covariance: np.ndarray
    status: int
    anchor_count: int
    consensus_count: int
    conflict_count: int
    residual_rms_rad: float


def integer_consensus(proposals,raw_relative,*,min_anchors):
    """Strict agreement among all available accepted anchors per IFG."""
    p=np.asarray(proposals,dtype=float); raw=np.asarray(raw_relative,dtype=float)
    if p.ndim!=2 or p.shape[1:]!=raw.shape or min_anchors<2: raise ValueError('invalid integer proposals')
    good=np.isfinite(p); count=good.sum(axis=0)
    lo=np.min(np.where(good,p,np.inf),axis=0); hi=np.max(np.where(good,p,-np.inf),axis=0)
    conflict=(count>=2)&(lo!=hi)
    accepted=(count>=min_anchors)&~conflict&np.isfinite(raw)
    out=np.full_like(raw,np.nan); out[accepted]=raw[accepted]+CYCLE*lo[accepted]
    return out,accepted,conflict


def fit_target(raw,linked,matched,reference_raw,target_height_coeff,reference_height_coeff,
               anchor_relative,anchor_height_coeff,anchor_abs_heights,velocity_coeff,whitening,config,*,
               reference_height_m,min_anchors=2,min_consensus_fraction=0.75,max_mismatch_rad=0.5,
               max_fit_rms_rad=2.,work_bytes=64*1024**2,velocity_grid=None):
    raw=np.asarray(raw,dtype=float); linked=np.asarray(linked,dtype=float); match=np.asarray(matched,dtype=bool)
    ref=np.asarray(reference_raw,dtype=float); h=np.asarray(target_height_coeff,dtype=float); hr=np.asarray(reference_height_coeff,dtype=float)
    ar=np.asarray(anchor_relative,dtype=float); ah=np.asarray(anchor_height_coeff,dtype=float); ha=np.asarray(anchor_abs_heights,dtype=float); v=np.asarray(velocity_coeff,dtype=float)
    t=len(raw)
    if any(x.shape!=(t,) for x in (linked,match,ref,h,hr,v)) or ar.ndim!=2 or ar.shape[1]!=t or ah.shape!=ar.shape or ha.shape!=(len(ar),): raise ValueError('misaligned densification observations')
    if min_anchors<2 or not 0<min_consensus_fraction<=1 or not 0<max_mismatch_rad<np.pi or not np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0: raise ValueError('invalid densification controls')
    if not all(np.isfinite(x).all() for x in (h,hr,ah,ha,v)) or not np.isfinite(reference_height_m): raise ValueError('nonfinite geometry or anchor heights')
    if np.any(np.abs(ha)>config.max_abs_node_height_m) or abs(reference_height_m)>config.max_abs_node_height_m: raise ValueError('anchor/reference height exceeds configured physical bound')
    mask=match & np.isfinite(raw)&np.isfinite(linked)&np.isfinite(ref)&(np.abs(wrap(raw-linked))<=max_mismatch_rad+1e-8)
    raw_rel=wrap(raw-ref); raw_rel[~mask]=np.nan
    proposals=[]
    nan=np.full(t,np.nan)
    def failure(code,na=0,nc=0,nf=0): return DensificationFit(nan.copy(),nan.copy(),np.full(2,np.nan),np.full((2,2),np.nan),code,na,nc,nf,np.nan)
    if mask.sum()<config.min_observations: return failure(2)
    for i in range(len(ar)):
        good=mask&np.isfinite(ar[i])
        if good.sum()<config.min_observations: continue
        # Exact identity b_t*h_t - b_a*h_a = b_t*(h_t-h_a)+(b_t-b_a)*h_a.
        offset=(h-ah[i])*ha[i]
        phase=wrap(linked-ref-ar[i]-offset); phase[~good]=np.nan
        # Target-reference covariance is a search metric for target-anchor
        # proposals; it is the supplied observation covariance for final GLS.
        f=fit_geodetic_arc(phase,h,h,v,whitening,config,work_bytes=work_bytes,velocity_grid=velocity_grid)
        if f.status!=0: continue
        pred=ar[i]+f.unwrapped+offset
        k=np.rint((pred-raw_rel)/CYCLE)
        err=pred-(raw_rel+CYCLE*k)
        valid=good&np.isfinite(k)&(np.abs(err)<=max_mismatch_rad+1e-6)&(np.abs(k)<2**31)
        if valid.sum()<config.min_observations: continue
        k[~valid]=np.nan; proposals.append(k)
    na=len(proposals)
    if na<min_anchors: return failure(1,na)
    relative,good,conflict=integer_consensus(proposals,raw_rel,min_anchors=min_anchors)
    nc=int(good.sum()); nf=int(conflict.sum())
    if nc<config.min_observations or nc/mask.sum()<min_consensus_fraction: return failure(2,na,nc,nf)
    A=np.column_stack((h[good],v[good])); y=relative[good]-(h[good]-hr[good])*reference_height_m
    L,_=whitening.factor(good); Aw=whiten(L,A); yw=whiten(L,y)
    scale=np.linalg.norm(Aw,axis=0)
    if np.any(scale<=np.finfo(float).tiny): return failure(3,na,nc,nf)
    U,s,Vt=np.linalg.svd(Aw/scale,full_matrices=False)
    if s[-1]<=0 or s[0]/s[-1]>config.max_condition: return failure(3,na,nc,nf)
    P=(Vt.T/s)@U.T/scale[:,None]; par=P@yw; cov=P@P.T
    rms=float(np.sqrt(np.mean((y-A@par)**2)))
    if abs(par[0]+reference_height_m)>config.max_abs_node_height_m or rms>max_fit_rms_rad:
        return failure(4,na,nc,nf)
    corrected=relative-(h*(par[0]+reference_height_m)-hr*reference_height_m)
    return DensificationFit(relative,corrected,par,cov,0,na,nc,nf,rms)
