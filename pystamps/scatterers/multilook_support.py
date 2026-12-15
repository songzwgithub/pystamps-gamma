"""DS phase linking on the complete spatial footprint of a GAMMA DIFF pixel.

Linking is a model of the selected complex looks, not the observed DIFF.
Comparison against the real DIFF is mandatory before using a linked phase
as an integer-initialization aid. No SLC phase interpolation is performed.
"""
from dataclasses import dataclass
import numpy as np
from pystamps.scatterers.homogeneity import select_homogeneous_samples, sample_covariance
from pystamps.scatterers.phase_linking import link_covariance
from pystamps.scatterers.emi import link_emi, link_emi_samples, phase_model_score


@dataclass(frozen=True, slots=True)
class SupportLink:
    phasor: np.ndarray
    shp_count: int
    model_score: float
    dominant_fraction: float
    status: int


def validate_support_selection(selection,max_ks):
    if selection=='ks':
        if max_ks is None or not np.isfinite(max_ks) or not 0<=max_ks<=1:
            raise ValueError('KS selection requires max_ks in [0,1]')
    elif selection=='full':
        if max_ks is not None:
            raise ValueError('full support requires max_ks=None; no KS test is applied')
    else:
        raise ValueError('support_selection must be ks or full')


def link_footprint(slc, *, reference, max_ks=None, min_samples, min_support_fraction,
                   estimator='emi', regularization=0.1, backend='auto', budget=None,
                   support_selection='ks'):
    """Full selection uses every complete nonzero sample, never a SHP claim.

    SupportLink.shp_count is retained as a legacy selected-sample count;
    workflows label it as not applicable in full mode.
    """
    validate_support_selection(support_selection,max_ks)
    z=np.asarray(slc)
    if z.ndim!=3 or not np.iscomplexobj(z) or z.shape[2]<2 or not 0<=reference<z.shape[2]:
        raise ValueError('complex footprint (azimuth, range, epoch) required')
    if not 0<min_support_fraction<=1 or min_samples<2 or estimator not in ('emi','evd'):
        raise ValueError('invalid support settings')
    h,w,t=z.shape; samples=z.reshape(-1,t)
    # Deterministic central sample; even-look cells use the upper/left central pixel.
    # This is only the SHP amplitude reference, NOT a phase observation for the cell.
    center=((h-1)//2)*w+(w-1)//2
    nan=np.full(t,np.nan+1j*np.nan,dtype=np.complex64)
    if min_samples>h*w: return SupportLink(nan,0,np.nan,np.nan,1)
    if support_selection=='full':
        amp=np.abs(samples)
        keep=np.isfinite(samples).all(axis=1)&np.isfinite(amp).all(axis=1)&(amp>0).all(axis=1)
        count=int(keep.sum())
        # Do not silently use a partial footprint in full-support mode.
        if count!=h*w: return SupportLink(nan,count,np.nan,np.nan,1)
    else:
        keep=select_homogeneous_samples(samples,center,max_ks=max_ks,min_samples=2,backend=backend,threads=1)
        count=int(keep.sum())
    if count<min_samples or count/(h*w)<min_support_fraction:
        return SupportLink(nan,count,np.nan,np.nan,1)
    if estimator=='emi':
        r=link_emi_samples(samples[keep],reference=reference,regularization=regularization,budget=budget)
        return SupportLink(r.phasor,count,r.model_score,r.dominant_fraction,0 if r.status==0 else 2)
    C=sample_covariance(samples[keep],budget=budget)
    r=link_covariance(C[None],reference=reference,budget=budget)
    z=r.phasor[0]; d=C.diagonal().real
    score=phase_model_score(C/np.sqrt(d[:,None]*d[None,:]),z)
    return SupportLink(z,count,score,float(r.dominant_fraction[0]),0 if np.isfinite(z).all() else 2)


def directed_linked_ifgs(phasor,pairs,*,sign):
    z=np.asarray(phasor); p=np.asarray(pairs)
    if z.ndim<1 or p.ndim!=2 or p.shape[1]!=2 or p.dtype.kind not in 'iu' or np.any(p<0) or np.any(p>=z.shape[-1]) or np.any(p[:,0]==p[:,1]) or sign not in (-1,1):
        raise ValueError('invalid directed IFG mapping or phase sign')
    return sign*np.angle(z[...,p[:,1]]*z[...,p[:,0]].conj())


def support_agreement(raw,linked,*,max_mismatch_rad):
    raw=np.asarray(raw,dtype=float); linked=np.asarray(linked,dtype=float)
    if raw.shape!=linked.shape or not 0<max_mismatch_rad<np.pi:
        raise ValueError('invalid support mismatch threshold')
    delta=(raw-linked+np.pi)%(2*np.pi)-np.pi
    match=np.isfinite(delta)&(np.abs(delta)<=max_mismatch_rad)
    return match,delta
