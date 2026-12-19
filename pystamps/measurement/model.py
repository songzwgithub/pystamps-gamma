"""Canonical native measurement contract (point-major arrays).

The archived native complex interferogram is master * conjugate(slave).
Canonical epoch phasors have the opposite phase of the native SLC phasor,
so D @ angle(epoch) agrees modulo 2*pi with the measured IFG phase.
The archived LOS conversion is -lambda/(4*pi) (in metres per radian).
No covariance is inferred merely from a unit phasor or an EMI model score.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def require(c, message):
    if not c:
        raise ValueError(message)


def unit(z):
    z=np.asarray(z); valid=np.isfinite(z)&(abs(z)>0)
    return np.divide(z,abs(z),out=np.full(z.shape,np.nan+1j*np.nan,dtype='c16'),where=valid)

@dataclass(frozen=True)
class Axis:
    dates: np.ndarray
    pairs: np.ndarray
    train: np.ndarray
    wavelength_m: float
    def __post_init__(self):
        d=np.asarray(self.dates).astype('U8');p=np.asarray(self.pairs);tr=np.asarray(self.train)
        require(d.ndim==1 and len(d)>=3 and all(len(s)==8 and s.isdigit() for s in d),'dates must be YYYYMMDD')
        dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in d]);require(np.all(np.diff(dt).astype(int)>0),'date order')
        require(p.dtype.kind in 'iu' and p.ndim==2 and p.shape[1]==2 and len(p)>0 and np.all(p>=0) and np.all(p<len(d)) and np.all(p[:,0]<p[:,1]) and len(np.unique(p,axis=0))==len(p),'invalid directed pairs')
        require(tr.dtype.kind=='b' and tr.shape==(len(p),) and tr.any() and (~tr).any(),'invalid train/holdout mask')
        require(np.isfinite(self.wavelength_m) and self.wavelength_m>0,'wavelength')
        for k,a in [('dates',d),('pairs',p.astype('i8')),('train',tr)]:
            a=a.copy();a.flags.writeable=False;object.__setattr__(self,k,a)
        require(self.components(self.train)==1,'training temporal network disconnected')
    @property
    def T(self): return len(self.dates)
    @property
    def E(self): return len(self.pairs)
    @property
    def D(self): return np.eye(self.T)[self.pairs[:,1]]-np.eye(self.T)[self.pairs[:,0]]
    @property
    def factor_mm(self): return -1000*self.wavelength_m/(4*np.pi)
    def components(self,mask):
        p=self.pairs[np.asarray(mask,bool)];u,v=p.T
        return connected_components(coo_matrix((np.ones(2*len(p)),(np.r_[u,v],np.r_[v,u])),shape=(self.T,self.T)).tocsr(),directed=False,return_labels=False)
    def match(self,other):
        require(np.array_equal(self.dates,other.dates) and np.array_equal(self.pairs,other.pairs) and np.array_equal(self.train,other.train) and abs(self.wavelength_m-other.wavelength_m)<1e-10,'observation axis mismatch')
    def edges_from_epoch(self,z):
        z=unit(z);i,j=self.pairs.T;return z[...,j]*z[...,i].conj()
    def from_native_epoch(self,z):
        z=unit(z).conj();return z*z[...,:1].conj()
    def epoch_from_ps_edges(self,z):
        # Only exact single-look closure: never apply this to raw DS coherence.
        z=unit(z);lookup={tuple(p):i for i,p in enumerate(self.pairs)}
        ix=[lookup[(i,i+1)] for i in range(self.T-1)]
        e=np.concatenate([np.ones(z.shape[:-1]+(1,),complex),np.cumprod(z[...,ix],axis=-1)],axis=-1)
        require(np.isfinite(e).all(),'PS adjacent missing');err=np.max(abs(self.edges_from_epoch(e)*z.conj()-1),initial=0.)
        require(err<5e-5,'PS closure parity failed: '+str(err));return unit(e)
    def height_epoch(self,h):
        h=np.asarray(h,float);v=h@np.linalg.pinv(self.D[:,1:]).T;v=np.concatenate([np.zeros(v.shape[:-1]+(1,)),v],axis=-1)
        return v,np.max(abs(v@self.D.T-h),axis=-1,initial=0.)

@dataclass
class ObservationBlock:
    """One observation lineage. A and B have disjoint support, not independence.

    raw_* and linked_* are alternatives from the same SAR samples. A solver
    must explicitly select an observation representation; never stack both
    without an independently specified joint covariance.
    """
    axis: Axis
    radar_xy: np.ndarray
    xy_m: np.ndarray
    kind: str
    direct: np.ndarray
    height_edge: np.ndarray
    epoch: np.ndarray | None = None
    epoch_valid: np.ndarray | None = None
    def validate(self):
        n=len(self.radar_xy);r=np.asarray(self.radar_xy);x=np.asarray(self.xy_m);z=np.asarray(self.direct);h=np.asarray(self.height_edge)
        require(self.kind in ('PS','DS'),'unknown kind')
        require(r.shape==x.shape==(n,2) and np.isfinite(r).all() and np.all(r==np.rint(r)) and np.all(r>=0) and np.isfinite(x).all(),'point geometry')
        require(len(np.unique(r,axis=0))==n,'duplicate identities in block')
        require(z.shape==h.shape==(n,self.axis.E) and z.dtype.kind=='c' and np.isfinite(h).all(),'edge dimensions/geometry')
        require(np.all(abs(z[np.isfinite(z)])<=1.0001),'invalid unit phase/coherence')
        if self.epoch is not None:
            q=np.asarray(self.epoch_valid);e=np.asarray(self.epoch);require(e.shape==(n,self.axis.T) and q.shape==(n,) and q.dtype.kind=='b','epoch dimensions')
            require(np.isfinite(e[q]).all() and np.allclose(abs(e[q]),1,atol=2e-6) and np.allclose(e[q,0],1,atol=2e-6),'invalid linked epoch phasor')
        return self
    @property
    def edge_valid(self): return np.isfinite(self.direct)&(abs(self.direct)>0)
    def representation(self,name):
        if name=='direct':return np.angle(self.direct),self.edge_valid
        if name=='linked':
            require(self.epoch is not None,'linked representation absent');q=np.asarray(self.epoch_valid);z=self.axis.edges_from_epoch(self.epoch);return np.angle(z),q[:,None]&np.isfinite(z)
        raise ValueError('select exactly one representation: direct or linked')


def linked_edge_covariance(axis, epoch_covariance):
    """Use explicit calibrated covariance only; no implicit sigma default."""
    q=np.asarray(epoch_covariance,float);require(q.shape==(axis.T,axis.T),'epoch covariance shape');whiten_psd(q)
    return axis.D@q@axis.D.T


def whiten_psd(covariance,rtol=1e-10):
    """Rank-revealing whitening W, W Q W^T = I on positive subspace.

    Null-space residuals must be checked separately; no diagonal jitter that
    fabricates independent information from linked IFGs.
    """
    q=np.asarray(covariance,float);require(q.ndim==2 and q.shape[0]==q.shape[1] and np.isfinite(q).all() and np.allclose(q,q.T,atol=1e-12,rtol=1e-10),'covariance not symmetric finite')
    d,v=np.linalg.eigh((q+q.T)/2);tol=rtol*max(np.max(abs(d),initial=0.),np.finfo(float).tiny);require(np.all(d>=-tol),'indefinite covariance');k=d>tol;require(k.any(),'zero covariance rank')
    return (v[:,k]/np.sqrt(d[k])).T,v[:,~k].T
