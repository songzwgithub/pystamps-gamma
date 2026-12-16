"""Point observations: record identity is independent of radar coordinates."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PointObservations:
    point_id: np.ndarray
    radar_xy: np.ndarray
    support_type: np.ndarray   # 0 single look, 1 multilook
    complex_ifg: np.ndarray    # (interferogram, observation)
    pairs: np.ndarray          # directed, zero-based
    dates: np.ndarray
    height_m: np.ndarray

    def __post_init__(self):
        n=len(self.point_id); t=len(self.dates); e=len(self.pairs)
        if (n==0 or self.point_id.shape!=(n,) or len(np.unique(self.point_id))!=n
            or self.radar_xy.shape!=(n,2) or self.support_type.shape!=(n,)
            or self.height_m.shape!=(n,) or self.complex_ifg.shape!=(e,n)
            or self.pairs.shape!=(e,2) or self.dates.shape!=(t,)):
            raise ValueError('invalid point observation dimensions or IDs')
        if (not np.issubdtype(self.point_id.dtype,np.integer) or not np.issubdtype(self.radar_xy.dtype,np.integer)
            or not np.issubdtype(self.pairs.dtype,np.integer) or not np.iscomplexobj(self.complex_ifg)
            or np.any(self.radar_xy<0) or not np.all(np.isin(self.support_type,[0,1]))
            or not np.all(np.isfinite(self.height_m)) or np.any(self.pairs<0)
            or np.any(self.pairs>=t) or np.any(self.pairs[:,0]>=self.pairs[:,1])
            or len(np.unique(self.pairs,axis=0))!=e or np.any(self.dates[1:]<=self.dates[:-1])):
            raise ValueError('invalid observation types, coordinates, heights or directed dates')

    def select(self, indices):
        i=np.asarray(indices,dtype=np.int64)
        if i.ndim!=1 or np.any(i<0) or np.any(i>=len(self.point_id)) or len(np.unique(i))!=len(i):
            raise ValueError('invalid observation selection')
        return PointObservations(self.point_id[i],self.radar_xy[i],self.support_type[i],self.complex_ifg[:,i],self.pairs,self.dates,self.height_m[i])

    def valid(self):
        return np.isfinite(self.complex_ifg)&(np.abs(self.complex_ifg)>0)

    def type_reference_phase(self, reference_index):
        i=int(reference_index)
        if not 0<=i<len(self.point_id) or not np.all(self.valid()[:,i]):
            raise ValueError('invalid reference')
        if np.any(self.support_type!=self.support_type[i]):
            raise ValueError('mixed phase datum: calibrate cross-support offset before referencing')
        z=self.complex_ifg.astype(np.complex128)
        return np.where(self.valid(),np.angle(z*np.conj(z[:,i,None])),np.nan)
