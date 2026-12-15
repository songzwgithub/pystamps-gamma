"""Rolling amplitude quality on the actual acquisition calendar."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from pystamps.quality.amplitude import amplitude_quality
from pystamps.runtime.resources import ResourceBudget

@dataclass(frozen=True, slots=True)
class TemporalQuality:
    end_dates: np.ndarray
    dispersion: np.ndarray
    normalized_mad: np.ndarray
    count: np.ndarray


def rolling_amplitude_quality(amplitude, dates, *, window_days=365, step_epochs=12,
                              min_observations=8, budget=None):
    dates = np.asarray(dates, dtype='datetime64[D]')
    if len(amplitude.shape)!=2 or dates.shape!=(amplitude.shape[1],) or not len(dates) or np.isnat(dates).any():
        raise ValueError('amplitude and acquisition axis must align')
    if np.any(np.diff(dates).astype(np.int64)<=0) or window_days<1 or step_epochs<1:
        raise ValueError('strictly increasing dates and positive window required')
    budget = budget or ResourceBudget.detect()
    ends = np.unique(np.r_[np.arange(0,len(dates),step_epochs),len(dates)-1])
    n = amplitude.shape[0]
    if 24*n*len(ends) >= budget.work_bytes:
        raise MemoryError('rolling quality output exceeds budget; reduce sampling cadence or points')
    da=np.empty((n,len(ends))); nm=da.copy(); ct=np.zeros(da.shape,dtype=np.int64)
    # Limit temporary row size, even if source is a memmap.
    sub = ResourceBudget(budget.cpu_threads,budget.work_bytes-24*n*len(ends))
    for j,i in enumerate(ends):
        first=int(np.searchsorted(dates,dates[i]-np.timedelta64(window_days,'D')))
        # Do not materialize an entire non-contiguous source in a single copy.
        block=sub.block_rows(total_rows=n,bytes_per_row=128*(i-first+1)+64)
        for a in range(0,n,max(1,block)):
            b=min(a+block,n)
            z=np.asarray(amplitude[a:b,first:i+1])
            q=amplitude_quality(z,min_observations=min_observations,budget=sub)
            da[a:b,j]=q.dispersion; nm[a:b,j]=q.normalized_mad; ct[a:b,j]=q.count
    return TemporalQuality(dates[ends],da,nm,ct)
