"""Piecewise amplitude stability and per-epoch validity for calibrated MLI support.

Detect adjacent-window log-amplitude median shifts, then compute normalized
MAD within each regime. This is a deterministic change detector, not PELT or
an independently calibrated statistical test. Missing/outlier epochs may be
masked before S01; no missing phase is synthesized.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True,slots=True)
class SegmentedQuality:
    quality: np.ndarray
    valid: np.ndarray
    break_count: np.ndarray


def segmented_amplitude_quality(amplitude,dates,*,window_epochs=8,log_shift=0.5,outlier_sigma=6.,min_segment=8,work_bytes=1024**3):
    a=np.asarray(amplitude); d=np.asarray(dates,dtype='datetime64[D]')
    if a.ndim!=2 or a.shape[1]!=len(d) or np.isnat(d).any() or np.any(np.diff(d).astype('i8')<=0): raise ValueError('amplitude requires chronological calibrated point/epoch axes')
    if min(window_epochs,min_segment)<3 or not np.isfinite(log_shift) or log_shift<=0 or not np.isfinite(outlier_sigma) or outlier_sigma<=0:
        raise ValueError('invalid amplitude segmentation parameters')
    n,t=a.shape
    if a.nbytes+n*t+64*n+128*t>work_bytes: raise MemoryError('amplitude quality arrays exceed work budget')
    valid=np.isfinite(a)&(a>0); q=np.zeros(n); counts=np.zeros(n,'i4')
    for i in range(n):
        x=np.full(t,np.nan); x[valid[i]]=np.log(a[i,valid[i]])
        candidates=[]
        for j in range(window_epochs,t-window_epochs+1):
            l=x[j-window_epochs:j]; r=x[j:j+window_epochs]
            if np.isfinite(l).sum()<window_epochs//2+1 or np.isfinite(r).sum()<window_epochs//2+1: continue
            gap=abs(np.nanmedian(r)-np.nanmedian(l))
            if gap>=log_shift: candidates.append((gap,j))
        breaks=[0,t]
        for _,j in sorted(candidates,key=lambda v:(-v[0],v[1])):
            if min(abs(j-k) for k in breaks)>=min_segment: breaks.append(j)
        breaks.sort(); counts[i]=len(breaks)-2; disp=[]; weights=[]
        for lo,hi in zip(breaks[:-1],breaks[1:]):
            seg=x[lo:hi]; mask=np.isfinite(seg)
            if mask.sum()<min_segment: valid[i,lo:hi]=False; continue
            med=np.nanmedian(seg); mad=np.nanmedian(np.abs(seg-med)); lim=max(0.1,outlier_sigma*1.4826*mad)
            ok=mask&(np.abs(seg-med)<=lim); valid[i,lo:hi]=ok
            if ok.sum()>=min_segment:
                z=a[i,lo:hi][ok]; v=np.median(z); disp.append(np.median(np.abs(z-v))/v); weights.append(ok.sum())
            else: valid[i,lo:hi]=False
        if weights: q[i]=valid[i].mean()/(1+np.average(disp,weights=weights))
    return SegmentedQuality(q,valid,counts)
