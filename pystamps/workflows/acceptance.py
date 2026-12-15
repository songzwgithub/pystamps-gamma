"""Read-only numerical and performance acceptance for existing engineering products.

Compare the exact ordered PS coordinates, acquisition dates, and reference
metadata before comparing values. HDF5 time series are streamed by rows.
No external measurements or Golden certification are inferred from parity.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import re
import os
import tempfile
import h5py
import numpy as np
from pystamps.runtime.resources import ResourceBudget


@dataclass
class Difference:
    count: int=0
    nan_mask_mismatch: int=0
    invalid_count: int=0
    sum_diff: float=0.0
    sum_sq: float=0.0
    max_abs: float=0.0

    def update(self,a,b):
        a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
        if a.shape!=b.shape: raise ValueError('comparison shape mismatch')
        self.nan_mask_mismatch+=int(np.count_nonzero(np.isnan(a)!=np.isnan(b)))
        self.invalid_count+=int(np.count_nonzero(np.isinf(a)|np.isinf(b)))
        good=np.isfinite(a)&np.isfinite(b)
        if np.any(good):
            v=b[good]-a[good]
            self.count+=len(v); self.sum_diff+=float(np.sum(v)); self.sum_sq+=float(v@v)
            self.max_abs=max(self.max_abs,float(np.max(np.abs(v))))

    def report(self,tolerance):
        passed=self.count>0 and self.nan_mask_mismatch==0 and self.invalid_count==0 and self.max_abs<=tolerance
        return dict(finite_pairs=self.count,nan_mask_mismatch=self.nan_mask_mismatch,
                    infinite_values=self.invalid_count,bias=self.sum_diff/self.count if self.count else None,
                    rmse=(self.sum_sq/self.count)**.5 if self.count else None,
                    max_abs=self.max_abs if self.count else None,tolerance=tolerance,passed=bool(passed))


def _compare_arrays(a,b,tolerance,budget):
    if a.shape!=b.shape or not len(a.shape) or a.shape[0]<1:
        raise ValueError('empty or unequal product shape')
    width=int(np.prod(a.shape[1:],dtype=np.int64))
    step=budget.block_rows(total_rows=a.shape[0],bytes_per_row=max(1,80*width))
    diff=Difference()
    for i in range(0,a.shape[0],step): diff.update(a[i:i+step],b[i:i+step])
    return diff.report(tolerance)


def _identity(a,b,label,budget):
    if a.shape!=b.shape: raise ValueError(f'{label} shape differs')
    if not len(a.shape):
        if not np.array_equal(a[()],b[()]): raise ValueError(f'{label} differs')
        return
    step=budget.block_rows(total_rows=a.shape[0],bytes_per_row=max(1,32*int(np.prod(a.shape[1:],dtype=np.int64))))
    for i in range(0,a.shape[0],max(1,step)):
        if not np.array_equal(a[i:i+step],b[i:i+step]): raise ValueError(f'{label} differs in rows beginning at {i}')


def _load_velocity_pair(a,b,key,budget,n,width=1):
    # NPZ members must be decompressed whole; reject a too-small budget first.
    if 64*n*max(1,width)>budget.work_bytes:
        raise MemoryError(f'NPZ member {key} exceeds working budget; increase --work-mib')
    return a[key],b[key]


def _time_log(path):
    text=Path(path).read_text(encoding='utf-8',errors='replace')
    elapsed=re.findall(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)',text)
    rss=re.findall(r'Maximum resident set size \(kbytes\):\s*(\d+)',text)
    status=re.findall(r'Exit status:\s*(\d+)',text)
    if len(elapsed)!=1 or len(rss)!=1 or len(status)!=1 or int(status[0])!=0:
        raise ValueError('exactly one successful GNU /usr/bin/time -v record required per log')
    parts=[float(x) for x in elapsed[0].split(':')]
    seconds=sum(x*60**i for i,x in enumerate(reversed(parts)))
    if seconds<=0 or int(rss[0])<=0: raise ValueError('invalid GNU time measurements')
    return {'elapsed_sec':seconds,'peak_rss_kib':int(rss[0])}


def compare_production_products(baseline,candidate,*,timeseries_tolerance_mm=0.1,
                                velocity_tolerance_mm_yr=0.1,budget=None,
                                baseline_time_log=None,candidate_time_log=None,
                                max_runtime_ratio=1.10,max_rss_ratio=1.10):
    baseline=Path(baseline).resolve(); candidate=Path(candidate).resolve()
    if baseline==candidate or not baseline.is_dir() or not candidate.is_dir():
        raise ValueError('two distinct existing product directories required')
    if any(not np.isfinite(x) or x<=0 for x in (timeseries_tolerance_mm,velocity_tolerance_mm_yr,max_runtime_ratio,max_rss_ratio)):
        raise ValueError('positive finite comparison tolerances/ratios required')
    if (baseline_time_log is None)!=(candidate_time_log is None): raise ValueError('supply both GNU time logs or neither')
    budget=budget or ResourceBudget.detect(work_bytes=1024**3)
    metrics={}
    with h5py.File(baseline/'corrected_timeseries.h5','r') as a,h5py.File(candidate/'corrected_timeseries.h5','r') as b:
        for key in ('lonlat','day','date_yyyymmdd','master_ix_1based','reference_ps_0based'):
            _identity(a[key],b[key],key,budget)
        for key in ('formula_phase','phase_to_los_mm','sign_convention','cumulative_reference'):
            if key not in a.attrs or key not in b.attrs or not np.array_equal(a.attrs[key],b.attrs[key]):
                raise ValueError(f'phase/reference attribute {key} differs or is missing')
        n=a['lonlat'].shape[0]; t=a['date_yyyymmdd'].size
        if a['lonlat'].shape!=(n,2) or not n or not t: raise ValueError('invalid production coordinates or dates')
        for key in ('los_master_ref_mm','cumulative_mm'):
            if a[key].shape!=(n,t) or b[key].shape!=(n,t): raise ValueError(f'{key} shape not aligned with coordinates and dates')
            metrics[key]=_compare_arrays(a[key],b[key],timeseries_tolerance_mm,budget)
        for filename,keys in (('velocity_full.npz',('velocity_mm_yr','endpoint_velocity_mm_yr','residual_rms_mm','cumulative_last_mm')),
                              ('annual_velocity.npz',('velocity_mm_yr','residual_rms_mm'))):
            with np.load(baseline/filename,allow_pickle=False) as x,np.load(candidate/filename,allow_pickle=False) as y:
                xx,yy=_load_velocity_pair(x,y,'lonlat',budget,n,2)
                _identity(xx,a['lonlat'],filename+' baseline lonlat',budget); _identity(yy,b['lonlat'],filename+' candidate lonlat',budget)
                del xx,yy
                if filename=='annual_velocity.npz':
                    for key in ('years','n_obs','span_days'):
                        if not np.array_equal(x[key],y[key]): raise ValueError(f'annual metadata {key} differs')
                    width=len(x['years'])
                else:
                    for key in ('n_obs','master_ix_1based','wavelength_m'):
                        if not np.array_equal(x[key],y[key]): raise ValueError(f'full-period metadata {key} differs')
                    width=1
                for key in keys:
                    xx,yy=_load_velocity_pair(x,y,key,budget,n,width)
                    expected_shape=(n,width) if filename=='annual_velocity.npz' else (n,)
                    if xx.shape!=expected_shape or yy.shape!=expected_shape: raise ValueError(f'{filename}:{key} shape mismatch')
                    tol=timeseries_tolerance_mm if key.endswith('_mm') else velocity_tolerance_mm_yr
                    # Reduce the block budget by the resident decompressed NPZ arrays.
                    free=budget.work_bytes-xx.nbytes-yy.nbytes
                    if free<1: raise MemoryError('NPZ arrays consume working budget')
                    metrics[filename+':'+key]=_compare_arrays(xx,yy,tol,ResourceBudget(budget.cpu_threads,free))
                    del xx,yy
    numerical=all(v['passed'] for v in metrics.values())
    perf=None
    if baseline_time_log is not None:
        if Path(baseline_time_log).resolve()==Path(candidate_time_log).resolve(): raise ValueError('distinct baseline and candidate time logs required')
        a=_time_log(baseline_time_log); b=_time_log(candidate_time_log)
        rt=b['elapsed_sec']/a['elapsed_sec']; rr=b['peak_rss_kib']/a['peak_rss_kib']
        perf=dict(baseline=a,candidate=b,runtime_ratio=rt,rss_ratio=rr,max_runtime_ratio=max_runtime_ratio,
                  max_rss_ratio=max_rss_ratio,passed=bool(rt<=max_runtime_ratio and rr<=max_rss_ratio),
                  rss_definition='GNU time max resident set size; not simultaneous aggregate process-tree RSS')
    status='FAIL' if not numerical or (perf is not None and not perf['passed']) else ('PASS_REGRESSION' if perf is not None else 'BLOCKED_PERFORMANCE_NOT_MEASURED')
    return dict(schema='pystamps.production_acceptance.v1',status=status,baseline=str(baseline),candidate=str(candidate),
                point_count=n,epoch_count=t,numerical_passed=numerical,metrics=metrics,performance=perf,
                external_golden='NOT_CERTIFIED_BY_THIS_COMPARISON',external_geodetic_validation='NOT_MEASURED',
                comparability='caller must ensure identical source inputs, configuration, workload, hardware and cache conditions')


def write_report(path, report):
    path=Path(path).resolve()
    if path.exists(): raise FileExistsError(path)
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent); os.close(fd); tmp=Path(name)
    try:
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        os.link(tmp,path)
    finally: tmp.unlink(missing_ok=True)
    return path
