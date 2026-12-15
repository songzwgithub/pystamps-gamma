"""S03: local APS prediction and deformation-model refit on S02 control points."""
from dataclasses import asdict,replace
import os
from pathlib import Path
import tempfile
import shutil
import h5py
import numpy as np
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, deformation_design, temporal_atmosphere_residual, predict_epoch, SpatialAPSProjector
from pystamps.runtime.resources import ResourceBudget
from pystamps.estimation.aps_temporal_cache import APSResidualProjector


def correct_geodetic_aps(network_path,output,*,config,budget=None,scratch_dir=None):
    budget=budget or ResourceBudget.detect(work_bytes=1024**3)
    src=Path(network_path).resolve(); out=Path(output).resolve()
    if out.exists(): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    with h5py.File(src,'r') as f:
        if f.attrs.get('schema')!='pystamps.geodetic_network.v1': raise ValueError('S02 network schema required')
        n,t=f['acquisition_phase_rad'].shape
        ref_epoch=int(f.attrs['reference_epoch']); dates=f['dates'][:].astype('datetime64[D]')
        ids=f['point_ids'][:]; xy=f['xy_m'][:]; flag=f['node_model_flag'][:]
        ref=np.flatnonzero(ids==f.attrs['reference_point_id'])
        if len(ref)!=1 or not 0<=ref_epoch<t or dates.shape!=(t,) or np.isnat(dates).any() or len(np.unique(dates))!=t or xy.shape!=(n,2) or not np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=n or flag.shape!=(n,):
            raise ValueError('invalid network identity, date or coordinate axis')
        ref=int(ref[0]); wavelength=float(f.attrs['wavelength_m']); sign=int(f.attrs['los_phase_sign'])
        if not np.isfinite(wavelength) or wavelength<=0 or sign not in (-1,1): raise ValueError('invalid LOS conversion')
        factor=sign*wavelength*1000/(4*np.pi)
        eligible=(flag==0) if config.anchor_policy=='unflagged' else np.isin(flag,[0,1]); eligible[ref]=False
        if eligible.sum()<config.min_neighbors: raise ValueError('too few eligible APS anchors')
        A,names=deformation_design(dates,ref_epoch,config.deformation_model)
        # Histories are disk-backed. Bound metadata and spatial solve workspace.
        free=budget.work_bytes-512*n-512*t*t-512*(2*config.neighbors)**2
        if free<max(1024**2,128*t): raise MemoryError('APS metadata/workspace exceeds budget')
        cache_bytes=min(32*1024**2,free//4)
        projector=APSResidualProjector(dates,ref_epoch,A,config,cache_bytes=cache_bytes)
        spatial_cache_bytes=min(256*1024**2,free//4)
        block=max(1,min(512,(free-cache_bytes-spatial_cache_bytes)//(128*t)))
        with tempfile.TemporaryDirectory(prefix='pystamps-aps-',dir=scratch_dir) as td:
            if shutil.disk_usage(td).free<24*n*t+1024**2: raise OSError('insufficient APS scratch')
            residual=np.memmap(Path(td)/'residual',mode='w+',dtype='f8',shape=(t,n))
            phase=np.memmap(Path(td)/'phase',mode='w+',dtype='f8',shape=(t,n))
            for a in range(0,n,block):
                b=min(n,a+block); y=f['acquisition_phase_rad'][a:b]; phase[:,a:b]=y.T
                for i in range(a,b):
                    residual[:,i]=projector.apply(y[i-a]) if eligible[i] else np.nan
            if np.any(np.isfinite(phase[:,ref]) & (np.abs(phase[:,ref])>1e-6)): raise ValueError('spatial reference phase must be zero')
            if np.any(np.isfinite(phase[ref_epoch]) & (np.abs(phase[ref_epoch])>1e-6)): raise ValueError('temporal reference phase must be zero')
            phase.flush(); residual.flush()
            requested_covariance=(config.range_m,config.sill_rad2,config.nugget_rad2)
            calibration=None
            if config.covariance_method=='pooled_robust':
                from pystamps.corrections.atmosphere.geodetic_variogram import fit_pooled_variogram
                calibration=fit_pooled_variogram(xy,residual,eligible,ref_epoch,config,work_bytes=free-cache_bytes)
                config=replace(config,range_m=calibration.range_m,sill_rad2=calibration.sill_rad2,nugget_rad2=calibration.nugget_rad2)
                print(f'[APS_VARIOGRAM] range={config.range_m:.3f} m; sill={config.sill_rad2:.6g}; nugget={config.nugget_rad2:.6g}',flush=True)
            spatial=SpatialAPSProjector(xy,eligible,xy,xy[ref],config,reference_index=ref,cache_bytes=spatial_cache_bytes,workers=budget.cpu_threads,block=block)
            fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); os.close(fd); tmp=Path(name)
            try:
                with h5py.File(tmp,'w') as o:
                    for key in ('dates','point_ids','xy_m','radar_rows','radar_cols','node_model_flag','node_parameters','node_parameter_covariance'):
                        f.copy(key,o)
                    for k in ('reference_point_id','reference_epoch','wavelength_m','los_phase_sign','xy_crs','reference_height_m'):
                        o.attrs[k]=f.attrs[k]
                    o.attrs.update(schema='pystamps.geodetic_aps.v1',status='aps_corrected_source_phase',source_network=str(src),
                        aps_model=f'{config.kriging_solver} local differential kriging; leave target and reference out; {config.covariance_method} exponential covariance',
                        variance_interpretation='conditional spatial prediction error under specified covariance; no temporal, geometry, ambiguity, or orbit uncertainty',
                        los_interpretation='residual-height and modeled APS removed; residual orbit and model errors remain; positive toward radar',
                        parameter_fit='OLS descriptive fit on corrected observed acquisition phases; no formal covariance',
                        model_parameter_units='velocity: mm/year; acceleration: mm/year^2; harmonic coefficients: mm')
                    for k,v in asdict(config).items(): o.attrs[k]=v
                    o.attrs['requested_covariance_range_sill_nugget']=requested_covariance
                    if calibration is not None:
                        o.attrs['variogram_fit_interpretation']='pooled robust residual semivariogram; conditional empirical spatial model, not independently calibrated atmosphere variance'
                        o.attrs['variogram_fit_condition']=calibration.condition
                        o.attrs['variogram_sample_point_count']=calibration.sample_points
                        o.attrs['variogram_sample_epoch_count']=calibration.sample_epochs
                        o.create_dataset('variogram_distance_m',data=calibration.distance_m)
                        o.create_dataset('variogram_semivariance_rad2',data=calibration.semivariance_rad2)
                        o.create_dataset('variogram_pair_epoch_count',data=calibration.count)
                    o.create_dataset('model_names',data=np.asarray(names,dtype='S40')); o.create_dataset('model_design',data=A)
                    o.create_dataset('aps_anchor_eligible',data=eligible)
                    chunk=(min(n,256),min(t,32))
                    def ds(key,dtype='f8',fill=np.nan): return o.create_dataset(key,shape=(n,t),dtype=dtype,chunks=chunk,fillvalue=fill)
                    aps=ds('aps_rad'); var=ds('aps_prediction_variance_rad2'); cnt=ds('aps_anchor_count','i4',0)
                    corr=ds('aps_corrected_phase_rad'); los=ds('aps_corrected_los_mm'); valid=ds('aps_applied','bool',False)
                    # epoch-major computation, batched writes by column; use bounded disk buffers for final row fits.
                    for j in range(t):
                        y=np.asarray(phase[j]); observed=np.isfinite(y)
                        if j==ref_epoch:
                            p=np.where(observed,0.,np.nan); v=p.copy(); c=np.zeros(n,'i4')
                        else:
                            p,v,c=spatial.predict(np.asarray(residual[j]),observed)
                        z=y-p; aps[:,j]=p; var[:,j]=v; cnt[:,j]=c; corr[:,j]=z; los[:,j]=z*factor; valid[:,j]=np.isfinite(z)
                        if j==0 or j+1==t or (j+1)%20==0: print(f'[APS] {j+1}/{t} epochs',flush=True)
                    o.attrs.update(spatial_cache_hits=spatial.hits,spatial_cache_misses=spatial.misses,spatial_cache_streamed=spatial.streamed)
                    # Keep conditional pre-APS and spatial APS uncertainties separate.
                    o.attrs['uncertainty_interpretation']='pre-APS propagated BLUE noise and conditional APS prediction standard deviations are separate; no total corrected LOS uncertainty claimed'
                    ast=ds('aps_prediction_std_mm'); pst=ds('height_corrected_los_std_mm')
                    has_variance='acquisition_phase_variance_rad2' in f
                    o.attrs['pre_aps_uncertainty_available']=has_variance
                    for a in range(0,n,block):
                        b=min(n,a+block); ast[a:b]=np.sqrt(var[a:b])*abs(factor)
                        if has_variance: pst[a:b]=np.sqrt(f['acquisition_phase_variance_rad2'][a:b])*abs(factor)
                    par=o.create_dataset('deformation_model_parameters_mm',shape=(n,A.shape[1]),dtype='f8',fillvalue=np.nan)
                    rms=o.create_dataset('deformation_residual_rms_mm',shape=(n,),dtype='f8',fillvalue=np.nan)
                    counts=o.create_dataset('deformation_valid_count',shape=(n,),dtype='i4')
                    for a in range(0,n,block):
                        b=min(n,a+block); Z=los[a:b]
                        for i,y in enumerate(Z,a):
                            good=np.isfinite(y); good[ref_epoch]=False; counts[i]=good.sum()
                            if good.sum()<max(config.min_observations,A.shape[1]+1) or np.linalg.matrix_rank(A[good])!=A.shape[1]: continue
                            p=np.linalg.lstsq(A[good],y[good],rcond=None)[0]; par[i]=p; rms[i]=np.sqrt(np.mean((y[good]-A[good]@p)**2))
                os.link(tmp,out)
            finally: tmp.unlink(missing_ok=True)
            del phase,residual
    return out
