"""S04: bounded footprint DS linking and actual GAMMA DIFF compatibility test."""
from pathlib import Path
import os
import tempfile
import h5py
import numpy as np
from pystamps.core import RasterWindow
from pystamps.io.gamma.geodetic_geometry import MultilookGrid
from pystamps.runtime.resources import ResourceBudget
from pystamps.runtime.parallel import plan_parallel, ParallelTasks
from pystamps.io.gamma.source_identity import gamma_metadata_signature
from pystamps.io.gamma.star_phase import StarPhase, footprint_qc
from pystamps.estimation.stochastic import point_variance_scales
from pystamps.scatterers.multilook_support import link_footprint,directed_linked_ifgs,support_agreement,validate_support_selection


def prepare_ds_support(project,rows,cols,xy_m,output,*,xy_crs,range_looks,azimuth_looks,
        reference_epoch,phase_aligned,phase_sign,max_ks=None,max_mismatch_rad,min_match_fraction=0.75,
        min_samples=8,min_support_fraction=0.5,min_model_score=0.7,estimator='emi',
        emi_regularization=0.1,backend='auto',tile_size=32,amplitude_scale=None,budget=None,point_variance_scale=None,parallel_backend="auto",support_selection="ks",phase_manifest=None,max_star_closure_rad=.3):
    validate_support_selection(support_selection,max_ks)
    budget=budget or ResourceBudget.detect(work_bytes=1024**3)
    rows=np.asarray(rows); cols=np.asarray(cols); xy=np.asarray(xy_m,dtype=float)
    n=len(rows); variance_scales=point_variance_scales(point_variance_scale,n); dates=project.network.acquisitions.dates; pairs=project.network.pairs; t=len(dates); m=len(pairs)
    if (phase_manifest is None and phase_aligned is not True) or (phase_manifest is not None and (phase_aligned is not False or phase_sign!=-1)) or phase_sign not in (-1,1) or not isinstance(xy_crs,str) or not xy_crs.strip():
        raise ValueError('explicit corrected RSLC, phase orientation and metric CRS required')
    if rows.shape!=(n,) or cols.shape!=(n,) or xy.shape!=(n,2) or not n or not np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=n:
        raise ValueError('unique finite target coordinates required')
    if not 0<=reference_epoch<t or not 0<min_match_fraction<=1 or not 0<max_mismatch_rad<np.pi or not -1<=min_model_score<=1 or tile_size<1:
        raise ValueError('invalid support reference or thresholds')
    if estimator not in ('emi','evd') or backend not in ('auto','python','native') or not 0<=emi_regularization<1 or not 0<min_support_fraction<=1 or min_samples<2 or min_samples>range_looks*azimuth_looks:
        raise ValueError('invalid footprint estimator or SHP settings')
    source_signature=gamma_metadata_signature(project)
    readers=[project.rslc(i) for i in range(t)]; diffs=[project.interferogram(i) for i in range(m)]
    grid=MultilookGrid(readers[0].shape,diffs[0].shape,range_looks,azimuth_looks)
    if any(r.shape!=grid.slc_shape or np.dtype(r.dtype).kind!='c' for r in readers) or any(r.shape!=grid.ifg_shape or np.dtype(r.dtype).kind!='c' for r in diffs):
        raise ValueError('incompatible source raster dimensions or dtype')
    phase_model=StarPhase(phase_manifest,project,grid.slc_shape) if phase_manifest is not None else None
    if not np.isfinite(max_star_closure_rad) or not 0<max_star_closure_rad<np.pi: raise ValueError("invalid star closure threshold")
    grid.centers(rows,cols)
    if len(np.unique(np.column_stack((rows,cols)),axis=0))!=n: raise ValueError('duplicate multilook targets')
    scales=np.ones(t) if amplitude_scale is None else np.asarray(amplitude_scale,dtype=float)
    if scales.shape!=(t,) or not np.isfinite(scales).all() or np.any(scales<=0): raise ValueError('invalid acquisition amplitude scales')
    # Include source tile, per-cell work arrays and both output histories.
    footprint=range_looks*azimuth_looks
    kernel_bytes=768*t*t+256*footprint*t+1024**2
    per_cell=(96 if phase_model else 32)*footprint*t+128*(m+t)+256
    # Reserve enough tile cells to expose outer parallelism where memory permits.
    min_tile_cells=min(tile_size,4)**2
    min_shared=per_cell*min_tile_cells if budget.work_bytes-192*n-kernel_bytes>=per_cell*min_tile_cells else per_cell
    plan=plan_parallel(budget,fixed_bytes=192*n,per_worker_bytes=kernel_bytes,
        min_shared_bytes=min_shared,max_tasks=min(n,tile_size**2),backend=parallel_backend)
    remaining=plan.remaining_bytes
    tile=min(tile_size,int(np.sqrt(max(0,remaining)//per_cell)))
    if tile<1: raise MemoryError('footprint DS working budget too small')
    sub=ResourceBudget(1,kernel_bytes)
    keys=np.column_stack((rows//tile,cols//tile)); order=np.lexsort((np.arange(n),keys[:,1],keys[:,0])); keys=keys[order]
    starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,n]
    out=Path(output).resolve()
    if out.exists(): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); os.close(fd); tmp=Path(name)
    try:
        with ParallelTasks(plan) as tasks, h5py.File(tmp,'w') as f:
            f.attrs.update(tasks.metadata())
            f.attrs.update(schema='pystamps.geodetic_support.v1',status='linked_phase_and_diff_screening_only',
                xy_crs=xy_crs,reference_epoch=reference_epoch,phase_sign=phase_sign,phase_aligned=True,source_metadata_signature=source_signature,
                rslc_shape=grid.slc_shape,ifg_shape=grid.ifg_shape,range_looks=range_looks,azimuth_looks=azimuth_looks,
                estimator=estimator,emi_regularization=emi_regularization,shp_max_ks=np.nan if support_selection=="full" else max_ks,min_samples=min_samples,
                min_support_fraction=min_support_fraction,min_model_score=min_model_score,max_mismatch_rad=max_mismatch_rad,
                min_match_fraction=min_match_fraction,source_phase_orientation='sign * angle(S_slave conj(S_master))',
                support_selection=support_selection,
                support_definition=('complete multilook RSLC cell; all samples required; no SHP selection or interpolation' if support_selection=='full' else 'multilook RSLC cell; central pixel is SHP amplitude reference only; no interpolation'),
                homogeneity_interpretation=('not tested; complete coherent multilook support' if support_selection=='full' else ('unfiltered legacy KS mode; no homogeneity claim' if max_ks==1 else 'KS effect-size screen; not calibrated significance')),
                shp_count_interpretation='-1: not applicable in full support mode; otherwise legacy selected-sample count',
                status_codes='0: accepted; 1: insufficient or incomplete support; 2: degenerate linking; 3: low link model score; 4: DIFF mismatch or insufficient matched observations')
            if phase_model is not None:
                f.attrs.update(phase_correction='gamma_star_1x1_window',phase_manifest=str(phase_model.path),phase_manifest_signature=phase_model.signature,phase_geometry_epoch=phase_model.geometry_epoch,max_star_closure_rad=max_star_closure_rad)
                f.attrs['status_codes']+='; 5: deterministic phase QC failed'
            for k,v in {'dates':dates.astype('S10'),'ifg_pairs':pairs,'radar_rows':rows,'radar_cols':cols,'xy_m':xy,'amplitude_scale':scales,'point_variance_scale':variance_scales}.items(): f.create_dataset(k,data=v)
            def ds(k,shape,dtype,fill): return f.create_dataset(k,shape=shape,dtype=dtype,chunks=(min(n,128),*shape[1:]),fillvalue=fill)
            ph=ds('linked_phasor',(n,t),'c8',np.complex64(np.nan+1j*np.nan)); raw=ds('diff_wrapped_rad',(n,m),'f8',np.nan)
            linked=ds('linked_ifg_rad',(n,m),'f8',np.nan); matched=ds('matched_ifg',(n,m),'bool',False)
            mismatch=ds('diff_link_mismatch_rad',(n,m),'f8',np.nan)
            sc=ds('shp_count',(n,),'i4',-1 if support_selection=='full' else 0); sample_count=ds('support_sample_count',(n,),'i4',0); model=ds('phase_model_score',(n,),'f8',np.nan)
            frac=ds('dominant_fraction',(n,),'f8',np.nan); st=ds('support_status',(n,),'u1',255)
            counts=ds('matched_ifg_count',(n,),'i4',0)
            if phase_model is not None:
                phase_ok=ds('phase_qc_pass',(n,),'bool',False); phase_cycle=ds('phase_qc_max_cycle_rad',(n,),'f8',np.nan); phase_match=ds('phase_qc_match_fraction',(n,),'f8',np.nan)
            accepted=0
            for a,b in zip(starts[:-1],starts[1:]):
                ids=np.sort(order[a:b]); ty,tx=keys[a]; r0=int(ty)*tile; c0=int(tx)*tile
                r1=min(grid.ifg_shape[0],r0+tile); c1=min(grid.ifg_shape[1],c0+tile)
                win=RasterWindow(c0*range_looks,r0*azimuth_looks,(c1-c0)*range_looks,(r1-r0)*azimuth_looks)
                if phase_model is None:
                    stack=np.empty((win.height,win.width,t),dtype=np.complex64)
                    for j,reader in enumerate(readers): stack[:,:,j]=reader.read(win)/scales[j]
                else:
                    stack,phase_valid,closure=phase_model.correct(readers,win,scales)
                y=np.full((len(ids),m),np.nan); z=np.full((len(ids),t),np.nan+1j*np.nan,dtype=np.complex64)
                cs=np.zeros(len(ids),'i4'); ms=np.full(len(ids),np.nan); fs=ms.copy(); codes=np.full(len(ids),255,'u1')
                for j,reader in enumerate(diffs):
                    sample=reader.sample(rows[ids],cols[ids]); good=np.isfinite(sample)&(np.abs(sample)>0)
                    y[good,j]=np.angle(sample[good])
                if phase_model is not None:
                    gate,cmax,mfrac=footprint_qc(stack,phase_valid,closure,rows[ids]-r0,cols[ids]-c0,(range_looks,azimuth_looks),pairs,y,max_closure=max_star_closure_rad,max_mismatch=max_mismatch_rad,min_fraction=min_match_fraction)
                    phase_ok[ids]=gate; phase_cycle[ids]=cmax; phase_match[ids]=mfrac
                    for i in ids[~gate]:
                        rr=(int(rows[i])-r0)*azimuth_looks; cc=(int(cols[i])-c0)*range_looks
                        stack[rr:rr+azimuth_looks,cc:cc+range_looks]=0
                def link_one(i):
                    rr=(int(rows[i])-r0)*azimuth_looks; cc=(int(cols[i])-c0)*range_looks
                    return link_footprint(stack[rr:rr+azimuth_looks,cc:cc+range_looks],reference=reference_epoch,
                        max_ks=max_ks,min_samples=min_samples,min_support_fraction=min_support_fraction,estimator=estimator,
                        regularization=emi_regularization,backend=backend,budget=sub,support_selection=support_selection)
                for k,result in enumerate(tasks.map(link_one,ids)):
                    z[k]=result.phasor; cs[k]=result.shp_count; ms[k]=result.model_score; fs[k]=result.dominant_fraction; codes[k]=result.status
                li=directed_linked_ifgs(z,pairs,sign=phase_sign); good,delta=support_agreement(y,li,max_mismatch_rad=max_mismatch_rad)
                num=good.sum(axis=1); codes[(codes==0)&(~np.isfinite(ms)|(ms<min_model_score))]=3
                codes[(codes==0)&(num/m<min_match_fraction)]=4
                if phase_model is not None: codes[~gate]=5
                good[codes!=0]=False
                ph[ids]=z; raw[ids]=y; linked[ids]=li; matched[ids]=good; mismatch[ids]=delta
                sample_count[ids]=cs; sc[ids]=-1 if support_selection=='full' else cs; model[ids]=ms; frac[ids]=fs; st[ids]=codes; counts[ids]=num
                accepted+=int(np.sum(codes==0))
                if a==0 or b==n: print(f'[DS_SUPPORT] {b}/{n} cells, {accepted} accepted',flush=True)
            f.attrs['accepted_count']=accepted
        if phase_model is not None: phase_model.unchanged()
        if gamma_metadata_signature(project)!=source_signature: raise RuntimeError('GAMMA source metadata changed during support linking')
        os.link(tmp,out)
    finally: tmp.unlink(missing_ok=True)
    return out
