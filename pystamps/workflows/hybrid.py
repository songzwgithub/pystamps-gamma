"""PS-control/DS densification in a shared source-phase datum.

Input DIFF and aligned RSLC products must describe the same radar grid and
phase preprocessing. This research path is model-dependent; agreement
between anchors that share a DS observation does not certify integer fixes.
"""
from __future__ import annotations
from pathlib import Path
import os
import tempfile
import h5py
import numpy as np
from scipy.spatial import cKDTree
from pystamps.phase.referenced_search import search_referenced_phase
from pystamps.runtime.resources import ResourceBudget

STATUS = {0: 'accepted', 1: 'invalid DS quality', 2: 'insufficient accepted anchors',
          3: 'inconsistent anchor solutions', 4: 'duplicate PS radar position'}


def _phase_reference(z, reference):
    z=np.asarray(z,dtype=np.complex64)
    amp=np.abs(z)
    valid=np.isfinite(z).all(axis=1)&np.isfinite(amp).all(axis=1)&(amp>0).all(axis=1)
    out=np.full(z.shape,np.nan+1j*np.nan,dtype=np.complex64)
    unit=z[valid]/amp[valid]
    out[valid]=unit*unit[:,reference,None].conj()
    return out,valid


def _sample_anchors(project, rows, cols, shape, reference, sign):
    order=np.lexsort((cols,rows)); t=len(project.network.acquisitions.dates)
    z=np.empty((len(rows),t),dtype=np.complex64)
    for i in range(t):
        reader=project.rslc(i)
        if reader.shape!=shape or np.dtype(reader.dtype).kind!='c':
            raise ValueError('aligned RSLC and DIFF must use the same complex radar grid')
        z[order,i]=reader.sample(rows[order],cols[order])
    z,valid=_phase_reference(z,reference)
    if sign==-1: z=z.conj()
    return z,valid


def fuse_gamma_ps_ds(project, control_path, linked_path, target_data, output, *,
                     same_geometry, phase_sign, xy_crs, max_anchor_distance_m,
                     max_control_mismatch_rad, max_anchor_spread_rad,
                     min_dominant_fraction, min_model_score, min_shp=8,
                     min_score_gap=0.0, neighbors=4, min_anchors=2,
                     budget=None, wavelength_m=None, phase_to_los_sign=None):
    """Densify from multiple PS anchors using bounded differential-phase hypotheses.

    target_data is an NPZ-like mapping: rows, cols, xy_m, dates,
    acquisition_design (epochs, parameters), candidates (hypotheses, parameters).
    The design maps *differential* parameter values to source-phase radians.
    It must be zero at the same acquisition datum. Output includes all PS and DS
    rows, but rejected DS rows remain NaN. No interpolation replaces observations.
    """
    if same_geometry is not True or not isinstance(xy_crs,str) or not xy_crs.strip():
        raise ValueError('explicit common radar geometry and projected metric CRS required')
    if phase_sign not in (-1,1) or not np.isfinite(max_anchor_distance_m) or max_anchor_distance_m<=0:
        raise ValueError('explicit phase sign and positive finite anchor radius required')
    if not (0<max_control_mismatch_rad<=np.pi and 0<max_anchor_spread_rad<np.pi):
        raise ValueError('phase mismatch/spread limits must be positive and below one half cycle')
    if not (0<=min_dominant_fraction<=1 and -1<=min_model_score<=1 and 0<=min_score_gap<=2):
        raise ValueError('invalid phase quality limits')
    if not (2<=min_anchors<=neighbors and min_shp>=2):
        raise ValueError('require at least two anchors and two SHP samples')
    if (wavelength_m is None)!=(phase_to_los_sign is None):
        raise ValueError('wavelength and phase-to-LOS sign must be specified together')
    if wavelength_m is not None and (not np.isfinite(wavelength_m) or wavelength_m<=0 or phase_to_los_sign not in (-1,1)):
        raise ValueError('invalid wavelength or LOS sign')
    budget=budget or ResourceBudget.detect()
    dates=project.network.acquisitions.dates.astype('datetime64[D]')
    t=len(dates)
    rows=np.asarray(target_data['rows']); cols=np.asarray(target_data['cols']); xy=np.asarray(target_data['xy_m'],dtype=np.float64)
    A=np.asarray(target_data['acquisition_design'],dtype=np.float64); H=np.asarray(target_data['candidates'],dtype=np.float64)
    n=len(rows)
    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu' or xy.shape!=(n,2) or not np.isfinite(xy).all() or n<1:
        raise ValueError('finite target coordinates and integer radar indices required')
    if not np.array_equal(np.asarray(target_data['dates']).astype('datetime64[D]'),dates):
        raise ValueError('target dates differ from GAMMA source order')
    if A.ndim!=2 or A.shape[0]!=t or not A.shape[1] or H.ndim!=2 or H.shape[1]!=A.shape[1] or len(H)<2:
        raise ValueError('invalid differential-phase model or candidate grid')
    if not np.isfinite(A).all() or not np.isfinite(H).all() or np.linalg.matrix_rank(A)!=A.shape[1] or len(np.unique(H,axis=0))!=len(H):
        raise ValueError('full-rank finite design and distinct finite candidate rows required')
    output=Path(output).expanduser().resolve()
    if output.exists(): raise FileExistsError(output)
    if not output.parent.is_dir(): raise FileNotFoundError(output.parent)
    with h5py.File(control_path,'r') as c,h5py.File(linked_path,'r') as d:
        if c.attrs.get('schema')!='pystamps.control_phase.v1' or d.attrs.get('schema')!='pystamps.ds_linked_phase.v1':
            raise ValueError('unsupported control or linked-phase schema')
        if not bool(d.attrs.get('phase_aligned',False)) or d.attrs.get('phase_convention')!='S_epoch * conj(S_reference)':
            raise ValueError('unsupported DS phase convention or alignment')
        for f in (c,d):
            if not np.array_equal(f['dates'][:].astype('datetime64[D]'),dates):
                raise ValueError('input product dates differ from GAMMA order')
        if not np.array_equal(c['ifg_pairs'][:],project.network.pairs):
            raise ValueError('control interferogram network differs from GAMMA')
        ref=int(c.attrs['reference_epoch'])
        if not 0<=ref<t or int(d.attrs['reference_epoch'])!=ref or np.max(np.abs(A[ref]))>1e-10:
            raise ValueError('control, DS and design must share the same temporal datum')
        if c['arc_status'].shape!=(len(project.network.pairs),) or c.attrs['spatial_redundancy']<1 or c.attrs['temporal_redundancy']<1 or np.any(c['arc_status'][:]!=0):
            raise ValueError('redundant control graph and completed local integer search required')
        if 'robust_converged' in c.attrs and not bool(c.attrs['robust_converged']):
            raise ValueError('control robust adjustment has not converged')
        if d['phasor'].dtype.kind!='c' or d['phasor'].shape!=(n,t) or d['radar_rows'].shape!=(n,) or d['radar_cols'].shape!=(n,) or d['shp_count'].shape!=(n,) or d['dominant_fraction'].shape!=(n,) or d['eigen_gap'].shape!=(n,):
            raise ValueError('invalid DS product dimensions')
        nr=c['point_ids'].shape[0]
        if c['point_ids'].ndim!=1 or c['point_ids'].dtype.kind not in 'iu' or nr<min_anchors or c['acquisition_phase_rad'].shape!=(nr,t):
            raise ValueError('invalid control product dimensions')
        # Reserve arrays that persist across blocks; sparse inputs are not loaded as dense grids.
        persistent=192*n+192*nr+96*nr*t+32*(A.size+H.size)+256*t*t
        remaining=budget.work_bytes-persistent
        if remaining<=0: raise MemoryError('control/target metadata exceeds working budget')
        pr=c['radar_rows'][:]; pc=c['radar_cols'][:]; pxy=c['xy_m'][:]; ids=c['point_ids'][:]; pphase=c['acquisition_phase_rad'][:]
        if pr.shape!=(nr,) or pc.shape!=(nr,) or pxy.shape!=(nr,2) or pr.dtype.kind not in 'iu' or pc.dtype.kind not in 'iu' or not np.isfinite(pxy).all() or not np.isfinite(pphase).all() or len(np.unique(ids))!=nr:
            raise ValueError('invalid PS coordinates, identities or phase')
        rid=np.flatnonzero(ids==int(c.attrs['reference_point_id']))
        if len(rid)!=1 or not np.allclose(pphase[rid[0]],0,atol=1e-6,rtol=0) or not np.allclose(pphase[:,ref],0,atol=1e-6,rtol=0):
            raise ValueError('control spatial or temporal datum is not zero')
        shape=project.rslc(0).shape; height,width=shape
        for i in range(len(project.network.pairs)):
            if project.interferogram(i).shape!=shape:
                raise ValueError('DIFF and RSLC radar grids differ; explicit geocoding/resampling is required')
        for r,q in ((pr,pc),(rows,cols)):
            if np.any(r<0) or np.any(q<0) or np.any(r>=height) or np.any(q>=width):
                raise ValueError('radar index outside common grid')
        pskeys=pr.astype(np.int64)*width+pc.astype(np.int64)
        dskeys=rows.astype(np.int64)*width+cols.astype(np.int64)
        if len(np.unique(pskeys))!=nr or len(np.unique(dskeys))!=n:
            raise ValueError('duplicate radar positions within input product')
        duplicate=np.isin(dskeys,pskeys)
        z,valid=_sample_anchors(project,pr,pc,shape,ref,phase_sign)
        if not valid[rid[0]]: raise ValueError('spatial reference has invalid RSLC samples')
        mismatch=np.full(nr,np.nan)
        mismatch[valid]=np.sqrt(np.mean(np.angle(z[valid]*z[rid[0]].conj()*np.exp(-1j*pphase[valid]))**2,axis=1))
        good=np.flatnonzero(valid & (mismatch<=max_control_mismatch_rad))
        if len(good)<min_anchors:
            raise ValueError('too few PS anchors agree with aligned RSLC source phase; check sign/preprocessing')
        tree=cKDTree(pxy[good]); k=min(neighbors,len(good))
        # Half of remaining memory for per-target arrays, half for model search.
        row_bytes=256*k*t+256*t+512*k+512
        block=min(n,max(1,(remaining//2)//row_bytes),4096)
        if row_bytes>remaining//2: raise MemoryError('insufficient hybrid target scratch budget')
        sub=ResourceBudget(budget.cpu_threads,remaining//2)
        fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); os.close(fd); tmp=Path(name)
        try:
            with h5py.File(tmp,'w') as f:
                f.attrs.update(schema='pystamps.hybrid_phase.v1',status='experimental',phase_units='rad',
                    reference_point_id=int(c.attrs['reference_point_id']),reference_epoch=ref,
                    source_phase_sign=int(phase_sign),xy_crs=xy_crs,control_source=str(Path(control_path).resolve()),
                    ds_source=str(Path(linked_path).resolve()),same_geometry=True,
                    model='referenced differential candidate search; local model-dependent integer initialization',
                    max_anchor_distance_m=max_anchor_distance_m,max_control_mismatch_rad=max_control_mismatch_rad,
                    max_anchor_spread_rad=max_anchor_spread_rad,min_dominant_fraction=min_dominant_fraction,
                    min_model_score=min_model_score,min_score_gap=min_score_gap,min_shp=min_shp,min_anchors=min_anchors,
                    status_codes='; '.join(f'{key}: {value}' for key,value in STATUS.items()))
                f.create_dataset('dates',data=dates.astype('S10')); f.create_dataset('ifg_pairs',data=project.network.pairs)
                f.create_dataset('acquisition_design_rad_per_parameter',data=A); f.create_dataset('candidate_parameters',data=H)
                f.create_dataset('radar_rows',data=np.r_[pr,rows]); f.create_dataset('radar_cols',data=np.r_[pc,cols]); f.create_dataset('xy_m',data=np.vstack((pxy,xy)))
                f.create_dataset('source_type',data=np.r_[np.zeros(nr,np.uint8),np.ones(n,np.uint8)])
                f.create_dataset('source_index',data=np.r_[ids,np.arange(n)])
                f.create_dataset('control_anchor_mismatch_rad',data=mismatch)
                f.create_dataset('control_anchor_eligible',data=np.isin(np.arange(nr),good))
                chunk=(min(nr+n,256),t)
                ph=f.create_dataset('acquisition_phase_rad',shape=(nr+n,t),dtype='float64',chunks=chunk,fillvalue=np.nan); ph[:nr]=pphase
                status=f.create_dataset('point_status',shape=(nr+n,),dtype='uint8',fillvalue=0)
                count=f.create_dataset('anchor_count',shape=(nr+n,),dtype='int32',fillvalue=0)
                spread=f.create_dataset('anchor_spread_rad',shape=(nr+n,),dtype='float32',fillvalue=np.nan)
                aid=f.create_dataset('anchor_point_ids',shape=(nr+n,k),dtype='int64',fillvalue=-1)
                score_ds=f.create_dataset('anchor_model_score',shape=(nr+n,k),dtype='float32',fillvalue=np.nan)
                gap_ds=f.create_dataset('anchor_score_gap',shape=(nr+n,k),dtype='float32',fillvalue=np.nan)
                index_ds=f.create_dataset('anchor_candidate_index',shape=(nr+n,k),dtype='int64',fillvalue=-1)
                f.create_dataset('ds_shp_count',shape=(nr+n,),dtype='int32',fillvalue=0)
                f.create_dataset('ds_dominant_fraction',shape=(nr+n,),dtype='float32',fillvalue=np.nan)
                los=None; factor=None
                if wavelength_m is not None:
                    factor=phase_to_los_sign*wavelength_m*1000/(4*np.pi)
                    f.attrs.update(wavelength_m=wavelength_m,phase_to_los_sign=int(phase_to_los_sign),los_positive='toward radar',los_units='mm',los_interpretation='source-phase equivalent; not independently atmosphere-corrected displacement')
                    los=f.create_dataset('los_equivalent_mm',shape=(nr+n,t),dtype='float32',chunks=chunk,fillvalue=np.nan); los[:nr]=pphase*factor
                for a in range(0,n,block):
                    b=min(n,a+block); size=b-a; sl=slice(nr+a,nr+b)
                    if not np.array_equal(rows[a:b],d['radar_rows'][a:b]) or not np.array_equal(cols[a:b],d['radar_cols'][a:b]):
                        raise ValueError('target radar indices differ from DS product order')
                    z_ds=d['phasor'][a:b]
                    raw,valid_ds=_phase_reference(z_ds,ref)
                    valid_ds &= np.abs(z_ds[:,ref]-1)<=1e-5
                    if phase_sign==-1: raw=raw.conj()
                    shp=d['shp_count'][a:b]; frac=d['dominant_fraction'][a:b]; eg=d['eigen_gap'][a:b]
                    f['ds_shp_count'][sl]=shp; f['ds_dominant_fraction'][sl]=frac
                    ok=valid_ds&(shp>=min_shp)&np.isfinite(frac)&(frac>=min_dominant_fraction)&np.isfinite(eg)&(eg>0)&~duplicate[a:b]
                    st=np.where(duplicate[a:b],4,np.where(ok,2,1)).astype(np.uint8)
                    dist,j=tree.query(xy[a:b],k=k,distance_upper_bound=max_anchor_distance_m,workers=budget.cpu_threads)
                    keep=ok[:,None] & np.isfinite(dist) & (j<len(good))
                    rr,kk=np.where(keep)
                    estimate=np.full((size,k,t),np.nan); score=np.full((size,k),np.nan); gaps=score.copy(); ai=np.full((size,k),-1,dtype=np.int64); ci=ai.copy()
                    if len(rr):
                        control_ix=good[j[rr,kk]]
                        diff=raw[rr]*z[control_ix].conj()
                        result=search_referenced_phase(diff,A,H,reference=ref,budget=sub)
                        score[rr,kk]=result.score; gaps[rr,kk]=result.score_gap; ai[rr,kk]=ids[control_ix]; ci[rr,kk]=result.candidate_index
                        fit=(result.score>=min_model_score)&(result.score_gap>max(1e-10,min_score_gap))
                        estimate[rr[fit],kk[fit]]=result.phase_rad[fit]+pphase[control_ix[fit]]
                    accepted=np.isfinite(estimate).all(axis=2); counts=accepted.sum(axis=1)
                    eligible=np.flatnonzero(counts>=min_anchors)
                    out=np.full((size,t),np.nan); spr=np.full(size,np.nan)
                    if len(eligible):
                        vals=estimate[eligible]; spr[eligible]=np.max(np.nanmax(vals,axis=1)-np.nanmin(vals,axis=1),axis=1)
                        agreed=eligible[spr[eligible]<=max_anchor_spread_rad]; st[eligible]=3; st[agreed]=0
                        # Use nearest accepted anchor; do not treat correlated anchors as independent weights.
                        primary=np.argmax(accepted[agreed],axis=1)
                        out[agreed]=estimate[agreed,primary]; out[agreed,ref]=0
                    ph[sl]=out; status[sl]=st; count[sl]=counts; spread[sl]=spr; aid[sl]=ai; score_ds[sl]=score; gap_ds[sl]=gaps; index_ds[sl]=ci
                    if los is not None: los[sl]=out*factor
                f.attrs['ps_count']=nr; f.attrs['ds_count']=n; f.attrs['ds_accepted_count']=sum(int(np.count_nonzero(status[a:min(nr+n,a+4096)]==0)) for a in range(nr,nr+n,4096))
            os.link(tmp,output)
        finally: tmp.unlink(missing_ok=True)
    return output
