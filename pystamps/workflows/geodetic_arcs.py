"""S01: GAMMA-native control arc observation and estimation product.

Produces a versioned arc table for the subsequent network-adjustment stage.
The point and arc tables use the original multilook DIFF observation grid.
No displacement or corrected time series is published by this step.
"""
from __future__ import annotations
from dataclasses import asdict
import os
from pathlib import Path
import shutil
import tempfile
import h5py
import numpy as np
from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry
from pystamps.estimation.stochastic import ifg_covariance, MaskWhitening, ScaledWhitening, point_variance_scales
from pystamps.phase.geodetic_arc import ArcFitConfig, ArcVelocityGrid, fit_geodetic_arc, MISSING_INTEGER, STATUS
from pystamps.network.control import build_control_network
from pystamps.runtime.resources import ResourceBudget
from pystamps.runtime.parallel import plan_parallel, ParallelTasks


def estimate_gamma_geodetic_arcs(project, rows, cols, xy_m, quality, output, *,
         config: ArcFitConfig, cell_m, reference_point_id, max_arc_m,
         topo_sign, los_sign, phase_geometry_confirmed, epoch_sigma_rad, ifg_sigma_rad,
         xy_crs, geometry_epoch=0, range_looks=None, azimuth_looks=None,
         neighbors=6, per_cell=4, min_quality=0., budget=None, scratch_dir=None,
         epoch_valid=None, amplitude_break_count=None, quality_source="external", point_variance_scale=None, parallel_backend="serial",
         augmentation_method="off", augmentation_max_points=500, augmentation_max_attempts=1500):
    budget=budget or ResourceBudget.detect(work_bytes=1024**3)
    from pystamps.network.augment_control import validate_augmentation
    validate_augmentation(augmentation_method,augmentation_max_points,augmentation_max_attempts)
    rows=np.asarray(rows); cols=np.asarray(cols); xy=np.asarray(xy_m,dtype=float); quality=np.asarray(quality,dtype=float)
    n=len(xy); variance_scales=point_variance_scales(point_variance_scale,n)
    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu':
        raise ValueError('aligned integer multilook radar coordinates required')
    if not isinstance(xy_crs,str) or not xy_crs.strip(): raise ValueError('explicit projected metric coordinate system required')
    if not np.isfinite(max_arc_m) or max_arc_m<=0: raise ValueError('finite positive physical arc length limit required')
    if type(reference_point_id) is not int or not 0<=reference_point_id<n: raise ValueError('explicit original point reference index required')
    if phase_geometry_confirmed is not True: raise ValueError('phase geometry confirmation is required')
    output=Path(output).expanduser().resolve()
    if output.exists(): raise FileExistsError(output)
    if not output.parent.is_dir(): raise FileNotFoundError(output.parent)
    scratch=Path(scratch_dir).expanduser().resolve() if scratch_dir else None
    if scratch is not None and not scratch.is_dir(): raise FileNotFoundError(scratch)
    dates=project.network.acquisitions.dates; pairs=project.network.pairs; t=len(pairs)
    if epoch_valid is not None:
        epoch_valid=np.asarray(epoch_valid)
        if epoch_valid.shape!=(n,len(dates)) or epoch_valid.dtype.kind!='b': raise ValueError('amplitude validity must align to point/epoch axes')
    if amplitude_break_count is not None and np.shape(amplitude_break_count)!=(n,): raise ValueError('amplitude break counts must align to points')
    if t<config.min_observations: raise ValueError('project has fewer IFGs than required observations per arc')
    # Build sparse graph once; S02 owns rejection/reconnection and final datum.
    net=build_control_network(xy,quality,cell_m=cell_m,per_cell=per_cell,min_quality=min_quality,
          neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)
    ids=net.point_ids; nr=len(ids); m=len(net.edges); vs=variance_scales[ids]
    if not np.any(ids==reference_point_id): raise ValueError('reference point not selected; adjust quality/cell selection')
    if augmentation_method=="bridge_repair" and nr>augmentation_max_points:
        raise ValueError(f"bridge repair limited to {augmentation_max_points} selected controls; got {nr}")
    if m==0: raise ValueError('no arcs within declared radius')
    if len(np.unique(np.column_stack((rows[ids],cols[ids])),axis=0))!=nr:
        raise ValueError('duplicate control radar positions')
    geometry=GammaArcGeometry.from_project(project,rows[ids],cols[ids],geometry_epoch=geometry_epoch,
        range_looks=range_looks,azimuth_looks=azimuth_looks,topo_sign=topo_sign,los_sign=los_sign,
        phase_geometry_confirmed=phase_geometry_confirmed)
    nh,nv=config.grid_sizes()
    # Reserve geometry, covariance, mask cache and estimated grid/GLS scratch.
    reserve=192*n+256*nr+96*m+80*t*t+256*t+(epoch_valid.nbytes if epoch_valid is not None else 0)
    fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t
    cache_bytes=max(8*t*t,min(32*1024**2,budget.work_bytes//8))
    velocity_grid_bytes=ArcVelocityGrid.estimate_bytes(t,config)
    plan=plan_parallel(budget,fixed_bytes=reserve+cache_bytes+velocity_grid_bytes,per_worker_bytes=fit_bytes+256*t+8*t*t,
        min_shared_bytes=max(128*nr,128*t),max_tasks=min(m,512),backend=parallel_backend)
    free=plan.remaining_bytes
    Q,se,si=ifg_covariance(len(dates),pairs,epoch_sigma_rad,ifg_sigma_rad)
    whitening=MaskWhitening(2*Q,max_bytes=cache_bytes)
    velocity_grid=ArcVelocityGrid(geometry.velocity_rad_per_mm_yr,config,work_bytes=velocity_grid_bytes)
    # Bound I/O row blocks and HDF5 chunks. Dense histories stay on disk.
    block=min(m,512,max(1,free//max(1,128*t)))
    order=np.lexsort((cols[ids],rows[ids])); rr=rows[ids][order]; cc=cols[ids][order]
    fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); os.close(fd); tmpout=Path(name)
    try:
        with tempfile.TemporaryDirectory(prefix='pystamps-geodetic-',dir=scratch) as td:
            if shutil.disk_usage(td).free < 16*nr*t+1024**2: raise OSError('insufficient geodetic scratch space')
            node=np.memmap(Path(td)/'node_phase.f32',mode='w+',dtype=np.float32,shape=(nr,t))
            hc=np.memmap(Path(td)/'height_coeff.f64',mode='w+',dtype=np.float64,shape=(nr,t))
            try:
                for j in range(t):
                    reader=project.interferogram(j)
                    if reader.shape!=geometry.grid.ifg_shape or np.dtype(reader.dtype).kind!='c': raise ValueError('unexpected GAMMA DIFF geometry or dtype')
                    z=reader.sample(rr,cc); amp=np.abs(z)
                    ok=np.isfinite(z)&np.isfinite(amp)&(amp>0)
                    if epoch_valid is not None:
                        i0,i1=pairs[j]; ordered_ids=ids[order]
                        ok &= epoch_valid[ordered_ids,i0]&epoch_valid[ordered_ids,i1]
                    p=np.full(nr,np.nan,dtype=np.float32); p[ok]=np.angle(z[ok])
                    node[order,j]=p; hc[:,j]=geometry.height_column(j)
                node.flush(); hc.flush()
                with ParallelTasks(plan) as tasks, h5py.File(tmpout,'w') as f:
                    f.attrs.update(tasks.metadata())
                    f.attrs.update(schema='pystamps.geodetic_arcs.v1',status='arc_estimation_only',
                        phase_orientation='directed GAMMA DIFF; arc=v-u; no free IFG offset',
                        parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',
                        los_positive='toward radar',topo_phase_sign=topo_sign,los_phase_sign=los_sign,
                        wavelength_m=geometry.radar.wavelength,xy_crs=xy_crs,geometry_epoch=geometry_epoch,
                        range_looks=geometry.grid.range_looks,azimuth_looks=geometry.grid.azimuth_looks,
                        rslc_shape=geometry.grid.slc_shape,ifg_shape=geometry.grid.ifg_shape,
                        reference_point_id=reference_point_id,initial_components=net.component_count,
                        covariance_model='point i: scale_i * Q; Q=D diag(epoch_sigma_rad^2) D.T + diag(ifg_sigma_rad^2); arc marginal=(scale_u+scale_v)*Q; shared endpoints correlated',
                        covariance_interpretation='conditional on fixed integers and assumed noise; geometry/APS/ambiguity uncertainty not included',
                        geometry_model='production spherical look geometry; mean endpoint coefficient for differential height; discarded term bounded by max_abs_node_height_m',
                        search_method='per-arc separable coarse grid, distinct local peaks, iterative integer GLS; not globally certified',
                        fit_quality='arc_coherence=weighted magnitude; acceptance uses arc_model_score=weighted mean cosine at fixed datum',
                        status_codes='; '.join(f'{k}: {v}' for k,v in STATUS.items()))
                    for key,value in asdict(config).items(): f.attrs[key]=value
                    for key,value in {'dates':dates.astype('S10'),'ifg_pairs':pairs,'point_ids':ids,'xy_m':net.xy_m,
                        'quality':quality[ids],'radar_rows':rows[ids],'radar_cols':cols[ids],
                        'rslc_center_rows':geometry.points.azimuth_original,'rslc_center_cols':geometry.points.range_original,
                        'slant_range_m':geometry.points.slant_range,'incidence_rad':geometry.points.incidence_angle,
                        'look_angle_rad':geometry.points.look_angle,'edges':net.edges,'component_labels':net.component_labels,
                        'velocity_coefficient_rad_per_mm_yr':geometry.velocity_rad_per_mm_yr,
                        'point_ifg_covariance_rad2':Q,'point_variance_scale':vs,'epoch_sigma_rad':se,'ifg_sigma_rad':si}.items(): f.create_dataset(key,data=value)
                    f.attrs['quality_source']=quality_source
                    if amplitude_break_count is not None: f.create_dataset('amplitude_break_count',data=np.asarray(amplitude_break_count)[ids])
                    if epoch_valid is not None: f.create_dataset('amplitude_epoch_valid',data=epoch_valid[ids],chunks=(min(nr,256),len(dates)))
                    bn=min(nr,256)
                    hp=f.create_dataset('height_coefficient_rad_per_m',shape=(nr,t),dtype='float64',chunks=(bn,t))
                    npd=f.create_dataset('node_wrapped_phase_rad',shape=(nr,t),dtype='float32',chunks=(bn,t))
                    for a in range(0,nr,bn): hp[a:a+bn]=hc[a:a+bn]; npd[a:a+bn]=node[a:a+bn]
                    def dataset(key,shape,dtype,fill):
                        return f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(m,block),*shape[1:]),fillvalue=fill)
                    params=dataset('arc_parameters',(m,2),'float64',np.nan)
                    pcov=dataset('arc_parameter_covariance',(m,2,2),'float64',np.nan)
                    ints=dataset('arc_integers',(m,t),'int32',MISSING_INTEGER)
                    valid=dataset('arc_valid',(m,t),'bool',False)
                    unwrapped=dataset('arc_unwrapped_rad',(m,t),'float64',np.nan)
                    residual=dataset('arc_model_residual_rad',(m,t),'float64',np.nan)
                    status=dataset('arc_status',(m,),'uint8',255)
                    metrics={k:dataset(k,(m,),'float64',np.nan) for k in ('arc_coherence','arc_model_score','arc_objective','arc_objective_gap','arc_geometry_error_bound_rad','arc_condition')}
                    counts={k:dataset(k,(m,),'int32',0) for k in ('arc_tested_hypotheses','arc_candidate_peaks','arc_dof')}
                    accepted=0
                    for a in range(0,m,block):
                        b=min(a+block,m); e=net.edges[a:b]; u,v=e.T
                        diff=np.asarray(node[v],dtype=float)-np.asarray(node[u],dtype=float)
                        diff=(diff+np.pi)%(2*np.pi)-np.pi
                        hu=hc[u]; hv=hc[v]
                        def fit_one(i):
                            return fit_geodetic_arc(diff[i],hu[i],hv[i],geometry.velocity_rad_per_mm_yr,ScaledWhitening(whitening,(vs[u[i]]+vs[v[i]])/2),config,work_bytes=fit_bytes,velocity_grid=velocity_grid)
                        fits=list(tasks.map(fit_one,range(len(e))))
                        sl=slice(a,b); params[sl]=[x.parameters for x in fits]; pcov[sl]=[x.covariance for x in fits]
                        ints[sl]=[x.integers for x in fits]; valid[sl]=[x.valid for x in fits]
                        unwrapped[sl]=[x.unwrapped for x in fits]; residual[sl]=[x.residual for x in fits]
                        codes=np.array([x.status for x in fits],dtype=np.uint8); status[sl]=codes; accepted+=int(np.sum(codes==0))
                        for k,attr in [('arc_coherence','coherence'),('arc_model_score','model_score'),('arc_objective','objective'),('arc_objective_gap','objective_gap'),('arc_geometry_error_bound_rad','geometry_error_bound_rad'),('arc_condition','condition')]: metrics[k][sl]=[getattr(x,attr) for x in fits]
                        for k,attr in [('arc_tested_hypotheses','tested_hypotheses'),('arc_candidate_peaks','candidate_peaks'),('arc_dof','dof')]: counts[k][sl]=[getattr(x,attr) for x in fits]
                        if a==0 or b==m or (a//block)%20==0: print(f'[GEODETIC] {b}/{m} arcs, {accepted} locally accepted',flush=True)
                    f.attrs['accepted_arc_count']=accepted
            finally:
                del node,hc
        if augmentation_method=="bridge_repair":
            from pystamps.network.augment_control import augment_private_product
            # Original product is still private; publish only after augmentation succeeds.
            del whitening,velocity_grid,Q
            augment_private_product(tmpout,max_arc_m=max_arc_m,budget=budget,max_points=augmentation_max_points,max_attempts=augmentation_max_attempts)
        os.link(tmpout,output)
    finally: tmpout.unlink(missing_ok=True)
    return output
