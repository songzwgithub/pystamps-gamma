"""S04: common-datum PS/DS-assisted densification, physical refit and APS."""
from dataclasses import fields,replace
import os
from pathlib import Path
import shutil
import tempfile
import h5py
import numpy as np
from scipy.spatial import cKDTree
from pystamps.phase.geodetic_densify import fit_target,wrap
from pystamps.phase.geodetic_arc import ArcVelocityGrid
from pystamps.estimation.stochastic import MaskWhitening, ScaledWhitening, point_variance_scales
from pystamps.estimation.correlated_network import TemporalProjector
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, deformation_design, temporal_atmosphere_residual,differential_prediction,SpatialAPSProjector
from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry
from pystamps.runtime.resources import ResourceBudget
from pystamps.runtime.parallel import plan_parallel, ParallelTasks
from pystamps.io.gamma.source_identity import gamma_metadata_signature
from pystamps.estimation.aps_temporal_cache import APSResidualProjector
from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest


def predict_new_targets(anchor_xy,residual,eligible,target_xy,observed,ref_xy,cfg,*,workers=1,block=512):
    """Predict target-reference APS using S03's same conditional model, only PS anchors."""
    return SpatialAPSProjector(anchor_xy,eligible,target_xy,ref_xy,cfg,workers=workers,block=block).predict(residual,observed)


def checked_temporal_solution(projector, y, *, min_redundancy, max_rms_rad):
    phase,residual,dof=projector.solve(y)
    good=np.isfinite(residual)
    rms=float(np.sqrt(np.mean(residual[good]**2))) if good.any() else np.nan
    accepted=dof>=min_redundancy and np.isfinite(rms) and rms<=max_rms_rad
    return phase,residual,dof,rms,accepted


def densify_geodetic(project,network_path,aps_path,support_path,output,*,config,
                      max_anchor_distance_m,neighbors=6,min_anchors=2,min_consensus_fraction=0.75,
                      min_temporal_redundancy=1,max_temporal_rms_rad=.6,max_fit_rms_rad=2.,anchor_policy='unflagged',
                      budget=None,scratch_dir=None,temporal_qc="diagnose",temporal_alpha=.01,temporal_max_cycles=2,temporal_min_gap=9.,temporal_max_errors=1,temporal_max_hypotheses=1000000,temporal_integer_kernel="auto",
                      ds_observation='raw_diff',linked_epoch_sigma_rad=None,max_linked_geometry_error_rad=.3,parallel_backend='serial'):
    budget=budget or ResourceBudget.detect(work_bytes=1024**3)
    if not np.isfinite(max_anchor_distance_m) or max_anchor_distance_m<=0 or not 2<=min_anchors<=neighbors<=64 or not 0<min_consensus_fraction<=1 or min_temporal_redundancy<1 or not np.isfinite(max_temporal_rms_rad) or max_temporal_rms_rad<=0 or not np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0 or anchor_policy not in ('unflagged','all_estimable'):
        raise ValueError('invalid densification controls')
    if type(temporal_max_errors) is not int or temporal_max_errors not in (1,2) or type(temporal_max_hypotheses) is not int or temporal_max_hypotheses<1: raise ValueError("invalid temporal hypothesis bounds")
    if temporal_integer_kernel not in ('auto','python','native') or temporal_qc not in ('off','diagnose','reject') or not 0<temporal_alpha<1 or type(temporal_max_cycles) is not int or not 1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or temporal_min_gap<0: raise ValueError('invalid temporal hypothesis settings')
    if ds_observation not in ('raw_diff','linked') or not np.isfinite(max_linked_geometry_error_rad) or max_linked_geometry_error_rad<=0:
        raise ValueError('invalid DS observation or geometry tolerance')
    if ds_observation=='linked' and (linked_epoch_sigma_rad is None or not np.isfinite(linked_epoch_sigma_rad) or linked_epoch_sigma_rad<=0):
        raise ValueError('linked observation requires calibrated positive linked_epoch_sigma_rad')
    if ds_observation=='raw_diff' and linked_epoch_sigma_rad is not None:
        raise ValueError('linked_epoch_sigma_rad is only valid for linked observation')
    out=Path(output).resolve(); src=Path(network_path).resolve(); ap=Path(aps_path).resolve(); sp=Path(support_path).resolve()
    if out.exists(): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    dates=project.network.acquisitions.dates; pairs=project.network.pairs; ne=len(dates); t=len(pairs)
    with h5py.File(src,'r') as c,h5py.File(ap,'r') as a,h5py.File(sp,'r') as d:
        if c.attrs.get('schema')!='pystamps.geodetic_network.v1' or a.attrs.get('schema')!='pystamps.geodetic_aps.v1' or d.attrs.get('schema')!='pystamps.geodetic_support.v1': raise ValueError('S02, S03 and S04 support schemas required')
        if Path(a.attrs['source_network']).resolve()!=src: raise ValueError('APS must derive from supplied network')
        for f in (c,a,d):
            if not np.array_equal(f['dates'][:].astype('datetime64[D]'),dates): raise ValueError('acquisition axis mismatch')
        for f in (c,d):
            if not np.array_equal(f['ifg_pairs'][:],pairs): raise ValueError('directed IFG axis mismatch')
        for key in ('reference_epoch','xy_crs'):
            if c.attrs[key]!=a.attrs[key] or c.attrs[key]!=d.attrs[key]: raise ValueError(f'{key} mismatch')
        for key in ('reference_point_id','reference_height_m','wavelength_m','los_phase_sign'):
            if c.attrs[key]!=a.attrs[key]: raise ValueError(f'network/APS {key} mismatch')
        for key in ('range_looks','azimuth_looks','rslc_shape','ifg_shape'):
            if not np.array_equal(c.attrs[key],d.attrs[key]): raise ValueError(f'{key} mismatch')
        support_selection=d.attrs.get('support_selection','ks')
        if support_selection not in ('ks','full'): raise ValueError('unknown support selection')
        support_code=2 if support_selection=='full' else (3 if d.attrs.get('shp_max_ks',np.nan)==1 else 1)
        if d.attrs.get('phase_correction')=='gamma_star_1x1_window':
            from pystamps.io.gamma.star_phase import manifest_signature
            if int(d.attrs['phase_geometry_epoch'])!=int(c.attrs['geometry_epoch']) or manifest_signature(d.attrs['phase_manifest'])!=d.attrs['phase_manifest_signature']:
                raise ValueError('star phase model changed or geometry epoch differs')
        source_signature=gamma_metadata_signature(project)
        if not bool(d.attrs.get('phase_aligned',False)) or d.attrs.get('source_metadata_signature')!=source_signature: raise ValueError('aligned support from the unchanged GAMMA source required')
        nr=c['point_ids'].shape[0]; n=d['radar_rows'].shape[0]; ref_epoch=int(c.attrs['reference_epoch']); rh=float(c.attrs['reference_height_m'])
        if nr<min_anchors+1 or n<1 or not 0<=ref_epoch<ne or not np.isfinite(rh) or abs(rh)>config.max_abs_node_height_m: raise ValueError('invalid point or reference axis/height bound')
        reserve=512*n+1024*nr+256*t*t+256*t*ne+128*ne*ne
        nh,nv=config.grid_sizes(); fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t
        velocity_grid_bytes=ArcVelocityGrid.estimate_bytes(t,config)
        plan=plan_parallel(budget,fixed_bytes=reserve+32*1024**2+velocity_grid_bytes,per_worker_bytes=fit_bytes+256*neighbors*t+8*t*t,
            min_shared_bytes=max(1024**2,256*(t+ne)),max_tasks=min(n,256),backend=parallel_backend)
        free=plan.remaining_bytes
        rows=d['radar_rows'][:]; cols=d['radar_cols'][:]; xy=d['xy_m'][:]
        pr=c['radar_rows'][:]; pc=c['radar_cols'][:]; pxy=c['xy_m'][:]; ids=c['point_ids'][:]; flag=c['node_model_flag'][:]; ppar=c['node_parameters'][:]
        if xy.shape!=(n,2) or pxy.shape!=(nr,2) or not np.isfinite(xy).all() or not np.isfinite(pxy).all(): raise ValueError('invalid coordinates')
        for key in ('point_ids','radar_rows','radar_cols','xy_m','node_model_flag','node_parameters','node_parameter_covariance'):
            if not np.array_equal(c[key][:],a[key][:],equal_nan=True): raise ValueError(f'network/APS {key} differs')
        for key in ('diff_wrapped_rad','linked_ifg_rad','matched_ifg'):
            if d[key].shape!=(n,t): raise ValueError('support IFG dimension differs')
        if c['relative_ifg_phase_rad'].shape!=(nr,t) or c['height_coefficient_rad_per_m'].shape!=(nr,t) or c['acquisition_phase_rad'].shape!=(nr,ne): raise ValueError('control phase axis mismatch')
        ref=np.flatnonzero(ids==c.attrs['reference_point_id']);
        if len(ref)!=1: raise ValueError('missing spatial reference')
        ref=int(ref[0]); cvs=point_variance_scales(c["point_variance_scale"][:] if "point_variance_scale" in c else None,nr); dvs=point_variance_scales(d["point_variance_scale"][:] if "point_variance_scale" in d else None,n); width=int(c.attrs['ifg_shape'][1]); height=int(c.attrs['ifg_shape'][0])
        for rr,cc in ((rows,cols),(pr,pc)):
            if rr.dtype.kind not in 'iu' or cc.dtype.kind not in 'iu' or np.any(rr<0) or np.any(cc<0) or np.any(rr>=height) or np.any(cc>=width): raise ValueError('invalid multilook coordinates')
        if len(np.unique(rows.astype('i8')*width+cols))!=n or len(np.unique(pr.astype('i8')*width+pc))!=nr: raise ValueError('duplicate within source')
        duplicate=np.isin(rows.astype('i8')*width+cols,pr.astype('i8')*width+pc)
        # Construct baseline geometry once; recalculate target pixel coefficients in blocks.
        geometry=GammaArcGeometry.from_project(project,rows[:1],cols[:1],geometry_epoch=int(c.attrs['geometry_epoch']),
            range_looks=int(c.attrs['range_looks']),azimuth_looks=int(c.attrs['azimuth_looks']),
            topo_sign=int(c.attrs['topo_phase_sign']),los_sign=int(c.attrs['los_phase_sign']),phase_geometry_confirmed=True)
        if not np.isclose(geometry.radar.wavelength,c.attrs['wavelength_m'],rtol=1e-10,atol=0) or not np.allclose(geometry.velocity_rad_per_mm_yr,c['velocity_coefficient_rad_per_mm_yr'][:],rtol=1e-10,atol=1e-12): raise ValueError('physical geometry/velocity coefficients differ')
        Q=2*c['point_ifg_covariance_rad2'][:]; vcoef=geometry.velocity_rad_per_mm_yr; href=c['height_coefficient_rad_per_m'][ref];
        velocity_grid=ArcVelocityGrid(vcoef,config,work_bytes=velocity_grid_bytes)
        linked_model=None
        if ds_observation=='linked':
            from pystamps.estimation.linked_observation import LinkedObservationModel
            linked_model=LinkedObservationModel(pairs,ne,linked_epoch_sigma_rad,cvs[ref]*Q/2)
            Q=linked_model.covariance
        white=MaskWhitening(Q,max_bytes=max(8*t*t+256,32*1024**2)); temporal=TemporalProjector(pairs,Q,n_epochs=ne,reference=ref_epoch)
        tester=TemporalHypothesisTest(pairs,Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//8,32*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses,integer_kernel=temporal_integer_kernel) if temporal_qc!='off' else None
        eligible=(flag==0) if anchor_policy=='unflagged' else np.isin(flag,[0,1])
        eligible &= np.isfinite(ppar).all(axis=1)&(np.abs(ppar[:,0]+rh)<=config.max_abs_node_height_m); eligible[ref]=False
        anchor_ids=np.flatnonzero(eligible)
        if len(anchor_ids)<min_anchors: raise ValueError('too few eligible nonreference PS anchors')
        tree=cKDTree(pxy[anchor_ids]); k=min(neighbors,len(anchor_ids)); block=max(1,min(256,(free*3//4)//max(1,256*(t+ne)+128*k)))
        apscfg=APSConfig(**{f.name:a.attrs.get(f.name,'separate' if f.name=='kriging_solver' else f.default) for f in fields(APSConfig)})
        A,names=deformation_design(dates,ref_epoch,apscfg.deformation_model)
        if not np.array_equal(a['model_names'][:],np.asarray(names,dtype='S40')) or not np.allclose(a['model_design'][:],A): raise ValueError('APS model design differs')
        apseligible=a['aps_anchor_eligible'][:].astype(bool); apseligible[ref]=False
        # Validate source raw anchor phase modulo 2pi against S02. Sample once per IFG.
        reference_raw=np.full(t,np.nan)
        order=np.lexsort((pc,pr));
        for j in range(t):
            z=project.interferogram(j).sample(pr[order],pc[order]); zz=np.empty(nr,dtype=np.complex64); zz[order]=z
            if np.isfinite(zz[ref]) and abs(zz[ref])>0: reference_raw[j]=np.angle(zz[ref])
            y=c['relative_ifg_phase_rad'][:,j]; good=np.isfinite(y)
            if good.any():
                if not np.isfinite(reference_raw[j]) or np.any(~np.isfinite(zz[good])|(np.abs(zz[good])==0)) or np.max(np.abs(wrap(y[good]-np.angle(zz[good])+reference_raw[j])))>1e-5:
                    raise ValueError(f'S02 anchor phase inconsistent with GAMMA DIFF {j}')
        with tempfile.TemporaryDirectory(prefix='pystamps-densify-',dir=scratch_dir) as td:
            if shutil.disk_usage(td).free<8*nr*(2*t+ne)+1024**2: raise OSError('insufficient densification scratch')
            rel=np.memmap(Path(td)/'relative',mode='w+',dtype='f8',shape=(nr,t)); hc=np.memmap(Path(td)/'height',mode='w+',dtype='f8',shape=(nr,t)); res=np.memmap(Path(td)/'aps_residual',mode='w+',dtype='f8',shape=(ne,nr)); res[:]=np.nan
            projector=APSResidualProjector(dates,ref_epoch,A,apscfg,cache_bytes=min(32*1024**2,free//8))
            for b0 in range(0,nr,block):
                b1=min(nr,b0+block); rel[b0:b1]=c['relative_ifg_phase_rad'][b0:b1]; hc[b0:b1]=c['height_coefficient_rad_per_m'][b0:b1]
                y=c['acquisition_phase_rad'][b0:b1]
                reconstructed=a['aps_corrected_phase_rad'][b0:b1]+a['aps_rad'][b0:b1]
                present=np.isfinite(reconstructed)
                if np.any(~np.isfinite(y[present])) or not np.allclose(y[present],reconstructed[present],rtol=1e-10,atol=1e-8): raise ValueError('APS corrected phase does not correspond to current S02 input')
                for i in range(b0,b1):
                    if apseligible[i]: res[:,i]=projector.apply(y[i-b0])
            rel.flush(); hc.flush(); res.flush()
            fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); os.close(fd); tmp=Path(name)
            try:
                with ParallelTasks(plan) as tasks, h5py.File(tmp,'w') as f:
                    f.attrs.update(tasks.metadata())
                    for key in ('reference_point_id','reference_epoch','reference_height_m','wavelength_m','los_phase_sign','xy_crs','range_looks','azimuth_looks','ifg_shape','rslc_shape'): f.attrs[key]=c.attrs[key]
                    f.attrs.update(schema='pystamps.geodetic_psds.v1',status='research_height_and_aps_corrected',source_network=str(src),source_aps=str(ap),source_support=str(sp),source_metadata_signature=source_signature,
                        phase_method=('DS linked phase for integer proposals and final linked observation GLS; raw DIFF used only for support screening' if linked_model is not None else 'DS linked phase for integer proposals; consensus raw GAMMA DIFF lift; exact fixed-integer target GLS'),
                        covariance_interpretation=('conditional linked target epoch noise plus raw reference IFG covariance; not total corrected displacement uncertainty' if linked_model is not None else 'conditional target parameter covariance from assumed (scale_target+scale_ref)*Q; not total corrected displacement uncertainty'),
                        los_interpretation='residual height and modeled APS removed; residual orbit and integer/model errors remain; positive toward radar',
                        status_codes='0: accepted; 1: duplicate control; 2: support rejected; 3: insufficient anchors; 4: integer consensus failure; 5: rank/condition failure; 6: physical model failure; 7: temporal redundancy or residual failure; 8: insufficient APS/model support; 9: control model unavailable; 10: linked geometry mismatch',
                        anchor_policy=anchor_policy,max_anchor_distance_m=max_anchor_distance_m,neighbors=neighbors,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,min_temporal_redundancy=min_temporal_redundancy,max_temporal_rms_rad=max_temporal_rms_rad,max_fit_rms_rad=max_fit_rms_rad)
                    from dataclasses import asdict
                    for key,value in asdict(config).items(): f.attrs[key]=value
                    for key,value in {'dates':dates.astype('S10'),'ifg_pairs':pairs,'model_names':np.asarray(names,dtype='S40'),'model_design':A,'radar_rows':np.r_[pr,rows],'radar_cols':np.r_[pc,cols],'xy_m':np.vstack((pxy,xy)),'source_type':np.r_[np.zeros(nr,'u1'),np.ones(n,'u1')],'source_index':np.r_[ids,np.arange(n)],'point_variance_scale':np.r_[cvs,dvs],'control_model_flag':flag,'ds_support_status':d['support_status'][:]}.items(): f.create_dataset(key,data=value)
                    f.attrs['support_selection']=support_selection
                    for key in ('phase_correction','phase_manifest','phase_manifest_signature','phase_geometry_epoch','max_star_closure_rad'):
                        if key in d.attrs: f.attrs[key]=d.attrs[key]
                    f.attrs['source_type_codes']='0: original control; 1: densification target (legacy compatibility; see point_support_type)'
                    f.attrs['point_support_type_codes']='0: original control; 1: KS-screened footprint; 2: complete coherent multilook footprint (not SHP); 3: legacy KS=1 unfiltered footprint (not SHP)'
                    f.create_dataset('point_support_type',data=np.r_[np.zeros(nr,'u1'),np.full(n,support_code,'u1')])
                    if support_code!=1:
                        f.attrs['phase_method']=f.attrs['phase_method'].replace('DS linked phase','Support-linked phase')
                    f.attrs['ds_observation']=ds_observation
                    f.attrs['max_linked_geometry_error_rad']=max_linked_geometry_error_rad
                    if linked_model is not None:
                        f.attrs['linked_epoch_sigma_rad']=linked_epoch_sigma_rad
                        f.attrs['linked_geometry_model']='orthogonal projection of target baseline coefficient to directed temporal incidence space; reference coefficient unchanged; discarded target term bounded'
                        f.attrs['linked_covariance_interpretation']='calibrated independent latent target epoch noise, differenced to IFGs, plus independent raw reference IFG noise; selection, overlapping support, atmosphere and integer uncertainty excluded'
                        f.attrs['linked_temporal_qc_interpretation']='linked phases have built-in temporal closure; QC tests integer lifts and reference/geometry inconsistency, not independent linked-phase quality'
                        f.attrs['point_variance_scale_interpretation']='raw DIFF variance scale only; DS values unused in linked mode'
                        f.create_dataset('ds_linked_relative_ifg_covariance_rad2',data=Q)
                    total=nr+n
                    f.create_dataset('point_observation_type',data=np.r_[np.zeros(nr,'u1'),np.full(n,1 if linked_model is not None else 0,'u1')])
                    f.attrs['point_observation_type_codes']='0: raw DIFF; 1: linked target minus raw reference'
                    def ds(key,shape,dtype='f8',fill=np.nan): return f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(total,128),*tuple(min(x,32) for x in shape[1:])),fillvalue=fill)
                    geometry_error=ds('linked_geometry_error_bound_rad',(total,))
                    stat=ds('point_status',(total,),'u1',255); pars=ds('physical_parameters',(total,2)); cov=ds('physical_parameter_covariance',(total,2,2))
                    phase=ds('height_corrected_acquisition_phase_rad',(total,ne)); aps=ds('aps_rad',(total,ne)); var=ds('aps_prediction_variance_rad2',(total,ne)); los=ds('aps_corrected_los_mm',(total,ne)); final=ds('deformation_model_parameters_mm',(total,A.shape[1])); rms=ds('deformation_residual_rms_mm',(total,)); cnt=ds('aps_anchor_count',(total,ne),'i4',0)
                    pst=ds('height_corrected_los_std_mm',(total,ne)); ast=ds('aps_prediction_std_mm',(total,ne))
                    f.attrs['uncertainty_interpretation']='conditional pre-APS BLUE measurement standard deviation and separate conditional APS prediction standard deviation; cross covariance not modeled; not total corrected LOS uncertainty'
                    ac=ds('integer_anchor_count',(total,),'i4',0); nc=ds('consensus_ifg_count',(total,),'i4',0); fc=ds('conflicting_ifg_count',(total,),'i4',0); tdof=ds('temporal_redundancy',(total,),'i4',0); fitr=ds('physical_residual_rms_rad',(total,))
                    f.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,temporal_integer_kernel=temporal_integer_kernel,
                        temporal_qc_interpretation='conditional closure diagnostics; proposed integer changes not applied; reject mode excludes nonpassing DS targets',temporal_qc_codes='0: null passes; 1: unique tested bounded alternative; 2: failed or ambiguous; 3: no redundancy; 4: hypothesis cap; 255: not tested')
                    qs=ds('temporal_qc_status',(total,),'u1',255); qd=ds('temporal_qc_dof',(total,),'i4',0); qi=ds('temporal_qc_candidate_ifg',(total,),'i4',-1); qk=ds('temporal_qc_candidate_cycles',(total,),'i4',0)
                    qix=ds('temporal_qc_candidate_ifgs',(total,2),'i4',-1); qvec=ds('temporal_qc_candidate_cycle_vector',(total,2),'i4',0); qhyp=ds('temporal_qc_hypotheses',(total,),'i8',0)
                    qp=ds('temporal_qc_p_diagnostic',(total,)); qg=ds('temporal_qc_candidate_gap',(total,))
                    ri=ds('relative_ifg_phase_rad',(total,t)); hi=ds('height_corrected_ifg_phase_rad',(total,t)); tr=ds('temporal_ifg_residual_rad',(total,t)); trms=ds('temporal_residual_rms_rad',(total,))
                    factor=float(c.attrs['los_phase_sign'])*float(c.attrs['wavelength_m'])*1000/(4*np.pi)
                    for b0 in range(0,nr,block):
                        b1=min(nr,b0+block); sl=slice(b0,b1); pp=a['deformation_model_parameters_mm'][sl];
                        ok=np.isfinite(pp).all(axis=1); stat[sl]=np.where(ok,0,9); pars[sl]=ppar[sl]; cov[sl]=c['node_parameter_covariance'][sl]; phase[sl]=c['acquisition_phase_rad'][sl]; aps[sl]=a['aps_rad'][sl]; var[sl]=a['aps_prediction_variance_rad2'][sl]; los[sl]=a['aps_corrected_los_mm'][sl]; final[sl]=pp; rms[sl]=a['deformation_residual_rms_mm'][sl]; cnt[sl]=a['aps_anchor_count'][sl]; ri[sl]=rel[sl]; hi[sl]=c['height_corrected_ifg_phase_rad'][sl]; tdof[sl]=c['temporal_redundancy'][sl]
                        for key,ds_qc in [('temporal_qc_status',qs),('temporal_qc_dof',qd),('temporal_qc_candidate_ifg',qi),('temporal_qc_candidate_cycles',qk),('temporal_qc_candidate_ifgs',qix),('temporal_qc_candidate_cycle_vector',qvec),('temporal_qc_hypotheses',qhyp),('temporal_qc_p_diagnostic',qp),('temporal_qc_candidate_gap',qg)]:
                            if key in c: ds_qc[sl]=c[key][sl]
                        if 'height_corrected_los_std_mm' in a: pst[sl]=a['height_corrected_los_std_mm'][sl]
                        ast[sl]=np.sqrt(var[sl])*abs(factor)
                        if 'temporal_ifg_residual_rad' in c:
                            r=c['temporal_ifg_residual_rad'][sl]; tr[sl]=r; count=np.isfinite(r).sum(axis=1); trms[sl]=np.sqrt(np.divide(np.nansum(r*r,axis=1),count,out=np.full(len(r),np.nan),where=count>0))
                    from pystamps.prep.gamma_geometry import calculate_candidate_geometry
                    max_mismatch=float(d.attrs['max_mismatch_rad'])
                    for b0 in range(0,n,block):
                        b1=min(n,b0+block); g=replace(geometry,points=calculate_candidate_geometry(rows[b0:b1],cols[b0:b1],geometry.radar)); H=np.column_stack([g.height_column(j) for j in range(t)])
                        if linked_model is not None:
                            H,error=linked_model.project_geometry(H,config.max_abs_node_height_m)
                            geometry_error[nr+b0:nr+b1]=error
                        distances,ix=tree.query(xy[b0:b1],k=k,distance_upper_bound=max_anchor_distance_m,workers=budget.cpu_threads)
                        raw=d['diff_wrapped_rad'][b0:b1]; linked=d['linked_ifg_rad'][b0:b1]; matched=d['matched_ifg'][b0:b1]; support_status=d['support_status'][b0:b1]
                        def fit_one(j):
                            i=b0+j
                            if duplicate[i]: return 1,None,None
                            if support_status[j]!=0: return 2,None,None
                            anchor=anchor_ids[ix[j,np.isfinite(distances[j])]]
                            if len(anchor)<min_anchors: return 3,None,None
                            if linked_model is not None and error[j]>max_linked_geometry_error_rad: return 10,None,None
                            # Raw DIFF matching is retained as a gate, never as an independent extra observation.
                            obs=linked[j] if linked_model is not None else raw[j]
                            noise_scale=1. if linked_model is not None else (dvs[i]+cvs[ref])/2
                            result=fit_target(obs,linked[j],matched[j],reference_raw,H[j],href,rel[anchor],hc[anchor],ppar[anchor,0]+rh,vcoef,ScaledWhitening(white,noise_scale),config,reference_height_m=rh,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,max_mismatch_rad=max_mismatch,max_fit_rms_rad=max_fit_rms_rad,work_bytes=fit_bytes,velocity_grid=velocity_grid)
                            return 0,result,noise_scale
                        for j,(early,result,noise_scale) in enumerate(list(tasks.map(fit_one,range(b1-b0)))):
                            p=nr+b0+j
                            if early: stat[p]=early; continue
                            ac[p]=result.anchor_count; nc[p]=result.consensus_count; fc[p]=result.conflict_count
                            if result.status: stat[p]=result.status+2; continue
                            if tester is not None:
                                q=tester.test(result.relative_ifg,H[j],href,rh,variance_scale=noise_scale)
                                qs[p]=q.status; qd[p]=q.dof; qi[p]=q.candidate_ifg; qk[p]=q.candidate_cycles; qp[p]=q.p_value; qg[p]=q.gap
                                if q.candidate_ifgs:
                                    qix[p,:len(q.candidate_ifgs)]=q.candidate_ifgs; qvec[p,:len(q.candidate_cycle_vector)]=q.candidate_cycle_vector
                                qhyp[p]=q.hypotheses
                                if temporal_qc=='reject' and q.status!=0: stat[p]=7; continue
                            z,r,degree,rr,ok=checked_temporal_solution(temporal,result.height_corrected_ifg,min_redundancy=min_temporal_redundancy,max_rms_rad=max_temporal_rms_rad); tdof[p]=degree; tr[p]=r; trms[p]=rr
                            if not ok: stat[p]=7; continue
                            pst[p]=np.sqrt(temporal.conditional_variance(result.height_corrected_ifg,H[j],vcoef,result.covariance,covariance_scale=noise_scale))*abs(factor)
                            stat[p]=8; pars[p]=result.parameters; cov[p]=result.covariance; fitr[p]=result.residual_rms_rad; ri[p]=result.relative_ifg; hi[p]=result.height_corrected_ifg; phase[p]=z
                        if b0==0 or b1==n or (b0//block)%20==0: print(f'[DENSIFY] {b1}/{n} DS targets',flush=True)
                    # No target contributes to its own APS or to other DS targets.
                    spatial=SpatialAPSProjector(pxy,apseligible,xy,pxy[ref],apscfg,cache_bytes=min(256*1024**2,free//8),workers=budget.cpu_threads,block=block)
                    for j in range(ne):
                        z=phase[nr:,j]; observed=np.isfinite(z)
                        if not np.isfinite(c['acquisition_phase_rad'][ref,j]): p=np.full(n,np.nan); v=p.copy(); count=np.zeros(n,'i4')
                        elif j==ref_epoch: p=np.where(observed,0.,np.nan); v=p.copy(); count=np.zeros(n,'i4')
                        else: p,v,count=spatial.predict(np.asarray(res[j]),observed)
                        aps[nr:,j]=p; var[nr:,j]=v; cnt[nr:,j]=count; los[nr:,j]=(z-p)*factor; ast[nr:,j]=np.sqrt(v)*abs(factor)
                    f.attrs.update(spatial_cache_hits=spatial.hits,spatial_cache_misses=spatial.misses,spatial_cache_streamed=spatial.streamed)
                    accepted=0
                    for b0 in range(0,n,block):
                        b1=min(n,b0+block); y=los[nr+b0:nr+b1]; codes=stat[nr+b0:nr+b1]
                        for j,i in enumerate(range(b0,b1)):
                            if codes[j]!=8: continue
                            good=np.isfinite(y[j]); good[ref_epoch]=False
                            if good.sum()<max(apscfg.min_observations,A.shape[1]+1) or np.linalg.matrix_rank(A[good])!=A.shape[1]: los[nr+i]=np.nan; continue
                            p=np.linalg.lstsq(A[good],y[j,good],rcond=None)[0]; final[nr+i]=p; rms[nr+i]=np.sqrt(np.mean((y[j,good]-A[good]@p)**2)); stat[nr+i]=0; accepted+=1
                    f.attrs['control_count']=nr; f.attrs['ds_target_count']=n; f.attrs['ds_accepted_count']=accepted
                    f.attrs['densified_accepted_count']=accepted
                    f.attrs['ks_screened_accepted_count']=accepted if support_code==1 else 0
                    f.attrs['full_multilook_accepted_count']=accepted if support_code==2 else 0
                    f.attrs['legacy_unfiltered_accepted_count']=accepted if support_code==3 else 0
                if gamma_metadata_signature(project)!=source_signature: raise RuntimeError('GAMMA source metadata changed during densification')
                os.link(tmp,out)
            finally: tmp.unlink(missing_ok=True)
            del rel,hc,res
    return out
