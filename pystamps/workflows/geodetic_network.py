"""S02 spatial integer consistency and exact-endpoint physical network GLS."""
from __future__ import annotations
import os
import shutil
import tempfile
from pathlib import Path
import h5py
import numpy as np
from pystamps.network.integer_sync import synchronize_integers, MISSING, CYCLE
from pystamps.network.conflict_branch import synchronize_conflicts
from pystamps.estimation.stochastic import point_variance_scales
from pystamps.estimation.correlated_network import joint_physical_gls, TemporalProjector
from pystamps.runtime.resources import ResourceBudget
from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest


def adjust_geodetic_network(arcs_path, output, *, reference_height_m, reference_epoch,
        min_observations=8, max_condition=1e4, min_redundancy=1, max_tree_trials=128,
        min_consensus_gap=1, allow_bridge_nodes=False, alpha=0.01, budget=None, scratch_dir=None,
        temporal_qc="diagnose", temporal_alpha=.01, temporal_max_cycles=2, temporal_min_gap=9.,
        integer_solver="tree_exchange", spatial_max_errors=2, spatial_max_states=4096,
        temporal_max_errors=1, temporal_max_hypotheses=1000000,temporal_integer_kernel="auto"):
    """Use S01's locally accepted arcs only. Source phase remains APS/orbit contaminated.

    All formal parameter uncertainties are conditional on fixed integers,
    exact specified geometry/reference height, and the S01 noise covariance.
    Marginal/global chi-square probabilities are screening diagnostics after
    data-dependent selection, not calibrated integer-fix probabilities.
    """
    budget=budget or ResourceBudget.detect(work_bytes=1024**3)
    if not np.isfinite(reference_height_m) or not 0<alpha<1 or type(allow_bridge_nodes) is not bool:
        raise ValueError('explicit finite reference height, alpha in (0,1), and bridge switch required')
    if min_observations<3 or not np.isfinite(max_condition) or max_condition<=1 or min_redundancy<1 or max_tree_trials<1 or min_consensus_gap<1:
        raise ValueError('invalid network controls')
    if temporal_integer_kernel not in ('auto','python','native') or temporal_qc not in ('off','diagnose','reject') or not 0<temporal_alpha<1 or type(temporal_max_cycles) is not int or not 1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or temporal_min_gap<0:
        raise ValueError('invalid temporal hypothesis settings')
    if integer_solver not in ("tree_exchange","conflict_branch") or type(spatial_max_errors) is not int or not 0<=spatial_max_errors<=16 or type(spatial_max_states) is not int or spatial_max_states<1 or type(temporal_max_errors) is not int or temporal_max_errors not in (1,2) or type(temporal_max_hypotheses) is not int or temporal_max_hypotheses<1:
        raise ValueError("invalid bounded integer search controls")
    src=Path(arcs_path).expanduser().resolve(); out=Path(output).expanduser().resolve()
    if out.exists(): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    scratch=Path(scratch_dir).expanduser().resolve() if scratch_dir else None
    if scratch is not None and not scratch.is_dir(): raise FileNotFoundError(scratch)
    with h5py.File(src,'r') as f:
        if f.attrs.get('schema')!='pystamps.geodetic_arcs.v1': raise ValueError('S01 geodetic arc schema required')
        if f.attrs.get('phase_orientation')!='directed GAMMA DIFF; arc=v-u; no free IFG offset': raise ValueError('unsupported source phase orientation')
        if abs(reference_height_m)>float(f.attrs['max_abs_node_height_m']): raise ValueError('reference height exceeds S01 geometry bound')
        n,t=f['node_wrapped_phase_rad'].shape; m=f['edges'].shape[0]; ne=len(f['dates'])
        if n<2 or t<min_observations or not 0<=reference_epoch<ne: raise ValueError('invalid network dimensions or temporal datum')
        # Bound in-memory graph, covariance, mask cache and one column/block.
        # Large histories are transposed to disk for sequential per-IFG access.
        reserve=1024*(n+m)+192*t*t+128*t*ne+64*ne*ne
        free=budget.work_bytes-reserve
        if free<max(1024**2,64*t): raise MemoryError('network metadata and covariance exceed working budget; increase work_mib or reduce control density')
        e=f['edges'][:]; ids=f['point_ids'][:]; pairs=f['ifg_pairs'][:]; Q=f['point_ifg_covariance_rad2'][:]; vcoef=f['velocity_coefficient_rad_per_mm_yr'][:]
        if e.shape!=(m,2) or e.dtype.kind not in 'iu' or np.any(e<0) or np.any(e>=n) or np.any(e[:,0]==e[:,1]) or len(np.unique(np.sort(e,axis=1),axis=0))!=m:
            raise ValueError('invalid or duplicate spatial arcs')
        if ids.shape!=(n,) or len(np.unique(ids))!=n or pairs.shape!=(t,2) or pairs.dtype.kind not in 'iu' or np.any(pairs<0) or np.any(pairs>=ne) or np.any(pairs[:,0]==pairs[:,1]):
            raise ValueError('invalid spatial or temporal identities')
        dates=f['dates'][:].astype('datetime64[D]')
        if np.isnat(dates).any() or len(np.unique(dates))!=ne: raise ValueError('invalid date axis')
        ref=np.flatnonzero(ids==f.attrs['reference_point_id'])
        if len(ref)!=1: raise ValueError('spatial reference missing')
        ref=int(ref[0]); vs=point_variance_scales(f["point_variance_scale"][:] if "point_variance_scale" in f else None,n); local=f['arc_status'][:]==0; quality=f['arc_model_score'][:]
        if quality.shape!=(m,) or local.shape!=(m,) or not np.isfinite(quality[local]).all(): raise ValueError('invalid locally accepted arcs')
        if f['height_coefficient_rad_per_m'].shape!=(n,t) or f['arc_unwrapped_rad'].shape!=(m,t) or f['arc_valid'].shape!=(m,t): raise ValueError('inconsistent S01 history axes')
        with tempfile.TemporaryDirectory(prefix='pystamps-network-',dir=scratch) as td:
            disk=8*t*(3*n+m)+n*t+1024**2
            if shutil.disk_usage(td).free<disk: raise OSError('insufficient network scratch space')
            # Keep raw phase and arc observations IFG-major; physical fit node-major.
            node=np.memmap(Path(td)/'node.f64',mode='w+',dtype='f8',shape=(t,n))
            arc=np.memmap(Path(td)/'arc.f64',mode='w+',dtype='f8',shape=(t,m))
            h=np.memmap(Path(td)/'height.f64',mode='w+',dtype='f8',shape=(n,t))
            rel=np.memmap(Path(td)/'relative.f64',mode='w+',dtype='f8',shape=(n,t)); rel[:]=np.nan
            bridge=np.memmap(Path(td)/'bridge.u8',mode='w+',dtype='u1',shape=(n,t)); bridge[:]=0
            block=max(1,min(1024,free//(64*t)))
            for a in range(0,n,block):
                b=min(n,a+block); node[:,a:b]=f['node_wrapped_phase_rad'][a:b].T; h[a:b]=f['height_coefficient_rad_per_m'][a:b]
            for a in range(0,m,block):
                b=min(m,a+block); z=f['arc_unwrapped_rad'][a:b]; mask=f['arc_valid'][a:b]
                if np.any(~np.isfinite(z[mask & local[a:b,None]])): raise ValueError('accepted arc missing valid phase')
                z[~mask|~local[a:b,None]]=np.nan; arc[:,a:b]=z.T
            node.flush(); arc.flush(); h.flush()
            status=np.full(t,1,dtype=np.uint8); redundancy=np.zeros(t,dtype=np.int32); conflicts=redundancy.copy(); trials=redundancy.copy()
            tested=np.zeros(m,dtype=np.int32); bad=tested.copy(); support_count=tested.copy()
            for j in range(t):
                y=node[j]; u,w=e.T; good=np.isfinite(arc[j])&np.isfinite(y[u])&np.isfinite(y[w])
                ix=np.flatnonzero(good)
                if not len(ix) or not np.isfinite(y[ref]): continue
                raw=y[w[ix]]-y[u[ix]]; delta=(arc[j,ix]-raw)/CYCLE; k=np.rint(delta)
                if not np.isfinite(k).all() or np.max(np.abs(k))>=2**31 or np.max(np.abs(delta-k))>1e-5:
                    raise ValueError(f'arc unwrapped phase is not an integer lift of raw node phase at IFG {j}')
                if integer_solver=="conflict_branch":
                    s=synchronize_conflicts(n,e[ix],k.astype(np.int64),quality[ix],reference=ref,max_errors=spatial_max_errors,
                        max_states=spatial_max_states,min_consensus_gap=min_consensus_gap,min_redundancy=min_redundancy)
                else:
                    s=synchronize_integers(n,e[ix],k.astype(np.int64),quality[ix],reference=ref,
                        max_tree_trials=max_tree_trials,min_consensus_gap=min_consensus_gap,min_redundancy=min_redundancy)
                status[j]=s.status; redundancy[j]=s.redundancy; conflicts[j]=s.disagreements; trials[j]=s.trials
                if s.status!=0: continue
                tested[ix]+=s.tested; bad[ix]+=s.tested&~s.supported; support_count[ix]+=s.supported
                valid=s.integers!=MISSING
                bridge[valid&~s.redundant_nodes,j]=1
                if not allow_bridge_nodes: valid &= s.redundant_nodes
                rel[valid,j]=y[valid]-y[ref]+CYCLE*s.integers[valid]
                rel[ref,j]=0
            rel.flush(); bridge.flush()
            # Test temporal closure after projecting out exact height geometry and
            # arbitrary acquisition deformation. Never silently change integer lifts.
            qc_status=np.full(n,255,'u1'); qc_dof=np.zeros(n,'i4'); qc_ifg=np.full(n,-1,'i4'); qc_cycles=np.zeros(n,'i4')
            qc_values=np.full((n,5),np.nan)
            qc_indices=np.full((n,2),-1,"i4"); qc_vector=np.zeros((n,2),"i4"); qc_hypotheses=np.zeros(n,"i8")
            if temporal_qc!='off':
                tester=TemporalHypothesisTest(pairs,2*Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//4,64*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses,integer_kernel=temporal_integer_kernel)
                for i in range(n):
                    if i==ref: continue
                    q=tester.test(rel[i],h[i],h[ref],reference_height_m,variance_scale=(vs[i]+vs[ref])/2)
                    qc_status[i]=q.status; qc_dof[i]=q.dof; qc_ifg[i]=q.candidate_ifg; qc_cycles[i]=q.candidate_cycles
                    qc_values[i]=[q.objective,q.p_value,q.improvement,q.gap,q.alternative_p]
                    qc_indices[i,:len(q.candidate_ifgs)]=q.candidate_ifgs; qc_vector[i,:len(q.candidate_cycle_vector)]=q.candidate_cycle_vector; qc_hypotheses[i]=q.hypotheses
                    if temporal_qc=='reject' and q.status!=0: rel[i]=np.nan
                del tester
                rel.flush()
            fit=joint_physical_gls(rel,h,vcoef,Q,reference=ref,reference_height_m=reference_height_m,
                      min_observations=min_observations,max_condition=max_condition,point_variance_scale=vs,block_rows=max(1,min(128,free//max(1,256*t))))
            # Conservative Bonferroni screening on marginal residuals; do not
            # claim calibrated significance after selection or automatically remove
            # large physical residuals (APS/nonlinear deformation may cause them).
            nfit=int(np.count_nonzero(fit.dof)); flag=np.full(n,2,dtype=np.uint8)
            valid=np.isfinite(fit.marginal_p); flag[valid]=(fit.marginal_p[valid]<alpha/max(1,nfit)).astype(np.uint8); flag[ref]=0
            outside=np.isfinite(fit.parameters[:,0]) & (np.abs(fit.parameters[:,0]+reference_height_m)>float(f.attrs['max_abs_node_height_m']))
            flag[outside]=3
            fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); os.close(fd); tmp=Path(name)
            try:
                with h5py.File(tmp,'w') as o:
                    for key in ('dates','ifg_pairs','point_ids','xy_m','radar_rows','radar_cols','rslc_center_rows','rslc_center_cols','slant_range_m','incidence_rad','look_angle_rad','edges','point_ifg_covariance_rad2','velocity_coefficient_rad_per_mm_yr'):
                        f.copy(key,o)
                    for key in ('wavelength_m','los_positive','los_phase_sign','topo_phase_sign','xy_crs','geometry_epoch','range_looks','azimuth_looks','rslc_shape','ifg_shape','reference_point_id','phase_orientation'):
                        o.attrs[key]=f.attrs[key]
                    o.create_dataset('point_variance_scale',data=vs)
                    o.attrs.update(schema='pystamps.geodetic_network.v1',status='network_estimation_only',source_arcs=str(src),
                        reference_height_m=reference_height_m,reference_epoch=reference_epoch,
                        parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',
                        parameter_covariance='conditional marginal 2x2 blocks of joint exact-endpoint GLS; Cov(y_i,y_j)=delta_ij*s_i*Q+s_ref*Q; APS/geometry/integer uncertainty excluded',
                        integer_method=integer_solver,spatial_max_errors=spatial_max_errors,spatial_max_states=spatial_max_states,
                        integer_interpretation='bounded connected maximum consensus; quality orders search; not stochastic fix probability',
                        ifg_status_codes='0: accepted; 1: insufficient redundant reference component; 2: competing consensus; 3: search capped; 4: no feasible solution within error bound',
                        node_model_flag_codes='0: not flagged; 1: marginal chi-square screening flag; 2: not estimable; 3: inferred absolute height exceeds S01 bound',
                        global_objective=fit.objective,global_dof=fit.degrees_of_freedom,global_p_diagnostic=fit.p_value,
                        screening_alpha=alpha,allow_bridge_nodes=allow_bridge_nodes,min_observations=min_observations,
                        max_condition=max_condition,min_redundancy=min_redundancy,max_tree_trials=max_tree_trials,min_consensus_gap=min_consensus_gap,
                        temporal_interpretation='source relative phase after modeled residual height subtraction only; APS and orbit not removed; conditional temporal marginal variance only')
                    for key,value in {'node_parameters':fit.parameters,'node_parameter_covariance':fit.covariance,
                        'node_marginal_objective':fit.marginal_objective,'node_marginal_p_diagnostic':fit.marginal_p,'node_model_dof':fit.dof,
                        'node_model_flag':flag,'reference_noise_estimate_rad':fit.reference_noise,
                        'ifg_integer_status':status,'ifg_spatial_redundancy':redundancy,'ifg_arc_disagreements':conflicts,'ifg_tree_trials':trials,
                        'arc_test_count':tested,'arc_inconsistent_count':bad,'arc_support_count':support_count,'arc_locally_accepted':local}.items(): o.create_dataset(key,data=value)
                    o.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,temporal_integer_kernel=temporal_integer_kernel,
                        temporal_qc_codes='0: null passes; 1: unique tested bounded alternative; 2: failed or ambiguous; 3: no redundant residual space; 4: hypothesis cap; 255: not tested',
                        temporal_qc_interpretation='diagnostic conditional on S01/S02 selection and assumed covariance; candidate additive cycles are never applied; reject mode excludes entire failed node history',
                        acquisition_variance_interpretation='conditional pre-APS marginal variance; includes BLUE height subtraction cross covariance; excludes geometry, orbit, APS and integer-selection uncertainty')
                    for key,value in {'temporal_qc_status':qc_status,'temporal_qc_dof':qc_dof,'temporal_qc_candidate_ifg':qc_ifg,'temporal_qc_candidate_cycles':qc_cycles,
                        'temporal_qc_candidate_ifgs':qc_indices,'temporal_qc_candidate_cycle_vector':qc_vector,'temporal_qc_hypotheses':qc_hypotheses,
                        'temporal_qc_objective':qc_values[:,0],'temporal_qc_p_diagnostic':qc_values[:,1],'temporal_qc_improvement':qc_values[:,2],'temporal_qc_candidate_gap':qc_values[:,3],'temporal_qc_alternative_p_diagnostic':qc_values[:,4]}.items(): o.create_dataset(key,data=value)
                    shape=(n,t); chunks=(min(n,256),t)
                    hd=o.create_dataset('height_coefficient_rad_per_m',shape=shape,dtype='f8',chunks=chunks)
                    rd=o.create_dataset('relative_ifg_phase_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)
                    bd=o.create_dataset('bridge_node_observation',shape=shape,dtype='u1',chunks=chunks)
                    corrected=o.create_dataset('height_corrected_ifg_phase_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)
                    ts=o.create_dataset('acquisition_phase_rad',shape=(n,ne),dtype='f8',chunks=(min(n,256),ne),fillvalue=np.nan)
                    pv=o.create_dataset('acquisition_phase_variance_rad2',shape=(n,ne),dtype='f8',chunks=(min(n,256),ne),fillvalue=np.nan)
                    tr=o.create_dataset('temporal_ifg_residual_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)
                    tdof=o.create_dataset('temporal_redundancy',shape=(n,),dtype='i4')
                    hr=np.asarray(h[ref]); temporal=TemporalProjector(pairs,2*Q,n_epochs=ne,reference=reference_epoch)
                    for a in range(0,n,block):
                        b=min(n,a+block); hd[a:b]=h[a:b]; rd[a:b]=rel[a:b]; bd[a:b]=bridge[a:b]
                        for i in range(a,b):
                            if flag[i] in (2,3) or not np.isfinite(fit.parameters[i]).all(): continue
                            y=np.asarray(rel[i])-(np.asarray(h[i])*(fit.parameters[i,0]+reference_height_m)-hr*reference_height_m)
                            corrected[i]=y
                            x,r,d=temporal.solve(y)
                            ts[i]=x; tr[i]=r; tdof[i]=d
                            pv[i]=temporal.conditional_variance(y,h[i],vcoef,fit.covariance[i],spatial_reference=i==ref,covariance_scale=(vs[i]+vs[ref])/2)
                    o.attrs['accepted_ifg_count']=int(np.sum(status==0)); o.attrs['estimable_point_count']=int(np.sum((flag!=2)&(flag!=3)))
                os.link(tmp,out)
            finally: tmp.unlink(missing_ok=True)
            del node,arc,h,rel,bridge
    print(f'[NETWORK_ESTIMATION_ONLY] {out}',flush=True)
    return out
