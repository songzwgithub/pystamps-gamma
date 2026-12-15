import numpy as np
import h5py
import pytest
from types import SimpleNamespace
from pystamps.runtime.resources import ResourceBudget
from pystamps.phase.geodetic_arc import ArcFitConfig
from pystamps.estimation.stochastic import MaskWhitening
from pystamps.phase.geodetic_densify import fit_target,integer_consensus,wrap
from pystamps.scatterers.multilook_support import link_footprint,directed_linked_ifgs,support_agreement
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig
from pystamps.workflows.geodetic_densify import predict_new_targets


def test_footprint_and_signed_ifg():
    p=np.array([.3,-1.2,2.,4.,.7]); z=np.exp(1j*p); s=np.tile(z,(2,10,1)).astype('c8')
    for method in ('emi','evd'):
        f=link_footprint(s,reference=2,max_ks=.2,min_samples=12,min_support_fraction=.6,estimator=method,backend='python')
        assert f.status==0 and f.shp_count==20 and f.model_score>.99999
        np.testing.assert_allclose(f.phasor,z*z[2].conj(),atol=1e-6)
        pairs=np.array([[0,1],[2,1],[3,4]])
        linked=directed_linked_ifgs(f.phasor,pairs,sign=-1)
        np.testing.assert_allclose(wrap(linked+p[pairs[:,1]]-p[pairs[:,0]]),0,atol=1e-6)
        raw=wrap(linked+np.array([.1,1.5,np.nan])); keep,delta=support_agreement(raw,linked,max_mismatch_rad=.3)
        np.testing.assert_array_equal(keep,[True,False,False]); np.testing.assert_allclose(delta[:2],[.1,1.5],atol=1e-6)
    s[:1,:4]=0
    assert link_footprint(s,reference=0,max_ks=.2,min_samples=18,min_support_fraction=.9,backend='python').status==1


def test_integer_consensus_rejects_conflict_and_missing():
    raw=np.array([.2,-.3,1.,2.,np.nan]); p=np.array([[1.,2.,1.,np.nan,1.],[1.,3.,1.,2.,1.],[1.,np.nan,1.,np.nan,1.]])
    y,ok,bad=integer_consensus(p,raw,min_anchors=2)
    np.testing.assert_array_equal(ok,[True,False,True,False,False]); np.testing.assert_array_equal(bad,[False,True,False,False,False]); np.testing.assert_allclose(y[ok],raw[ok]+2*np.pi)


def test_exact_endpoint_fit_uses_measured_diff_and_covariance():
    rng=np.random.default_rng(42); t=27; h=rng.uniform(-.45,.45,t); hr=h+.03*rng.normal(size=t); ah=np.stack([h+.02*rng.normal(size=t),h+.04*rng.normal(size=t)])
    v=rng.uniform(-.8,.8,t); rh=2.; heights=np.array([4.1,-2.5]); target_height=5.3; target_velocity=-9.2
    ref=wrap(hr*rh+np.linspace(.1,2.,t)); ar=ah*heights[:,None]-hr*rh+np.array([-2.3,3.8])[:,None]*v
    relative=h*target_height-hr*rh+v*target_velocity
    raw=wrap(relative+ref); linked=wrap(raw+.02*np.sin(np.arange(t))); match=np.ones(t,bool); match[3]=False
    Q=.02*np.eye(t)+.003*np.ones((t,t)); cfg=ArcFitConfig(12,.5,25.,1.,15.,min_observations=8,min_coherence=.9,min_objective_gap=.1,max_seeds=32)
    r=fit_target(raw,linked,match,ref,h,hr,ar,ah,heights,v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)
    assert r.status==0 and r.anchor_count==2 and r.consensus_count==t-1
    np.testing.assert_allclose(r.parameters,[target_height-rh,target_velocity],atol=1e-8)
    np.testing.assert_allclose(r.relative_ifg[match],relative[match],atol=1e-8)
    np.testing.assert_allclose(r.height_corrected_ifg[match],v[match]*target_velocity,atol=1e-8)
    A=np.column_stack((h[match],v[match])); np.testing.assert_allclose(r.covariance,np.linalg.inv(A.T@np.linalg.solve(Q[np.ix_(match,match)],A)),atol=1e-10)
    r2=fit_target(raw,linked,match,ref,h,hr,ar[:1],ah[:1],heights[:1],v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)
    assert r2.status==1 and np.isnan(r2.relative_ifg).all()


def test_ps_only_aps_prediction_reference_invariance():
    xy=np.column_stack((np.arange(6)*100.,np.zeros(6))); target=np.array([[150.,200.],[400.,100.],[10000.,0.]])
    cfg=APSConfig(1000.,.3,.01,1000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear'); y=np.arange(6)*.1
    eligible=np.ones(6,bool); eligible[0]=False; observed=np.ones(3,bool)
    p,v,c=predict_new_targets(xy,y,eligible,target,observed,xy[0],cfg)
    p2,v2,c2=predict_new_targets(xy,y+123,eligible,target,observed,xy[0],cfg)
    np.testing.assert_allclose(p,p2,atol=1e-10,equal_nan=True); np.testing.assert_allclose(v,v2,equal_nan=True); np.testing.assert_array_equal(c,c2)
    assert np.isfinite(p[:2]).all() and (v[:2]>=0).all() and np.isnan(p[2])


def _project(tmp_path):
    from pystamps.io.gamma import GammaRasterReader
    from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry
    par=tmp_path/'ref.rslc.par'; par.write_text('''range_samples: 40
azimuth_lines: 20
range_pixel_spacing: 2.3
near_range_slc: 800000
center_range_slc: 800045
sar_to_earth_center: 7071000
earth_radius_below_sensor: 6371000
prf: 1600
heading: -13
radar_frequency: 5400000000
''')
    ml=tmp_path/'ref.mli.par'; ml.write_text('range_looks: 10\nazimuth_looks: 2\n')
    days=np.array([0,17,43,86,149,239,371,506,600,712,810,925]); dates=np.datetime64('2020-01-01')+days.astype('timedelta64[D]')
    pairs=np.array(sorted({(i,i+1) for i in range(len(days)-1)}|{(i,i+2) for i in range(len(days)-2)}|{(i,i+3) for i in range(len(days)-3)}))
    acqs=tuple(SimpleNamespace(par=par,mli_par=ml,rslc=tmp_path/f'{j}.rslc',mli=None) for j in range(len(dates)))
    rng=np.random.default_rng(321); baseline=rng.uniform(-150,150,len(dates)); ifgs=[]
    for j,(u,v) in enumerate(pairs):
        base=tmp_path/f'{j}.base'; base.write_text(f'initial_baseline(TCN): 0 {baseline[v]-baseline[u]} 0\ninitial_baseline_rate: 0 0 0\n')
        ifgs.append(SimpleNamespace(base=base,diff=tmp_path/f'{j}.diff',diff_par=None,off=None,coherence=None))
    tab=tmp_path/'RSLC_tab'; tab.write_text('synthetic source identity'); itab=tmp_path/'itab'; np.savetxt(itab,pairs+1,fmt='%d')
    source=SimpleNamespace(width=4,length=10,acquisitions=acqs,interferograms=tuple(ifgs),rslc_tab=tab,itab=itab)
    project=SimpleNamespace(source=source,network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs))
    project.interferogram=lambda i:GammaRasterReader.open(ifgs[i].diff,width=4,length=10,dtype='fcomplex')
    project.rslc=lambda i:GammaRasterReader.open(acqs[i].rslc,width=40,length=20,dtype='fcomplex')
    rows=np.array([0,1,2,3,4,5,6,7,8]); cols=np.ones(len(rows),int); xy=np.column_stack((rows*100.,cols*100.))
    h=np.array([1.7,2.4,-1.7,4.2,1.,-2.,3.,5.3,-.4]); vel=np.array([2.3,-5.7,8.2,3.,-4.,1.,-1.,-9.2,4.])
    geometry=GammaArcGeometry.from_project(project,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)
    H=np.column_stack([geometry.height_column(j) for j in range(len(pairs))]); vcoef=geometry.velocity_rad_per_mm_yr
    D=np.eye(len(dates))[pairs[:,1]]-np.eye(len(dates))[pairs[:,0]]; phi=H*h[:,None]+vcoef*vel[:,None]
    epoch=np.linalg.lstsq(D[:,1:],phi.T,rcond=None)[0]; epoch=np.column_stack((np.zeros(len(rows)),epoch.T))
    for j,a in enumerate(acqs):
        z=np.ones((20,40),dtype='c8')
        for i,(r,c) in enumerate(zip(rows,cols)): z[2*r:2*r+2,10*c:10*c+10]=np.exp(1j*epoch[i,j])
        z.astype('>c8').tofile(a.rslc)
    for j,f in enumerate(ifgs):
        z=np.ones((10,4),dtype='c8'); z[rows,cols]=np.exp(1j*phi[:,j]); z[rows[-1],cols[-1]]*=np.exp(1.5j); z.astype('>c8').tofile(f.diff)
    return project,geometry,rows,cols,xy,h,vel,H,vcoef,phi


@pytest.mark.parametrize("ds_observation",["raw_diff","linked"])
def test_real_gamma_support_and_densification(tmp_path,ds_observation):
    from pystamps.workflows.geodetic_support import prepare_ds_support
    from pystamps.workflows.geodetic_densify import densify_geodetic
    from pystamps.workflows.geodetic_aps import correct_geodetic_aps
    p,g,rows,cols,xy,h,vel,H,vcoef,phi=_project(tmp_path)
    dates=p.network.acquisitions.dates; pairs=p.network.pairs; n=7; ref=2; Q=.01*np.eye(len(pairs)); relative=phi[:n]-phi[0]
    corrected=relative-(H[:n]*h[:n,None]-H[0]*h[0]); day=(dates-dates[ref]).astype('int64')/365.2425; phase=-(4*np.pi/(1000*g.radar.wavelength))*(vel[:n]-vel[0])[:,None]*day
    src=tmp_path/'network.h5'; aps=tmp_path/'aps.h5'; support=tmp_path/'support.h5'; out=tmp_path/'psds.h5'; budget=ResourceBudget(1,128*1024**2)
    with h5py.File(src,'w') as f:
        f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=g.radar.wavelength,los_phase_sign=-1,topo_phase_sign=1,xy_crs='EPSG:32650',reference_height_m=h[0],geometry_epoch=0,range_looks=10,azimuth_looks=2,rslc_shape=(20,40),ifg_shape=(10,4))
        for k,z in dict(dates=dates.astype('S10'),ifg_pairs=pairs,point_ids=np.arange(n),xy_m=xy[:n],radar_rows=rows[:n],radar_cols=cols[:n],node_model_flag=np.zeros(n,'u1'),node_parameters=np.column_stack((h[:n]-h[0],vel[:n]-vel[0])),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=phase,relative_ifg_phase_rad=relative,height_corrected_ifg_phase_rad=corrected,height_coefficient_rad_per_m=H[:n],velocity_coefficient_rad_per_mm_yr=vcoef,point_ifg_covariance_rad2=Q,temporal_redundancy=np.full(n,len(pairs)-len(dates)+1)).items(): f.create_dataset(k,data=z)
    c=APSConfig(1000.,.3,.01,3000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear')
    correct_geodetic_aps(src,aps,config=c,budget=budget)
    # Add a coherent velocity bias to only the raw target DIFF, within the
    # support-agreement threshold. Linked mode must not inherit that bias.
    if ds_observation=='linked':
        for j,f in enumerate(p.source.interferograms):
            arr=np.fromfile(f.diff,dtype='>c8').reshape(10,4)
            arr[rows[n],cols[n]]*=np.exp(1j*.25*vcoef[j]); arr.tofile(f.diff)
    prepare_ds_support(p,rows[n:],cols[n:],xy[n:],support,xy_crs='EPSG:32650',range_looks=10,azimuth_looks=2,reference_epoch=ref,phase_aligned=True,phase_sign=1,max_ks=.2,max_mismatch_rad=.2,min_samples=8,min_support_fraction=.5,backend='python',tile_size=2,budget=budget)
    with h5py.File(support) as f: np.testing.assert_array_equal(f['support_status'][:],[0,4]); assert f['shp_count'][0]==20
    cfg=ArcFitConfig(12,.5,30.,1.,15.,min_observations=8,min_coherence=.85,min_objective_gap=.01,max_seeds=40)
    densify_geodetic(p,src,aps,support,out,config=cfg,max_anchor_distance_m=3000.,neighbors=5,min_anchors=2,budget=budget,ds_observation=ds_observation,linked_epoch_sigma_rad=.05 if ds_observation=='linked' else None)
    with h5py.File(out) as f:
        assert f.attrs['ds_accepted_count']==1 and f['point_status'][n]==0 and f['point_status'][n+1]==2
        assert f['temporal_qc_status'][n]==0
        assert f.attrs['ds_observation']==ds_observation
        assert f['point_observation_type'][n]==(1 if ds_observation=='linked' else 0)
        if ds_observation=='linked':
            from pystamps.estimation.linked_observation import LinkedObservationModel
            model=LinkedObservationModel(pairs,len(dates),.05,Q)
            Hlink,_=model.project_geometry(H[n:n+1],cfg.max_abs_node_height_m)
            X=np.column_stack((Hlink[0],vcoef)); C=model.covariance
            np.testing.assert_allclose(f['ds_linked_relative_ifg_covariance_rad2'][:],C)
            np.testing.assert_allclose(f['physical_parameter_covariance'][n],np.linalg.inv(X.T@np.linalg.solve(C,X)),rtol=1e-8)
            # The stored observation must be an integer lift of the linked
            # phase, not an integer lift of biased raw target DIFF.
            with h5py.File(support) as sf:
                relative=f['relative_ifg_phase_rad'][n]; reference=wrap(phi[0])
                assert np.max(np.abs(wrap(relative-sf['linked_ifg_rad'][0]+reference)))<1e-6
                assert np.max(np.abs(wrap(relative-sf['diff_wrapped_rad'][0]+reference)))>.01
        assert np.isfinite(f['height_corrected_los_std_mm'][n]).all()
        assert f['height_corrected_los_std_mm'][n,ref]==0.
        assert np.isfinite(f['aps_prediction_std_mm'][n]).all()
        assert np.isnan(f['height_corrected_los_std_mm'][n+1]).all()
        np.testing.assert_allclose(f['physical_parameters'][n],[h[n]-h[0],vel[n]-vel[0]],atol=3e-5)
        np.testing.assert_allclose(f['aps_corrected_los_mm'][n],(vel[n]-vel[0])*day,atol=3e-5)
        np.testing.assert_allclose(f['deformation_model_parameters_mm'][n,0],vel[n]-vel[0],atol=3e-5)
        assert np.isnan(f['aps_corrected_los_mm'][n+1]).all() and f['integer_anchor_count'][n]>=2
    from importlib.util import find_spec
    if find_spec('threadpoolctl') is not None:
        support2=tmp_path/'support_threaded.h5'; out2=tmp_path/'psds_threaded.h5'
        parallel_budget=ResourceBudget(2,128*1024**2)
        # Put both targets in a single tile to exercise simultaneous footprint work.
        prepare_ds_support(p,rows[n:],cols[n:],xy[n:],support2,xy_crs='EPSG:32650',range_looks=10,azimuth_looks=2,reference_epoch=ref,phase_aligned=True,phase_sign=1,max_ks=.2,max_mismatch_rad=.2,min_samples=8,min_support_fraction=.5,backend='python',tile_size=10,budget=parallel_budget,parallel_backend='threads')
        densify_geodetic(p,src,aps,support2,out2,config=cfg,max_anchor_distance_m=3000.,neighbors=5,min_anchors=2,budget=parallel_budget,ds_observation=ds_observation,linked_epoch_sigma_rad=.05 if ds_observation=='linked' else None,parallel_backend='threads')
        for original,updated in ((support,support2),(out,out2)):
            with h5py.File(original) as serial,h5py.File(updated) as parallel:
                assert set(serial)==set(parallel)
                for key in serial:
                    x,y=serial[key][:],parallel[key][:]
                    if x.dtype.kind in 'fc': np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-8,equal_nan=True,err_msg=key)
                    else: np.testing.assert_array_equal(x,y,err_msg=key)
    # Metadata mismatch must block reuse, even though axes still agree.
    p.source.rslc_tab.write_text('changed')
    with pytest.raises(ValueError,match='unchanged GAMMA'):
        densify_geodetic(p,src,aps,support,tmp_path/'stale.h5',config=cfg,max_anchor_distance_m=3000.,budget=budget)


def test_application_new_profile_and_dependencies(tmp_path):
    from pystamps.workflows.application import select_steps,task_args,DEPS,NETWORK,APS,SUPPORT,DENSIFY,_validate_research_argv
    assert select_steps('geodetic-psi')[-1]==APS
    assert select_steps('geodetic-psds')[-2:]==(SUPPORT,DENSIFY) and DEPS[DENSIFY]==(NETWORK,APS,SUPPORT)
    raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5'},'ds_support':{'input':'points.npz','output':'support.h5','method':'footprint_emi_ks','parallel_backend':'threads','xy_crs':'EPSG:32650','range_looks':10,'azimuth_looks':2,'reference_epoch':0,'phase_aligned':True,'phase_sign':1,'max_ks':.2,'max_mismatch_rad':.3},'geodetic_densification':{'method':'integer_consensus_gls','parallel_backend':'serial','output':'combined.h5','max_anchor_distance_m':3000.,'height_bound_m':12.,'height_step_m':.5,'velocity_bound_mm_yr':30.,'velocity_step_mm_yr':1.,'max_abs_node_height_m':15.},'adaptive_resources':{'work_mib':128}}
    argv,inputs,out=task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path/'gamma'); assert argv[0]=='geodetic-support' and argv[argv.index('--estimator')+1]=='emi' and argv[argv.index('--parallel-backend')+1]=='threads'; _validate_research_argv(argv)
    argv,inputs,out=task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path/'gamma'); assert argv[0]=='geodetic-densify' and argv[argv.index('--parallel-backend')+1]=='serial' and inputs==[tmp_path/x for x in ('net.h5','aps.h5','support.h5')]; _validate_research_argv(argv)


def test_temporal_integer_loop_gate():
    from pystamps.estimation.correlated_network import TemporalProjector
    from pystamps.workflows.geodetic_densify import checked_temporal_solution
    pairs=np.array([[0,1],[1,2],[0,2]])
    p=TemporalProjector(pairs,np.eye(3),n_epochs=3,reference=0)
    x,r,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.]),min_redundancy=1,max_rms_rad=.5)
    assert ok and dof==1 and rms<1e-12
    np.testing.assert_allclose(x,[0.,1.,3.])
    _,_,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.+2*np.pi]),min_redundancy=1,max_rms_rad=.5)
    assert not ok and rms>2.
