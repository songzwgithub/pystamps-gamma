"""S07 joint differential BLUP, empirical variogram, and linked DS model."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.distance import cdist
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig,differential_prediction
from pystamps.corrections.atmosphere.geodetic_variogram import fit_pooled_variogram
from pystamps.estimation.linked_observation import LinkedObservationModel


def test_joint_differential_matches_augmented_system():
    rng=np.random.default_rng(42); xy=rng.uniform(0,2000,(24,2)); y=rng.normal(size=24); target=xy[0]; ref=xy[1]
    cfg=APSConfig(600.,.8,.05,4000.,neighbors=6,min_neighbors=3)
    it=np.arange(2,10); ir=np.arange(7,15); ids=np.union1d(it,ir); X=xy[ids]
    K=.8*np.exp(-cdist(X,X)/600)+.05*np.eye(len(ids)); c=.8*(np.exp(-np.linalg.norm(X-target,axis=1)/600)-np.exp(-np.linalg.norm(X-ref,axis=1)/600))
    aug=np.block([[K,np.ones((len(ids),1))],[np.ones((1,len(ids))),np.zeros((1,1))]])
    w=np.linalg.solve(aug,np.r_[c,0])[:-1]; prior=1.6*(1-np.exp(-np.linalg.norm(target-ref)/600))
    got,var=differential_prediction(xy,y,target,ref,it,ir,cfg)
    assert got==pytest.approx(w@y[ids],abs=1e-12); assert var==pytest.approx(prior-2*w@c+w@K@w)
    _,old=differential_prediction(xy,y,target,ref,it,ir,replace(cfg,kriging_solver='separate'))
    assert var<old
    a,b=differential_prediction(xy,y+123.,target,ref,it,ir,cfg); assert a==pytest.approx(got,abs=1e-10) and b==pytest.approx(var)
    a,b=differential_prediction(xy,y,ref,target,ir,it,cfg); assert a==pytest.approx(-got) and b==pytest.approx(var)
    a,b=differential_prediction(xy,y,target,target,it,it,cfg); assert a==0 and b==0


def test_variogram_calibration_and_limits():
    rng=np.random.default_rng(55); xy=rng.uniform(0,3000,(200,2)); n=len(xy); t=128
    true_range=600.; sill=.7; nug=.08
    K=sill*np.exp(-cdist(xy,xy)/true_range)+nug*np.eye(n)
    y=rng.standard_normal((t,n))@np.linalg.cholesky(K).T
    y+=rng.normal(0,20,(t,1)); y[0]=0.; y[5,0]=1000.
    cfg=APSConfig(500.,.5,.1,3500.,covariance_method='pooled_robust',variogram_max_points=200,variogram_max_epochs=120)
    f=fit_pooled_variogram(xy,y,np.ones(n,bool),0,cfg)
    assert .5*true_range<f.range_m<2*true_range
    assert .65*(sill+nug)<f.sill_rad2+f.nugget_rad2<1.35*(sill+nug)
    assert f.condition<1e4 and len(f.count)>=6 and np.all(f.count>=64)
    with pytest.raises(ValueError): fit_pooled_variogram(xy,np.zeros_like(y),np.ones(n,bool),0,cfg)
    with pytest.raises(MemoryError): fit_pooled_variogram(xy,y,np.ones(n,bool),0,cfg,work_bytes=1)


def test_linked_covariance_and_geometry_projection():
    e=np.array([[0,1],[1,2],[0,2],[2,3],[0,3]]); D=np.eye(4)[e[:,1]]-np.eye(4)[e[:,0]]; Q=.03*np.eye(len(e)); sig=np.array([.1,.2,.3,.4])
    m=LinkedObservationModel(e,4,sig,Q)
    np.testing.assert_allclose(m.covariance,D@np.diag(sig**2)@D.T+Q)
    H=np.array([D@np.array([.1,-.2,.3,.4]),[.1,.2,.9,.4,.5]])
    projected,bound=m.project_geometry(H,10.)
    expected=(D@np.linalg.lstsq(D,H.T,rcond=None)[0]).T
    np.testing.assert_allclose(projected,expected,atol=1e-12)
    np.testing.assert_allclose(bound,10*np.max(np.abs(H-expected),axis=1),atol=1e-12)
    assert bound[0]<1e-10 and bound[1]>.3
    assert np.linalg.eigvalsh(m.covariance)[0]>0
    with pytest.raises(ValueError): LinkedObservationModel(e,4,0.,Q)


def test_s07_managed_arguments(tmp_path):
    from pystamps.workflows.application import task_args,APS,DENSIFY,_validate_research_argv
    raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5','method':'local_differential_kriging','range_m':1000.,'sill_rad2':.3,'nugget_rad2':.01,'max_distance_m':3000.,'kriging_solver':'joint','covariance_method':'pooled_robust','variogram_max_points':128},'ds_support':{'output':'support.h5'},'geodetic_densification':{'method':'integer_consensus_gls','output':'combined.h5','max_anchor_distance_m':3000.,'height_bound_m':12.,'height_step_m':.5,'velocity_bound_mm_yr':30.,'velocity_step_mm_yr':1.,'max_abs_node_height_m':15.,'ds_observation':'linked'},'adaptive_resources':{'work_mib':128}}
    argv,_,_=task_args(raw,APS,tmp_path,tmp_path,tmp_path); _validate_research_argv(argv)
    assert argv[argv.index('--kriging-solver')+1]=='joint' and argv[argv.index('--covariance-method')+1]=='pooled_robust'
    with pytest.raises(ValueError,match='linked_epoch_sigma_rad'): task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path)
    raw['geodetic_densification']['linked_epoch_sigma_rad']=.12
    argv,_,_=task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path); _validate_research_argv(argv)
    assert argv[argv.index('--ds-observation')+1]=='linked' and argv[argv.index('--linked-epoch-sigma-rad')+1]=='0.12'


def test_pooled_variogram_product(tmp_path):
    import h5py
    from pystamps.corrections.atmosphere.geodetic_aps import deformation_design
    from pystamps.workflows.geodetic_aps import correct_geodetic_aps
    from pystamps.runtime.resources import ResourceBudget
    rng=np.random.default_rng(551); n=100; t=80; xy=rng.uniform(0,2000,(n,2)); dates=np.datetime64('2020-01-01')+np.arange(t)*np.timedelta64(18,'D'); ref=0
    C=.6*np.exp(-cdist(xy,xy)/400)+.15*np.eye(n)
    y=np.linalg.cholesky(C)@rng.standard_normal((n,t)); y-=y[:1]; y-=y[:,ref,None]
    cfg=APSConfig(300.,.5,.1,2500.,neighbors=5,min_neighbors=3,deformation_model='linear',min_observations=5,covariance_method='pooled_robust',variogram_max_epochs=79,variogram_bins=16)
    src=tmp_path/'network.h5'; out=tmp_path/'aps.h5'
    with h5py.File(src,'w') as f:
        f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=.056,los_phase_sign=-1,xy_crs='EPSG:32650',reference_height_m=0.)
        for k,z in dict(dates=dates.astype('S10'),point_ids=np.arange(n),xy_m=xy,radar_rows=np.arange(n),radar_cols=np.zeros(n,int),node_model_flag=np.zeros(n,'u1'),node_parameters=np.zeros((n,2)),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=y).items(): f.create_dataset(k,data=z)
    correct_geodetic_aps(src,out,config=cfg,budget=ResourceBudget(1,64*1024**2))
    with h5py.File(out) as f:
        assert f.attrs['covariance_method']=='pooled_robust' and f.attrs['kriging_solver']=='joint'
        np.testing.assert_array_equal(f.attrs['requested_covariance_range_sill_nugget'],[300.,.5,.1])
        assert f.attrs['range_m']>0 and f.attrs['sill_rad2']>0 and f.attrs['nugget_rad2']>0
        assert f['variogram_distance_m'].shape==f['variogram_semivariance_rad2'].shape==f['variogram_pair_epoch_count'].shape
        assert np.isfinite(f['aps_rad'][:]).all() and np.all(f['aps_prediction_variance_rad2'][:]>=0.)
