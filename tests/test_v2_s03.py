import numpy as np
import h5py
import pytest
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig,deformation_design,temporal_atmosphere_residual,predict_epoch,differential_prediction
from pystamps.scatterers.emi import link_emi
from pystamps.quality.segmented import segmented_amplitude_quality
from pystamps.runtime.resources import ResourceBudget


def cfg(**kw):
    return APSConfig(**dict(range_m=3000.,sill_rad2=0.3,nugget_rad2=0.01,max_distance_m=10000.,neighbors=5,min_neighbors=3,min_observations=5,**kw))


def test_emi_known_phase_and_reference():
    p=np.array([0.,.5,-1.2,2.,-.3]); z=np.exp(1j*p); M=.8**np.abs(np.subtract.outer(np.arange(len(z)),np.arange(len(z))))
    C=M*z[:,None]*z[None,:].conj()
    r=link_emi(C,reference=2,regularization=.1)
    assert r.status==0 and r.eigen_gap>0 and r.model_score>0.99999
    np.testing.assert_allclose(r.phasor,z*z[2].conj(),atol=1e-6)
    assert link_emi(np.eye(5),regularization=.1).status==2
    assert link_emi(np.ones((5,5)),regularization=0.).status==1
    assert link_emi(np.ones((5,5)),regularization=.1).status==0


def test_segmented_quality_and_outlier():
    rng=np.random.default_rng(42); t=48
    dates=np.datetime64('2020-01-01')+np.arange(t)*np.timedelta64(12,'D')
    a=np.exp(rng.normal(0,.01,(2,t))); a[0,24:]*=3; a[0,13]=30; a[1,8]=np.nan
    q=segmented_amplitude_quality(a,dates,window_epochs=6,min_segment=6)
    assert q.break_count[0]>=1 and not q.valid[0,13] and not q.valid[1,8]
    assert q.quality[0]>.7 and q.quality[1]>.9


def test_aps_protects_linear_seasonal_and_missing():
    dates=np.datetime64('2020-01-01')+np.arange(30)*np.timedelta64(24,'D'); ref=4; c=cfg()
    A,names=deformation_design(dates,ref,'linear_annual'); y=A@np.array([.4,1.3,-.6]); y[3]=np.nan
    r=temporal_atmosphere_residual(y,dates,ref,A,c)
    assert np.isnan(r[3]) and r[ref]==0 and np.nanmax(np.abs(r))<1e-10


def test_spatial_prediction_differential_variance_and_leaveout():
    xy=np.array([[0,0],[100,100],[200,100],[300,100],[400,100],[500,100],[600,100]],float); n=len(xy)
    y=np.linspace(0,1,n); c=cfg(); ok=np.ones(n,bool)
    p,v,count=predict_epoch(xy,y,ok,ok,0,c)
    assert p[0]==v[0]==0 and (count[1:]>=3).all() and (v[1:]>0).all()
    y[3]+=10000; y[0]+=10000
    p2,v2,_=predict_epoch(xy,y,ok,ok,0,c)
    assert p[3]==pytest.approx(p2[3]) and v[3]==pytest.approx(v2[3])
    a,b=differential_prediction(xy,y,xy[3],xy[0],[1,2,4,5],[1,2,4,5],c)
    a2,b2=differential_prediction(xy,y+500,xy[3],xy[0],[1,2,4,5],[1,2,4,5],c)
    assert a==pytest.approx(a2,abs=1e-8) and b==pytest.approx(b2)


def test_aps_hdf5_product(tmp_path):
    from pystamps.workflows.geodetic_aps import correct_geodetic_aps
    n=8; t=24; ref=2; dates=np.datetime64('2020-01-01')+np.arange(t)*np.timedelta64(24,'D'); c=cfg()
    A,_=deformation_design(dates,ref,'linear_annual'); p=np.column_stack((np.arange(n)*.1,np.arange(n)*.2,np.arange(n)*-.1)); y=p@A.T
    y[2,7]=np.nan; xy=np.column_stack((np.arange(n)*100.,np.zeros(n)))
    src=tmp_path/'network.h5'; out=tmp_path/'aps.h5'
    with h5py.File(src,'w') as f:
        f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=.056,los_phase_sign=-1,xy_crs='EPSG:32650',reference_height_m=0.)
        for k,z in dict(dates=dates.astype('S10'),point_ids=np.arange(n),xy_m=xy,radar_rows=np.arange(n),radar_cols=np.zeros(n,int),node_model_flag=np.zeros(n,'u1'),node_parameters=np.zeros((n,2)),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=y).items(): f.create_dataset(k,data=z)
    correct_geodetic_aps(src,out,config=c,budget=ResourceBudget(1,64*1024**2))
    with h5py.File(out) as f:
        assert f.attrs['schema']=='pystamps.geodetic_aps.v1'; assert np.isnan(f['aps_corrected_phase_rad'][2,7]); assert np.nanmax(np.abs(f['aps_rad'][:]))<1e-9
        np.testing.assert_allclose(f['aps_corrected_los_mm'][:],y*(-.056*1000/(4*np.pi)),atol=1e-9,equal_nan=True)
        np.testing.assert_allclose(f['deformation_model_parameters_mm'][:],p*(-.056*1000/(4*np.pi)),atol=1e-9)


def test_aps_managed_dependency(tmp_path):
    from pystamps.workflows.application import task_args,select_steps,DEPS,APS,NETWORK,_validate_research_argv
    assert select_steps('geodetic-psi')[-1]==APS and DEPS[APS]==(NETWORK,)
    raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5','method':'local_differential_kriging','range_m':1000.,'sill_rad2':.3,'nugget_rad2':.01,'max_distance_m':3000.},'adaptive_resources':{'work_mib':128}}
    argv,inputs,out=task_args(raw,APS,tmp_path,tmp_path,tmp_path/'gamma')
    assert argv[0]=='geodetic-aps' and inputs==[tmp_path/'net.h5'] and out==tmp_path/'aps.h5'
    _validate_research_argv(argv)


def test_emi_ds_product(tmp_path):
    from types import SimpleNamespace
    from pystamps.workflows.ds_gamma import link_gamma_targets
    dates=np.datetime64('2020-01-01')+np.arange(5)*np.timedelta64(12,'D')
    z=np.exp(1j*np.array([0.,.5,-1.,2.,.2])).astype('c8')
    class Reader:
        shape=(8,8); dtype=np.dtype('complex64')
        def __init__(self,j): self.j=j
        def read(self,w): return np.full((w.height,w.width),z[self.j],dtype='c8')
    p=SimpleNamespace(network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates)),rslc=Reader)
    out=link_gamma_targets(p,np.array([2,4]),np.array([2,4]),tmp_path/'ds.h5',phase_aligned=True,max_ks=.2,radius=1,min_samples=4,reference=1,backend='python',estimator='emi',budget=ResourceBudget(1,64*1024**2))
    with h5py.File(out) as f:
        assert 'EMI' in f.attrs['estimator'] and np.all(f['link_status'][:]==0)
        np.testing.assert_allclose(f['phasor'][:],np.tile(z*z[1].conj(),(2,1)),atol=1e-6)
        assert np.all(f['phase_model_score'][:]>0.99999)


def test_emi_managed_arguments(tmp_path):
    from pystamps.workflows.application import DS, task_args, _validate_research_argv
    raw={'ds':{'method':'emi_ks','input':'points.npz','output':'ds.h5','phase_aligned':True,'max_ks':.2,'reference_epoch':0,'emi_regularization':.15},'adaptive_resources':{'work_mib':128}}
    argv,_,_=task_args(raw,DS,tmp_path,tmp_path,tmp_path/'gamma')
    assert argv[argv.index('--estimator')+1]=='emi' and argv[argv.index('--emi-regularization')+1]=='0.15'
    _validate_research_argv(argv)
