import numpy as np
import pytest
import h5py
from types import SimpleNamespace
from pystamps.io.gamma.geodetic_geometry import (MultilookGrid,height_phase_coefficient,
    velocity_phase_coefficient,GammaArcGeometry)
from pystamps.estimation.stochastic import ifg_covariance,MaskWhitening
from pystamps.phase.geodetic_arc import ArcFitConfig,fit_geodetic_arc,MISSING_INTEGER
from pystamps.runtime.resources import ResourceBudget


def test_multilook_and_signed_model():
    g=MultilookGrid((20,100),(10,10),10,2)
    rr,cc=g.centers(np.array([0,9]),np.array([0,9]))
    np.testing.assert_array_equal(rr,[.5,18.5]); np.testing.assert_array_equal(cc,[4.5,94.5])
    assert g.bounds(9,9)==(18,20,90,100)
    with pytest.raises(ValueError): MultilookGrid((21,101),(11,11),10,2)
    with pytest.raises(ValueError): g.centers(np.array([10]),np.array([0]))
    np.testing.assert_allclose(height_phase_coefficient([100.,-100.],800000.,np.pi/6,.056,sign=-1),[-4*np.pi*100/(.056*400000),4*np.pi*100/(.056*400000)])
    d=np.array(['2020-01-01','2021-01-01'],dtype='datetime64[D]')
    out=velocity_phase_coefficient(d,np.array([[0,1],[1,0]]),.056,sign=-1)
    np.testing.assert_allclose(out,[-4*np.pi*366/(365.2425*56),4*np.pi*366/(365.2425*56)])


def test_correlated_ifg_covariance_and_missing_factor():
    p=np.array([[0,1],[1,2],[0,2]])
    Q,se,si=ifg_covariance(3,p,[.1,.2,.3],.05)
    D=np.array([[-1,1,0],[0,-1,1],[-1,0,1]])
    expected=(D*se**2)@D.T+np.diag(si**2)
    np.testing.assert_allclose(Q,expected); assert Q[0,1]<0 and Q[0,2]>0
    cache=MaskWhitening(2*Q); mask=np.array([True,False,True]); L,w=cache.factor(mask)
    np.testing.assert_allclose(L@L.T,2*Q[np.ix_(mask,mask)])
    assert cache.factor(mask)[0] is L
    with pytest.raises(ValueError): ifg_covariance(3,p,.1,0)


def _problem():
    rng=np.random.default_rng(42); t=22
    h=rng.uniform(-.45,.45,t); v=rng.uniform(-.8,.8,t)
    C=.012*np.eye(t)+.002*np.ones((t,t))
    cfg=ArcFitConfig(10,1,20,2,5,min_observations=8,min_coherence=.9,min_objective_gap=1,max_seeds=16)
    return h,v,C,cfg


def test_continuous_gls_and_missing_epochs():
    h,v,C,cfg=_problem(); A=np.column_stack((h,v)); truth=np.array([3.27,-7.41]); phi=np.angle(np.exp(1j*(A@truth)))
    phi[[2,7]]=np.nan; fit=fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg)
    assert fit.status==0; np.testing.assert_allclose(fit.parameters,truth,atol=1e-10)
    keep=np.isfinite(phi); Ak=A[keep]; Ck=C[np.ix_(keep,keep)]
    np.testing.assert_allclose(fit.covariance,np.linalg.inv(Ak.T@np.linalg.solve(Ck,Ak)),atol=1e-12)
    np.testing.assert_allclose(fit.unwrapped[keep],(A@truth)[keep],atol=1e-10)
    assert fit.dof==keep.sum()-2 and np.all(fit.integers[~keep]==MISSING_INTEGER)
    assert np.isnan(fit.unwrapped[~keep]).all()


def test_correlated_noise_gls_matches_oracle():
    h,v,C,cfg=_problem(); A=np.column_stack((h,v)); rng=np.random.default_rng(1)
    obs=A@np.array([3.27,-7.41])+rng.multivariate_normal(np.zeros(len(h)),C)
    fit=fit_geodetic_arc(np.angle(np.exp(1j*obs)),h,h,v,MaskWhitening(C),cfg)
    assert fit.status==0
    x=np.linalg.solve(A.T@np.linalg.solve(C,A),A.T@np.linalg.solve(C,obs))
    np.testing.assert_allclose(fit.parameters,x,atol=1e-10)
    np.testing.assert_allclose(fit.objective,fit.residual@np.linalg.solve(C,fit.residual),atol=1e-9)


def test_ambiguity_alias_and_geometry_guard():
    rng=np.random.default_rng(0); h=rng.uniform(-.3,.3,12); v=np.arange(1,13)*2*np.pi/10
    C=np.eye(12)*.01; cfg=ArcFitConfig(5,.5,20,1,5,min_observations=6,max_seeds=40,min_objective_gap=1)
    phi=np.angle(np.exp(1j*(h*1.1+v*2)))
    fit=fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg)
    assert fit.status==6 and fit.tested_hypotheses>=2 and fit.objective_gap<1e-6
    assert fit_geodetic_arc(phi,h,h+.2,v,MaskWhitening(C),cfg).status==3
    assert fit_geodetic_arc(phi,h,h,h,MaskWhitening(C),cfg).status==2
    assert fit_geodetic_arc(np.full(12,np.nan),h,h,v,MaskWhitening(C),cfg).status==1
    with pytest.raises(MemoryError): fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg,work_bytes=1)


def _synthetic_project(tmp_path):
    from pystamps.io.gamma import GammaRasterReader
    # Actual legacy GAMMA geometry parser and binary reader are exercised here.
    p=tmp_path/'ref.rslc.par'; p.write_text('''range_samples: 40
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
    dates=np.datetime64('2020-01-01')+np.array([0,17,43,86,149,239,371,506]).astype('timedelta64[D]')
    pairs=np.array([[0,1],[0,2],[1,3],[2,4],[3,5],[4,6],[5,7],[0,7],[1,6],[2,7],[0,4],[3,7]])
    acqs=tuple(SimpleNamespace(par=p,mli_par=ml) for _ in dates)
    rng=np.random.default_rng(321)
    ifgs=[]
    for i,b in enumerate(rng.uniform(-160,160,len(pairs))):
        base=tmp_path/f'{i}.base'; base.write_text(f'initial_baseline(TCN): 0 {b} 0\ninitial_baseline_rate: 0 0 0\n')
        ifgs.append(SimpleNamespace(base=base,diff=tmp_path/f'{i}.diff'))
    source=SimpleNamespace(width=4,length=10,acquisitions=acqs,interferograms=tuple(ifgs))
    project=SimpleNamespace(source=source,network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs))
    project.interferogram=lambda i:GammaRasterReader.open(ifgs[i].diff,width=4,length=10,dtype='fcomplex')
    return project


def test_real_gamma_geometry_and_arc_product(tmp_path):
    from pystamps.workflows.geodetic_arcs import estimate_gamma_geodetic_arcs
    p=_synthetic_project(tmp_path); rows=np.array([1,4,7]); cols=np.ones(3,dtype=int)
    g=GammaArcGeometry.from_project(p,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)
    assert (g.grid.range_looks,g.grid.azimuth_looks)==(10,2)
    heights=np.array([0.,2.4,-1.7]); velocity=np.array([0.,-5.7,8.2])
    for j,f in enumerate(p.source.interferograms):
        z=np.ones((10,4),dtype=np.complex64)
        z[rows,cols]=np.exp(1j*(g.height_column(j)*heights+g.velocity_rad_per_mm_yr[j]*velocity))
        if j==3: z[rows[-1],cols[-1]]=0
        z.astype('>c8').tofile(f.diff)
    cfg=ArcFitConfig(8,.5,20,1,5,min_observations=8,max_seeds=24,min_objective_gap=.01)
    out=estimate_gamma_geodetic_arcs(p,rows,cols,np.array([[0.,0.],[10.,0.],[20.,0.]]),np.ones(3),tmp_path/'arcs.h5',
        config=cfg,cell_m=100,reference_point_id=0,max_arc_m=100,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True,
        epoch_sigma_rad=.05,ifg_sigma_rad=.05,xy_crs='EPSG:32650',neighbors=2,budget=ResourceBudget(1,64*1024**2))
    # Compare complete datasets with the threaded path, including missing masks.
    from importlib.util import find_spec
    if find_spec('threadpoolctl') is not None:
        other=estimate_gamma_geodetic_arcs(p,rows,cols,np.array([[0.,0.],[10.,0.],[20.,0.]]),np.ones(3),tmp_path/'arcs_threaded.h5',
            config=cfg,cell_m=100,reference_point_id=0,max_arc_m=100,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True,
            epoch_sigma_rad=.05,ifg_sigma_rad=.05,xy_crs='EPSG:32650',neighbors=2,budget=ResourceBudget(2,64*1024**2),parallel_backend='threads')
        with h5py.File(out) as serial,h5py.File(other) as parallel:
            assert set(serial)==set(parallel)
            for key in serial:
                x,y=serial[key][:],parallel[key][:]
                if x.dtype.kind in 'fc': np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9,equal_nan=True,err_msg=key)
                else: np.testing.assert_array_equal(x,y,err_msg=key)
    with h5py.File(out) as f:
        u,v=f['edges'][:].T
        assert f.attrs['schema']=='pystamps.geodetic_arcs.v1' and f.attrs['accepted_arc_count']==3
        np.testing.assert_allclose(f['arc_parameters'][:],np.column_stack((heights[v]-heights[u],velocity[v]-velocity[u])),atol=2e-5)
        np.testing.assert_array_equal(f['arc_valid'][:,3],(u!=2)&(v!=2))
        assert f['point_ifg_covariance_rad2'].shape==(12,12)
        assert 'acquisition_phase_rad' not in f


def test_geodetic_application_plan(tmp_path):
    from pystamps.workflows.application import (load_project_config,select_steps,task_args,project_locations,
        _validate_research_argv,GEODETIC)
    path=tmp_path/'pystamps.yaml'; path.write_text('''application: {workflow: geodetic-psi}
paths: {work_dir: work, data_dir: ../gamma}
geodetic:
  input: points.npz
  parallel_backend: threads
  phase_geometry_confirmed: true
  xy_crs: EPSG:32650
  topo_sign: 1
  los_sign: -1
  cell_m: 1000
  reference_point_id: 0
  max_arc_m: 2000
  epoch_sigma_rad: 0.1
  ifg_sigma_rad: 0.1
  height_bound_m: 10
  height_step_m: 1
  velocity_bound_mm_yr: 30
  velocity_step_mm_yr: 2
  max_abs_node_height_m: 10
''')
    raw=load_project_config(path); assert select_steps('geodetic-psi')==(GEODETIC,'network.adjust','corrections.aps')
    base,work,data=project_locations(raw,path); argv,inputs,out=task_args(raw,GEODETIC,base,work,data)
    assert argv[0]=='geodetic-arcs' and '--phase-geometry-confirmed' in argv and '--height-bound-m' in argv
    assert out==work/'research/geodetic_arcs.h5'
    assert argv[argv.index('--parallel-backend')+1]=='threads'
    _validate_research_argv(argv)
