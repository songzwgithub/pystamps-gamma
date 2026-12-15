from types import SimpleNamespace
from pathlib import Path
import itertools
import h5py
import numpy as np
import pytest
from pystamps.runtime.resources import ResourceBudget
from pystamps.network.adjustment import adjust_network
from pystamps.network.robust import robust_adjust_network
from pystamps.phase.referenced_search import search_referenced_phase
from pystamps.io.gamma import GammaRasterReader
from pystamps.workflows.control_parameters import estimate_gamma_control_parameters
from pystamps.workflows.adaptive_cli import _write_control
from pystamps.workflows.ds_gamma import link_gamma_targets
from pystamps.workflows.hybrid import fuse_gamma_ps_ds
from pystamps.workflows.acceptance import compare_production_products, write_report

BUDGET=ResourceBudget(2,32*1024**2)


def test_robust_parameter_graph():
    n=6; e=np.array(list(itertools.combinations(range(n),2)))
    truth=np.column_stack((np.arange(n)*.4,np.arange(n)*5.))
    y=truth[e[:,1]]-truth[e[:,0]]
    y[0]+=[30.,150.]
    plain=adjust_network(n,e,y)
    robust=robust_adjust_network(n,e,y,parameter_scales=[.1,.5],max_iterations=100)
    assert robust.converged and robust.weights[0]<.02 and np.all(robust.weights>0)
    assert np.linalg.norm(robust.solution.nodes-truth)<np.linalg.norm(plain.nodes-truth)/10
    with pytest.raises(ValueError,match='redundant'):
        robust_adjust_network(2,np.array([[0,1]]),np.ones((1,1)),parameter_scales=[1])


def test_referenced_phase_multiple_cycles_and_alias():
    A=np.array([0.,.71,1.87,3.8,5.7])[:,None]; H=np.arange(-4.,5.)[:,None]
    truth=np.array([2.,-3.])[:,None]@A.T
    z=np.exp(1j*truth)
    s=search_referenced_phase(z,A,H,reference=0,budget=BUDGET)
    np.testing.assert_allclose(s.phase_rad,truth,atol=1e-10)
    np.testing.assert_allclose(s.score,1,atol=1e-10)
    assert np.all(s.score_gap>0.01)
    # Exact alias on an integer-spaced temporal axis is not uniquely resolved.
    a=np.arange(5.)[:,None]
    r=search_referenced_phase(np.ones((1,5),complex),a,np.array([[0.],[2*np.pi]]),reference=0,budget=BUDGET)
    assert r.score_gap[0]<1e-10
    with pytest.raises(ValueError,match='zero at reference'):
        search_referenced_phase(z,A+1,H,reference=0,budget=BUDGET)


def _reader_series(tmp_path,arrays,name):
    out=[]
    for i,z in enumerate(arrays):
        p=tmp_path/f'{i}.{name}'; z.astype('>c8').tofile(p)
        out.append(GammaRasterReader.open(p,width=z.shape[1],length=z.shape[0],dtype='fcomplex'))
    return out


def _hybrid_fixture(tmp_path):
    dates=np.array(['2020-01-01','2020-01-03','2020-01-07','2020-01-12','2020-01-23'],dtype='datetime64[D]')
    t=np.array([0.,.71,1.87,3.8,5.7]); design=t[:,None]; pairs=np.array(list(itertools.combinations(range(len(t)),2)))
    A=design[pairs[:,1]]-design[pairs[:,0]]; H=np.arange(-4.,5.)[:,None]
    slopes=np.full((9,12),3.); slopes[1,[1,5,9]]=[0.,1.,2.]
    arrays=[np.exp(1j*slopes*p) for p in t]
    for z in arrays: z[8,0]=0
    rs=_reader_series(tmp_path,arrays,'rslc')
    diff=_reader_series(tmp_path,[arrays[j]*arrays[i].conj() for i,j in pairs],'diff')
    net=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs)
    project=SimpleNamespace(network=net,rslc=lambda i:rs[i],interferogram=lambda i:diff[i])
    pr=np.array([1,1,1]); pc=np.array([1,5,9]); pxy=np.column_stack((pc*10.,pr*10.))
    control=estimate_gamma_control_parameters(project,pr,pc,pxy,np.ones(3),A,H,cell_m=100,
                reference_point_id=0,min_coherence=.99,reference_epoch=0,neighbors=2,budget=BUDGET,
                parameter_scales=np.array([.5]))
    control_path=_write_control(tmp_path/'control.h5',project,control,dict(rows=pr,cols=pc,design=A,candidates=H,parameter_scales=np.array([.5])))
    rows=np.array([6,1,8]); cols=np.array([5,5,0]); xy=np.column_stack((cols*10.,rows*10.))
    linked=link_gamma_targets(project,rows,cols,tmp_path/'ds.h5',phase_aligned=True,max_ks=.2,
            radius=1,min_samples=4,reference=0,budget=BUDGET,backend='python')
    inp=dict(rows=rows,cols=cols,xy_m=xy,dates=dates,acquisition_design=design,candidates=H)
    kwargs=dict(same_geometry=True,phase_sign=1,xy_crs='test metric CRS',max_anchor_distance_m=200.,
                max_control_mismatch_rad=.2,max_anchor_spread_rad=.1,min_dominant_fraction=.8,
                min_model_score=.99,min_shp=4,min_anchors=2,neighbors=3,budget=BUDGET)
    return project,control_path,linked,inp,kwargs,t


def test_hybrid_end_to_end_and_qc(tmp_path):
    project,c,d,inp,kw,t=_hybrid_fixture(tmp_path)
    with h5py.File(c) as f:
        assert f.attrs['robust_converged']
        np.testing.assert_allclose(f['parameter_arc_weights'][:],1.)
    out=fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'hybrid.h5',**kw,wavelength_m=.0555,phase_to_los_sign=-1)
    with h5py.File(out) as f:
        np.testing.assert_array_equal(f['source_type'][:],[0,0,0,1,1,1])
        np.testing.assert_array_equal(f['point_status'][:],[0,0,0,0,4,1])
        np.testing.assert_allclose(f['acquisition_phase_rad'][:4],np.arange(4.)[:,None]*t,atol=2e-6)
        assert np.isnan(f['acquisition_phase_rad'][4:]).all()
        assert f['anchor_count'][3]==3 and f['anchor_spread_rad'][3]<1e-5
        np.testing.assert_allclose(f['los_equivalent_mm'][3],-3*t*.0555*1000/(4*np.pi),atol=2e-5)
        assert f.attrs['ds_accepted_count']==1
    with pytest.raises(FileExistsError): fuse_gamma_ps_ds(project,c,d,inp,out,**kw)
    with pytest.raises(ValueError,match='geometry'):
        fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'invalid.h5',**dict(kw,same_geometry=False))
    with pytest.raises(ValueError,match='too few PS anchors'):
        fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'wrong-sign.h5',**dict(kw,phase_sign=-1))
    # A too-restrictive distance gate must reject rather than interpolate.
    f2=fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'far.h5',**dict(kw,max_anchor_distance_m=1))
    with h5py.File(f2) as f: assert f['point_status'][3]==2 and np.isnan(f['acquisition_phase_rad'][3]).all()


def _production_fixture(root,delta=0.,bad_nan=False):
    root.mkdir(); xy=np.array([[110.,37.],[110.1,37.1],[110.2,37.2]])
    v=np.arange(12.,dtype=np.float32).reshape(3,4); v[0,2]=np.nan
    if bad_nan: v[0,2]=0
    with h5py.File(root/'corrected_timeseries.h5','w') as f:
        for k,a in dict(lonlat=xy,day=np.arange(4.),date_yyyymmdd=np.array([20200101,20200102,20200103,20200104]),
                    master_ix_1based=np.array(1),reference_ps_0based=np.array([0]),los_master_ref_mm=v+delta,cumulative_mm=v+delta).items():
            f.create_dataset(k,data=a)
        f.attrs.update(formula_phase='test formula',phase_to_los_mm=-4.5,sign_convention='toward radar',cumulative_reference='first acquisition = 0 mm')
    z=np.arange(3.)+delta
    np.savez_compressed(root/'velocity_full.npz',lonlat=xy,velocity_mm_yr=z,endpoint_velocity_mm_yr=z,residual_rms_mm=z,
                      cumulative_last_mm=z,n_obs=4,master_ix_1based=1,wavelength_m=.0555)
    a=np.column_stack((z,z+1))
    np.savez_compressed(root/'annual_velocity.npz',lonlat=xy,velocity_mm_yr=a,residual_rms_mm=a,
                      years=np.array([2020,2021]),n_obs=np.array([4,4]),span_days=np.array([180.,180.]))


def _time_fixture(path,elapsed,rss):
    path.write_text(f'Elapsed (wall clock) time (h:mm:ss or m:ss): {elapsed}\nMaximum resident set size (kbytes): {rss}\nExit status: 0\n')


def test_production_acceptance_and_performance(tmp_path):
    a=tmp_path/'old'; b=tmp_path/'new'; _production_fixture(a); _production_fixture(b,.01)
    report=compare_production_products(a,b,budget=BUDGET)
    assert report['numerical_passed'] and report['status']=='BLOCKED_PERFORMANCE_NOT_MEASURED'
    assert report['metrics']['cumulative_mm']['finite_pairs']==11
    assert report['metrics']['cumulative_mm']['rmse']==pytest.approx(.01,abs=1e-6)
    l0=tmp_path/'time0'; l1=tmp_path/'time1'; _time_fixture(l0,'1:00.00',1000); _time_fixture(l1,'1:05.00',1050)
    report=compare_production_products(a,b,budget=BUDGET,baseline_time_log=l0,candidate_time_log=l1)
    assert report['status']=='PASS_REGRESSION'
    out=write_report(tmp_path/'acceptance.json',report); assert out.is_file()
    with pytest.raises(FileExistsError): write_report(out,report)
    _time_fixture(l1,'2:00.00',1050)
    assert compare_production_products(a,b,budget=BUDGET,baseline_time_log=l0,candidate_time_log=l1)['status']=='FAIL'
    c=tmp_path/'bad'; _production_fixture(c,bad_nan=True)
    assert compare_production_products(a,c,budget=BUDGET)['status']=='FAIL'
    with h5py.File(b/'corrected_timeseries.h5','r+') as f: f['reference_ps_0based'][0]=1
    with pytest.raises(ValueError,match='reference_ps'): compare_production_products(a,b,budget=BUDGET)


def test_final_cli_help_and_explicit_parameters():
    import argparse
    from pystamps.workflows.final_cli import register_final_commands
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True); register_final_commands(s)
    a=p.parse_args(['v2-acceptance','--baseline','a','--candidate','b','--output','c'])
    assert a.timeseries_tolerance_mm==.1
    assert 'hybrid-fuse' in s.choices
