import os
from types import SimpleNamespace
import numpy as np
import pytest
import h5py
from scipy.stats import ks_2samp
from pystamps.runtime.resources import ResourceBudget
from pystamps.network.ambiguity import resolve_arc_ambiguities
from pystamps.scatterers.homogeneity import ks_distances, select_homogeneous_samples, sample_covariance
from pystamps.quality.temporal import rolling_amplitude_quality
from pystamps.io.gamma import GammaRasterReader
from pystamps.workflows.ds_gamma import link_gamma_targets
from pystamps.workflows.control_parameters import estimate_gamma_control_parameters

BUDGET = ResourceBudget(2, 32*1024**2)


def test_integer_adjustment_corrects_cycle_with_explicit_prior():
    edges=np.array([[0,1],[1,2],[0,2]])
    truth=np.array([[2.0,1.0],[2.0,2.0],[4.0,3.0]])
    wrapped=np.angle(np.exp(1j*truth))
    prior=truth.copy(); prior[2,0]=0.5
    # Prior initially chooses k=0 for the third arc; closure adjustment corrects it.
    result=resolve_arc_ambiguities(3,edges,wrapped,prior,prior_weight=0.02,budget=BUDGET)
    np.testing.assert_allclose(result.node_phase_rad,[[0,0],[2,1],[4,3]],atol=1e-10)
    assert result.integers[2,0]==1 and result.updates[0]>=1
    assert result.redundancy==1 and np.all(result.status==0)
    np.testing.assert_allclose(result.residual_rad,0,atol=1e-10)


def test_integer_disconnected_and_memory():
    e=np.array([[0,1],[2,3]])
    with pytest.raises(ValueError,match='connected'):
        resolve_arc_ambiguities(4,e,np.zeros((2,2)),np.zeros((2,2)))
    with pytest.raises(MemoryError):
        resolve_arc_ambiguities(2,np.array([[0,1]]),np.zeros((1,2)),np.zeros((1,2)),budget=ResourceBudget(1,16))


def test_ks_matches_scipy_ties():
    rng=np.random.default_rng(42); rows=rng.integers(1,6,(50,23)).astype(float); ref=rows[0]
    expected=np.array([ks_2samp(row,ref,method='asymp').statistic for row in rows])
    np.testing.assert_allclose(ks_distances(rows,ref,backend='python'),expected,atol=1e-14)
    np.testing.assert_allclose(ks_distances(rows,ref,backend='auto'),expected,atol=1e-14)


def test_native_ks_parallel_parity():
    if os.environ.get('PYSTAMPS_REQUIRE_NATIVE_KS')!='1':
        try: from pystamps.kernels._stage2_native import ks_distance_sorted_rows
        except ImportError: pytest.skip('native extension unavailable in isolated Python test environment')
    rng=np.random.default_rng(12); rows=rng.integers(0,20,(160,55)); ref=rows[3]
    expected=ks_distances(rows,ref,backend='python')
    for threads in (1,2):
        np.testing.assert_allclose(ks_distances(rows,ref,backend='native',threads=threads),expected,atol=1e-14)


def test_homogeneous_covariance_and_missing():
    phi=np.array([0.,.4,1.2,-1.7]); z=np.tile(np.exp(1j*phi),(10,1))
    z[8]*=5; z[9,0]=0
    selected=select_homogeneous_samples(z,0,max_ks=.2,min_samples=8,backend='python')
    assert selected.sum()==8
    C=sample_covariance(z[selected],budget=BUDGET)
    np.testing.assert_allclose(C,np.exp(1j*(phi[:,None]-phi[None,:])),atol=1e-12)
    assert not select_homogeneous_samples(z,9,max_ks=.2,min_samples=2).any()


def test_rolling_actual_dates():
    dates=np.array(['2020-01-01','2020-01-10','2020-04-01','2020-04-10'],dtype='datetime64[D]')
    q=rolling_amplitude_quality(np.array([[1.,1.,3.,5.]]),dates,window_days=30,step_epochs=1,min_observations=2,budget=BUDGET)
    np.testing.assert_array_equal(q.count,[[1,2,1,2]])
    assert np.isnan(q.dispersion[0,0]) and q.dispersion[0,1]==0
    np.testing.assert_allclose(q.dispersion[0,-1],.25)


def _readers(tmp_path, arrays, suffix):
    readers=[]
    for i,z in enumerate(arrays):
        path=tmp_path/f'{i}.{suffix}'; z.astype('>c8').tofile(path)
        readers.append(GammaRasterReader.open(path,width=z.shape[1],length=z.shape[0],dtype='fcomplex'))
    return readers


def test_ds_gamma_tiled_reference_and_target_order(tmp_path):
    phi=np.array([0.,.3,1.8,2.7]); dates=np.arange('2020-01-01','2020-01-05',dtype='datetime64[D]')
    amp=np.ones((7,8)); amp[3,3]=8
    readers=_readers(tmp_path,[amp*np.exp(1j*p) for p in phi],'rslc')
    project=SimpleNamespace(network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates)),rslc=lambda i:readers[i])
    rows=np.array([5,2,0,3]); cols=np.array([6,2,0,3]); output=tmp_path/'linked.h5'
    with pytest.raises(ValueError,match='phase-aligned'):
        link_gamma_targets(project,rows,cols,output,phase_aligned=False,max_ks=.25)
    link_gamma_targets(project,rows,cols,output,phase_aligned=True,max_ks=.25,radius=1,min_samples=4,reference=1,tile_size=3,budget=BUDGET,backend='python')
    with h5py.File(output) as f:
        np.testing.assert_array_equal(f['radar_rows'][:],rows)
        np.testing.assert_array_equal(f['radar_cols'][:],cols)
        expected=np.exp(1j*(phi-phi[1]))
        np.testing.assert_allclose(f['phasor'][:3],np.tile(expected,(3,1)),atol=1e-6)
        assert np.isnan(f['phasor'][3]).all() and f['shp_count'][3]==0
        assert f.attrs['reference_epoch']==1
    with pytest.raises(FileExistsError):
        link_gamma_targets(project,rows,cols,output,phase_aligned=True,max_ks=.25,budget=BUDGET)


def test_control_temporal_graph_and_export(tmp_path):
    dates=np.array(['2020-01-01','2020-01-02','2020-01-04','2020-01-08'],dtype='datetime64[D]')
    days=(dates-dates[0]).astype(int)
    pairs=np.array([[0,1],[0,2],[1,3],[2,3],[0,3]])
    design=.55*(days[pairs[:,1]]-days[pairs[:,0]])[:,None]
    truth=np.array([0.,1.,2.]); arrays=[]
    for j in range(len(pairs)):
        z=np.ones((2,3),complex); z[0]=np.exp(1j*truth*design[j,0]); arrays.append(z)
    readers=_readers(tmp_path,arrays,'diff')
    project=SimpleNamespace(network=SimpleNamespace(pairs=pairs,acquisitions=SimpleNamespace(dates=dates)),interferogram=lambda i:readers[i])
    rows=np.zeros(3,dtype=int); cols=np.arange(3); candidates=np.arange(-2,3)[:,None].astype(float)
    result=estimate_gamma_control_parameters(project,rows,cols,np.array([[0.,0.],[1.,0.],[2.,0.]]),np.ones(3),design,candidates,
        cell_m=10,reference_point_id=0,min_coherence=.99,reference_epoch=0,neighbors=2,budget=BUDGET)
    np.testing.assert_allclose(result.acquisition_adjustment.nodes.T,truth[:,None]*days[None,:]*.55,atol=1e-6)
    np.testing.assert_allclose(result.acquisition_adjustment.residuals,0,atol=1e-6)
    from pystamps.workflows.adaptive_cli import _write_control
    out=_write_control(tmp_path/'control.h5',project,result,dict(rows=rows,cols=cols,design=design,candidates=candidates))
    with h5py.File(out) as f:
        np.testing.assert_allclose(f['acquisition_phase_rad'][:],truth[:,None]*days[None,:]*.55,atol=1e-6)
        assert f.attrs['spatial_redundancy']==1 and f.attrs['temporal_redundancy']==2
