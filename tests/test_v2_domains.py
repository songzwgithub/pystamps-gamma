from importlib import import_module
import numpy as np
import pytest
from pystamps.runtime.resources import ResourceBudget
from pystamps.workflows.catalog import resolve_steps, select_tasks
from pystamps.network.control import balanced_points, build_control_network
from pystamps.network.adjustment import adjust_network, incidence_matrix
from pystamps.quality.amplitude import amplitude_quality
from pystamps.estimation.linear import fit_shared_design
from pystamps.phase.arc_estimation import search_arc_parameters
from pystamps.deformation.models import time_design
from pystamps.scatterers.phase_linking import link_covariance

def test_budget_and_workflow():
    r=ResourceBudget(1,1024)
    assert r.block_rows(total_rows=50,bytes_per_row=128,concurrent_blocks=2)==4
    with pytest.raises(MemoryError): r.block_rows(total_rows=1,bytes_per_row=1025)
    assert resolve_steps(None,None,"phase.unwrap","corrections.scn")== (6,8)
    assert resolve_steps(None,None,None,None)==(1,8)
    with pytest.raises(ValueError): resolve_steps(1,None,"phase.unwrap",None)
    with pytest.raises(ValueError): select_tasks("hybrid-psds")

def test_amplitude_quality():
    x=np.array([[2,2,2,2],[1,2,3,np.nan],[0,np.nan,1,2]],dtype=np.float32)
    q=amplitude_quality(x,budget=ResourceBudget(1,384))
    np.testing.assert_array_equal(q.count,[4,3,2])
    np.testing.assert_allclose(q.dispersion[:2],[0,np.std([1,2,3])/2])
    np.testing.assert_allclose(q.normalized_mad[:2],[0,0.5])
    assert np.isnan(q.dispersion[-1])

def test_control_network():
    x=np.array([[0,0],[1,0],[10,0],[11,0],[20,0]],float)
    q=np.array([.5,.9,.8,.2,.9])
    np.testing.assert_array_equal(balanced_points(x,q,cell_m=10,per_cell=1),[1,2,4])
    net=build_control_network(x,q,cell_m=10,per_cell=1,neighbors=2,budget=ResourceBudget(1,192))
    assert net.component_count==1 and len(net.edges)==3
    split=build_control_network(x,q,cell_m=10,per_cell=1,neighbors=2,max_arc_m=9.5)
    assert split.component_count==2

def test_network_adjustment():
    e=np.array([[0,1],[1,2],[0,2]])
    truth=np.array([[0,0],[1,4],[3,9]],float)
    y=incidence_matrix(3,e)@truth
    s=adjust_network(3,e,y,weights=np.array([1.,2.,3.]),chunk_epochs=1)
    np.testing.assert_allclose(s.nodes,truth,atol=1e-12)
    np.testing.assert_allclose(s.residuals,0,atol=1e-12)
    assert s.redundancy==1
    y[2,0]+=2*np.pi
    s=adjust_network(3,e,y)
    assert s.weighted_rss[0]>1 and s.weighted_rss[1]<1e-20
    with pytest.raises(ValueError,match="disconnected"):
        adjust_network(4,np.array([[0,1],[2,3]]),np.ones(2))

def test_gls_and_time_model():
    dates=np.datetime64('2020-01-01')+np.arange(12)*np.timedelta64(73,'D')
    A,names=time_design(dates,quadratic=True,annual=True)
    beta=np.array([[2.,-3.,0.4,1.,2.],[3.,5.,-.2,2.,-.8]])
    C=.4**np.abs(np.subtract.outer(np.arange(12),np.arange(12)))
    s=fit_shared_design(A,beta@A.T,covariance=C,budget=ResourceBudget(1,1024))
    np.testing.assert_allclose(s.parameters,beta,atol=1e-10)
    np.testing.assert_allclose(s.parameter_covariance,np.linalg.inv(A.T@np.linalg.solve(C,A)),atol=1e-10)
    assert s.degrees_of_freedom==7 and names[1]=='velocity_per_year'
    with pytest.raises(ValueError,match="rank-deficient"):
        fit_shared_design(np.ones((4,2)),np.ones((2,4)))

def test_wrapped_arc_search():
    A=np.column_stack(([0,.4,1.1,2.4,3.8],[.2,-.8,1.6,.6,-1.]))
    H=np.array([[v,h] for v in [-2.,0.,2.] for h in [-1.,0.,1.]])
    beta=H[[0,8]]; offset=np.array([.7,-.3])
    y=np.angle(np.exp(1j*(beta@A.T+offset[:,None])))
    s=search_arc_parameters(y,A,H,budget=ResourceBudget(1,8192))
    np.testing.assert_allclose(s.parameters,beta)
    np.testing.assert_allclose(s.offset_rad,offset,atol=1e-12)
    np.testing.assert_allclose(s.coherence,1,atol=1e-12)

def test_evd_phase_linking():
    phase=np.array([.3,-1.2,2.5]); v=np.exp(1j*phase)
    C=np.stack([v[:,None]*v[None,:].conj(),np.eye(3)])
    result=link_covariance(C,reference=1,budget=ResourceBudget(1,2048))
    np.testing.assert_allclose(result.phasor[0],np.exp(1j*(phase-phase[1])),atol=1e-6)
    assert np.isnan(result.phasor[1]).all()
    np.testing.assert_allclose(result.dominant_fraction,[1,1/3],atol=1e-12)

@pytest.mark.parametrize("old,new", [
    ("pystamps.prep.gamma_binary","pystamps.io.gamma.binary"),
    ("pystamps.prep.gamma_sbas","pystamps.io.gamma.discovery"),
    ("pystamps.pipeline.ported","pystamps.compat.stamps"),
    ("pystamps.pipeline.stages","pystamps.workflows.stamps"),
    ("pystamps.pipeline.stage5_lowmem","pystamps.scatterers.merge"),
    ("pystamps.pipeline.stage6_sbas","pystamps.phase.sbas"),
    ("pystamps.pipeline.stage7_sbas","pystamps.corrections.scla"),
    ("pystamps.pipeline.stage8_sbas","pystamps.corrections.atmosphere.scn"),
    ("pystamps.pipeline.stage8_sbas_krig","pystamps.corrections.atmosphere.kriging_workflow"),
    ("pystamps.pipeline.gacos_correction","pystamps.corrections.atmosphere.gacos"),
    ("pystamps.pipeline.sbas_production","pystamps.corrections.orbit"),
])
def test_legacy_module_identity(old,new):
    assert import_module(old) is import_module(new)

def test_extracted_kernels_identity():
    from pystamps.compat import stamps
    from pystamps.phase import single_master
    from pystamps.corrections.atmosphere import kriging_workflow, kriging, variogram
    assert stamps._compute_active_single_master_uw_space_time is single_master._compute_active_single_master_uw_space_time
    assert kriging_workflow._ordinary_kriging_one is kriging._ordinary_kriging_one
    assert kriging_workflow._fit_exp_variogram is variogram._fit_exp_variogram
