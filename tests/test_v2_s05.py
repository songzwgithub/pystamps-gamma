import itertools
import numpy as np
import pytest
from scipy.linalg import block_diag
from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest
from pystamps.estimation.correlated_network import TemporalProjector,joint_physical_gls
from pystamps.estimation.phase_uncertainty import propagated_phase_diagonal
from pystamps.estimation.aps_temporal_cache import APSResidualProjector
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig,deformation_design,temporal_atmosphere_residual


def test_temporal_hypotheses_correlated_missing_and_nonlinear():
    rng=np.random.default_rng(42); ne=7; e=np.array(list(itertools.combinations(range(ne),2))); t=len(e)
    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T)
    h=rng.uniform(-.3,.3,t); hr=h+.03*rng.normal(size=t)
    x=np.array([0.,-3.,6.,20.,-3.,.1,2.3]); rh=2.; y=D@x+h*3.1+(h-hr)*rh
    y[3]=np.nan; test=TemporalHypothesisTest(e,Q,n_epochs=ne)
    assert test.test(y,h,hr,rh).status==0
    y[5]+=2*np.pi
    z=test.test(y,h,hr,rh)
    assert z.status==1 and z.candidate_ifg==5 and z.candidate_cycles==-1 and z.alternative_p>.99
    assert z.dof==t-1-(ne-1)-1 and z.p_value<1e-8
    # A full epoch integer shift is unobservable by temporal closure.
    y[5]-=2*np.pi; y+=2*np.pi*D[:,2]
    assert test.test(y,h,hr,rh).status==0
    assert len(test.cache)==1


def test_triangle_ambiguous_and_tree_untestable():
    e=np.array([[0,1],[1,2],[0,2]]); y=np.array([0.,0.,2*np.pi]); h=np.zeros(3)
    z=TemporalHypothesisTest(e,.01*np.eye(3),n_epochs=3).test(y,h,h,0.)
    assert z.status==2 and z.gap<1e-8
    z=TemporalHypothesisTest(e[:2],.01*np.eye(2),n_epochs=3).test(y[:2],h[:2],h[:2],0.)
    assert z.status==3


def test_height_subtraction_covariance_matches_full_linear_propagation():
    rng=np.random.default_rng(14); ne=6; e=np.array(list(itertools.combinations(range(ne),2))); t=len(e)
    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.01*np.eye(t)+.02*D@D.T
    h=rng.uniform(-.3,.3,t); v=D@np.arange(ne)*.3; good=np.ones(t,bool);good[2]=False
    h1=h[good]; v1=v[good]; A=np.column_stack((h1,v1)); C=Q[np.ix_(good,good)]; W=np.linalg.inv(C); G=np.linalg.solve(A.T@W@A,A.T@W); Cpar=G@C@G.T
    B=D[good,1:]; P=np.linalg.solve(B.T@W@B,B.T@W); T=P@(np.eye(good.sum())-np.outer(h1,G[0])); expected=np.diag(T@C@T.T)
    got=propagated_phase_diagonal(P,np.diag(P@C@P.T),h1,v1,Cpar)
    np.testing.assert_allclose(got,expected,rtol=1e-9,atol=1e-12)
    y=A@np.array([2.,-3.]); obs=np.full(t,np.nan);obs[good]=y
    projector=TemporalProjector(e,Q,n_epochs=ne,reference=0); projector.solve(obs)
    np.testing.assert_allclose(projector.conditional_variance(obs,h,v,Cpar),np.r_[0.,expected],atol=1e-11)
    assert np.all(projector.conditional_variance(obs,h,v,Cpar,spatial_reference=True)==0)


def test_joint_shared_reference_covariance_propagation():
    rng=np.random.default_rng(91); ne=5; e=np.array(list(itertools.combinations(range(ne),2))); t=len(e); n=4
    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.01*np.eye(t)+.02*D@D.T; H=rng.uniform(-.3,.3,(n,t)); v=D@np.arange(ne)*.3
    y=rng.normal(size=(n,t));y[0]=0.;y[1,2]=np.nan;y[2,4]=np.nan
    fit=joint_physical_gls(y,H,v,Q,reference=0,reference_height_m=2.,min_observations=5)
    ix=[np.flatnonzero(np.isfinite(y[i])) for i in range(1,n)]
    X=block_diag(*[np.column_stack((H[i,a],v[a])) for i,a in enumerate(ix,1)])
    C=np.block([[Q[np.ix_(a,b)]*(1+(i==j)) for j,b in enumerate(ix)] for i,a in enumerate(ix)]); W=np.linalg.inv(C); G=np.linalg.solve(X.T@W@X,X.T@W)
    offset=0
    for i,a in enumerate(ix,1):
        obs=np.zeros((len(a),len(C))); obs[:,offset:offset+len(a)]=np.eye(len(a));offset+=len(a)
        W_i=np.linalg.inv(2*Q[np.ix_(a,a)]); B=D[a,1:]; P=np.linalg.solve(B.T@W_i@B,B.T@W_i)
        R=P@(obs-np.outer(H[i,a],G[2*(i-1)])); expect=np.diag(R@C@R.T)
        pr=TemporalProjector(e,2*Q,n_epochs=ne,reference=0)
        np.testing.assert_allclose(pr.conditional_variance(y[i],H[i],v,fit.covariance[i]),np.r_[0.,expect],atol=1e-10)


def test_cached_aps_operator_matches_original_with_missing_and_irregular_dates():
    rng=np.random.default_rng(17); dates=np.datetime64('2019-01-01')+np.cumsum(rng.integers(10,31,45)).astype('timedelta64[D]'); ref=8
    cfg=APSConfig(1000,.4,.01,5000,smooth_days=95,min_observations=9,temporal_min_samples=4)
    A,_=deformation_design(dates,ref,'linear_annual'); P=APSResidualProjector(dates,ref,A,cfg,cache_bytes=1024**2)
    for i in range(12):
        y=rng.normal(size=len(dates))+A@np.array([.5,1.3,-.4]);y[ref]=0.;y[[1,4,27]]=np.nan
        np.testing.assert_allclose(P.apply(y),temporal_atmosphere_residual(y,dates,ref,A,cfg),atol=1e-10,equal_nan=True)
    assert len(P.cache)==1 and P.bytes<=P.cache_bytes
    P0=APSResidualProjector(dates,ref,A,cfg,cache_bytes=0)
    np.testing.assert_allclose(P0.apply(y),P.apply(y),atol=1e-10,equal_nan=True)
    assert not P0.cache


def test_managed_temporal_qc_options(tmp_path):
    from pystamps.workflows.application import task_args, NETWORK, _validate_research_argv
    raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'net.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0,'temporal_qc':'reject','temporal_alpha':.005,'temporal_max_cycles':2,'temporal_min_gap':9.},'adaptive_resources':{'work_mib':128}}
    argv,inputs,out=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path/'gamma')
    assert argv[argv.index('--temporal-qc')+1]=='reject' and argv[argv.index('--temporal-alpha')+1]=='0.005'
    _validate_research_argv(argv)


def test_spatially_consistent_wrong_ifg_diagnose_and_reject(tmp_path):
    import h5py
    from test_v2_geodetic_network import test_h5_network_exact_endpoint_recovery
    from pystamps.workflows.geodetic_network import adjust_geodetic_network
    from pystamps.runtime.resources import ResourceBudget
    test_h5_network_exact_endpoint_recovery(tmp_path)
    src=tmp_path/'arcs.h5'; budget=ResourceBudget(1,64*1024**2)
    with h5py.File(src,'r+') as f:
        e=f['edges'][:]; j=1; bad_node=2
        # All spatial arcs agree with the wrong node lift at one IFG.
        z=f['arc_unwrapped_rad'][:,j]; z+=2*np.pi*((e[:,1]==bad_node).astype(int)-(e[:,0]==bad_node).astype(int)); f['arc_unwrapped_rad'][:,j]=z
    for mode in ('diagnose','reject'):
        out=tmp_path/(mode+'.h5')
        adjust_geodetic_network(src,out,reference_height_m=2.1,reference_epoch=0,min_observations=8,budget=budget,temporal_qc=mode)
        with h5py.File(out) as f:
            assert f['temporal_qc_status'][2]==1 and f['temporal_qc_candidate_ifg'][2]==1 and f['temporal_qc_candidate_cycles'][2]==-1
            assert f['temporal_qc_status'][1]==0
            assert np.all(f['acquisition_phase_variance_rad2'][0]==0.)
            assert np.isfinite(f['acquisition_phase_variance_rad2'][1]).all()
            if mode=='reject': assert np.isnan(f['relative_ifg_phase_rad'][2]).all() and f['node_model_flag'][2]==2
            else: assert np.isfinite(f['relative_ifg_phase_rad'][2]).all()
