"""Bounded integer search, calibrated heteroscedastic GLS and workflow integration."""
import itertools
from dataclasses import replace
import h5py
import numpy as np
import pytest
from scipy.linalg import block_diag
from pystamps.network.conflict_branch import synchronize_conflicts
from pystamps.network.integer_sync import MISSING
from pystamps.estimation.sparse_integer import sparse_integer_search
from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest
from pystamps.estimation.correlated_network import joint_physical_gls, TemporalProjector
from pystamps.estimation.stochastic import MaskWhitening, ScaledWhitening
from pystamps.phase.geodetic_arc import fit_geodetic_arc


def _spatial_oracle(n,e,k,max_errors):
    # Independent exhaustive enumeration of all allowed deleted-edge sets.
    D=np.eye(n)[e[:,1]]-np.eye(n)[e[:,0]]; X=D[:,1:]; sols={}
    for count in range(max_errors+1):
        for deleted in itertools.combinations(range(len(e)),count):
            good=np.ones(len(e),bool); good[list(deleted)]=False
            if np.linalg.matrix_rank(X[good])!=n-1: continue
            z=np.r_[0,np.rint(np.linalg.lstsq(X[good],k[good],rcond=None)[0])].astype(int)
            if not np.array_equal(D[good]@z,k[good]): continue
            cost=int(np.count_nonzero(D@z!=k))
            if cost<=max_errors and len(e)-cost>=n: sols[tuple(z)]=cost
    return sorted(sols.items(),key=lambda x:x[1])


def test_spatial_two_errors_and_caps():
    e=np.array(list(itertools.combinations(range(6),2))); true=np.array([0,2,-3,1,6,-5]); k=true[e[:,1]]-true[e[:,0]]
    k[[0,5]]+=[1,-2]; q=np.ones(len(k));q[[0,5]]=3
    got=synchronize_conflicts(6,e,k,q,reference=0,max_errors=2,max_states=4096)
    assert got.status==0 and got.disagreements==2 and got.redundant_nodes.all()
    np.testing.assert_array_equal(got.integers,true)
    assert synchronize_conflicts(6,e,k,q,reference=0,max_errors=1).status==4
    assert synchronize_conflicts(6,e,k,q,reference=0,max_errors=2,max_states=1).status==3
    e=np.array([[0,1],[0,2],[1,2]]); k=np.array([1,0,0]); q=np.ones(3)
    got=synchronize_conflicts(3,e,k,q,reference=0,max_errors=2,min_redundancy=1)
    # A triangle cannot retain a redundant graph after deleting an edge.
    assert got.status==4 and (got.integers==MISSING).all()


def test_spatial_search_matches_exhaustive_random():
    rng=np.random.default_rng(42); n=5; e=np.array(list(itertools.combinations(range(n),2)))
    for _ in range(24):
        z=rng.integers(-3,4,n);z-=z[0]; k=z[e[:,1]]-z[e[:,0]]
        bad=rng.choice(len(e),size=int(rng.integers(0,4)),replace=False); k[bad]+=rng.choice([-2,-1,1,2],len(bad))
        ranked=_spatial_oracle(n,e,k,2); got=synchronize_conflicts(n,e,k,rng.random(len(e)),reference=0,max_errors=2,max_states=4096)
        if not ranked: assert got.status==4
        elif len(ranked)>1 and ranked[0][1]==ranked[1][1]: assert got.status==2
        else:
            assert got.status==0 and got.disagreements==ranked[0][1]
            np.testing.assert_array_equal(got.integers,ranked[0][0])


def test_sparse_integer_search_matches_full_enumeration():
    rng=np.random.default_rng(19)
    for _ in range(10):
        B=rng.normal(size=(6,7)); r=rng.normal(size=6)*12; g=B.T@r; G=B.T@B
        got=sparse_integer_search(g,np.diag(G),lambda i:G[:,i],max_cycles=2,max_errors=2)
        vals=[(0.,(),())]
        for ne in (1,2):
            for ix in itertools.combinations(range(7),ne):
                for cyc in itertools.product((-2,-1,1,2),repeat=ne):
                    q=2*np.pi*np.array(cyc); v=B[:,ix]@q
                    vals.append((float(r@r-(r+v)@(r+v)),ix,cyc))
        vals.sort(reverse=True)
        assert got.improvement==pytest.approx(vals[0][0],abs=1e-10)
        assert got.gap==pytest.approx(vals[0][0]-vals[1][0],abs=1e-10)
        assert got.indices==vals[0][1] and got.cycles==vals[0][2]
        assert got.count==len(vals)-1
    assert sparse_integer_search(g,np.diag(G),lambda i:G[:,i],max_hypotheses=1).capped


def test_temporal_double_error_and_scale():
    rng=np.random.default_rng(21); ne=8; e=np.array(list(itertools.combinations(range(ne),2))); t=len(e)
    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T); h=rng.uniform(-.3,.3,t); hr=h+.03*rng.normal(size=t)
    y=D@rng.normal(size=ne)*12+h*3.1+(h-hr)*2; y[[5,18]]+=2*np.pi*np.array([1,-2]);y[0]=np.nan
    test=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2)
    got=test.test(y,h,hr,2.,variance_scale=3.)
    assert got.status==1 and got.candidate_ifgs==(5,18) and got.candidate_cycle_vector==(-1,2)
    assert got.candidate_ifg==-1 and got.candidate_cycles==0 and got.alternative_p>.999
    direct=TemporalHypothesisTest(e,3*Q,n_epochs=ne,max_errors=2).test(y,h,hr,2.)
    assert direct.status==got.status and direct.candidate_ifgs==got.candidate_ifgs
    assert direct.objective==pytest.approx(got.objective)
    assert direct.improvement==pytest.approx(got.improvement)
    assert TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,max_hypotheses=1).test(y,h,hr,2.).status==4


def test_heteroscedastic_joint_gls_matches_full_matrix():
    rng=np.random.default_rng(47); n,t=5,12; R=rng.normal(size=(t,t)); Q=(R@R.T+np.eye(t))*.003
    scale=np.array([2.5,.4,1.5,4.,.7]); H=rng.uniform(-.3,.3,(n,t)); v=rng.uniform(-.1,.1,t)
    y=rng.normal(size=(n,t)); y[0]=0; y[1,2]=np.nan; y[3,1:3]=np.nan; rh=3.1
    f=joint_physical_gls(y,H,v,Q,reference=0,reference_height_m=rh,min_observations=5,point_variance_scale=scale)
    masks=[np.flatnonzero(np.isfinite(y[i])) for i in range(1,n)]
    X=block_diag(*[np.column_stack((H[i,a],v[a])) for i,a in enumerate(masks,1)])
    obs=np.concatenate([y[i,a]-(H[i,a]-H[0,a])*rh for i,a in enumerate(masks,1)])
    C=np.block([[Q[np.ix_(a,b)]*(scale[0]+(scale[i+1] if i==j else 0)) for j,b in enumerate(masks)] for i,a in enumerate(masks)])
    W=np.linalg.inv(C); S=np.linalg.inv(X.T@W@X); beta=S@X.T@W@obs
    np.testing.assert_allclose(f.parameters[1:].ravel(),beta,atol=1e-10)
    for i in range(n-1): np.testing.assert_allclose(f.covariance[i+1],S[i*2:i*2+2,i*2:i*2+2],atol=1e-10)
    r=obs-X@beta; assert f.objective==pytest.approx(r@W@r)
    with pytest.raises(ValueError): joint_physical_gls(y,H,v,Q,reference=0,reference_height_m=rh,point_variance_scale=[1,1,0,1,1])


def test_scaled_arc_and_strict_search():
    from test_v2_geodetic import _problem
    h,v,C,cfg=_problem(); y=np.angle(np.exp(1j*(3.27*h-7.41*v))); base=MaskWhitening(C)
    a=fit_geodetic_arc(y,h,h,v,base,cfg); b=fit_geodetic_arc(y,h,h,v,ScaledWhitening(base,3),cfg)
    assert a.status==b.status==0
    np.testing.assert_allclose(a.parameters,b.parameters,atol=1e-10)
    np.testing.assert_allclose(b.covariance,a.covariance*3,atol=1e-10)
    strict=fit_geodetic_arc(y,h,h,v,base,replace(cfg,max_seeds=2,search_policy='strict'))
    assert strict.status==8 and strict.candidate_peaks>2


def test_network_workflow_bounded_and_variance_scales(tmp_path):
    from test_v2_geodetic_network import test_h5_network_exact_endpoint_recovery
    from pystamps.workflows.geodetic_network import adjust_geodetic_network
    from pystamps.runtime.resources import ResourceBudget
    test_h5_network_exact_endpoint_recovery(tmp_path)
    src=tmp_path/'arcs.h5'; out=tmp_path/'s06.h5'
    with h5py.File(src,'r+') as f:
        f.create_dataset('point_variance_scale',data=[2.,1.,.5,1.5,3.]); y=f['arc_unwrapped_rad'][:,0];y[7]-=2*np.pi;f['arc_unwrapped_rad'][:,0]=y
    adjust_geodetic_network(src,out,reference_height_m=2.1,reference_epoch=0,min_observations=8,budget=ResourceBudget(1,64*1024**2),integer_solver='conflict_branch',spatial_max_errors=2,temporal_max_errors=2)
    with h5py.File(out) as f:
        assert f.attrs['integer_method']=='conflict_branch' and f['ifg_arc_disagreements'][0]==2
        assert f['ifg_integer_status'][0]==0
        np.testing.assert_allclose(f['point_variance_scale'][:],[2.,1.,.5,1.5,3.])
        assert np.isfinite(f['acquisition_phase_variance_rad2'][1:]).all()
        assert f['temporal_qc_candidate_ifgs'].shape==(5,2)


def test_managed_s06_options(tmp_path):
    from pystamps.workflows.application import task_args, NETWORK, _validate_research_argv
    raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'net.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0,'integer_solver':'conflict_branch','spatial_max_errors':2,'temporal_max_errors':2},'adaptive_resources':{'work_mib':128}}
    argv,inputs,out=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path/'gamma')
    assert argv[argv.index('--integer-solver')+1]=='conflict_branch' and argv[argv.index('--temporal-max-errors')+1]=='2'
    _validate_research_argv(argv)
