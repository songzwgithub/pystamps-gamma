"""S08 exact computational shortcuts and optional native integer scanning."""
from dataclasses import replace
import itertools
import os
import numpy as np
import pytest
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, SpatialAPSProjector, predict_epoch, differential_prediction
from pystamps.estimation.correlated_network import joint_physical_gls
from pystamps.estimation.sparse_integer import sparse_integer_search
from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest
from pystamps.scatterers.emi import link_emi,link_emi_samples
from pystamps.scatterers.homogeneity import sample_covariance


def test_spatial_cache_reuse_and_mask_invalidation():
    rng=np.random.default_rng(42); xy=rng.uniform(0,2000,(64,2)); y=rng.normal(size=len(xy)); eligible=np.ones(len(xy),bool); observed=eligible.copy(); cfg=APSConfig(600.,.8,.05,4000.,neighbors=6,min_neighbors=3)
    for solver in ('joint','separate'):
        c=replace(cfg,kriging_solver=solver)
        project=SpatialAPSProjector(xy,eligible,xy,xy[0],c,reference_index=0,cache_bytes=2**20,block=8)
        for k in range(5):
            yy=y+2*k; oo=observed.copy()
            if k in (2,3): yy[8]=np.nan; oo[7]=False
            if k==4: oo[0]=False
            got=project.predict(yy,oo); direct=predict_epoch(xy,yy,eligible,oo,0,c,block=8)
            for a,b in zip(got,direct): np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True)
        assert project.hits==2 and project.misses==3 and project.bytes<=project.cache_bytes
        tiny=SpatialAPSProjector(xy,eligible,xy,xy[0],c,reference_index=0,cache_bytes=10)
        for a,b in zip(tiny.predict(y,observed),predict_epoch(xy,y,eligible,observed,0,c)):
            np.testing.assert_allclose(a,b,equal_nan=True)
        assert tiny.streamed==1 and not tiny.cache


def test_spatial_external_target_exact_union_and_missing():
    rng=np.random.default_rng(73); xy=rng.uniform(0,2000,(30,2)); targets=rng.uniform(0,2000,(11,2)); y=rng.normal(size=len(xy)); elig=np.ones(len(xy),bool); elig[0]=False; y[4]=np.nan
    cfg=APSConfig(600.,.8,.05,4000.,neighbors=5,min_neighbors=3); observed=np.ones(len(targets),bool); observed[-1]=False
    proj=SpatialAPSProjector(xy,elig,targets,xy[0],cfg,cache_bytes=2**20)
    ids=np.flatnonzero(elig&np.isfinite(y)); ir=ids[np.argsort(np.linalg.norm(xy[ids]-xy[0],axis=1))[:cfg.neighbors]]
    for epoch in range(2):
        vals=y+epoch; got,var,count=proj.predict(vals,observed)
        for j in range(len(targets)-1):
            it=ids[np.argsort(np.linalg.norm(xy[ids]-targets[j],axis=1))[:cfg.neighbors]]
            p,v=differential_prediction(xy,vals,targets[j],xy[0],it,ir,cfg)
            assert got[j]==pytest.approx(p,abs=1e-12) and var[j]==pytest.approx(v,abs=1e-12) and count[j]==5
        assert np.isnan(got[-1]) and count[-1]==0
    assert proj.hits==1


def test_grouped_gls_many_blocks_and_masks():
    # Compare against a separately constructed Schur normal equation with
    # scalar point loops. Includes heterogeneous variances and degenerate points.
    rng=np.random.default_rng(500); n,t=271,18; R=rng.normal(size=(t,t)); Q=(R@R.T+np.eye(t))*.003
    h=rng.uniform(-.2,.2,(n,t)); v=rng.uniform(-.1,.1,t); h[9]=v; h[15]=0
    y=rng.normal(size=(n,t)); ref=7; y[ref]=0; y[::3,2:4]=np.nan; y[::5,5]=np.nan; scales=rng.uniform(.25,4,n); rh=2.1
    S=np.linalg.inv(Q)/scales[ref]; rhs=np.zeros(t); terms={}
    for i in range(n):
        if i==ref or i in (9,15): continue
        ix=np.flatnonzero(np.isfinite(y[i])); A=np.column_stack((h[i,ix],v[ix])); z=y[i,ix]-(h[i,ix]-h[ref,ix])*rh
        W=np.linalg.inv(Q[np.ix_(ix,ix)])/scales[i]; C=np.linalg.inv(A.T@W@A); G=C@A.T@W; P=W-W@A@G
        S[np.ix_(ix,ix)]+=P; rhs[ix]-=P@z; terms[i]=(ix,A,z,W,C,G)
    common=np.linalg.solve(S,rhs); Sinv=np.linalg.inv(S)
    got=joint_physical_gls(y,h,v,Q,reference=ref,reference_height_m=rh,min_observations=5,point_variance_scale=scales,cache_masks=2)
    np.testing.assert_allclose(got.reference_noise,common,rtol=1e-10,atol=1e-10)
    obj=common@np.linalg.solve(Q,common)/scales[ref]
    for i,(ix,A,z,W,C,G) in terms.items():
        beta=G@(z+common[ix]); cov=C+G@Sinv[np.ix_(ix,ix)]@G.T
        np.testing.assert_allclose(got.parameters[i],beta,atol=1e-10); np.testing.assert_allclose(got.covariance[i],cov,atol=1e-10)
        r=z+common[ix]-A@beta; obj+=r@W@r
    assert np.isnan(got.parameters[[9,15]]).all() and got.objective==pytest.approx(obj,rel=1e-11)


def test_sample_gram_emi_matches_dense():
    rng=np.random.default_rng(22)
    for n,t in ((9,48),(20,245),(18,9)):
        z=rng.normal(size=(n,t))+1j*rng.normal(size=(n,t)); phase=np.exp(1j*rng.normal(size=t)); z+=3*phase[None,:]
        for reg in (.1,.8):
            a=link_emi(sample_covariance(z),reference=3,regularization=reg); b=link_emi_samples(z,reference=3,regularization=reg)
            assert a.status==b.status
            np.testing.assert_allclose(a.phasor,b.phasor,atol=1e-7,equal_nan=True)
            np.testing.assert_allclose([a.dominant_fraction,a.eigen_gap,a.model_score],[b.dominant_fraction,b.eigen_gap,b.model_score],atol=1e-12,equal_nan=True)
    z=np.ones((4,12),complex); assert link_emi_samples(z,regularization=0.).status==link_emi(sample_covariance(z),regularization=0.).status


def test_lazy_gram_matches_streamed_and_budget():
    rng=np.random.default_rng(91); ne=9; e=np.array(list(itertools.combinations(range(ne),2))); t=len(e); D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T)
    h=rng.uniform(-.3,.3,t); y=D@rng.normal(size=ne)+h*2; y[[5,18]]+=2*np.pi*np.array([1,-2]); a=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,cache_bytes=2**20,integer_kernel='python'); b=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,cache_bytes=0,integer_kernel='python')
    for i in range(4):
        yy=y.copy(); yy[0 if i%2 else 1]=np.nan
        aa=a.test(yy,h,h,0.); bb=b.test(yy,h,h,0.)
        assert aa.status==bb.status and aa.candidate_ifgs==bb.candidate_ifgs and aa.candidate_cycle_vector==bb.candidate_cycle_vector
        np.testing.assert_allclose([aa.objective,aa.improvement,aa.gap],[bb.objective,bb.improvement,bb.gap],atol=1e-8,rtol=1e-12,equal_nan=True)
    assert len(a.cache)==2 and all(v[-1] is not None for v in a.cache.values()) and a.bytes<=a.cache_bytes
    assert b.bytes==0


def test_native_pair_scan_matches_numpy_and_ties():
    try:
        from pystamps.kernels import _stage2_native as native
        kernel=native.sparse_integer_top2_pairs
    except (ImportError,AttributeError):
        if os.environ.get('PYSTAMPS_REQUIRE_NATIVE_GEODETIC')=='1': pytest.fail('S08 native kernel required')
        pytest.skip('native extension unavailable in isolated harness')
    rng=np.random.default_rng(14)
    for i in range(12):
        B=rng.normal(size=(12,15)); G=np.ascontiguousarray(B.T@B); cross=np.ascontiguousarray(B.T@rng.normal(size=len(B))*.05); scale=1.7
        grad=rng.normal(size=15)*40; gram=(G-np.outer(cross,cross))/scale
        if i==0: G=np.eye(15); cross[:]=0; gram=G/scale; grad[:]=10
        def scan(ix,single,d): return kernel(G,cross,np.ascontiguousarray(ix,dtype=np.int64),np.ascontiguousarray(single),np.ascontiguousarray(d),scale)
        a=sparse_integer_search(grad,np.diag(gram),lambda j:gram[:,j],max_cycles=3,max_errors=2)
        b=sparse_integer_search(grad,np.diag(gram),lambda j:gram[:,j],max_cycles=3,max_errors=2,pair_scan=scan)
        assert a.indices==b.indices and a.cycles==b.cycles and a.count==b.count
        assert a.improvement==pytest.approx(b.improvement,abs=1e-10) and a.gap==pytest.approx(b.gap,abs=1e-10)


def test_native_closure_dispatch_and_explicit_budget():
    try:
        from pystamps.kernels import _stage2_native
        _stage2_native.sparse_integer_top2_pairs
    except (ImportError,AttributeError):
        if os.environ.get('PYSTAMPS_REQUIRE_NATIVE_GEODETIC')=='1': pytest.fail('S08 native kernel required')
        pytest.skip('native extension unavailable in isolated harness')
    rng=np.random.default_rng(42); ne=8; e=np.array(list(itertools.combinations(range(ne),2))); t=len(e); D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T); h=rng.uniform(-.3,.3,t); y=D@rng.normal(size=ne)+2*h; y[[5,18]]+=2*np.pi*np.array([1,-2]); y[0]=np.nan
    py=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,integer_kernel='python'); native=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,integer_kernel='native')
    a=py.test(y,h,h,0.); b=native.test(y,h,h,0.)
    assert a.status==b.status==1 and a.candidate_ifgs==b.candidate_ifgs==(5,18) and a.candidate_cycle_vector==b.candidate_cycle_vector==(-1,2)
    np.testing.assert_allclose([a.objective,a.improvement,a.gap],[b.objective,b.improvement,b.gap],atol=1e-8,rtol=1e-12)
    with pytest.raises(MemoryError): TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,integer_kernel='native',cache_bytes=0).test(y,h,h,0.)


def test_s08_cli_kernel_option(tmp_path):
    import argparse
    from pystamps.workflows.geodetic_network_cli import register_network_commands
    from pystamps.workflows.geodetic_densify_cli import register_densify_commands
    p=argparse.ArgumentParser(); subs=p.add_subparsers(dest='command',required=True); register_network_commands(subs); register_densify_commands(subs)
    a=p.parse_args(['geodetic-network','--arcs','a.h5','--output','b.h5','--reference-height-m','0','--reference-epoch','0','--temporal-integer-kernel','native']); assert a.temporal_integer_kernel=='native'
    from pystamps.workflows.application import task_args,NETWORK,_validate_research_argv
    raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'net.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0,'temporal_integer_kernel':'native'},'adaptive_resources':{'work_mib':128}}
    argv,_,_=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path); _validate_research_argv(argv); assert argv[argv.index('--temporal-integer-kernel')+1]=='native'
