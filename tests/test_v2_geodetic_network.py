import itertools
from pathlib import Path
import h5py
import numpy as np
import pytest
from scipy.linalg import block_diag
from pystamps.network.integer_sync import synchronize_integers, MISSING
from pystamps.estimation.correlated_network import joint_physical_gls, temporal_gls
from pystamps.workflows.geodetic_network import adjust_geodetic_network
from pystamps.runtime.resources import ResourceBudget


def test_integer_consensus_reject_one():
    n=5; e=np.array(list(itertools.combinations(range(n),2))); true=np.array([0,2,-3,1,6]); k=true[e[:,1]]-true[e[:,0]]
    k[0]+=1; quality=np.ones(len(e)); quality[0]=2 # erroneous edge enters first tree
    x=synchronize_integers(n,e,k,quality,reference=0)
    assert x.status==0 and x.disagreements==1 and not x.supported[0]
    np.testing.assert_array_equal(x.integers,true)
    assert x.redundant_nodes.all()


def test_triangle_is_ambiguous_and_cap_rejected():
    e=np.array([[0,1],[0,2],[1,2]]); k=np.array([1,0,0]); q=np.ones(3)
    x=synchronize_integers(3,e,k,q,reference=0)
    assert x.status==2 and (x.integers==MISSING).all()
    x=synchronize_integers(3,e,k,q,reference=0,max_tree_trials=1)
    assert x.status==3


def test_bridge_and_missing_component():
    e=np.array([[0,1],[0,2],[1,2],[2,3],[4,5]]); z=np.array([0,1,-1,3,7,10]); k=z[e[:,1]]-z[e[:,0]]
    x=synchronize_integers(6,e,k,np.ones(len(e)),reference=0)
    assert x.status==0 and x.redundancy==1
    np.testing.assert_array_equal(x.integers[:4],z[:4]); assert np.all(x.integers[4:]==MISSING)
    np.testing.assert_array_equal(x.redundant_nodes,[1,1,1,0,0,0])


def test_joint_gls_matches_full_covariance_missing_nonzero_height():
    rng=np.random.default_rng(42); n,t=5,12; R=rng.normal(size=(t,t)); Q=(R@R.T+np.eye(t))*.003
    h=rng.uniform(-.3,.3,(n,t)); v=rng.uniform(-.1,.1,t)
    p=rng.normal(size=(n,2)); p[0]=0; h0=3.1
    noise=rng.multivariate_normal(np.zeros(t),Q,size=n)
    y=h*(p[:,0,None]+h0)-h[0]*h0+v*p[:,1,None]+noise-noise[0]; y[0]=0
    y[1,1]=np.nan; y[3,3:5]=np.nan
    fit=joint_physical_gls(y,h,v,Q,reference=0,reference_height_m=h0,min_observations=5)
    ix=[np.flatnonzero(np.isfinite(y[i])) for i in range(1,n)]
    design=block_diag(*[np.column_stack((h[i,ix[i-1]],v[ix[i-1]])) for i in range(1,n)])
    obs=np.concatenate([y[i,ix[i-1]]-(h[i,ix[i-1]]-h[0,ix[i-1]])*h0 for i in range(1,n)])
    C=np.block([[Q[np.ix_(a,b)]*(2 if i==j else 1) for j,b in enumerate(ix)] for i,a in enumerate(ix)])
    W=np.linalg.inv(C); covariance=np.linalg.inv(design.T@W@design); beta=covariance@design.T@W@obs; r=obs-design@beta
    np.testing.assert_allclose(fit.parameters[1:].ravel(),beta,atol=1e-10)
    for i in range(n-1): np.testing.assert_allclose(fit.covariance[i+1],covariance[2*i:2*i+2,2*i:2*i+2],atol=1e-10)
    assert fit.objective==pytest.approx(r@W@r,abs=1e-10)
    assert fit.degrees_of_freedom==len(obs)-2*(n-1)


def test_temporal_disconnected():
    pairs=np.array([[0,1],[1,2],[0,2],[3,4]]); x=np.array([0.,2.,3.,5.,8.]); y=x[pairs[:,1]]-x[pairs[:,0]]
    a,r,d=temporal_gls(y,pairs,np.eye(4),n_epochs=5,reference=0)
    np.testing.assert_allclose(a[:3],x[:3]); assert np.isnan(a[3:]).all() and np.isnan(r[-1]) and d==1


def test_h5_network_exact_endpoint_recovery(tmp_path):
    rng=np.random.default_rng(81); n,ne=5,6; e=np.array(list(itertools.combinations(range(n),2))); m=len(e)
    pairs=np.array(list(itertools.combinations(range(ne),2))); t=len(pairs)
    days=np.array([0,17,60,180,330,480]); dates=np.datetime64('2020-01-01')+days.astype('timedelta64[D]')
    height=rng.uniform(-.3,.3,(n,t)); v=(days[pairs[:,1]]-days[pairs[:,0]])*.2
    p=np.array([[0.,0.],[2.5,-.4],[-1.2,.9],[3.3,-.25],[.8,1.2]]); h0=2.1
    unwrapped=height*(p[:,0,None]+h0)+v*p[:,1,None]; wrapped=((unwrapped+np.pi)%(2*np.pi)-np.pi).astype('f4')
    u,w=e.T; a=unwrapped[w]-unwrapped[u]
    # Compute actual integer lifts of float32 samples, as S01 does.
    raw=wrapped[w].astype(float)-wrapped[u].astype(float); a=raw+2*np.pi*np.rint((a-raw)/(2*np.pi)); a[0,0]+=2*np.pi
    quality=np.ones(m); quality[0]=1.01
    path=tmp_path/'arcs.h5'; out=tmp_path/'network.h5'
    with h5py.File(path,'w') as f:
        f.attrs.update(schema='pystamps.geodetic_arcs.v1',phase_orientation='directed GAMMA DIFF; arc=v-u; no free IFG offset',max_abs_node_height_m=10.,reference_point_id=0,
            wavelength_m=.055,los_positive='toward radar',los_phase_sign=1,topo_phase_sign=1,xy_crs='EPSG:32650',geometry_epoch=0,range_looks=10,azimuth_looks=2,rslc_shape=(20,40),ifg_shape=(10,4))
        arrays={'dates':dates.astype('S10'),'ifg_pairs':pairs,'point_ids':np.arange(n),'xy_m':np.column_stack((np.arange(n),np.zeros(n))), 'radar_rows':np.arange(n),'radar_cols':np.zeros(n,int),
            'rslc_center_rows':np.arange(n)*2+.5,'rslc_center_cols':np.full(n,4.5),'slant_range_m':np.full(n,830000.),'incidence_rad':np.full(n,.7),'look_angle_rad':np.full(n,.6),
            'edges':e,'point_ifg_covariance_rad2':np.eye(t)*.04,'velocity_coefficient_rad_per_mm_yr':v,'node_wrapped_phase_rad':wrapped,'height_coefficient_rad_per_m':height,
            'arc_unwrapped_rad':a,'arc_valid':np.ones_like(a,bool),'arc_status':np.zeros(m,np.uint8),'arc_model_score':quality}
        for k,x in arrays.items(): f.create_dataset(k,data=x)
    adjust_geodetic_network(path,out,reference_height_m=h0,reference_epoch=0,min_observations=8,budget=ResourceBudget(1,64*1024**2))
    with h5py.File(out) as f:
        assert f.attrs['schema']=='pystamps.geodetic_network.v1' and f.attrs['accepted_ifg_count']==t
        np.testing.assert_allclose(f['node_parameters'][:],p,atol=1e-6)
        assert f['arc_inconsistent_count'][0]==1
        np.testing.assert_allclose(f['acquisition_phase_rad'][:],p[:,1,None]*(days*.2),atol=1e-6)
        assert 'displacement_mm' not in f


def test_managed_network_args(tmp_path):
    from pystamps.workflows.application import task_args,select_steps,DEPS,NETWORK,GEODETIC,_validate_research_argv
    assert select_steps('geodetic-psi')==(GEODETIC,NETWORK,'corrections.aps')
    assert select_steps('geodetic-psi',dostep=NETWORK)==(NETWORK,) and DEPS[NETWORK]==(GEODETIC,)
    raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'network.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0},'adaptive_resources':{'work_mib':128}}
    argv,inputs,out=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path/'gamma')
    assert inputs==[tmp_path/'arcs.h5'] and out==tmp_path/'network.h5'
    assert argv[0]=='geodetic-network' and '--gamma-root' not in argv and '--arcs' in argv
    _validate_research_argv(argv)
