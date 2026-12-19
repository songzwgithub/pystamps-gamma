import numpy as np
from pystamps.scatterers.native_ds import centers,support,amplitude_power,BatchEMI
from pystamps.scatterers.native_sync import plan_edges,edge_coherence,link_sparse,synchronize,score


def test_exact_phase_and_direct_pairs():
    rng=np.random.default_rng(42);n=15;phase=rng.uniform(-np.pi,np.pi,n);s=rng.normal(size=(1,21,31))+1j*rng.normal(size=(1,21,31));z=(s*np.exp(1j*phase[:,None,None])).astype('c8');p=centers(z.shape[1:],(3,4),(2,3));idx,m=support(amplitude_power(z),p,n,(3,4));m[0]=False
    out,e,c,count=link_sparse(z,idx,m,min_looks=10,batch=11);ok=out.valid
    assert np.array_equal(ok,count>=10)
    np.testing.assert_allclose(out.phase[ok],np.broadcast_to(np.exp(1j*(phase-phase[0])),out.phase[ok].shape),atol=2e-6)
    full=BatchEMI(min_looks=10).run(z,idx,m,covariance=True);np.testing.assert_allclose(c[ok],full[-1][ok][:,e[:,0],e[:,1]],atol=1e-6)
    for i in np.flatnonzero(ok)[:3]:
        zz=z.reshape(n,-1)[:,idx[i,m[i]]].astype("c16");g=zz@zz.conj().T;d=np.diag(g).real;g/=np.sqrt(d[:,None]*d[None,:]);np.testing.assert_allclose(c[i],g[e[:,0],e[:,1]],atol=2e-7,rtol=0)
    assert np.all(out.score_final[ok]>=out.score_initial[ok]-1e-10)


def test_long_graph_and_noisy():
    rng=np.random.default_rng(423);n=280;e=plan_edges(n);p=np.exp(1j*rng.uniform(-np.pi,np.pi,(3,n)));p*=p[:,:1].conj();a,b=e.T;c=p[:,a]*p[:,b].conj()*.7;c[1]*=np.exp(1j*rng.normal(0,.15,len(e)));c[2,0]=0
    r=synchronize(c,e,n,max_iter=80);assert r.valid.tolist()==[True,True,False];np.testing.assert_allclose(r.phase[0],p[0],atol=2e-6);assert np.all(r.score_final[:2]>=r.score_initial[:2]-1e-10);assert np.all(r.min_cut_weight[:2]>0);assert np.isfinite(r.stationarity_rad[:2]).all();assert len(e)<6*n


def test_objective_and_sign():
    e=plan_edges(15);a,b=e.T;p=np.exp(1j*np.arange(15)*.71)[None,:];c=p[:,a]*p[:,b].conj();r=synchronize(c,e,15);np.testing.assert_allclose(score(r.phase,c,e),1,atol=1e-7);np.testing.assert_allclose(r.phase,p,atol=1e-7)
