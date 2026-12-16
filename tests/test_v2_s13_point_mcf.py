import numpy as np
from pystamps.io.gamma.point_observations import PointObservations
from pystamps.phase.point_mcf import PointMCF,wrap

def test_point_identity():
    x=PointObservations(np.array([9,10]),np.array([[2,3],[2,3]]),np.array([0,1]),np.array([[1+1j,1-1j]]),np.array([[0,1]]),np.array(['20190101','20190107']),np.array([10.,11.]))
    assert len(x.select([0,1]).point_id)==2
    try:x.type_reference_phase(0)
    except ValueError:pass
    else:raise AssertionError('mixed reference accepted')
    np.testing.assert_allclose(x.select([1]).type_reference_phase(0),0)

def test_mcf():
    rng=np.random.default_rng(42); xy=rng.uniform(0,1,(200,2));m=PointMCF(xy); true=3*xy[:,0]+2*xy[:,1]; p=wrap(true);u,d=m.unwrap(p,7)
    np.testing.assert_allclose(u,true-true[7],atol=1e-8)
    model=20*xy[:,0]-11*xy[:,1];u,d=m.unwrap(wrap(model+true),7,model=model);np.testing.assert_allclose(u,model+true-model[7]-true[7],atol=1e-8)
    noisy=rng.uniform(-np.pi,np.pi,len(xy));u,d=m.unwrap(noisy,7);assert d['residue_triangles']>0 and d['flow_edges']>0;np.testing.assert_allclose(wrap(u-(noisy-noisy[7])),0,atol=1e-8)
if __name__=='__main__':test_point_identity();test_mcf();print('[PASS S13 POINT/MCF SELFTEST]')
