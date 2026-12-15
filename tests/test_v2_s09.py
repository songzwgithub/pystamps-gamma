"""S09 parallel task planning, cache concurrency and numerical equivalence."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_ident
from importlib.util import find_spec
import numpy as np
import pytest
from pystamps.runtime.resources import ResourceBudget
from pystamps.runtime.parallel import ParallelTasks, plan_parallel
from pystamps.estimation.stochastic import MaskWhitening, ScaledWhitening
from pystamps.phase.geodetic_arc import ArcFitConfig, fit_geodetic_arc
from pystamps.scatterers.multilook_support import link_footprint


def test_memory_and_cpu_cap():
    p=plan_parallel(ResourceBudget(32,1000),fixed_bytes=100,per_worker_bytes=200,min_shared_bytes=350,max_tasks=100)
    assert 1<=p.workers<=2 and p.remaining_bytes>=350
    p=plan_parallel(ResourceBudget(32,1000),fixed_bytes=100,per_worker_bytes=200,min_shared_bytes=350,max_tasks=100,backend='serial')
    assert p.workers==1 and p.remaining_bytes==700
    with pytest.raises(MemoryError): plan_parallel(ResourceBudget(1,100),fixed_bytes=10,per_worker_bytes=100,min_shared_bytes=1,max_tasks=1)
    with pytest.raises(ValueError): plan_parallel(ResourceBudget(1,100),fixed_bytes=1,per_worker_bytes=10,min_shared_bytes=1,max_tasks=1,backend='invalid')


def test_ordered_threads_and_exception_cleanup():
    pytest.importorskip('threadpoolctl')
    p=plan_parallel(ResourceBudget(2,1000),fixed_bytes=100,per_worker_bytes=200,min_shared_bytes=100,max_tasks=2,backend='threads')
    if p.workers<2: pytest.skip('two CPUs not available')
    gate=Barrier(2,timeout=10)
    def run(i):
        gate.wait(); return i,get_ident()
    with ParallelTasks(p) as q:
        result=list(q.map(run,[3,1])); assert [x[0] for x in result]==[3,1] and result[0][1]!=result[1][1]
        assert q.metadata()['parallel_blas_threads']==1
    with pytest.raises(RuntimeError,match='not active'): q.map(run,[])
    def fail(i): raise ValueError('worker failure')
    with pytest.raises(ValueError,match='worker failure'):
        with ParallelTasks(p) as q: list(q.map(fail,[0,1]))
    with ParallelTasks(p) as q: assert list(q.map(abs,[-2,-3]))==[2,3]


def test_whitening_concurrent_eviction():
    rng=np.random.default_rng(42); t=48; A=rng.normal(size=(t,6)); Q=A@A.T+np.eye(t)*.5
    masks=[rng.random(t)>.2 for _ in range(24)]; masks+=masks[::-1]
    cache=MaskWhitening(Q,max_bytes=8*t*t+1024)
    def factor(mask):
        L,w=cache.factor(mask); np.testing.assert_allclose(L@L.T,Q[np.ix_(mask,mask)],rtol=1e-12,atol=1e-12); assert np.isclose(w.sum(),1.)
    with ThreadPoolExecutor(max_workers=4) as e: list(e.map(factor,masks))
    assert 0<cache.bytes<=cache.max_bytes
    assert cache.bytes==sum(L.nbytes+w.nbytes+len(k)+128 for k,(L,w) in cache.cache.items())


def test_parallel_arc_and_emi_numeric_equivalence():
    pytest.importorskip('threadpoolctl')
    rng=np.random.default_rng(12); t=36; n=16; h=rng.uniform(-.45,.45,(n,t)); v=rng.uniform(-.7,.7,t)
    params=rng.uniform([-4,-10],[4,10],(n,2)); y=np.angle(np.exp(1j*(h*params[:,0,None]+v*params[:,1,None])))
    y[::3,3]=np.nan; Q=.02*np.eye(t)+.003*np.ones((t,t)); cfg=ArcFitConfig(8,.5,20,1,6,min_coherence=.8,min_objective_gap=.01,max_seeds=12)
    z=rng.normal(size=(n,2,10,1))+1j*rng.normal(size=(n,2,10,1)); z=z*np.exp(1j*rng.uniform(-np.pi,np.pi,(n,1,1,t)))
    def run(backend):
        cache=MaskWhitening(Q,max_bytes=8*t*t+1024)
        plan=plan_parallel(ResourceBudget(2,128*1024**2),fixed_bytes=1024**2,per_worker_bytes=8*1024**2,min_shared_bytes=1024**2,max_tasks=n,backend=backend)
        def arc(i): return fit_geodetic_arc(y[i],h[i],h[i],v,ScaledWhitening(cache,1+i/10),cfg)
        def ds(i): return link_footprint(z[i],reference=0,max_ks=1.,min_samples=8,min_support_fraction=.4,backend='python')
        with ParallelTasks(plan) as tasks: return list(tasks.map(arc,range(n))),list(tasks.map(ds,range(n)))
    a,b=run('serial'),run('threads')
    for x,y0 in zip(a[0],b[0]):
        assert x.status==y0.status; np.testing.assert_array_equal(x.integers,y0.integers)
        np.testing.assert_allclose(x.parameters,y0.parameters,atol=1e-10,equal_nan=True)
        np.testing.assert_allclose(x.covariance,y0.covariance,atol=1e-10,equal_nan=True)
    for x,y0 in zip(a[1],b[1]):
        assert x.status==y0.status and x.shp_count==y0.shp_count
        np.testing.assert_allclose(x.phasor,y0.phasor,atol=1e-6,equal_nan=True)
        np.testing.assert_allclose([x.model_score,x.dominant_fraction],[y0.model_score,y0.dominant_fraction],atol=1e-10,equal_nan=True)


def test_shared_velocity_grid_preserves_every_arc_output():
    from dataclasses import fields,replace
    from pystamps.phase.geodetic_arc import ArcVelocityGrid
    rng=np.random.default_rng(42); t=29; h=rng.uniform(-.45,.45,t); v=rng.uniform(-.7,.7,t)
    cfg=ArcFitConfig(10,.5,20,1,6,min_objective_gap=.01,max_seeds=16)
    need=ArcVelocityGrid.estimate_bytes(t,cfg)
    with pytest.raises(MemoryError): ArcVelocityGrid(v,cfg,work_bytes=need-1)
    grid=ArcVelocityGrid(v,cfg,work_bytes=need)
    assert not grid.rhs.flags.writeable
    white=MaskWhitening(.02*np.eye(t)+.003*np.ones((t,t)))
    for mask in (np.ones(t,bool),rng.random(t)>.2):
        y=np.angle(np.exp(1j*(3.25*h-8.3*v))); y[~mask]=np.nan
        a=fit_geodetic_arc(y,h,h,v,white,cfg); b=fit_geodetic_arc(y,h,h,v,white,cfg,velocity_grid=grid)
        for f in fields(a):
            x,z=np.asarray(getattr(a,f.name)),np.asarray(getattr(b,f.name))
            if x.dtype.kind in 'fc': np.testing.assert_allclose(x,z,rtol=1e-12,atol=1e-12,equal_nan=True)
            else: np.testing.assert_array_equal(x,z)
        with pytest.raises(ValueError,match='does not match'): fit_geodetic_arc(y,h,h,v+.01,white,cfg,velocity_grid=grid)
        with pytest.raises(ValueError,match='does not match'): fit_geodetic_arc(y,h,h,v,white,replace(cfg,velocity_step_mm_yr=.5),velocity_grid=grid)


def test_optional_limiter_fallback(monkeypatch):
    import pystamps.runtime.parallel as mod
    monkeypatch.setattr(mod,'find_spec',lambda name: None)
    opts=dict(fixed_bytes=100,per_worker_bytes=100,min_shared_bytes=100,max_tasks=4)
    plan=plan_parallel(ResourceBudget(4,1000),**opts)
    assert plan.workers==1 and plan.blas_threads==0 and plan.reason=='threadpoolctl_unavailable'
    with ParallelTasks(plan) as tasks: assert list(tasks.map(abs,[-1,-2]))==[1,2]
    with pytest.raises(RuntimeError,match='threadpoolctl'): plan_parallel(ResourceBudget(4,1000),**opts,backend='threads')
