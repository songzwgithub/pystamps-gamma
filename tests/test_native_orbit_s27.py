import numpy as np
import pytest
from pystamps.io.gamma import native_orbit as ref
from pystamps.io.gamma import native_orbit_fast as fast


def scene():
    rng=np.random.default_rng(27)
    t=np.linspace(-60,60,13)
    p=np.c_[ref.A+700000-3.8*t*t,7500*t,5*t+1e-3*t*t]
    v=np.c_[-7.6*t,np.full(len(t),7500),5+2e-3*t]
    return t,p,v,rng


def test_cached_polynomials():
    t,p,v,rng=scene()
    a=ref.Orbit(t,p,v); b=fast.CachedOrbit(t,p,v)
    tt=np.r_[t,rng.uniform(-60,60,100)]
    for d in range(3):
        np.testing.assert_array_equal(a.eval(tt,'poly8',d),b.eval(tt,'poly8',d))
        np.testing.assert_array_equal(a.eval(tt,'hermite',d),b.eval(tt,'hermite',d))
    with pytest.raises(ValueError):
        b.eval(np.array([61.]),'poly8')


def test_real_geometry_equivalence():
    t,p,v,rng=scene(); n=4096
    a=ref.Orbit(t,p,v); b=fast.CachedOrbit(t,p,v)
    tt=rng.uniform(-15,15,n); r=rng.uniform(800000,1000000,n); h=rng.uniform(-20,3000,n)
    s=ref.xyz(0,5,0); report=[]
    x=ref.rdr2xyz(a,tt,r,h,s,'poly8'); y=fast.rdr2xyz(b,tt,r,h,s,'poly8',diagnostics=report)
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)
    p2=p+np.array([100.,-20.,80.]); a2=ref.Orbit(t,p2,v); b2=fast.CachedOrbit(t,p2,v)
    ra,ta=ref.geo2range(a2,x,tt+1,'poly8'); rb,tb=fast.geo2range(b2,y,tt+1,'poly8',diagnostics=report)
    e=(ra-rb)*4*np.pi/.0554657595
    assert np.sqrt(np.mean(e**2))<=2e-6 and np.max(abs(e))<=1e-5
    np.testing.assert_allclose(ta,tb,rtol=0,atol=1e-8)
    assert all(not d['fallback'] and d['iterations']<12 for d in report)


def test_sim_points_api_and_hermite():
    t,p,v,_=scene(); ps=[dict(start_time='-10',azimuth_line_time='0.1',near_range_slc='850000',range_pixel_spacing='2',center_time='0')]*2
    points=np.array([[0,0],[100,100],[500,200]]); h=np.array([0.,100.,2000.]); s=ref.xyz(0,5,0)
    oo=[ref.Orbit(t,p,v),ref.Orbit(t,p+[100,-20,80],v)]
    ff=[fast.CachedOrbit(t,p,v),fast.CachedOrbit(t,p+[100,-20,80],v)]
    for method in ('poly8','hermite'):
        a=ref.sim_points(points,h,ps,oo,0,s,method); b=fast.sim_points(points,h,ps,ff,0,s,method)
        for x,y in zip(a,b): np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)


def test_failed_tight_residual_falls_back(monkeypatch):
    t,p,v,_=scene(); a=fast.CachedOrbit(t,p,v); tt=np.array([0.]); r=np.array([900000.]); h=np.array([10.]); s=ref.xyz(0,5,0)
    original=ref.rdr2xyz; expected=original(a,tt,r,h,s,'poly8'); called=[]
    # Force only the fast final residual check to fail. The reference result
    # is computed beforehand so the mocked check cannot affect it.
    monkeypatch.setattr(ref,'height',lambda x: np.array([10000.]))
    def fallback(*args):
        called.append(True); return expected
    monkeypatch.setattr(ref,'rdr2xyz',fallback)
    report=[]; result=fast.rdr2xyz(a,tt,r,h,s,'poly8',diagnostics=report)
    np.testing.assert_array_equal(result,expected)
    assert called and report[-1]['fallback']
