import numpy as np
import pytest
from pystamps.io.gamma import native_orbit as a
from pystamps.io.gamma import native_observations as n


def test_quadratic_tensor_matches_polynomial_at_edges():
    yy, xx = np.indices((8, 8))
    def poly(x, y): return 2+3*x+y+x*x+.5*y*y+.3*x*y
    pt = np.array([[13,1], [67,7], [202,22]])
    y, x = n.footprint27(pt)
    truth = poly((x-13)/27, (y-1)/3)
    np.testing.assert_allclose(n.phase_footprint27(poly(xx, yy), pt), truth, atol=1e-10)
    np.testing.assert_allclose(n.coherent_look(np.exp(1j*truth), np.ones_like(truth), truth), 1, atol=1e-12)
    with pytest.raises(ValueError): n.phase_footprint27(poly(xx, yy), np.array([[229,1]]))


def test_strict_validity_and_dem():
    s = np.ones((2,81), complex); s[0,0] = 0
    z = n.coherent_look(s, np.ones_like(s), np.zeros_like(s.real))
    assert np.isnan(z[0]) and z[1] == 1
    np.testing.assert_allclose(n.reduce_dem_3x3(np.arange(36).reshape(6,6)), [[7,10],[25,28]])


def test_single_orientation_and_height():
    rng = np.random.default_rng(42)
    ph = rng.normal(size=(4,6)); star = rng.normal(size=(4,6))
    pairs = np.array([[0,1],[0,2],[1,3],[2,3]])
    hc = rng.normal(size=(4,6)); dh = rng.normal(size=6)
    s = np.exp(1j*(ph-star)); u,v = pairs.T
    np.testing.assert_allclose(n.single_observations(s,star,pairs,hc,dh),np.exp(1j*(ph[u]-ph[v]-hc*dh)),atol=1e-7)
    s[:,2] = 0
    assert np.isnan(n.single_observations(s,star,pairs,hc,dh)[:,2]).all()


@pytest.mark.parametrize('method', ['hermite','poly8'])
def test_range_doppler_roundtrip(method):
    t = np.linspace(-30,30,7)
    p = np.c_[np.full(len(t),a.A+700000),7500*t,np.zeros(len(t))]
    o = a.Orbit(t,p,np.tile([0,7500,0],(len(t),1)))
    r = np.full(3,900000.); tt = np.array([-2.,0,2.]); h = np.array([0.,1000.,2000.])
    x = a.rdr2xyz(o,tt,r,h,a.xyz(0,5,0),method)
    np.testing.assert_allclose(a.height(x),h,atol=1e-5)
    rr, at = a.geo2range(o,x,tt+1,method)
    np.testing.assert_allclose(rr,r,atol=1e-6)
    np.testing.assert_allclose(at,tt,atol=1e-8)
