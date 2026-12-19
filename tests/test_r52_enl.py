import numpy as np
from pystamps.measurement.stochastic_r5 import estimate_enl_from_samples


def test_known_gaussian_spatial_correlation():
    rng = np.random.default_rng(5201)
    m, t = 20, 20000
    def cn(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    for rho in (0., .3, .6, .9, 1.):
        z = np.sqrt(rho)*cn((1,t))+np.sqrt(1-rho)*cn((m,t))
        expected = m/(1+(m-1)*rho**2)
        got = estimate_enl_from_samples(z)['enl_effective']
        assert abs(got/expected-1) < .12, (rho, expected, got)


def test_short_support_is_not_independence():
    z = np.ones((8,3), complex)
    result = estimate_enl_from_samples(z)
    assert result['enl_effective'] == 1
    assert result['enl_status'] == 'insufficient_temporal_information'
