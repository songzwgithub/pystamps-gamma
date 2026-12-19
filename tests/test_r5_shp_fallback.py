import numpy as np
from scipy.stats import chi2
from pystamps.measurement.stochastic_r5 import adaptive_shp_support


def test_shp_fallback_increases_support():
    # Constant intensity ratios chosen to lie between the two GLRT thresholds.
    T = 40
    target = (chi2.ppf(.98, 1) + chi2.ppf(.999, 1)) / 2
    from scipy.optimize import brentq
    ratio = brentq(lambda r: 2*T*(2*np.log((1+r)/2)-np.log(r))-target, 1.00001, 10)
    z = np.full((T, 3, 3), np.sqrt(ratio), dtype=np.complex128)
    z[:, 1, 1] = 1
    out = adaptive_shp_support(z, np.array([[1,1]]), half=(1,1), min_looks=4, seasonal_aware=False)
    assert out['tier'][0] == 2
    assert out['looks'][0] == 8
    assert out['threshold_relaxed'][0] > out['threshold_strict'][0]
