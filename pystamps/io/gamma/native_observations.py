"""Native coherent differential observations (S22C/D kernels).
Unwrapped phase in radians; zero-based (range, azimuth) pixel coordinates.
The 27x3 footprint and 9x1 DEM are the validated Aletsch configurations.
"""
import numpy as np


def reduce_dem_3x3(dem):
    d = np.asarray(dem, dtype='f8')
    if d.ndim != 2 or d.shape[0] % 3 or d.shape[1] % 3:
        raise ValueError('DEM shape not divisible by 3')
    return d.reshape(d.shape[0]//3, 3, d.shape[1]//3, 3).mean(axis=(1, 3))


def quadratic_weights(x, n):
    x = np.asarray(x, float)
    if n < 4 or not np.isfinite(x).all():
        raise ValueError('invalid phase grid or sample coordinates')
    i = np.clip(np.floor(x + .5).astype(int), 1, n - 2)
    q = x - i
    return np.stack((i-1, i, i+1), -1), np.stack((q*(q-1)/2, 1-q*q, q*(q+1)/2), -1)


def quadratic_phase(ph, yy, xx):
    """Tensor Lagrange interpolation, including one-sided edge stencils."""
    ph = np.asarray(ph, dtype='f8')
    yy, xx = np.broadcast_arrays(yy, xx)
    if ph.ndim != 2 or min(ph.shape) < 4 or not np.isfinite(ph).all():
        raise ValueError('invalid unwrapped phase grid')
    iy, wy = quadratic_weights(yy, ph.shape[0])
    ix, wx = quadratic_weights(xx, ph.shape[1])
    z = np.zeros(xx.shape, dtype='f8')
    for i in range(3):
        for j in range(3):
            z += wy[..., i] * wx[..., j] * ph[iy[..., i], ix[..., j]]
    return z


def footprint27(pt):
    pt = np.asarray(pt)
    if pt.ndim != 2 or pt.shape[1] != 2 or pt.dtype.kind not in 'iu':
        raise ValueError('integer radar coordinates required')
    if np.any(pt < 0) or np.any(pt[:, 0] % 27 != 13) or np.any(pt[:, 1] % 3 != 1):
        raise ValueError('27x3 centers required')
    x = pt[:, 0, None] + np.tile(np.arange(-13, 14), 3)
    y = pt[:, 1, None] + np.repeat(np.arange(-1, 2), 27)
    return y, x


def phase_footprint27(ph, pt):
    y, x = footprint27(pt)
    ph = np.asarray(ph)
    if ph.ndim != 2 or np.any(y >= ph.shape[0]*3) or np.any(x >= ph.shape[1]*27):
        raise ValueError('footprint outside phase grid')
    return quadratic_phase(ph, (y-1)/3, (x-13)/27)


def coherent_look(s, t, phase):
    """Subtract phase before normalized coherent averaging; strict validity."""
    s = np.asarray(s, 'c16'); t = np.asarray(t, 'c16'); phase = np.asarray(phase, 'f8')
    if s.ndim != 2 or s.shape != t.shape or s.shape != phase.shape:
        raise ValueError('aligned point-by-look arrays required')
    good = np.isfinite(s) & np.isfinite(t) & np.isfinite(phase) & (abs(s)>0) & (abs(t)>0)
    valid = good.all(axis=1)
    s = np.where(good, s, 0); t = np.where(good, t, 0); phase = np.where(good, phase, 0)
    den = np.sqrt(np.sum(abs(s)**2, axis=1)*np.sum(abs(t)**2, axis=1))
    out = np.full(len(s), np.nan+1j*np.nan)
    valid &= den > 0
    out[valid] = np.sum(s[valid]*t[valid].conj()*np.exp(-1j*phase[valid]), axis=1)/den[valid]
    return out


def single_observations(s, star, pairs, hc, dh):
    """Unit phasors in master*conj(slave) orientation, with height correction."""
    s = np.asarray(s, 'c16'); star = np.asarray(star, 'f8')
    pairs = np.asarray(pairs); hc = np.asarray(hc, 'f8'); dh = np.asarray(dh, 'f8')
    if (s.ndim != 2 or s.shape != star.shape or pairs.ndim != 2 or pairs.shape[1] != 2
            or pairs.dtype.kind not in 'iu' or np.any(pairs < 0) or np.any(pairs >= len(s))
            or np.any(pairs[:, 0] >= pairs[:, 1]) or hc.shape != (len(pairs), s.shape[1])
            or dh.shape != (s.shape[1],)):
        raise ValueError('invalid single observation axes')
    ok = np.isfinite(s).all(0) & (abs(s)>0).all(0) & np.isfinite(star).all(0) & np.isfinite(hc).all(0) & np.isfinite(dh)
    u, v = pairs.T
    zz = np.divide(s, abs(s), out=np.zeros_like(s), where=abs(s)>0)*np.exp(1j*star)
    z = zz[u]*zz[v].conj()*np.exp(-1j*hc*dh[None, :])
    z[:, ~ok] = np.nan+1j*np.nan
    return z.astype('c8')
