from __future__ import annotations
import numpy as np

def _ordinary_kriging_operator_1d(
    years: np.ndarray,
    a: float,
    nugget: float,
    sill: float,
    nmax: int,
    exclude_self: bool,
) -> np.ndarray:
    years = np.asarray(years, dtype=np.float64)
    n = years.size
    W = np.zeros((n, n), dtype=np.float64)
    aa = max(float(a), 1.0e-9)
    nugget = max(float(nugget), 0.0)
    sill = max(float(sill), 1.0e-12)
    dx_max = aa * 4.0

    for target in range(n):
        d = np.abs(years - years[target])
        if exclude_self:
            d[target] = np.inf
        order = np.argsort(d)
        order = order[: min(int(nmax), n)]
        order = order[d[order] < dx_max]
        if order.size == 0:
            order = np.asarray([int(np.argmin(d))], dtype=np.int64)

        obs_t = years[order]
        H = np.abs(obs_t[:, None] - obs_t[None, :])
        h0 = np.abs(obs_t - years[target])
        K = sill * np.exp(-H / aa)
        K.flat[:: K.shape[0] + 1] += nugget
        k0 = sill * np.exp(-h0 / aa)  # nugget intentionally excluded: StaMPS ps_kriging
        ones = np.ones(order.size, dtype=np.float64)
        aug = np.empty((order.size + 1, order.size + 1), dtype=np.float64)
        aug[:-1, :-1] = K
        aug[:-1, -1] = ones
        aug[-1, :-1] = ones
        aug[-1, -1] = 0.0
        rhs = np.r_[k0, 1.0]
        try:
            sol = np.linalg.solve(aug, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(aug, rhs, rcond=None)[0]
        W[target, order] = sol[:-1]
    return W


def _ordinary_kriging_batch_full50(
    neigh_xy: np.ndarray,
    neigh_z: np.ndarray,
    target_xy: np.ndarray,
    a: float,
    nugget: float,
    sill: float,
) -> np.ndarray:
    """Vectorized ordinary kriging where every target uses the same k neighbors count."""
    B, k, _ = neigh_xy.shape
    aa = max(float(a), 1.0e-9)
    nugget = max(float(nugget), 0.0)
    sill = max(float(sill), 1.0e-12)
    diff = neigh_xy[:, :, None, :] - neigh_xy[:, None, :, :]
    H = np.sqrt(np.sum(diff * diff, axis=3))
    K = sill * np.exp(-H / aa)
    diag = np.arange(k)
    K[:, diag, diag] += nugget
    h0 = np.sqrt(np.sum((neigh_xy - target_xy[:, None, :]) ** 2, axis=2))
    k0 = sill * np.exp(-h0 / aa)
    ones = np.ones((B, k), dtype=np.float64)
    rhs = np.stack((k0, ones), axis=2)  # B,k,2
    try:
        q = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        q = np.empty_like(rhs)
        for b in range(B):
            q[b] = np.linalg.lstsq(K[b], rhs[b], rcond=None)[0]
    kinv_k = q[:, :, 0]
    kinv_1 = q[:, :, 1]
    num = 1.0 - np.sum(kinv_k, axis=1)
    den = np.sum(kinv_1, axis=1)
    mu = np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > 1.0e-15)
    w = kinv_k + kinv_1 * mu[:, None]
    return np.sum(w * neigh_z, axis=1)


def _ordinary_kriging_one(
    obs_xy: np.ndarray,
    obs_z: np.ndarray,
    target_xy: np.ndarray,
    a: float,
    nugget: float,
    sill: float,
) -> float:
    if len(obs_z) == 0:
        return float("nan")
    z = _ordinary_kriging_batch_full50(
        obs_xy[None, :, :], obs_z[None, :], target_xy[None, :], a, nugget, sill
    )
    return float(z[0])
