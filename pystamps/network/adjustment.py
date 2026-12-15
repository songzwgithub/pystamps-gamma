"""Grounded weighted least squares on independent directed arc observations.

Not an integer ambiguity solver. Residuals from edges constructed from an
already integrated node field are tautological and cannot detect unwrap errors.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

@dataclass(frozen=True, slots=True)
class NetworkSolution:
    nodes: np.ndarray
    residuals: np.ndarray
    weighted_rss: np.ndarray
    redundancy: int

def incidence_matrix(n_nodes, edges):
    raw = np.asarray(edges)
    if n_nodes < 2 or raw.ndim != 2 or raw.shape[1] != 2 or raw.dtype.kind not in "iu":
        raise ValueError("invalid node count or edge table")
    if not raw.size or raw.min() < 0 or raw.max() >= n_nodes:
        raise ValueError("edge endpoint out of bounds or empty graph")
    e = raw.astype(np.int64,copy=False)
    if np.any(e[:,0] == e[:,1]):
        raise ValueError("self edge")
    m = len(e); rows = np.arange(m)
    return sparse.coo_matrix((np.r_[-np.ones(m),np.ones(m)],
        (np.r_[rows,rows],np.r_[e[:,0],e[:,1]])),shape=(m,n_nodes)).tocsr()

def adjust_network(n_nodes, edges, observations, *, weights=None, reference=0, chunk_epochs=32):
    A = incidence_matrix(n_nodes,edges)
    y = np.asarray(observations,dtype=np.float64)
    if y.ndim == 1:
        y = y[:,None]
    if y.ndim != 2 or y.shape[0] != A.shape[0] or y.shape[1] == 0 or not np.isfinite(y).all():
        raise ValueError("finite independent arc observations (edges, epochs) required")
    if not 0 <= reference < n_nodes or chunk_epochs < 1:
        raise ValueError("invalid reference or chunk size")
    adj = (abs(A).T @ abs(A)).tocsr()
    if connected_components(adj,directed=False,return_labels=False) != 1:
        raise ValueError("disconnected control network; solve each component with an explicit datum")
    w = np.ones(A.shape[0]) if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape != (A.shape[0],) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("positive, finite shared arc weights required")
    keep = np.arange(n_nodes) != reference
    B = A[:,keep].tocsc()
    BT_W = B.T.multiply(w[None,:]).tocsr()
    factor = splu((BT_W @ B).tocsc())
    x = np.zeros((n_nodes,y.shape[1])); v = np.empty_like(y)
    rss = np.empty(y.shape[1])
    for start in range(0,y.shape[1],chunk_epochs):
        end = min(start+chunk_epochs,y.shape[1]); z = y[:,start:end]
        x[keep,start:end] = factor.solve(np.asarray(BT_W @ z))
        v[:,start:end] = z - A @ x[:,start:end]
        rss[start:end] = np.sum(w[:,None]*v[:,start:end]**2,axis=0)
    return NetworkSolution(x,v,rss,A.shape[0]-n_nodes+1)
