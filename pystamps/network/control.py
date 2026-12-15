"""Spatially balanced, sparse control network (projected metric coordinates)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from pystamps.runtime.resources import ResourceBudget

@dataclass(frozen=True, slots=True)
class ControlNetwork:
    point_ids: np.ndarray  # indices into the original scatterer table
    xy_m: np.ndarray
    edges: np.ndarray     # zero-based local node indices, u -> v
    component_labels: np.ndarray
    component_count: int

def balanced_points(xy_m, quality, *, cell_m, per_cell=4, min_quality=0.0):
    xy = np.asarray(xy_m, dtype=np.float64)
    q = np.asarray(quality, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or q.shape != (len(xy),):
        raise ValueError("expected (n,2) coordinates and (n,) quality")
    if not np.isfinite(cell_m) or cell_m <= 0 or per_cell < 1 or not np.isfinite(min_quality):
        raise ValueError("invalid selection settings")
    ids = np.flatnonzero(np.isfinite(xy).all(axis=1) & np.isfinite(q) & (q >= min_quality))
    if not ids.size:
        return ids
    coords = xy[ids]
    cells = np.floor((coords-coords.min(axis=0))/cell_m)
    if not np.isfinite(cells).all() or np.max(cells) >= 2**63:
        raise ValueError("invalid cell coordinates")
    cells = cells.astype(np.int64)
    order = np.lexsort((ids, -q[ids], cells[:,1], cells[:,0]))
    sorted_cells = cells[order]
    starts = np.r_[True, np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)]
    position = np.arange(len(order))
    ranks = position - np.maximum.accumulate(np.where(starts,position,0))
    return np.sort(ids[order[ranks < per_cell]])

def build_control_network(xy_m, quality, *, cell_m, per_cell=4,
                          min_quality=0.0, neighbors=6, max_arc_m=np.inf,
                          budget=None):
    if neighbors < 1 or np.isnan(max_arc_m) or max_arc_m <= 0:
        raise ValueError("invalid neighborhood")
    ids = balanced_points(xy_m, quality, cell_m=cell_m, per_cell=per_cell,
                          min_quality=min_quality)
    xy = np.asarray(xy_m, dtype=np.float64)[ids]
    n = len(ids)
    if n < 2:
        raise ValueError("at least two selected points required")
    if np.unique(xy, axis=0).shape[0] != n:
        raise ValueError("duplicate selected point coordinates")
    budget = budget or ResourceBudget.detect()
    k = min(n, neighbors+1)
    block = budget.block_rows(total_rows=n, bytes_per_row=64*k)
    tree = cKDTree(xy)
    chunks = []
    for a in range(0,n,block):
        b = min(a+block,n)
        dist, j = tree.query(xy[a:b], k=k, distance_upper_bound=max_arc_m,
                             workers=budget.cpu_threads)
        i = np.broadcast_to(np.arange(a,b)[:,None], j.shape)
        keep = (j < n) & (j != i) & np.isfinite(dist) & (dist > 0)
        u,v = i[keep],j[keep]
        chunks.append(np.column_stack((np.minimum(u,v),np.maximum(u,v))))
    edges = np.unique(np.concatenate(chunks,axis=0),axis=0)
    u,v = edges.T
    adj = sparse.coo_matrix((np.ones(2*len(edges)),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
    count, labels = connected_components(adj,directed=False)
    return ControlNetwork(ids,xy,edges,labels,int(count))
