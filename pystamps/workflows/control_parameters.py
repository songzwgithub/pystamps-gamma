"""Experimental DePSI-inspired control-parameter estimation on GAMMA DIFF.

This is not a displacement time-series or integer ambiguity solution. The
caller supplies projected coordinates, quality, physical phase design,
candidate grid and a reference. Raw source phase sign is preserved.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
import numpy as np
from pystamps.network.control import ControlNetwork, build_control_network
from pystamps.network.adjustment import NetworkSolution, adjust_network
from pystamps.phase.arc_estimation import ArcSearchResult, search_arc_parameters
from pystamps.runtime.resources import ResourceBudget

@dataclass(frozen=True, slots=True)
class ControlParameterResult:
    network: ControlNetwork
    arc_estimates: ArcSearchResult
    accepted_arcs: np.ndarray
    adjustment: NetworkSolution
    reference_point_id: int

def estimate_gamma_control_parameters(project, radar_rows, radar_cols, xy_m, quality,
                                      design, candidates, *, cell_m,
                                      reference_point_id, min_coherence,
                                      per_cell=4, min_quality=0.0, neighbors=6,
                                      max_arc_m=np.inf, budget=None, scratch_dir=None):
    """Sample only control points; keep arc phase observations on scratch disk.

    Design rows must align exactly to project.network.pairs. Parameters
    correspond to signed source-phase differences; explicit conversion to
    LOS/vertical displacement belongs to the caller's design. All selected
    points must have finite nonzero complex samples; missing patterns are
    not yet supported. Adjusted node parameters are relative to the datum,
    using equal weights because coherence is not an absolute variance.
    """
    budget=budget or ResourceBudget.detect()
    rows=np.asarray(radar_rows); cols=np.asarray(radar_cols)
    n=len(xy_m)
    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu':
        raise ValueError('zero-based integer radar coordinates must align with scatterers')
    if not 0<=min_coherence<=1: raise ValueError('min_coherence outside [0,1]')
    A=np.asarray(design,dtype=np.float64)
    t=len(project.network.pairs)
    if A.ndim!=2 or len(A)!=t or t<2: raise ValueError('design must align to GAMMA interferogram order')
    net=build_control_network(xy_m,quality,cell_m=cell_m,per_cell=per_cell,
         min_quality=min_quality,neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)
    if net.component_count!=1: raise ValueError('initial control network is disconnected')
    ids=net.point_ids; refs=np.flatnonzero(ids==reference_point_id)
    if len(refs)!=1: raise ValueError('reference point not in selected control network')
    m=len(net.edges); scratch=Path(scratch_dir) if scratch_dir is not None else None
    if scratch is not None and not scratch.is_dir(): raise ValueError('scratch_dir must exist')
    # Sort radar coordinates for locality, then restore network node order.
    order=np.lexsort((cols[ids],rows[ids])); radar_r=rows[ids][order]; radar_c=cols[ids][order]
    if np.unique(np.column_stack((radar_r,radar_c)),axis=0).shape[0]!=len(ids):
        raise ValueError('duplicate control radar coordinates')
    if 64*len(ids)>budget.work_bytes:
        raise MemoryError('control sample buffer exceeds working budget; reduce control density')
    u,v=net.edges.T
    with tempfile.TemporaryDirectory(prefix='pystamps-control-',dir=scratch) as tmp:
        if shutil.disk_usage(tmp).free < 4*m*t+1024**2: raise OSError('insufficient scratch space')
        arcs=np.memmap(Path(tmp)/'arc_phase.f32',mode='w+',dtype=np.float32,shape=(m,t))
        try:
            # Process one interferogram at a time; no full raster or PS history loaded.
            for j in range(t):
                z_sorted=project.interferogram(j).sample(radar_r,radar_c)
                if not np.iscomplexobj(z_sorted) or not np.isfinite(z_sorted).all() or np.any(np.abs(z_sorted)==0):
                    raise ValueError(f'nonfinite, zero or noncomplex control phase in IFG {j}')
                z=np.empty(len(ids),dtype=np.complex64); z[order]=z_sorted
                z/=np.abs(z)
                block=budget.block_rows(total_rows=m,bytes_per_row=64)
                for a in range(0,m,block):
                    b=min(a+block,m)
                    arcs[a:b,j]=np.angle(z[v[a:b]]*z[u[a:b]].conj())
            arcs.flush()
            estimates=search_arc_parameters(arcs,A,candidates,budget=budget)
        finally:
            del arcs
    accepted=estimates.coherence>=min_coherence
    if np.count_nonzero(accepted)<len(ids)-1: raise ValueError('too few accepted control arcs')
    solution=adjust_network(len(ids),net.edges[accepted],estimates.parameters[accepted],reference=int(refs[0]))
    return ControlParameterResult(net,estimates,accepted,solution,int(reference_point_id))
