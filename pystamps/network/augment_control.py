"""Conservative, bounded control-arc augmentation for small control networks.

The original selected points, datum, phase histories and locally accepted arcs
are unchanged. New arcs must pass the same estimator and agree with every
already connected integer path for every IFG. Inconsistent components are
not repaired here; the downstream integer solver still owns acceptance.
"""
from collections import Counter
from dataclasses import fields
from pathlib import Path
import json
import os
import shutil
import tempfile
import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pystamps.phase.geodetic_arc import ArcFitConfig, ArcVelocityGrid, fit_geodetic_arc
from pystamps.estimation.stochastic import MaskWhitening, ScaledWhitening, point_variance_scales
from pystamps.runtime.resources import ResourceBudget
from pystamps.runtime.parallel import ParallelTasks, plan_parallel

CYCLE=2*np.pi

def graph(n, edges):
    """Connected and 2-edge-connected component labels, plus bridge indices.
    Small validation network only; recursive DFS bounded by n<=500.
    """
    e=np.asarray(edges,dtype=int).reshape(-1,2)
    adj=[[] for _ in range(n)]
    for i,(u,v) in enumerate(e):
        adj[u].append((v,i)); adj[v].append((u,i))
    entry=np.full(n,-1,int); low=entry.copy(); labels=entry.copy(); bridges=[]; clock=0
    def visit(u,parent,component):
        nonlocal clock
        entry[u]=low[u]=clock; clock+=1; labels[u]=component
        for v,i in adj[u]:
            if i==parent: continue
            if entry[v]<0:
                visit(v,i,component); low[u]=min(low[u],low[v])
                if low[v]>entry[u]: bridges.append(i)
            else: low[u]=min(low[u],entry[v])
    for u in range(n):
        if entry[u]<0: visit(u,-1,u)
    keep=np.ones(len(e),bool); keep[bridges]=False; u,v=e[keep].T
    A=coo_matrix((np.ones(2*len(u)),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
    _,blocks=connected_components(A,directed=False)
    return labels,blocks,np.asarray(bridges,int)

def graph_report(n,edges,ref):
    comp,block,br=graph(n,edges)
    size=np.bincount(block)
    return dict(components=sorted(np.unique(comp,return_counts=True)[1].tolist(),reverse=True),
        bridge_free_blocks=sorted(size.tolist(),reverse=True),bridges=int(len(br)),
        reference_component=int((comp==comp[ref]).sum()),reference_block=int(size[block[ref]]),largest_block=int(size.max()))

def integer_state(n,edges,lifts,valid):
    """All-component integer potentials per IFG, and inconsistent component flags."""
    t=lifts.shape[1]; labels=np.empty((n,t),int); z=np.zeros((n,t),np.int64); bad=np.zeros((n,t),bool)
    for j in range(t):
        adj=[[] for _ in range(n)]
        for (u,v),k in zip(edges[valid[:,j]],lifts[valid[:,j],j]):
            adj[u].append((v,int(k))); adj[v].append((u,-int(k)))
        labels[:,j]=-1
        for u in range(n):
            if labels[u,j]>=0: continue
            labels[u,j]=u; stack=[u]; conflict=False
            for a in stack:
                for b,k in adj[a]:
                    q=z[a,j]+k
                    if labels[b,j]<0:
                        labels[b,j]=u; z[b,j]=q; stack.append(b)
                    elif z[b,j]!=q: conflict=True
            if conflict: bad[stack,j]=True
    return labels,z,bad

def candidate_consistent(state,u,v,k):
    labels,z,bad=state
    same=labels[u]==labels[v]
    return not (bad[u]|bad[v]).any() and np.all((z[v]-z[u])[same]==k[same])

FIT_FIELDS={'arc_parameters':'parameters','arc_parameter_covariance':'covariance','arc_integers':'integers','arc_valid':'valid',
 'arc_unwrapped_rad':'unwrapped','arc_model_residual_rad':'residual','arc_status':'status','arc_coherence':'coherence',
 'arc_model_score':'model_score','arc_objective':'objective','arc_objective_gap':'objective_gap','arc_condition':'condition',
 'arc_geometry_error_bound_rad':'geometry_error_bound_rad','arc_tested_hypotheses':'tested_hypotheses','arc_candidate_peaks':'candidate_peaks','arc_dof':'dof'}


def validate_augmentation(method, max_points, max_attempts):
    if method not in ('off','bridge_repair') or type(max_points) is not int or not 2<=max_points<=500 or type(max_attempts) is not int or max_attempts<1:
        raise ValueError('augmentation requires off|bridge_repair, 2..500 max_points, positive max_attempts')


def augment_private_product(path, *, max_arc_m, budget, max_points=500, max_attempts=1500):
    """Modify ONLY an unpublished private arc product. Caller publishes atomically.

    All-pairs spatial query is intentionally limited to small networks. No
    automatic reference change, quality threshold change, or integer repair.
    """
    validate_augmentation('bridge_repair',max_points,max_attempts)
    if not np.isfinite(max_arc_m) or max_arc_m<=0: raise ValueError('positive finite arc radius required')
    with h5py.File(path,'r+') as f:
        if f.attrs.get('schema')!='pystamps.geodetic_arcs.v1' or 'augmentation_report' in f.attrs:
            raise ValueError('expected unaugmented private S01 arc product')
        n,t=f['node_wrapped_phase_rad'].shape; m=len(f['edges'])
        if n>max_points or n<2: raise ValueError(f'bounded bridge repair requires 2..{max_points} selected control points; got {n}')
        if set(k for k in f if k.startswith('arc_'))!=set(FIT_FIELDS): raise ValueError('unsupported S01 arc dataset schema')
        cfg=ArcFitConfig(**{k.name:(f.attrs[k.name].item() if isinstance(f.attrs[k.name],np.generic) else f.attrs[k.name]) for k in fields(ArcFitConfig)})
        nh,nv=cfg.grid_sizes(); fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t
        grid_bytes=ArcVelocityGrid.estimate_bytes(t,cfg)
        candidates_bound=n*(n-1)//2; attempt_bound=min(max_attempts,candidates_bound)
        # Includes dense histories, retained fits, graph/candidate Python objects,
        # dataset extension copies and state rebuild scratch. Not process RSS.
        fixed=128*(m+n+attempt_bound)*t+512*candidates_bound+128*t*t+grid_bytes+1024**2
        cache_bytes=max(8*t*t,min(32*1024**2,budget.work_bytes//8))
        plan=plan_parallel(budget,fixed_bytes=fixed+cache_bytes,per_worker_bytes=fit_bytes+256*t+8*t*t,min_shared_bytes=1024**2,max_tasks=1,backend='serial')
        ids=f['point_ids'][:]; ix=np.flatnonzero(ids==f.attrs['reference_point_id'])
        if len(ix)!=1: raise ValueError('reference point not found')
        ref=int(ix[0]); xy=f['xy_m'][:]; quality=f['quality'][:]
        e=f['edges'][:]; status=f['arc_status'][:]; node=f['node_wrapped_phase_rad'][:].astype(float); h=f['height_coefficient_rad_per_m'][:]; v=f['velocity_coefficient_rad_per_mm_yr'][:]
        Q=f['point_ifg_covariance_rad2'][:]; vs=point_variance_scales(f['point_variance_scale'][:] if 'point_variance_scale' in f else None,n)
        if e.shape!=(m,2) or e.dtype.kind not in 'iu' or np.any(e<0) or np.any(e>=n) or np.any(e[:,0]==e[:,1]) or len(np.unique(np.sort(e,axis=1),axis=0))!=m: raise ValueError('invalid arc graph')
        if xy.shape!=(n,2) or quality.shape!=(n,) or not np.isfinite(xy).all() or not np.isfinite(quality).all(): raise ValueError('invalid control coordinates or quality')
        accepted=e[status==0]; y=f['arc_unwrapped_rad'][:][status==0]; valid=f['arc_valid'][:][status==0]&np.isfinite(y)
        u,w=accepted.T; delta=(y-(node[w]-node[u]))/CYCLE
        if not np.isfinite(delta[valid]).all() or np.max(np.abs(delta[valid]-np.rint(delta[valid])),initial=0)>=1e-5: raise ValueError('original arc integer mismatch')
        lifts=np.zeros(y.shape,np.int64); lifts[valid]=np.rint(delta[valid]).astype(np.int64)
        initial=graph_report(n,accepted,ref); comp,blocks,_=graph(n,accepted); comp0=comp.copy(); state=integer_state(n,accepted,lifts,valid)
        initial_conflicts=int(state[2].sum())
        print('[AUGMENT_BEFORE]',json.dumps(initial),'inconsistent_point_ifgs',initial_conflicts,flush=True)
        old={tuple(sorted(map(int,a))) for a in e}; cand=[]
        for u,w in cKDTree(xy).query_pairs(max_arc_m,output_type='ndarray'):
            u,w=sorted((int(u),int(w)))
            if (u,w) in old or blocks[u]==blocks[w]: continue
            priority=0 if comp0[u]==comp0[w]==comp0[ref] else 1 if comp0[u]==comp0[ref] or comp0[w]==comp0[ref] else 2
            cand.append((priority,float(np.linalg.norm(xy[u]-xy[w])),-min(quality[u],quality[w]),u,w))
        cand.sort(); white=MaskWhitening(2*Q,max_bytes=cache_bytes); grid=ArcVelocityGrid(v,cfg,work_bytes=grid_bytes)
        added=[]; fits=[]; counts=Counter()
        with ParallelTasks(plan):
            for _,dist,_,u,w in cand:
                if blocks[u]==blocks[w]: counts['topologically_redundant']+=1; continue
                if counts['attempted']>=max_attempts: counts['search_cap']=1; break
                if (state[2][u]|state[2][w]).any(): counts['existing_component_conflict']+=1; continue
                raw=node[w]-node[u]; wrapped=(raw+np.pi)%CYCLE-np.pi
                fit=fit_geodetic_arc(wrapped,h[u],h[w],v,ScaledWhitening(white,(vs[u]+vs[w])/2),cfg,work_bytes=fit_bytes,velocity_grid=grid)
                counts['attempted']+=1; reason=f'fit_status_{fit.status}'
                if fit.status==0:
                    if not fit.valid.all() or not np.isfinite(fit.unwrapped).all(): reason='incomplete_observation'
                    else:
                        kd=(fit.unwrapped-raw)/CYCLE; k=np.rint(kd).astype(np.int64)
                        if np.max(np.abs(kd-k))>=1e-5: raise ValueError('candidate not integer lift')
                        if not candidate_consistent(state,u,w,k): reason='cycle_conflict'
                        else:
                            reason='added'; added.append((u,w)); fits.append(fit)
                            accepted=np.vstack((accepted,[u,w])); lifts=np.vstack((lifts,k)); valid=np.vstack((valid,np.ones(t,bool)))
                            state=integer_state(n,accepted,lifts,valid); comp,blocks,_=graph(n,accepted)
                            print('[AUGMENT_ADDED]',len(added),'edge',u,w,'distance',round(dist,1),'reference_block',int((blocks==blocks[ref]).sum()),flush=True)
                counts[reason]+=1
        after=graph_report(n,accepted,ref)
        if added:
            for key,attr in [('edges',None),*FIT_FIELDS.items()]:
                ds=f[key]; x=ds[:]; attrs=dict(ds.attrs); chunks=ds.chunks; fillvalue=ds.fillvalue
                z=np.asarray(added if attr is None else [getattr(fit,attr) for fit in fits],dtype=x.dtype)
                del ds; del f[key]
                ds=f.create_dataset(key,data=np.concatenate((x,z),axis=0),chunks=chunks,fillvalue=fillvalue)
                for name,val in attrs.items(): ds.attrs[name]=val
            f.attrs['accepted_arc_count']=int((f['arc_status'][:]==0).sum())
        report=dict(before=initial,after=after,search=dict(counts),candidate_count=len(cand),initial_inconsistent_point_ifgs=initial_conflicts,
            reference_id=int(ids[ref]),added_edges=added,max_arc_m=float(max_arc_m),max_attempts=max_attempts,max_points=max_points)
        f.attrs.update(augmentation_method='bridge_repair',augmentation_original_arc_count=m,augmentation_added_arcs=len(added),augmentation_report=json.dumps(report))
        print('[AUGMENT_AFTER]',json.dumps(report),flush=True)
        return report


def augment_copy(source, output, **kwargs):
    """Atomic replay on a completed S01 product; never overwrite source/output."""
    src=Path(source).resolve(); out=Path(output).resolve()
    if out.exists(): raise FileExistsError(out)
    fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); os.close(fd); tmp=Path(name)
    try:
        shutil.copyfile(src,tmp)
        result=augment_private_product(tmp,**kwargs)
        os.link(tmp,out)
        return result
    finally: tmp.unlink(missing_ok=True)
