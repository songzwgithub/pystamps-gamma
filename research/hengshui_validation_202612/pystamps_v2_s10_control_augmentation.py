#!/usr/bin/env python3
"""S10: integrate optional bounded bridge-repair control arc augmentation on 700f7ed.
Run Python regressions and optional real Aletsch replay before commit/push.
"""
from __future__ import annotations
import argparse, ast, os, subprocess, sys, tempfile, time
from pathlib import Path
BASE='700f7ed'
BRANCH='refactor/v2-architecture'
VERSION='pystamps/_version.py'
MARKER='docs/V2_S10_AUGMENTATION.md'
YAML='pystamps/data/production.yaml'
EXPECTED={'pystamps/workflows/geodetic_arcs.py':(13001,2295725435), 'pystamps/workflows/geodetic_cli.py':(5138,1810330469), YAML:(21102,257615054)}
FILES={'pystamps/network/augment_control.py': '"""Conservative, bounded control-arc augmentation for small control '
                                        'networks.\n'
                                        '\n'
                                        'The original selected points, datum, phase histories and locally '
                                        'accepted arcs\n'
                                        'are unchanged. New arcs must pass the same estimator and agree with '
                                        'every\n'
                                        'already connected integer path for every IFG. Inconsistent components '
                                        'are\n'
                                        'not repaired here; the downstream integer solver still owns acceptance.\n'
                                        '"""\n'
                                        'from collections import Counter\n'
                                        'from dataclasses import fields\n'
                                        'from pathlib import Path\n'
                                        'import json\n'
                                        'import os\n'
                                        'import shutil\n'
                                        'import tempfile\n'
                                        'import h5py\n'
                                        'import numpy as np\n'
                                        'from scipy.spatial import cKDTree\n'
                                        'from scipy.sparse import coo_matrix\n'
                                        'from scipy.sparse.csgraph import connected_components\n'
                                        'from pystamps.phase.geodetic_arc import ArcFitConfig, ArcVelocityGrid, '
                                        'fit_geodetic_arc\n'
                                        'from pystamps.estimation.stochastic import MaskWhitening, '
                                        'ScaledWhitening, point_variance_scales\n'
                                        'from pystamps.runtime.resources import ResourceBudget\n'
                                        'from pystamps.runtime.parallel import ParallelTasks, plan_parallel\n'
                                        '\n'
                                        'CYCLE=2*np.pi\n'
                                        '\n'
                                        'def graph(n, edges):\n'
                                        '    """Connected and 2-edge-connected component labels, plus bridge '
                                        'indices.\n'
                                        '    Small validation network only; recursive DFS bounded by n<=500.\n'
                                        '    """\n'
                                        '    e=np.asarray(edges,dtype=int).reshape(-1,2)\n'
                                        '    adj=[[] for _ in range(n)]\n'
                                        '    for i,(u,v) in enumerate(e):\n'
                                        '        adj[u].append((v,i)); adj[v].append((u,i))\n'
                                        '    entry=np.full(n,-1,int); low=entry.copy(); labels=entry.copy(); '
                                        'bridges=[]; clock=0\n'
                                        '    def visit(u,parent,component):\n'
                                        '        nonlocal clock\n'
                                        '        entry[u]=low[u]=clock; clock+=1; labels[u]=component\n'
                                        '        for v,i in adj[u]:\n'
                                        '            if i==parent: continue\n'
                                        '            if entry[v]<0:\n'
                                        '                visit(v,i,component); low[u]=min(low[u],low[v])\n'
                                        '                if low[v]>entry[u]: bridges.append(i)\n'
                                        '            else: low[u]=min(low[u],entry[v])\n'
                                        '    for u in range(n):\n'
                                        '        if entry[u]<0: visit(u,-1,u)\n'
                                        '    keep=np.ones(len(e),bool); keep[bridges]=False; u,v=e[keep].T\n'
                                        '    '
                                        'A=coo_matrix((np.ones(2*len(u)),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()\n'
                                        '    _,blocks=connected_components(A,directed=False)\n'
                                        '    return labels,blocks,np.asarray(bridges,int)\n'
                                        '\n'
                                        'def graph_report(n,edges,ref):\n'
                                        '    comp,block,br=graph(n,edges)\n'
                                        '    size=np.bincount(block)\n'
                                        '    return '
                                        'dict(components=sorted(np.unique(comp,return_counts=True)[1].tolist(),reverse=True),\n'
                                        '        '
                                        'bridge_free_blocks=sorted(size.tolist(),reverse=True),bridges=int(len(br)),\n'
                                        '        '
                                        'reference_component=int((comp==comp[ref]).sum()),reference_block=int(size[block[ref]]),largest_block=int(size.max()))\n'
                                        '\n'
                                        'def integer_state(n,edges,lifts,valid):\n'
                                        '    """All-component integer potentials per IFG, and inconsistent '
                                        'component flags."""\n'
                                        '    t=lifts.shape[1]; labels=np.empty((n,t),int); '
                                        'z=np.zeros((n,t),np.int64); bad=np.zeros((n,t),bool)\n'
                                        '    for j in range(t):\n'
                                        '        adj=[[] for _ in range(n)]\n'
                                        '        for (u,v),k in zip(edges[valid[:,j]],lifts[valid[:,j],j]):\n'
                                        '            adj[u].append((v,int(k))); adj[v].append((u,-int(k)))\n'
                                        '        labels[:,j]=-1\n'
                                        '        for u in range(n):\n'
                                        '            if labels[u,j]>=0: continue\n'
                                        '            labels[u,j]=u; stack=[u]; conflict=False\n'
                                        '            for a in stack:\n'
                                        '                for b,k in adj[a]:\n'
                                        '                    q=z[a,j]+k\n'
                                        '                    if labels[b,j]<0:\n'
                                        '                        labels[b,j]=u; z[b,j]=q; stack.append(b)\n'
                                        '                    elif z[b,j]!=q: conflict=True\n'
                                        '            if conflict: bad[stack,j]=True\n'
                                        '    return labels,z,bad\n'
                                        '\n'
                                        'def candidate_consistent(state,u,v,k):\n'
                                        '    labels,z,bad=state\n'
                                        '    same=labels[u]==labels[v]\n'
                                        '    return not (bad[u]|bad[v]).any() and '
                                        'np.all((z[v]-z[u])[same]==k[same])\n'
                                        '\n'
                                        "FIT_FIELDS={'arc_parameters':'parameters','arc_parameter_covariance':'covariance','arc_integers':'integers','arc_valid':'valid',\n"
                                        ' '
                                        "'arc_unwrapped_rad':'unwrapped','arc_model_residual_rad':'residual','arc_status':'status','arc_coherence':'coherence',\n"
                                        ' '
                                        "'arc_model_score':'model_score','arc_objective':'objective','arc_objective_gap':'objective_gap','arc_condition':'condition',\n"
                                        ' '
                                        "'arc_geometry_error_bound_rad':'geometry_error_bound_rad','arc_tested_hypotheses':'tested_hypotheses','arc_candidate_peaks':'candidate_peaks','arc_dof':'dof'}\n"
                                        '\n'
                                        '\n'
                                        'def validate_augmentation(method, max_points, max_attempts):\n'
                                        "    if method not in ('off','bridge_repair') or type(max_points) is not "
                                        'int or not 2<=max_points<=500 or type(max_attempts) is not int or '
                                        'max_attempts<1:\n'
                                        "        raise ValueError('augmentation requires off|bridge_repair, "
                                        "2..500 max_points, positive max_attempts')\n"
                                        '\n'
                                        '\n'
                                        'def augment_private_product(path, *, max_arc_m, budget, max_points=500, '
                                        'max_attempts=1500):\n'
                                        '    """Modify ONLY an unpublished private arc product. Caller publishes '
                                        'atomically.\n'
                                        '\n'
                                        '    All-pairs spatial query is intentionally limited to small networks. '
                                        'No\n'
                                        '    automatic reference change, quality threshold change, or integer '
                                        'repair.\n'
                                        '    """\n'
                                        "    validate_augmentation('bridge_repair',max_points,max_attempts)\n"
                                        '    if not np.isfinite(max_arc_m) or max_arc_m<=0: raise '
                                        "ValueError('positive finite arc radius required')\n"
                                        "    with h5py.File(path,'r+') as f:\n"
                                        "        if f.attrs.get('schema')!='pystamps.geodetic_arcs.v1' or "
                                        "'augmentation_report' in f.attrs:\n"
                                        "            raise ValueError('expected unaugmented private S01 arc "
                                        "product')\n"
                                        "        n,t=f['node_wrapped_phase_rad'].shape; m=len(f['edges'])\n"
                                        "        if n>max_points or n<2: raise ValueError(f'bounded bridge repair "
                                        "requires 2..{max_points} selected control points; got {n}')\n"
                                        "        if set(k for k in f if k.startswith('arc_'))!=set(FIT_FIELDS): "
                                        "raise ValueError('unsupported S01 arc dataset schema')\n"
                                        '        cfg=ArcFitConfig(**{k.name:(f.attrs[k.name].item() if '
                                        'isinstance(f.attrs[k.name],np.generic) else f.attrs[k.name]) for k in '
                                        'fields(ArcFitConfig)})\n'
                                        '        nh,nv=cfg.grid_sizes(); fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                        '        grid_bytes=ArcVelocityGrid.estimate_bytes(t,cfg)\n'
                                        '        candidates_bound=n*(n-1)//2; '
                                        'attempt_bound=min(max_attempts,candidates_bound)\n'
                                        '        # Includes dense histories, retained fits, graph/candidate '
                                        'Python objects,\n'
                                        '        # dataset extension copies and state rebuild scratch. Not '
                                        'process RSS.\n'
                                        '        '
                                        'fixed=128*(m+n+attempt_bound)*t+512*candidates_bound+128*t*t+grid_bytes+1024**2\n'
                                        '        cache_bytes=max(8*t*t,min(32*1024**2,budget.work_bytes//8))\n'
                                        '        '
                                        "plan=plan_parallel(budget,fixed_bytes=fixed+cache_bytes,per_worker_bytes=fit_bytes+256*t+8*t*t,min_shared_bytes=1024**2,max_tasks=1,backend='serial')\n"
                                        "        ids=f['point_ids'][:]; "
                                        "ix=np.flatnonzero(ids==f.attrs['reference_point_id'])\n"
                                        "        if len(ix)!=1: raise ValueError('reference point not found')\n"
                                        "        ref=int(ix[0]); xy=f['xy_m'][:]; quality=f['quality'][:]\n"
                                        "        e=f['edges'][:]; status=f['arc_status'][:]; "
                                        "node=f['node_wrapped_phase_rad'][:].astype(float); "
                                        "h=f['height_coefficient_rad_per_m'][:]; "
                                        "v=f['velocity_coefficient_rad_per_mm_yr'][:]\n"
                                        "        Q=f['point_ifg_covariance_rad2'][:]; "
                                        "vs=point_variance_scales(f['point_variance_scale'][:] if "
                                        "'point_variance_scale' in f else None,n)\n"
                                        "        if e.shape!=(m,2) or e.dtype.kind not in 'iu' or np.any(e<0) or "
                                        'np.any(e>=n) or np.any(e[:,0]==e[:,1]) or '
                                        "len(np.unique(np.sort(e,axis=1),axis=0))!=m: raise ValueError('invalid "
                                        "arc graph')\n"
                                        '        if xy.shape!=(n,2) or quality.shape!=(n,) or not '
                                        'np.isfinite(xy).all() or not np.isfinite(quality).all(): raise '
                                        "ValueError('invalid control coordinates or quality')\n"
                                        "        accepted=e[status==0]; y=f['arc_unwrapped_rad'][:][status==0]; "
                                        "valid=f['arc_valid'][:][status==0]&np.isfinite(y)\n"
                                        '        u,w=accepted.T; delta=(y-(node[w]-node[u]))/CYCLE\n'
                                        '        if not np.isfinite(delta[valid]).all() or '
                                        'np.max(np.abs(delta[valid]-np.rint(delta[valid])),initial=0)>=1e-5: '
                                        "raise ValueError('original arc integer mismatch')\n"
                                        '        lifts=np.zeros(y.shape,np.int64); '
                                        'lifts[valid]=np.rint(delta[valid]).astype(np.int64)\n'
                                        '        initial=graph_report(n,accepted,ref); '
                                        'comp,blocks,_=graph(n,accepted); comp0=comp.copy(); '
                                        'state=integer_state(n,accepted,lifts,valid)\n'
                                        '        initial_conflicts=int(state[2].sum())\n'
                                        '        '
                                        "print('[AUGMENT_BEFORE]',json.dumps(initial),'inconsistent_point_ifgs',initial_conflicts,flush=True)\n"
                                        '        old={tuple(sorted(map(int,a))) for a in e}; cand=[]\n'
                                        '        for u,w in '
                                        "cKDTree(xy).query_pairs(max_arc_m,output_type='ndarray'):\n"
                                        '            u,w=sorted((int(u),int(w)))\n'
                                        '            if (u,w) in old or blocks[u]==blocks[w]: continue\n'
                                        '            priority=0 if comp0[u]==comp0[w]==comp0[ref] else 1 if '
                                        'comp0[u]==comp0[ref] or comp0[w]==comp0[ref] else 2\n'
                                        '            '
                                        'cand.append((priority,float(np.linalg.norm(xy[u]-xy[w])),-min(quality[u],quality[w]),u,w))\n'
                                        '        cand.sort(); white=MaskWhitening(2*Q,max_bytes=cache_bytes); '
                                        'grid=ArcVelocityGrid(v,cfg,work_bytes=grid_bytes)\n'
                                        '        added=[]; fits=[]; counts=Counter()\n'
                                        '        with ParallelTasks(plan):\n'
                                        '            for _,dist,_,u,w in cand:\n'
                                        '                if blocks[u]==blocks[w]: '
                                        "counts['topologically_redundant']+=1; continue\n"
                                        "                if counts['attempted']>=max_attempts: "
                                        "counts['search_cap']=1; break\n"
                                        '                if (state[2][u]|state[2][w]).any(): '
                                        "counts['existing_component_conflict']+=1; continue\n"
                                        '                raw=node[w]-node[u]; wrapped=(raw+np.pi)%CYCLE-np.pi\n'
                                        '                '
                                        'fit=fit_geodetic_arc(wrapped,h[u],h[w],v,ScaledWhitening(white,(vs[u]+vs[w])/2),cfg,work_bytes=fit_bytes,velocity_grid=grid)\n'
                                        "                counts['attempted']+=1; "
                                        "reason=f'fit_status_{fit.status}'\n"
                                        '                if fit.status==0:\n'
                                        '                    if not fit.valid.all() or not '
                                        "np.isfinite(fit.unwrapped).all(): reason='incomplete_observation'\n"
                                        '                    else:\n'
                                        '                        kd=(fit.unwrapped-raw)/CYCLE; '
                                        'k=np.rint(kd).astype(np.int64)\n'
                                        '                        if np.max(np.abs(kd-k))>=1e-5: raise '
                                        "ValueError('candidate not integer lift')\n"
                                        '                        if not candidate_consistent(state,u,w,k): '
                                        "reason='cycle_conflict'\n"
                                        '                        else:\n'
                                        "                            reason='added'; added.append((u,w)); "
                                        'fits.append(fit)\n'
                                        '                            accepted=np.vstack((accepted,[u,w])); '
                                        'lifts=np.vstack((lifts,k)); valid=np.vstack((valid,np.ones(t,bool)))\n'
                                        '                            state=integer_state(n,accepted,lifts,valid); '
                                        'comp,blocks,_=graph(n,accepted)\n'
                                        '                            '
                                        "print('[AUGMENT_ADDED]',len(added),'edge',u,w,'distance',round(dist,1),'reference_block',int((blocks==blocks[ref]).sum()),flush=True)\n"
                                        '                counts[reason]+=1\n'
                                        '        after=graph_report(n,accepted,ref)\n'
                                        '        if added:\n'
                                        "            for key,attr in [('edges',None),*FIT_FIELDS.items()]:\n"
                                        '                ds=f[key]; x=ds[:]; attrs=dict(ds.attrs); '
                                        'chunks=ds.chunks; fillvalue=ds.fillvalue\n'
                                        '                z=np.asarray(added if attr is None else '
                                        '[getattr(fit,attr) for fit in fits],dtype=x.dtype)\n'
                                        '                del ds; del f[key]\n'
                                        '                '
                                        'ds=f.create_dataset(key,data=np.concatenate((x,z),axis=0),chunks=chunks,fillvalue=fillvalue)\n'
                                        '                for name,val in attrs.items(): ds.attrs[name]=val\n'
                                        '            '
                                        "f.attrs['accepted_arc_count']=int((f['arc_status'][:]==0).sum())\n"
                                        '        '
                                        'report=dict(before=initial,after=after,search=dict(counts),candidate_count=len(cand),initial_inconsistent_point_ifgs=initial_conflicts,\n'
                                        '            '
                                        'reference_id=int(ids[ref]),added_edges=added,max_arc_m=float(max_arc_m),max_attempts=max_attempts,max_points=max_points)\n'
                                        '        '
                                        "f.attrs.update(augmentation_method='bridge_repair',augmentation_original_arc_count=m,augmentation_added_arcs=len(added),augmentation_report=json.dumps(report))\n"
                                        "        print('[AUGMENT_AFTER]',json.dumps(report),flush=True)\n"
                                        '        return report\n'
                                        '\n'
                                        '\n'
                                        'def augment_copy(source, output, **kwargs):\n'
                                        '    """Atomic replay on a completed S01 product; never overwrite '
                                        'source/output."""\n'
                                        '    src=Path(source).resolve(); out=Path(output).resolve()\n'
                                        '    if out.exists(): raise FileExistsError(out)\n'
                                        '    '
                                        "fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                        'os.close(fd); tmp=Path(name)\n'
                                        '    try:\n'
                                        '        shutil.copyfile(src,tmp)\n'
                                        '        result=augment_private_product(tmp,**kwargs)\n'
                                        '        os.link(tmp,out)\n'
                                        '        return result\n'
                                        '    finally: tmp.unlink(missing_ok=True)\n',
 'pystamps/workflows/geodetic_arcs.py': '"""S01: GAMMA-native control arc observation and estimation product.\n'
                                        '\n'
                                        'Produces a versioned arc table for the subsequent network-adjustment '
                                        'stage.\n'
                                        'The point and arc tables use the original multilook DIFF observation '
                                        'grid.\n'
                                        'No displacement or corrected time series is published by this step.\n'
                                        '"""\n'
                                        'from __future__ import annotations\n'
                                        'from dataclasses import asdict\n'
                                        'import os\n'
                                        'from pathlib import Path\n'
                                        'import shutil\n'
                                        'import tempfile\n'
                                        'import h5py\n'
                                        'import numpy as np\n'
                                        'from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                                        'from pystamps.estimation.stochastic import ifg_covariance, '
                                        'MaskWhitening, ScaledWhitening, point_variance_scales\n'
                                        'from pystamps.phase.geodetic_arc import ArcFitConfig, ArcVelocityGrid, '
                                        'fit_geodetic_arc, MISSING_INTEGER, STATUS\n'
                                        'from pystamps.network.control import build_control_network\n'
                                        'from pystamps.runtime.resources import ResourceBudget\n'
                                        'from pystamps.runtime.parallel import plan_parallel, ParallelTasks\n'
                                        '\n'
                                        '\n'
                                        'def estimate_gamma_geodetic_arcs(project, rows, cols, xy_m, quality, '
                                        'output, *,\n'
                                        '         config: ArcFitConfig, cell_m, reference_point_id, max_arc_m,\n'
                                        '         topo_sign, los_sign, phase_geometry_confirmed, epoch_sigma_rad, '
                                        'ifg_sigma_rad,\n'
                                        '         xy_crs, geometry_epoch=0, range_looks=None, '
                                        'azimuth_looks=None,\n'
                                        '         neighbors=6, per_cell=4, min_quality=0., budget=None, '
                                        'scratch_dir=None,\n'
                                        '         epoch_valid=None, amplitude_break_count=None, '
                                        'quality_source="external", point_variance_scale=None, '
                                        'parallel_backend="serial",\n'
                                        '         augmentation_method="off", augmentation_max_points=500, '
                                        'augmentation_max_attempts=1500):\n'
                                        '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                        '    from pystamps.network.augment_control import validate_augmentation\n'
                                        '    '
                                        'validate_augmentation(augmentation_method,augmentation_max_points,augmentation_max_attempts)\n'
                                        '    rows=np.asarray(rows); cols=np.asarray(cols); '
                                        'xy=np.asarray(xy_m,dtype=float); '
                                        'quality=np.asarray(quality,dtype=float)\n'
                                        '    n=len(xy); '
                                        'variance_scales=point_variance_scales(point_variance_scale,n)\n'
                                        '    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in '
                                        "'iu' or cols.dtype.kind not in 'iu':\n"
                                        "        raise ValueError('aligned integer multilook radar coordinates "
                                        "required')\n"
                                        '    if not isinstance(xy_crs,str) or not xy_crs.strip(): raise '
                                        "ValueError('explicit projected metric coordinate system required')\n"
                                        '    if not np.isfinite(max_arc_m) or max_arc_m<=0: raise '
                                        "ValueError('finite positive physical arc length limit required')\n"
                                        '    if type(reference_point_id) is not int or not '
                                        "0<=reference_point_id<n: raise ValueError('explicit original point "
                                        "reference index required')\n"
                                        "    if phase_geometry_confirmed is not True: raise ValueError('phase "
                                        "geometry confirmation is required')\n"
                                        '    output=Path(output).expanduser().resolve()\n'
                                        '    if output.exists(): raise FileExistsError(output)\n'
                                        '    if not output.parent.is_dir(): raise '
                                        'FileNotFoundError(output.parent)\n'
                                        '    scratch=Path(scratch_dir).expanduser().resolve() if scratch_dir else '
                                        'None\n'
                                        '    if scratch is not None and not scratch.is_dir(): raise '
                                        'FileNotFoundError(scratch)\n'
                                        '    dates=project.network.acquisitions.dates; '
                                        'pairs=project.network.pairs; t=len(pairs)\n'
                                        '    if epoch_valid is not None:\n'
                                        '        epoch_valid=np.asarray(epoch_valid)\n'
                                        '        if epoch_valid.shape!=(n,len(dates)) or '
                                        "epoch_valid.dtype.kind!='b': raise ValueError('amplitude validity must "
                                        "align to point/epoch axes')\n"
                                        '    if amplitude_break_count is not None and '
                                        "np.shape(amplitude_break_count)!=(n,): raise ValueError('amplitude break "
                                        "counts must align to points')\n"
                                        "    if t<config.min_observations: raise ValueError('project has fewer "
                                        "IFGs than required observations per arc')\n"
                                        '    # Build sparse graph once; S02 owns rejection/reconnection and final '
                                        'datum.\n'
                                        '    '
                                        'net=build_control_network(xy,quality,cell_m=cell_m,per_cell=per_cell,min_quality=min_quality,\n'
                                        '          neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)\n'
                                        '    ids=net.point_ids; nr=len(ids); m=len(net.edges); '
                                        'vs=variance_scales[ids]\n'
                                        "    if not np.any(ids==reference_point_id): raise ValueError('reference "
                                        "point not selected; adjust quality/cell selection')\n"
                                        '    if augmentation_method=="bridge_repair" and '
                                        'nr>augmentation_max_points:\n'
                                        '        raise ValueError(f"bridge repair limited to '
                                        '{augmentation_max_points} selected controls; got {nr}")\n'
                                        "    if m==0: raise ValueError('no arcs within declared radius')\n"
                                        '    if '
                                        'len(np.unique(np.column_stack((rows[ids],cols[ids])),axis=0))!=nr:\n'
                                        "        raise ValueError('duplicate control radar positions')\n"
                                        '    '
                                        'geometry=GammaArcGeometry.from_project(project,rows[ids],cols[ids],geometry_epoch=geometry_epoch,\n'
                                        '        '
                                        'range_looks=range_looks,azimuth_looks=azimuth_looks,topo_sign=topo_sign,los_sign=los_sign,\n'
                                        '        phase_geometry_confirmed=phase_geometry_confirmed)\n'
                                        '    nh,nv=config.grid_sizes()\n'
                                        '    # Reserve geometry, covariance, mask cache and estimated grid/GLS '
                                        'scratch.\n'
                                        '    reserve=192*n+256*nr+96*m+80*t*t+256*t+(epoch_valid.nbytes if '
                                        'epoch_valid is not None else 0)\n'
                                        '    fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                        '    cache_bytes=max(8*t*t,min(32*1024**2,budget.work_bytes//8))\n'
                                        '    velocity_grid_bytes=ArcVelocityGrid.estimate_bytes(t,config)\n'
                                        '    '
                                        'plan=plan_parallel(budget,fixed_bytes=reserve+cache_bytes+velocity_grid_bytes,per_worker_bytes=fit_bytes+256*t+8*t*t,\n'
                                        '        '
                                        'min_shared_bytes=max(128*nr,128*t),max_tasks=min(m,512),backend=parallel_backend)\n'
                                        '    free=plan.remaining_bytes\n'
                                        '    '
                                        'Q,se,si=ifg_covariance(len(dates),pairs,epoch_sigma_rad,ifg_sigma_rad)\n'
                                        '    whitening=MaskWhitening(2*Q,max_bytes=cache_bytes)\n'
                                        '    '
                                        'velocity_grid=ArcVelocityGrid(geometry.velocity_rad_per_mm_yr,config,work_bytes=velocity_grid_bytes)\n'
                                        '    # Bound I/O row blocks and HDF5 chunks. Dense histories stay on '
                                        'disk.\n'
                                        '    block=min(m,512,max(1,free//max(1,128*t)))\n'
                                        '    order=np.lexsort((cols[ids],rows[ids])); rr=rows[ids][order]; '
                                        'cc=cols[ids][order]\n'
                                        '    '
                                        "fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); "
                                        'os.close(fd); tmpout=Path(name)\n'
                                        '    try:\n'
                                        '        with '
                                        "tempfile.TemporaryDirectory(prefix='pystamps-geodetic-',dir=scratch) as "
                                        'td:\n'
                                        '            if shutil.disk_usage(td).free < 16*nr*t+1024**2: raise '
                                        "OSError('insufficient geodetic scratch space')\n"
                                        '            '
                                        "node=np.memmap(Path(td)/'node_phase.f32',mode='w+',dtype=np.float32,shape=(nr,t))\n"
                                        '            '
                                        "hc=np.memmap(Path(td)/'height_coeff.f64',mode='w+',dtype=np.float64,shape=(nr,t))\n"
                                        '            try:\n'
                                        '                for j in range(t):\n'
                                        '                    reader=project.interferogram(j)\n'
                                        '                    if reader.shape!=geometry.grid.ifg_shape or '
                                        "np.dtype(reader.dtype).kind!='c': raise ValueError('unexpected GAMMA "
                                        "DIFF geometry or dtype')\n"
                                        '                    z=reader.sample(rr,cc); amp=np.abs(z)\n'
                                        '                    ok=np.isfinite(z)&np.isfinite(amp)&(amp>0)\n'
                                        '                    if epoch_valid is not None:\n'
                                        '                        i0,i1=pairs[j]; ordered_ids=ids[order]\n'
                                        '                        ok &= '
                                        'epoch_valid[ordered_ids,i0]&epoch_valid[ordered_ids,i1]\n'
                                        '                    p=np.full(nr,np.nan,dtype=np.float32); '
                                        'p[ok]=np.angle(z[ok])\n'
                                        '                    node[order,j]=p; hc[:,j]=geometry.height_column(j)\n'
                                        '                node.flush(); hc.flush()\n'
                                        "                with ParallelTasks(plan) as tasks, h5py.File(tmpout,'w') "
                                        'as f:\n'
                                        '                    f.attrs.update(tasks.metadata())\n'
                                        '                    '
                                        "f.attrs.update(schema='pystamps.geodetic_arcs.v1',status='arc_estimation_only',\n"
                                        "                        phase_orientation='directed GAMMA DIFF; arc=v-u; "
                                        "no free IFG offset',\n"
                                        '                        '
                                        "parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',\n"
                                        "                        los_positive='toward "
                                        "radar',topo_phase_sign=topo_sign,los_phase_sign=los_sign,\n"
                                        '                        '
                                        'wavelength_m=geometry.radar.wavelength,xy_crs=xy_crs,geometry_epoch=geometry_epoch,\n'
                                        '                        '
                                        'range_looks=geometry.grid.range_looks,azimuth_looks=geometry.grid.azimuth_looks,\n'
                                        '                        '
                                        'rslc_shape=geometry.grid.slc_shape,ifg_shape=geometry.grid.ifg_shape,\n'
                                        '                        '
                                        'reference_point_id=reference_point_id,initial_components=net.component_count,\n'
                                        "                        covariance_model='point i: scale_i * Q; Q=D "
                                        'diag(epoch_sigma_rad^2) D.T + diag(ifg_sigma_rad^2); arc '
                                        "marginal=(scale_u+scale_v)*Q; shared endpoints correlated',\n"
                                        "                        covariance_interpretation='conditional on fixed "
                                        'integers and assumed noise; geometry/APS/ambiguity uncertainty not '
                                        "included',\n"
                                        "                        geometry_model='production spherical look "
                                        'geometry; mean endpoint coefficient for differential height; discarded '
                                        "term bounded by max_abs_node_height_m',\n"
                                        "                        search_method='per-arc separable coarse grid, "
                                        "distinct local peaks, iterative integer GLS; not globally certified',\n"
                                        "                        fit_quality='arc_coherence=weighted magnitude; "
                                        "acceptance uses arc_model_score=weighted mean cosine at fixed datum',\n"
                                        "                        status_codes='; '.join(f'{k}: {v}' for k,v in "
                                        'STATUS.items()))\n'
                                        '                    for key,value in asdict(config).items(): '
                                        'f.attrs[key]=value\n'
                                        '                    for key,value in '
                                        "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'point_ids':ids,'xy_m':net.xy_m,\n"
                                        '                        '
                                        "'quality':quality[ids],'radar_rows':rows[ids],'radar_cols':cols[ids],\n"
                                        '                        '
                                        "'rslc_center_rows':geometry.points.azimuth_original,'rslc_center_cols':geometry.points.range_original,\n"
                                        '                        '
                                        "'slant_range_m':geometry.points.slant_range,'incidence_rad':geometry.points.incidence_angle,\n"
                                        '                        '
                                        "'look_angle_rad':geometry.points.look_angle,'edges':net.edges,'component_labels':net.component_labels,\n"
                                        '                        '
                                        "'velocity_coefficient_rad_per_mm_yr':geometry.velocity_rad_per_mm_yr,\n"
                                        '                        '
                                        "'point_ifg_covariance_rad2':Q,'point_variance_scale':vs,'epoch_sigma_rad':se,'ifg_sigma_rad':si}.items(): "
                                        'f.create_dataset(key,data=value)\n'
                                        "                    f.attrs['quality_source']=quality_source\n"
                                        '                    if amplitude_break_count is not None: '
                                        "f.create_dataset('amplitude_break_count',data=np.asarray(amplitude_break_count)[ids])\n"
                                        '                    if epoch_valid is not None: '
                                        "f.create_dataset('amplitude_epoch_valid',data=epoch_valid[ids],chunks=(min(nr,256),len(dates)))\n"
                                        '                    bn=min(nr,256)\n'
                                        '                    '
                                        "hp=f.create_dataset('height_coefficient_rad_per_m',shape=(nr,t),dtype='float64',chunks=(bn,t))\n"
                                        '                    '
                                        "npd=f.create_dataset('node_wrapped_phase_rad',shape=(nr,t),dtype='float32',chunks=(bn,t))\n"
                                        '                    for a in range(0,nr,bn): hp[a:a+bn]=hc[a:a+bn]; '
                                        'npd[a:a+bn]=node[a:a+bn]\n'
                                        '                    def dataset(key,shape,dtype,fill):\n'
                                        '                        return '
                                        'f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(m,block),*shape[1:]),fillvalue=fill)\n'
                                        '                    '
                                        "params=dataset('arc_parameters',(m,2),'float64',np.nan)\n"
                                        '                    '
                                        "pcov=dataset('arc_parameter_covariance',(m,2,2),'float64',np.nan)\n"
                                        '                    '
                                        "ints=dataset('arc_integers',(m,t),'int32',MISSING_INTEGER)\n"
                                        "                    valid=dataset('arc_valid',(m,t),'bool',False)\n"
                                        '                    '
                                        "unwrapped=dataset('arc_unwrapped_rad',(m,t),'float64',np.nan)\n"
                                        '                    '
                                        "residual=dataset('arc_model_residual_rad',(m,t),'float64',np.nan)\n"
                                        "                    status=dataset('arc_status',(m,),'uint8',255)\n"
                                        "                    metrics={k:dataset(k,(m,),'float64',np.nan) for k in "
                                        "('arc_coherence','arc_model_score','arc_objective','arc_objective_gap','arc_geometry_error_bound_rad','arc_condition')}\n"
                                        "                    counts={k:dataset(k,(m,),'int32',0) for k in "
                                        "('arc_tested_hypotheses','arc_candidate_peaks','arc_dof')}\n"
                                        '                    accepted=0\n'
                                        '                    for a in range(0,m,block):\n'
                                        '                        b=min(a+block,m); e=net.edges[a:b]; u,v=e.T\n'
                                        '                        '
                                        'diff=np.asarray(node[v],dtype=float)-np.asarray(node[u],dtype=float)\n'
                                        '                        diff=(diff+np.pi)%(2*np.pi)-np.pi\n'
                                        '                        hu=hc[u]; hv=hc[v]\n'
                                        '                        def fit_one(i):\n'
                                        '                            return '
                                        'fit_geodetic_arc(diff[i],hu[i],hv[i],geometry.velocity_rad_per_mm_yr,ScaledWhitening(whitening,(vs[u[i]]+vs[v[i]])/2),config,work_bytes=fit_bytes,velocity_grid=velocity_grid)\n'
                                        '                        fits=list(tasks.map(fit_one,range(len(e))))\n'
                                        '                        sl=slice(a,b); params[sl]=[x.parameters for x in '
                                        'fits]; pcov[sl]=[x.covariance for x in fits]\n'
                                        '                        ints[sl]=[x.integers for x in fits]; '
                                        'valid[sl]=[x.valid for x in fits]\n'
                                        '                        unwrapped[sl]=[x.unwrapped for x in fits]; '
                                        'residual[sl]=[x.residual for x in fits]\n'
                                        '                        codes=np.array([x.status for x in '
                                        'fits],dtype=np.uint8); status[sl]=codes; '
                                        'accepted+=int(np.sum(codes==0))\n'
                                        '                        for k,attr in '
                                        "[('arc_coherence','coherence'),('arc_model_score','model_score'),('arc_objective','objective'),('arc_objective_gap','objective_gap'),('arc_geometry_error_bound_rad','geometry_error_bound_rad'),('arc_condition','condition')]: "
                                        'metrics[k][sl]=[getattr(x,attr) for x in fits]\n'
                                        '                        for k,attr in '
                                        "[('arc_tested_hypotheses','tested_hypotheses'),('arc_candidate_peaks','candidate_peaks'),('arc_dof','dof')]: "
                                        'counts[k][sl]=[getattr(x,attr) for x in fits]\n'
                                        '                        if a==0 or b==m or (a//block)%20==0: '
                                        "print(f'[GEODETIC] {b}/{m} arcs, {accepted} locally "
                                        "accepted',flush=True)\n"
                                        "                    f.attrs['accepted_arc_count']=accepted\n"
                                        '            finally:\n'
                                        '                del node,hc\n'
                                        '        if augmentation_method=="bridge_repair":\n'
                                        '            from pystamps.network.augment_control import '
                                        'augment_private_product\n'
                                        '            # Original product is still private; publish only after '
                                        'augmentation succeeds.\n'
                                        '            del whitening,velocity_grid,Q\n'
                                        '            '
                                        'augment_private_product(tmpout,max_arc_m=max_arc_m,budget=budget,max_points=augmentation_max_points,max_attempts=augmentation_max_attempts)\n'
                                        '        os.link(tmpout,output)\n'
                                        '    finally: tmpout.unlink(missing_ok=True)\n'
                                        '    return output\n',
 'pystamps/workflows/geodetic_cli.py': '"""CLI options for the S01 physical arc estimator."""\n'
                                       'from __future__ import annotations\n'
                                       'from dataclasses import fields\n'
                                       'import numpy as np\n'
                                       'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                                       'from pystamps.runtime.resources import ResourceBudget\n'
                                       '\n'
                                       'FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig))\n'
                                       "OPTIONS=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','geometry_epoch','range_looks','azimuth_looks',\n"
                                       '         '
                                       "'cell_m','reference_point_id','max_arc_m','neighbors','per_cell','min_quality','epoch_sigma_rad','ifg_sigma_rad','scratch_dir',\n"
                                       '         '
                                       "'quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment','parallel_backend','augmentation_method','augmentation_max_points','augmentation_max_attempts',*FIT_OPTIONS)\n"
                                       "REQUIRED=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','cell_m','reference_point_id','max_arc_m',\n"
                                       '          '
                                       "'epoch_sigma_rad','ifg_sigma_rad','height_bound_m','height_step_m','velocity_bound_mm_yr','velocity_step_mm_yr','max_abs_node_height_m')\n"
                                       '\n'
                                       '\n'
                                       'def register_geodetic_commands(subparsers):\n'
                                       "    p=subparsers.add_parser('geodetic-arcs',help='GAMMA physical arc "
                                       "estimation (S01, no displacement output)')\n"
                                       "    for key in ('gamma-root','input','output'): "
                                       "p.add_argument('--'+key,required=True)\n"
                                       '    '
                                       "p.add_argument('--phase-geometry-confirmed',action='store_true',required=True)\n"
                                       "    p.add_argument('--xy-crs',required=True)\n"
                                       "    for key in ('topo-sign','los-sign'): "
                                       "p.add_argument('--'+key,type=int,choices=(-1,1),required=True)\n"
                                       "    p.add_argument('--geometry-epoch',type=int,default=0)\n"
                                       "    p.add_argument('--range-looks',type=int); "
                                       "p.add_argument('--azimuth-looks',type=int)\n"
                                       "    p.add_argument('--reference-point-id',type=int,required=True)\n"
                                       "    for key in ('cell-m','max-arc-m','epoch-sigma-rad','ifg-sigma-rad'): "
                                       "p.add_argument('--'+key,type=float,required=True)\n"
                                       "    p.add_argument('--neighbors',type=int,default=6); "
                                       "p.add_argument('--per-cell',type=int,default=4)\n"
                                       "    p.add_argument('--min-quality',type=float,default=0.)\n"
                                       '    '
                                       "p.add_argument('--quality-method',choices=('external','segmented_amplitude'),default='external')\n"
                                       "    p.add_argument('--amplitude-window-epochs',type=int,default=8)\n"
                                       "    p.add_argument('--amplitude-log-shift',type=float,default=0.5)\n"
                                       "    p.add_argument('--amplitude-outlier-sigma',type=float,default=6.)\n"
                                       "    p.add_argument('--amplitude-min-segment',type=int,default=8)\n"
                                       '    '
                                       "p.add_argument('--parallel-backend',choices=('auto','serial','threads'),default='serial')\n"
                                       '    '
                                       "p.add_argument('--augmentation-method',choices=('off','bridge_repair'),default='off')\n"
                                       "    p.add_argument('--augmentation-max-points',type=int,default=500)\n"
                                       "    p.add_argument('--augmentation-max-attempts',type=int,default=1500)\n"
                                       "    p.add_argument('--scratch-dir'); "
                                       "p.add_argument('--cpu-threads',type=int); "
                                       "p.add_argument('--work-mib',type=int,default=1024)\n"
                                       '    from dataclasses import MISSING\n'
                                       '    for f in fields(ArcFitConfig):\n'
                                       "        kw={'choices':('local','strict')} if f.name=='search_policy' else "
                                       "{'type':int if f.name in "
                                       "('min_observations','max_seeds','max_iterations','max_grid_candidates') "
                                       'else float}\n'
                                       "        if f.default is MISSING: kw['required']=True\n"
                                       "        else: kw['default']=f.default\n"
                                       "        p.add_argument('--'+f.name.replace('_','-'),**kw)\n"
                                       '\n'
                                       '\n'
                                       'def run_geodetic_command(args):\n'
                                       '    from pystamps.io.gamma import import_gamma_project\n'
                                       '    from pystamps.workflows.geodetic_arcs import '
                                       'estimate_gamma_geodetic_arcs\n'
                                       '    cfg=ArcFitConfig(**{k:getattr(args,k) for k in FIT_OPTIONS})\n'
                                       '    '
                                       'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                       '    project=import_gamma_project(args.gamma_root)\n'
                                       '    with np.load(args.input,allow_pickle=False) as inp:\n'
                                       '        if not '
                                       "np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates): "
                                       "raise ValueError('input dates must match original GAMMA order')\n"
                                       "        if inp['ifg_pairs'].dtype.kind not in 'iu' or not "
                                       "np.array_equal(inp['ifg_pairs'],project.network.pairs): raise "
                                       "ValueError('input IFG pairs must match directed GAMMA network')\n"
                                       '        '
                                       "quality_keys=('quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment')\n"
                                       '        options={k:getattr(args,k) for k in OPTIONS if k not in '
                                       'FIT_OPTIONS and k not in quality_keys}\n'
                                       "        method=getattr(args,'quality_method','external'); "
                                       "quality=inp['quality'] if method=='external' else None\n"
                                       "        if method=='segmented_amplitude':\n"
                                       '            from pystamps.quality.segmented import '
                                       'segmented_amplitude_quality\n'
                                       '            '
                                       "q=segmented_amplitude_quality(inp['amplitude'],project.network.acquisitions.dates,window_epochs=args.amplitude_window_epochs,\n"
                                       '                '
                                       'log_shift=args.amplitude_log_shift,outlier_sigma=args.amplitude_outlier_sigma,min_segment=args.amplitude_min_segment,work_bytes=budget.work_bytes)\n'
                                       '            quality=q.quality; '
                                       'options.update(epoch_valid=q.valid,amplitude_break_count=q.break_count,quality_source=method)\n'
                                       '        # Optional calibrated vectors override the scalar settings; exact '
                                       'axes validated.\n'
                                       "        for k in ('epoch_sigma_rad','ifg_sigma_rad'):\n"
                                       '            if k in inp: options[k]=inp[k]\n'
                                       '        if "point_variance_scale" in inp: '
                                       'options["point_variance_scale"]=inp["point_variance_scale"]\n'
                                       '        '
                                       "output=estimate_gamma_geodetic_arcs(project,inp['rows'],inp['cols'],inp['xy_m'],quality,args.output,\n"
                                       '                 config=cfg,budget=budget,**options)\n'
                                       "    print(f'[ARC_ESTIMATION_ONLY] {output}')\n"
                                       '    return 0\n',
 'tests/test_v2_s10_augmentation.py': 'import argparse\n'
                                      'from dataclasses import asdict\n'
                                      'import json\n'
                                      'from pathlib import Path\n'
                                      'import h5py\n'
                                      'import numpy as np\n'
                                      'import pytest\n'
                                      'from pystamps.network.augment_control import (graph_report, integer_state, '
                                      'candidate_consistent,\n'
                                      '    augment_copy, validate_augmentation, FIT_FIELDS)\n'
                                      'from pystamps.phase.geodetic_arc import ArcFitConfig, fit_geodetic_arc\n'
                                      'from pystamps.estimation.stochastic import MaskWhitening\n'
                                      'from pystamps.runtime.resources import ResourceBudget\n'
                                      '\n'
                                      '\n'
                                      'def make_arcs(path, *, conflict=False, missing=False):\n'
                                      '    n,t=6,12\n'
                                      '    rng=np.random.default_rng(42)\n'
                                      '    h=np.broadcast_to(rng.uniform(-.2,.2,t),(n,t)).copy(); '
                                      'v=rng.uniform(-.5,.5,t)\n'
                                      '    heights=np.array([0.,1.,-1.,2.,-2.,3.]); '
                                      'velocities=np.array([0.,1.,2.,3.,4.,5.])\n'
                                      '    unwrapped=h*heights[:,None]+v*velocities[:,None]\n'
                                      '    node=(unwrapped+np.pi)%(2*np.pi)-np.pi\n'
                                      '    if missing: node[0,0]=np.nan; node[1,0]=np.nan; node[2,0]=np.nan\n'
                                      '    '
                                      'cfg=ArcFitConfig(10,.5,20,1,5,min_observations=8,min_coherence=.9,min_objective_gap=.01,max_seeds=16)\n'
                                      '    Q=np.eye(t)*.04\n'
                                      '    xy=np.array([[0,0],[0,10],[10,0],[20,0],[20,10],[30,0]],float)\n'
                                      '    e=np.array([[0,1],[0,2],[1,2],[2,3],[3,4],[3,5],[4,5]])\n'
                                      '    white=MaskWhitening(2*Q)\n'
                                      '    fits=[]\n'
                                      '    for u,w in e:\n'
                                      '        raw=node[w]-node[u]\n'
                                      '        '
                                      'f=fit_geodetic_arc((raw+np.pi)%(2*np.pi)-np.pi,h[u],h[w],v,white,cfg)\n'
                                      '        assert f.status==0; fits.append(f)\n'
                                      "    with h5py.File(path,'w') as f:\n"
                                      '        '
                                      "f.attrs.update(schema='pystamps.geodetic_arcs.v1',reference_point_id=0,accepted_arc_count=len(e),**asdict(cfg))\n"
                                      '        for k,a in '
                                      "{'point_ids':np.arange(n),'xy_m':xy,'quality':np.ones(n),'edges':e,'node_wrapped_phase_rad':node,\n"
                                      '            '
                                      "'height_coefficient_rad_per_m':h,'velocity_coefficient_rad_per_mm_yr':v,'point_ifg_covariance_rad2':Q,'point_variance_scale':np.ones(n)}.items(): "
                                      'f[k]=a\n'
                                      '        for k,attr in FIT_FIELDS.items(): '
                                      'f[k]=np.asarray([getattr(fit,attr) for fit in fits])\n'
                                      '        if conflict:\n'
                                      "            f['arc_unwrapped_rad'][4,2]+=2*np.pi; "
                                      "f['arc_integers'][4,2]+=1\n"
                                      '    return e\n'
                                      '\n'
                                      '\n'
                                      'def test_bridge_repair_atomic_preserves_inputs(tmp_path):\n'
                                      "    src=tmp_path/'original.h5'; dst=tmp_path/'augmented.h5'; "
                                      'e=make_arcs(src)\n'
                                      '    before=src.read_bytes()\n'
                                      '    '
                                      'r=augment_copy(src,dst,max_arc_m=40,budget=ResourceBudget(2,128*1024**2))\n'
                                      '    assert src.read_bytes()==before\n'
                                      "    assert r['before']['reference_block']==3 and "
                                      "r['after']['reference_block']==6\n"
                                      "    assert len(r['added_edges'])==1 and r['after']['bridges']==0\n"
                                      '    with h5py.File(src) as a,h5py.File(dst) as b:\n'
                                      "        assert set(a)==set(b); assert b.attrs['reference_point_id']==0\n"
                                      "        assert b.attrs['accepted_arc_count']==8\n"
                                      '        for k in a:\n'
                                      '            np.testing.assert_array_equal(a[k][:],b[k][:len(a[k])])\n'
                                      '        assert '
                                      "json.loads(b.attrs['augmentation_report'])==json.loads(json.dumps(r))\n"
                                      '    with pytest.raises(FileExistsError): '
                                      'augment_copy(src,dst,max_arc_m=40,budget=ResourceBudget(1,128*1024**2))\n'
                                      '\n'
                                      '\n'
                                      'def test_conflicting_components_and_missing_data(tmp_path):\n'
                                      '    for name,kwargs,reason in '
                                      "[('conflict',{'conflict':True},'existing_component_conflict'),('missing',{'missing':True},'incomplete_observation')]:\n"
                                      "        a=tmp_path/(name+'.h5'); b=tmp_path/(name+'_out.h5'); "
                                      'make_arcs(a,**kwargs)\n'
                                      '        '
                                      'r=augment_copy(a,b,max_arc_m=40,budget=ResourceBudget(1,128*1024**2))\n'
                                      "        assert r['search'][reason]>0 and not r['added_edges']\n"
                                      "        assert r['after']['reference_block']==3\n"
                                      '\n'
                                      '\n'
                                      'def test_limits_and_cli(tmp_path):\n'
                                      '    from pystamps.workflows.geodetic_cli import '
                                      'register_geodetic_commands, OPTIONS\n'
                                      "    assert 'augmentation_method' in OPTIONS\n"
                                      '    p=argparse.ArgumentParser(); subs=p.add_subparsers(); '
                                      'register_geodetic_commands(subs)\n'
                                      "    assert '--augmentation-method' in "
                                      "subs.choices['geodetic-arcs'].format_help()\n"
                                      '    with pytest.raises(ValueError): '
                                      "validate_augmentation('bridge_repair',501,100)\n"
                                      "    a=tmp_path/'a.h5'; b=tmp_path/'b.h5'; make_arcs(a)\n"
                                      "    with pytest.raises(ValueError,match='selected control'): "
                                      'augment_copy(a,b,max_arc_m=40,max_points=5,budget=ResourceBudget(1,128*1024**2))\n'
                                      '    assert not b.exists()\n'
                                      '    with pytest.raises(MemoryError): '
                                      'augment_copy(a,b,max_arc_m=40,budget=ResourceBudget(1,1024))\n'
                                      '    assert not b.exists()\n'
                                      '\n'
                                      '\n'
                                      'def test_augmentation_in_arc_workflow(tmp_path,monkeypatch):\n'
                                      '    from test_v2_geodetic import _synthetic_project\n'
                                      '    from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                                      '    from pystamps.network.control import ControlNetwork\n'
                                      '    from pystamps.workflows import geodetic_arcs\n'
                                      '    p=_synthetic_project(tmp_path)\n'
                                      '    rows=np.array([1,2,3,4,5,6]); cols=np.ones(6,dtype=int)\n'
                                      '    xy=np.array([[0,0],[0,10],[10,0],[20,0],[20,10],[30,0]],float)\n'
                                      '    e=np.array([[0,1],[0,2],[1,2],[2,3],[3,4],[3,5],[4,5]])\n'
                                      "    monkeypatch.setattr(geodetic_arcs,'build_control_network',lambda "
                                      '*a,**kw: ControlNetwork(np.arange(6),xy,e,np.zeros(6,dtype=int),1))\n'
                                      '    '
                                      'geom=GammaArcGeometry.from_project(p,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)\n'
                                      '    for j,f in enumerate(p.source.interferograms):\n'
                                      '        z=np.ones((10,4),dtype=np.complex64); '
                                      'z[rows,cols]=np.exp(1j*(geom.height_column(j)*np.arange(6)*.2+geom.velocity_rad_per_mm_yr[j]*np.arange(6)*.5)); '
                                      "z.astype('>c8').tofile(f.diff)\n"
                                      '    '
                                      "kw=dict(config=ArcFitConfig(8,.5,20,1,5,min_observations=8,max_seeds=24,min_objective_gap=.01),cell_m=100,reference_point_id=0,max_arc_m=40,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True,epoch_sigma_rad=.05,ifg_sigma_rad=.05,xy_crs='EPSG:32650',budget=ResourceBudget(1,128*1024**2))\n"
                                      '    '
                                      "a=geodetic_arcs.estimate_gamma_geodetic_arcs(p,rows,cols,xy,np.ones(6),tmp_path/'a.h5',**kw)\n"
                                      '    '
                                      "b=geodetic_arcs.estimate_gamma_geodetic_arcs(p,rows,cols,xy,np.ones(6),tmp_path/'b.h5',augmentation_method='bridge_repair',**kw)\n"
                                      '    with h5py.File(a) as old,h5py.File(b) as new:\n'
                                      "        assert 'augmentation_report' not in old.attrs\n"
                                      '        assert '
                                      "json.loads(new.attrs['augmentation_report'])['after']['reference_block']==6\n"
                                      '        for k in old: '
                                      'np.testing.assert_array_equal(old[k][:],new[k][:len(old[k])])\n',
 'docs/V2_S10_AUGMENTATION.md': '# S10 — bounded small-control-network bridge repair\n'
                                '\n'
                                'The Aletsch real-data smoke test on `700f7ed` retained 11 of 87 selected\n'
                                "controls. The accepted graph's reference component had 45 nodes, but a\n"
                                'single bridge separated its 11-node and 34-node redundant subgraphs. An\n'
                                'additional 329.9 m accepted arc closed the bridge and restored all 45\n'
                                'nodes under the original reference, phase model, quality and bridge policy.\n'
                                '30/30 IFGs remained accepted. This is a network recovery result, not an\n'
                                'independent displacement-accuracy test.\n'
                                '\n'
                                '## Optional workflow configuration\n'
                                '\n'
                                '```yaml\n'
                                'geodetic:\n'
                                "  augmentation_method: bridge_repair  # 'off' is the default\n"
                                '  augmentation_max_points: 500       # hard implementation limit <=500\n'
                                '  augmentation_max_attempts: 1500\n'
                                '```\n'
                                '\n'
                                'The `arcs.estimate` task first runs the unmodified initial arc estimator,\n'
                                'then augments its unpublished HDF5 output before atomic publication. It\n'
                                'never changes selected point IDs, reference, original arc status/parameters,\n'
                                'variance scales, physical coefficients or any acceptance thresholds. All\n'
                                'added arcs use the configured maximum arc length. Search prioritizes the\n'
                                'reference component, then its neighbors; only untested pairs between\n'
                                'initial bridge-free blocks are considered. Complete candidate IFG support\n'
                                'and agreement with existing integer potentials are mandatory. Previously\n'
                                'inconsistent components are excluded, not silently repaired. The S02\n'
                                'solver and bridge policy still govern the final datum connection. This is\n'
                                'a greedy augmentation, not a global network-design optimum. The topology\n'
                                'report uses locally accepted arcs; downstream temporal and spatial\n'
                                'acceptance may be more restrictive. A capped search is reported and any\n'
                                'added arcs have already passed the same checks.\n'
                                '\n'
                                '`augmentation_report` records before/after component sizes, bridge-free\n'
                                'block sizes, candidate counts, skipped/rejected reasons, added edge indices\n'
                                'and initial inconsistent point-IFG count. `augmentation_original_arc_count`\n'
                                'identifies the unmodified prefix of the arc table. `component_labels` and\n'
                                '`initial_components` retain the original graph provenance. An enabled repair\n'
                                'that exceeds the selected point cap or workspace budget fails before\n'
                                'publication. This small-network implementation is not intended for millions\n'
                                'of controls; scalable partitioned augmentation is separate work.\n'
                                '\n'
                                '`pystamps.network.augment_control.augment_copy` provides a safe replay on an\n'
                                'existing unaugmented S01 product, without reading SAR again. It publishes\n'
                                'only a distinct output after successful repair. Rerunning the workflow with\n'
                                'the option enabled uses ordinary task receipts and output protection.\n'
                                '\n'
                                'For Aletsch, 42 controls outside the reference component remain unresolved;\n'
                                'in particular a non-reference inconsistent component caused many candidate\n'
                                'arcs to be skipped. Recovering those points requires an independently\n'
                                'checked integer-network and model strategy, not relaxed coherence limits.\n'}

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def dirty_paths():
    return set(git('diff','--name-only','HEAD').splitlines())|set(git('diff','--cached','--name-only').splitlines())


def fnv(s):
    h=2166136261
    for c in s: h=((h^ord(c))*16777619)&0xffffffff
    return len(s),h


def migrate(root):
    writes={}
    for path,expected in EXPECTED.items():
        p=root/path; s=p.read_text(encoding='utf-8').rstrip()+'\n'
        if fnv(s)!=expected: raise RuntimeError(f'base file mismatch: {path}')
        if path in FILES: writes[path]=FILES[path]
        else:
            anchor='geodetic:\n  parallel_backend: serial  # serial | threads | auto\n'
            if s.count(anchor)!=1: raise RuntimeError('missing YAML anchor')
            writes[path]=s.replace(anchor,anchor+'  augmentation_method: "off"  # off | bridge_repair (small control networks only)\n  augmentation_max_points: 500\n  augmentation_max_attempts: 1500\n',1)
    for path,s in FILES.items():
        if path not in EXPECTED:
            if (root/path).exists(): raise RuntimeError(f'refusing to overwrite {path}')
            writes[path]=s
    for path,s in writes.items():
        if path.endswith('.py'): ast.parse(s,filename=path)
    import yaml
    raw=yaml.safe_load(writes[YAML]); assert raw['geodetic']['augmentation_method']=='off'
    for path,s in writes.items():
        p=root/path; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(s.rstrip()+'\n',encoding='utf-8')
    print('[MIGRATED]',len(writes),'files',flush=True)
    return set(writes)


def run_logged(cmd,log,env):
    print('\n[RUN]',' '.join(map(str,cmd)),flush=True)
    with log.open('w',encoding='utf-8') as out, subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) as proc:
        for line in proc.stdout: print(line,end='',flush=True); out.write(line)
        if proc.wait(): raise RuntimeError(f'command failed; log: {log}')


REPLAY=r'''
import json,sys
from pathlib import Path
import h5py,numpy as np,yaml
from pystamps.network.augment_control import augment_copy
from pystamps.runtime.resources import ResourceBudget
root=Path(sys.argv[1]); prior=Path(sys.argv[2]); output=Path(sys.argv[3]); cfg=yaml.safe_load((root/'pystamps.yaml').read_text())
report=augment_copy(root/'work/research/geodetic_arcs.h5',output,max_arc_m=float(cfg['geodetic']['max_arc_m']),budget=ResourceBudget.detect(cpu_threads=8,work_bytes=2048*1024**2),max_points=500,max_attempts=1500)
assert report['before']['reference_block']==11 and report['after']['reference_block']==45 and len(report['added_edges'])==1,report
with h5py.File(prior/'geodetic_arcs.h5') as a,h5py.File(output) as b:
    assert set(a)==set(b)
    assert a.attrs['reference_point_id']==b.attrs['reference_point_id']==21
    assert a.attrs['accepted_arc_count']==b.attrs['accepted_arc_count']==246
    for k in a:
        x,y=a[k][:],b[k][:]
        if x.dtype.kind in 'fc': np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10,equal_nan=True,err_msg=k)
        else: np.testing.assert_array_equal(x,y,err_msg=k)
with h5py.File(prior/'geodetic_network.h5') as f:
    assert f.attrs['estimable_point_count']==45 and f.attrs['accepted_ifg_count']==30
with h5py.File(prior/'geodetic_aps.h5') as f:
    assert int(np.isfinite(f['deformation_model_parameters_mm'][:,0]).sum())==45
print('[PASS ALETSCH REPLAY] identical repaired arc product (numeric tolerance 1e-10); prior verified downstream outputs: 45 points, 30 IFGs. No new downstream inversion run.')
'''


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true'); ap.add_argument('--resume',action='store_true')
    ap.add_argument('--verify-aletsch',action='store_true',help='replay the real arc augmentation and compare all datasets against the previous experiment')
    ap.add_argument('--aletsch-root',type=Path,default=Path.home()/'software/pystamps-v2-validation/aletsch_700f7ed_20261215-203526')
    ap.add_argument('--repair-root',type=Path,default=None)
    a=ap.parse_args(); os.environ.update(GIT_PAGER='cat',PAGER='cat')
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE): raise RuntimeError(f'expected {BRANCH} at {BASE}')
    allowed=set(FILES)|{YAML}; dirty=dirty_paths()-{VERSION}
    # Resume only the expected staged/tracked migration and any new files.
    if a.resume:
        if dirty-allowed or not (root/MARKER).is_file() or not all((root/p).is_file() for p in allowed): raise RuntimeError('unexpected changes or incomplete migration')
        for p,s in FILES.items():
            if (root/p).read_text(encoding='utf-8').rstrip()!=s.rstrip(): raise RuntimeError(f'resume content mismatch: {p}')
        changed=allowed
    else:
        if dirty or git('diff','--cached','--name-only'): raise RuntimeError(f'clean tree/index required except unstaged generated version: {sorted(dirty)}')
        changed=migrate(root)
    logs=root.parent/('pystamps-v2-s10-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    env=os.environ.copy(); env.update(PYSTAMPS_TEST_PYTHON=sys.executable,PYO3_PYTHON=sys.executable,PYSTAMPS_REQUIRE_NATIVE_KS='1',PYSTAMPS_REQUIRE_NATIVE_GEODETIC='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(root)+os.pathsep+env.get('PYTHONPATH',''))
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s10_augmentation.py','-v'],logs/'augmentation-tests.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s10-test-') as tmp:
        cfg=Path(tmp)/'pystamps.yaml'; run_logged([sys.executable,'-m','pystamps.cli','-g',str(cfg)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(cfg),'--plan'],logs/'production-plan.log',env)
        cfg.write_text('application: {workflow: geodetic-psi}\ngeodetic: {augmentation_method: bridge_repair, augmentation_max_points: 500, augmentation_max_attempts: 1500}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(cfg),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-arcs','--help'],logs/'arcs-help.log',env)
    if a.verify_aletsch:
        prior=a.repair_root or a.aletsch_root/'network_repair_20261215-211341'
        run_logged([sys.executable,'-c',REPLAY,str(a.aletsch_root.expanduser()),str(prior.expanduser()),str(logs/'aletsch_replay_arcs.h5')],logs/'aletsch-replay.log',env)
    else: print('[NOT RUN] real Aletsch replay; pass --verify-aletsch to compare previous repair',flush=True)
    if dirty_paths()-changed-{VERSION} or git('diff','--name-only','--',*sorted(changed)) or set(git('diff','--cached','--name-only').splitlines())!=changed: raise RuntimeError('unexpected source changes after staging')
    run_logged(['git','diff','--cached','--check'],logs/'final-diff-check.log',env)
    print('[PASS] Python and configuration regressions; no Rust source changes or rebuild required; logs:',logs,flush=True)
    if a.push:
        subprocess.run(['git','--no-pager','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','feat: add optional bounded control network bridge augmentation'],check=True)
        commit=git('rev-parse','--short','HEAD'); print('[COMMITTED]',commit,flush=True)
        p=subprocess.run(['git','push','origin',BRANCH],check=False)
        if p.returncode:
            print(f'[PUSH_PENDING] Local commit {commit} is intact; retry git push origin {BRANCH}',flush=True); raise SystemExit(p.returncode)
        print('[PUSHED]',commit,flush=True)
    else: print('[READY] staged changes; no commit/push requested',flush=True)
    print('[NEXT] resolve remaining disconnected/conflicting component diagnostics and validate deterministically corrected RSLC for DS; no release or main merge',flush=True)

if __name__=='__main__': main()
