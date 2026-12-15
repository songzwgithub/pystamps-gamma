#!/usr/bin/env python3
"""Reproducible S09 serial/outer-thread kernel benchmark, no external SAR data."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from pystamps.runtime.resources import ResourceBudget
from pystamps.runtime.parallel import ParallelTasks, plan_parallel
from pystamps.estimation.stochastic import MaskWhitening
from pystamps.phase.geodetic_arc import ArcFitConfig, ArcVelocityGrid, fit_geodetic_arc
from pystamps.phase.geodetic_densify import fit_target, wrap
from pystamps.scatterers.multilook_support import link_footprint


def compare(a,b):
    """Check every output of numerical dataclasses, including discrete QC."""
    from dataclasses import fields
    max_diff=0.
    for x,y in zip(a,b,strict=True):
        for f in fields(x):
            v,w=np.asarray(getattr(x,f.name)),np.asarray(getattr(y,f.name))
            if v.dtype.kind in 'fc':
                np.testing.assert_allclose(v,w,rtol=1e-8,atol=1e-7,equal_nan=True,err_msg=f.name)
                ok=np.isfinite(v)&np.isfinite(w)
                if ok.any(): max_diff=max(max_diff,float(np.max(np.abs(v[ok]-w[ok]))))
            else: np.testing.assert_array_equal(v,w,err_msg=f.name)
    return max_diff


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',default='1,2,4,8'); p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--epochs',type=int,default=245); p.add_argument('--arcs',type=int,default=64)
    p.add_argument('--targets',type=int,default=24); p.add_argument('--work-mib',type=int,default=1024)
    p.add_argument('--output'); a=p.parse_args()
    requested=list(dict.fromkeys(int(x) for x in a.workers.split(',')))
    if not requested or min(requested)<1 or min(a.repeats,a.arcs,a.targets,a.work_mib)<1 or a.epochs<12:
        p.error('positive sizes/workers/repeats and at least 12 epochs required')
    requested=[1]+[x for x in requested if x!=1]
    rng=np.random.default_rng(20261215); t=a.epochs; n=a.arcs; nd=a.targets
    h=rng.uniform(-.45,.45,(max(n,nd),t)); v=rng.uniform(-.7,.7,t)
    truth=rng.uniform([-8.,-25.],[8.,25.],(max(n,nd),2)); Q=.02*np.eye(t)+.003*np.ones((t,t))
    obs=wrap(h*truth[:,0,None]+v*truth[:,1,None]); obs[::3,3]=np.nan
    cfg=ArcFitConfig(20.,.5,50.,1.,30.,min_coherence=.85,min_objective_gap=.01,max_seeds=8)
    nh,nv=cfg.grid_sizes(); grid_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t
    phases=np.exp(1j*rng.uniform(-np.pi,np.pi,(nd,1,1,t)))
    amp=rng.uniform(.8,1.2,(nd,2,10,1)); z=(amp*phases+.05*(rng.normal(size=(nd,2,10,t))+1j*rng.normal(size=(nd,2,10,t)))).astype('c8')
    hr=rng.uniform(-.3,.3,t); reference=wrap(rng.uniform(-.1,.1,t)); ah=np.stack([hr+.01*rng.normal(size=t) for _ in range(3)])
    ha=np.array([-2.,1.,3.]); av=np.array([-4.,1.,5.]); ar=ah*ha[:,None]+av[:,None]*v
    raw=wrap(h[:nd]*truth[:nd,0,None]+truth[:nd,1,None]*v+reference); linked=wrap(raw+.01*np.sin(np.arange(t)))
    match=np.ones(t,bool); match[3]=False
    cache_bytes=max(8*t*t+1024,16*1024**2)
    cases=[('arc_fit',n,grid_bytes+256*t+8*t*t),('ds_emi',nd,768*t*t+256*20*t+1024**2),('densify_fit',nd,grid_bytes+256*3*t+8*t*t)]
    results=[]
    for kernel,count,worker_bytes in cases:
        baseline=None; baseline_seconds=None
        configurations=[(1,False)]+[(w,True) for w in requested] if kernel!='ds_emi' else [(w,False) for w in requested]
        for workers,cached in configurations:
            budget=ResourceBudget.detect(cpu_threads=workers,work_bytes=a.work_mib*1024**2)
            plan=plan_parallel(budget,fixed_bytes=cache_bytes+32*1024**2+(ArcVelocityGrid.estimate_bytes(t,cfg) if cached else 0),per_worker_bytes=worker_bytes,min_shared_bytes=1024**2,max_tasks=count,backend='threads')
            elapsed=[]; last=None
            for _ in range(a.repeats):
                white=MaskWhitening(Q,max_bytes=cache_bytes)
                start=time.perf_counter()
                grid=ArcVelocityGrid(v,cfg,work_bytes=ArcVelocityGrid.estimate_bytes(t,cfg)) if cached else None
                if kernel=='arc_fit':
                    def run(i): return fit_geodetic_arc(obs[i],h[i],h[i],v,white,cfg,work_bytes=grid_bytes,velocity_grid=grid)
                elif kernel=='ds_emi':
                    def run(i): return link_footprint(z[i],reference=0,max_ks=1.,min_samples=8,min_support_fraction=.4,backend='python',budget=ResourceBudget(1,worker_bytes))
                else:
                    def run(i): return fit_target(raw[i],linked[i],match,reference,h[i],hr,ar,ah,ha,v,white,cfg,reference_height_m=0.,min_anchors=2,max_mismatch_rad=.2,work_bytes=grid_bytes,velocity_grid=grid)
                with ParallelTasks(plan) as tasks: last=list(tasks.map(run,range(count)))
                elapsed.append(time.perf_counter()-start)
            sec=float(np.median(elapsed))
            if baseline is None: baseline=last; baseline_seconds=sec
            diff=compare(baseline,last)
            record=dict(kernel=kernel,velocity_grid_cached=cached,requested_workers=workers,effective_workers=plan.workers,blas_threads=plan.blas_threads,
                tasks=count,accepted=sum(x.status==0 for x in last),seconds=sec,speedup=baseline_seconds/sec,max_abs_difference=diff)
            results.append(record); print(json.dumps(record),flush=True)
    out=dict(epochs=t,repeats=a.repeats,work_mib=a.work_mib,results=results,scope='synthetic compute kernels only; no GAMMA IO or full workflow')
    if a.output: Path(a.output).write_text(json.dumps(out,indent=2)+'\n')
    return 0

if __name__=='__main__': raise SystemExit(main())
