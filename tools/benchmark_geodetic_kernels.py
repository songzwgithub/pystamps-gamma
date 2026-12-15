#!/usr/bin/env python3
"""Reproducible S08 synthetic kernel benchmarks (not whole-pipeline speedup).

Run from the repository root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
The baseline GLS implementation is read from the trusted local S07 revision.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import types
import numpy as np
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig,SpatialAPSProjector,predict_epoch
from pystamps.estimation.correlated_network import joint_physical_gls
from pystamps.scatterers.emi import link_emi,link_emi_samples
from pystamps.scatterers.homogeneity import sample_covariance
from pystamps.estimation.sparse_integer import sparse_integer_search


def measure(fn,repeats):
    times=[]
    for _ in range(repeats):
        start=time.perf_counter(); result=fn(); times.append(time.perf_counter()-start)
    return float(np.median(times)),result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-ref',default='5eb7e85'); p.add_argument('--baseline-file',type=Path,help='trusted local S07 GLS source for an isolated benchmark'); p.add_argument('--repeats',type=int,default=3); p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.repeats<1: raise ValueError('positive repetitions required')
    rng=np.random.default_rng(5508); rows=[]
    def record(name,a,b,error,dimensions):
        rows.append(dict(kernel=name,baseline_seconds=a,optimized_seconds=b,speedup=a/b,max_abs_difference=error,dimensions=dimensions))
    # Full cached/uncached prediction including initial weight generation.
    n,nt=500,20; xy=rng.uniform(0,2000,(n,2)); y=rng.normal(size=(nt,n)); good=np.ones(n,bool); cfg=APSConfig(600.,.8,.05,4000.,neighbors=12,min_neighbors=4)
    def aps(cache):
        projector=SpatialAPSProjector(xy,good,xy,xy[0],cfg,reference_index=0,cache_bytes=cache)
        return np.stack([projector.predict(z,good)[0] for z in y])
    a,x=measure(lambda:aps(0),args.repeats); b,z=measure(lambda:aps(64*1024**2),args.repeats)
    np.testing.assert_allclose(x,z,rtol=1e-10,atol=1e-10); record('spatial_aps',a,b,float(np.max(np.abs(x-z))),dict(points=n,epochs=nt,neighbors=12))
    # Load original source from the repository's exact committed baseline.
    source=args.baseline_file.read_text() if args.baseline_file else subprocess.check_output(['git','show',args.baseline_ref+':pystamps/estimation/correlated_network.py'],text=True)
    import sys
    module=types.ModuleType('_s08_benchmark_baseline'); sys.modules[module.__name__]=module; exec(compile(source,'<trusted S07 GLS baseline>','exec'),module.__dict__)
    n,t=1024,245; h=rng.uniform(-.3,.3,(n,t)); v=rng.uniform(-.1,.1,t); R=rng.normal(size=(t,12)); Q=.03*np.eye(t)+.0001*(R@R.T); y=rng.normal(size=(n,t)); y[0]=0.; y[::3,3:9]=np.nan; scales=rng.uniform(.25,4,n)
    def gls(fn): return fn(y,h,v,Q,reference=0,reference_height_m=2.,point_variance_scale=scales)
    a,x=measure(lambda:gls(module.joint_physical_gls),args.repeats); b,z=measure(lambda:gls(joint_physical_gls),args.repeats)
    for name in ('parameters','covariance','reference_noise','marginal_objective'): np.testing.assert_allclose(getattr(x,name),getattr(z,name),rtol=1e-9,atol=1e-9,equal_nan=True)
    np.testing.assert_allclose(x.objective,z.objective,rtol=1e-9,atol=1e-9)
    record('joint_gls',a,b,float(np.nanmax(np.abs(x.parameters-z.parameters))),dict(points=n,ifgs=t,mask_patterns=2))
    n,t,nt=20,245,8; samples=[]
    for _ in range(nt):
        phase=np.exp(1j*rng.normal(size=t)); samples.append(rng.normal(size=(n,t))+1j*rng.normal(size=(n,t))+3*phase[None,:])
    a,x=measure(lambda:[link_emi(sample_covariance(s),regularization=.3) for s in samples],args.repeats)
    b,z=measure(lambda:[link_emi_samples(s,regularization=.3) for s in samples],args.repeats)
    for u,w in zip(x,z):
        assert u.status==w.status; np.testing.assert_allclose(u.phasor,w.phasor,atol=1e-7,equal_nan=True)
        np.testing.assert_allclose(u.dominant_fraction,w.dominant_fraction,atol=1e-12,equal_nan=True)
    error=max(abs(u.dominant_fraction-w.dominant_fraction) for u,w in zip(x,z)); record('emi_sample_gram',a,b,float(error),dict(looks=n,epochs=t,targets=nt))
    try:
        from pystamps.kernels import _stage2_native as native
        kernel=native.sparse_integer_top2_pairs
    except (ImportError,AttributeError):
        print('[SKIP] native integer benchmark: extension not available',flush=True)
    else:
        t=632; R=rng.normal(size=(300,t)); G=np.ascontiguousarray(R.T@R); cross=np.zeros(t); grad=rng.normal(size=t)*4000
        def scan(ix,single,d): return kernel(G,cross,np.ascontiguousarray(ix,dtype=np.int64),np.ascontiguousarray(single),np.ascontiguousarray(d),1.)
        def search(pair_scan=None): return sparse_integer_search(grad,np.diag(G),lambda i:G[:,i],max_cycles=2,max_errors=2,max_hypotheses=4000000,pair_scan=pair_scan)
        a,x=measure(search,args.repeats); b,z=measure(lambda:search(scan),args.repeats)
        assert x.indices==z.indices and x.cycles==z.cycles and x.count==z.count and not x.capped
        np.testing.assert_allclose([x.improvement,x.gap],[z.improvement,z.gap],rtol=1e-10,atol=1e-9)
        record('native_double_integer_scan',a,b,max(abs(x.improvement-z.improvement),abs(x.gap-z.gap)),dict(ifgs=t,hypotheses=x.count))
    result=json.dumps({'scope':'synthetic kernel timing; median wall seconds; no end-to-end equivalence claim','repeats':args.repeats,'results':rows},indent=2)
    print(result)
    if args.output: args.output.write_text(result+'\n',encoding='utf-8')

if __name__=='__main__': main()
