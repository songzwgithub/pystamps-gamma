#!/usr/bin/env python3
"""Read-only S18A observation/geometry audit. No solver changes."""
import argparse
import itertools
import json
from pathlib import Path
import h5py
import numpy as np


def emit(tag, **kw):
    print(f'[{tag}] {json.dumps(kw, ensure_ascii=False, allow_nan=False)}', flush=True)


def stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {'n': 0}
    return dict(n=int(x.size), median=float(np.median(x)),
                rms=float(np.sqrt(np.mean(x*x))),
                p95_abs=float(np.percentile(np.abs(x), 95)),
                max_abs=float(np.max(np.abs(x))))


def graph(pairs, n):
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError('ifg_pairs must have shape (E,2)')
    if pairs.min() != 0 or pairs.max() != n-1:
        raise ValueError('expected zero-based date indices covering all dates; inspect pairs')
    adj = [[] for _ in range(n)]
    edge = {}
    for k, (a,b) in enumerate(pairs):
        a,b = int(a),int(b)
        if a == b or (a,b) in edge or (b,a) in edge:
            raise ValueError('self-loop or duplicate undirected IFG; inspect pairs')
        adj[a].append((b,k,1)); adj[b].append((a,k,-1))
        edge[a,b] = (k,1); edge[b,a] = (k,-1)
    # A directed edge a->b carries theta[a]-theta[b].
    seen={0}; order=[]; queue=[0]; tree=set()
    for a in queue:
        for b,k,s in adj[a]:
            if b not in seen:
                seen.add(b); queue.append(b); order.append((a,b,k,s)); tree.add(k)
    if len(seen)!=n:
        raise ValueError('disconnected temporal graph')
    cycles=[]
    for a,b,c in itertools.combinations(range(n),3):
        if all(x in edge for x in ((a,b),(b,c),(c,a))):
            cycles.append([edge[a,b],edge[b,c],edge[c,a]])
    return order, [k for k in range(len(pairs)) if k not in tree], cycles


def residuals(z,h,pairs,n,order,chords,triangles):
    valid = np.isfinite(z) & (np.abs(z)>0)
    unit = np.full(z.shape,np.nan+1j*np.nan,dtype=np.complex128)
    np.divide(z,np.abs(z),out=unit,where=valid)
    theta=np.full((n,z.shape[1]),np.nan+1j*np.nan,dtype=np.complex128)
    height=np.full((n,z.shape[1]),np.nan)
    theta[0]=1; height[0]=0
    for a,b,k,s in order:
        u=unit[k] if s==1 else np.conj(unit[k])
        theta[b]=theta[a]*np.conj(u)
        height[b]=height[a]-s*h[k]
    a,b=pairs[chords].T
    f=np.angle(unit[chords]*np.conj(theta[a])*theta[b])
    g=h[chords]-(height[a]-height[b])
    t=[]; tg=[]
    for cyc in triangles:
        u=np.ones(z.shape[1],dtype=np.complex128); v=np.zeros(z.shape[1])
        for k,s in cyc:
            u *= unit[k] if s==1 else np.conj(unit[k]); v += s*h[k]
        t.append(np.angle(u)); tg.append(v)
    return f,g,np.asarray(t).reshape(len(triangles),z.shape[1]),np.asarray(tg).reshape(len(triangles),z.shape[1]),valid


def col_rms(x):
    ok=np.isfinite(x); count=ok.sum(axis=0)
    return np.sqrt(np.divide(np.where(ok,x*x,0).sum(axis=0),count,
                             out=np.full(x.shape[1],np.nan),where=count>0))


def unique_ids(x,name):
    if x.ndim!=1 or np.unique(x).size!=x.size:
        raise ValueError(f'{name}: nonunique or invalid point_id')


def map_ids(source,target):
    order=np.argsort(source); ss=source[order]; pos=np.searchsorted(ss,target)
    safe=np.minimum(pos,len(ss)-1)
    ok=(pos<len(ss)) & (ss[safe]==target)
    return np.where(ok,order[safe],-1)


def run(base, chunk):
    obs=base/'aletsch_s16d_amplitude_v1/observations.h5'
    geo=base/'aletsch_s17_geometry_v1/geometry.npz'
    out=base/'aletsch_s17_solve_v1/point_deformation.h5'
    with h5py.File(obs,'r') as f, np.load(geo,allow_pickle=False) as g, h5py.File(out,'r') as o:
        assert f.attrs['phase_orientation']=='master*conj(slave)'
        ids=f['point_id'][:]; gid=g['point_id']; oid=o['point_id'][:]
        for x,n in [(ids,'obs'),(gid,'geo'),(oid,'out')]: unique_ids(x,n)
        if not np.array_equal(f['dates'][:],o['dates'][:]): raise ValueError('dates differ')
        gi=map_ids(gid,ids); oi=map_ids(oid,ids)
        if np.any(gi<0) or np.any(map_ids(ids,oid)<0): raise ValueError('point_id join failed')
        gv=g['valid'][gi]; present=oi>=0
        st=f['support_type'][:]; quality=np.zeros(len(ids),bool); quality[present]=o['quality'][:][oi[present]]
        if not np.array_equal(st[present],o['support_type'][:][oi[present]]): raise ValueError('support type differs')
        if not np.array_equal(f['radar_xy'][:][present],o['radar_xy'][:][oi[present]]): raise ValueError('radar coordinates differ')
        pairs=f['ifg_pairs'][:]; nd=len(f['dates']); order,chords,tri=graph(pairs,nd)
        emit('INPUT',n_points=len(ids),n_output=len(oid),n_geometry_valid=int(gv.sum()),n_ifg=len(pairs),n_dates=nd,cycle_rank=len(chords),n_triangles=len(tri),role=str(f.attrs.get('role','')),geometry_epoch=str(f.attrs.get('geometry_epoch','')),wavelength_m=float(g['wavelength_m']))
        coeff=g['height_coefficient_rad_per_m']
        if coeff.shape != (len(pairs),len(gid)) or f['raw_complex'].shape != (len(pairs),len(ids)): raise ValueError('array shape mismatch')
        if not np.isfinite(coeff[:,gi[gv]]).all(): raise ValueError('nonfinite geometry coefficient on valid points')
        names=['fundamental_phase_rms_rad','triangle_phase_rms_rad','fundamental_geometry_rms_rad_per_m','triangle_geometry_rms_rad_per_m','valid_ifg_fraction']
        values={k:np.full(len(ids),np.nan) for k in names}
        for start in range(0,len(ids),chunk):
            sl=slice(start,min(start+chunk,len(ids)))
            h=coeff[:,gi[sl]].copy(); h[:,~gv[sl]]=np.nan
            a,b,c,d,valid=residuals(f['raw_complex'][:,sl],h,pairs,nd,order,chords,tri)
            for k,v in zip(names,[col_rms(a),col_rms(c),col_rms(b),col_rms(d),valid.mean(axis=0)]): values[k][sl]=v
        for s in np.unique(st):
            m=st==s
            emit('SUPPORT',support=int(s),input=int(m.sum()),geometry_valid=int((m&gv).sum()),output=int((m&present).sum()),accepted=int((m&quality).sum()),missing_geometry_valid=int((m&gv&~present).sum()),output_geometry_invalid=int((m&present&~gv).sum()))
            for label,mask in [('all',m),('geometry_valid',m&gv),('accepted',m&quality),('rejected_output',m&present&~quality),('missing_output',m&~present)]:
                emit('GROUP',support=int(s),group=label,n=int(mask.sum()),**{k:stats(v[mask]) for k,v in values.items()})
    emit('DONE',note='Internal closure only; not external accuracy or integer correctness. Triangle and fundamental cycle statistics depend on topology.')


def selftest():
    p=np.array([[0,1],[2,1],[0,2],[2,3],[3,0]])
    order,chords,tri=graph(p,4)
    theta=np.array([[0.,0.],[1.2,-2.],[3.1,2.4],[-1.3,1.]])
    h=theta[p[:,0]]-theta[p[:,1]]; z=np.exp(1j*h)
    a,b,c,d,v=residuals(z,h,p,4,order,chords,tri)
    assert max(np.max(np.abs(x)) for x in (a,b,c,d))<1e-12
    z[2,0]*=np.exp(0.7j)
    a,b,c,d,v=residuals(z,h,p,4,order,chords,tri)
    assert np.max(np.abs(c[:,0]))>0.6 and np.max(np.abs(c[:,1]))<1e-12
    z[2,0]=0
    a,b,c,d,v=residuals(z,h,p,4,order,chords,tri)
    assert not v[2,0] and np.isnan(c[:,0]).any()
    emit('PASS_SELFTEST',checks=['directed closure','geometry closure','injected nonclosure','zero amplitude mask'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--base',type=Path,default=Path('/home/s/software/pystamps-v2-validation')); ap.add_argument('--chunk',type=int,default=4096); ap.add_argument('--selftest',action='store_true'); a=ap.parse_args()
    if a.chunk<1: ap.error('--chunk must be positive')
    selftest()
    if not a.selftest: run(a.base,a.chunk)
