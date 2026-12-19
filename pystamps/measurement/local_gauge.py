#!/usr/bin/env python3
"""R64: reconstruct native reference graph, audit, and propose PS integer corrections.
Inputs: R60 physical.h5 only. No RSLC reads; no change to R60--R63 products.
Offsets are relative per component. Repair proposals are raw LOS only, not released.
"""
import argparse, itertools, json, time
from collections import defaultdict, Counter, deque
from pathlib import Path
import numpy as np

MODES=('total','corrected')

def emit(tag, row):
    print('['+tag+']',json.dumps(row,allow_nan=False),flush=True)

def stats(a):
    a=np.asarray(a,float).ravel();a=a[np.isfinite(a)]
    if not len(a):return {'n':0}
    return dict(n=len(a),rms=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a))))

def block(k):return (k[0]//16,k[1]//16)
def cohort(k):
    x,y=block(k)
    # Global assignment: all copies of a physical key use the same role.
    h=(x+3*y)%5
    return 0 if h<3 else 1 if h==3 else 2

def rms(a,axis=None):return np.sqrt(np.mean(np.asarray(a)**2,axis=axis))

def load(src,site):
    import h5py
    obs=defaultdict(list); dates=None; factor=None; pairs=None
    for j in range(4):
        with h5py.File(src/f'site_{site}_tile_{j}/physical.h5','r') as h:
            d=h['dates'][:].astype('S8');f=float(h.attrs['los_factor_mm_per_rad'])
            p=h['pairs'][:]
            if dates is None:dates=d;factor=f;pairs=p
            assert np.array_equal(d,dates) and np.array_equal(p,pairs) and np.isclose(f,factor)
            rad=h['radar_xy'][:]; assert np.all(rad==np.rint(rad))
            for rep in ('direct','linked'):
                g=h[rep];m=g['M1'];kind=g['kind'][:];ref=g['reference_index'][:]
                total=g['total_los_mm'][:]; corrected=m['conditional_height_corrected_los_mm'][:]
                assert total.shape==corrected.shape==(len(rad),2,len(dates))
                valid=g['candidate'][:].astype(bool)&(ref>=0)&(ref!=np.arange(len(ref)))
                valid &= np.isfinite(total).all((1,2))&np.isfinite(corrected).all((1,2))
                seen=set()
                for i in np.flatnonzero(valid):
                    k=tuple(map(int,rad[i]))+(int(kind[i]),)
                    assert k not in seen;seen.add(k)
                    r=int(ref[i]);assert 0<=r<len(rad)
                    obs[k].append(dict(v=(rep,j,r),i=int(i),total=total[i].astype(float),
                                       corrected=corrected[i].astype(float)))
    return obs,dates,abs(factor)*2*np.pi

def groups(obs):
    out=defaultdict(list)
    for k,oo in sorted(obs.items()):
        if k[2]!=0:continue
        for a,b in itertools.combinations(sorted(oo,key=lambda v:v['v']),2):
            assert a['v']!=b['v']
            out[a['v'],b['v']].append((k,a,b))
    return out

def difference(rows):
    return {m:np.stack([a[m]-b[m] for k,a,b in rows]) for m in MODES}

def inliers(d,off):
    a=d['total']-off['total'];b=d['corrected']-off['corrected']
    return (rms(a,(1,2))<=.25)&(np.max(abs(a),axis=(1,2))<=1.)&(
        rms(b,(1,2))<=1.)&(np.max(abs(b),axis=(1,2))<=3.)

def evaluate(rows,off,cy):
    if not rows:return dict(nodes=0)
    dd=difference(rows);res={m:dd[m]-off[m] for m in MODES}
    z=res['total']/cy;k=np.rint(z)
    cyc=np.any((abs(k)>=1)&(abs(z-k)<=.1),axis=(1,2))
    match=inliers(dd,off)
    return dict(nodes=len(rows),inlier_nodes=int(match.sum()),inlier_fraction=float(match.mean()),
                cycle_nodes=int(cyc.sum()),total_mm=stats(res['total']),
                corrected_mm=stats(res['corrected']),total_point_rms_mm=stats(rms(res['total'],(1,2))),
                corrected_point_rms_mm=stats(rms(res['corrected'],(1,2))))

def fit_edges(group,cy):
    records=[];accepted=[]
    for (u,v),rows in sorted(group.items()):
        a,b,c=[[r for r in rows if cohort(r[0])==i] for i in range(3)]
        rec=dict(u=list(u),v=list(v),fit=len(a),gate=len(b),audit=len(c),status='insufficient_spatial_support')
        e=dict(u=u,v=v,fit=a,gate=b,audit=c,rec=rec);records.append(e)
        if len(a)<12 or len(b)<4 or len(c)<4 or len({block(r[0]) for r in a})<3:continue
        d=difference(a)
        off={m:np.median(d[m].mean(1),axis=0) for m in MODES}
        ok=inliers(d,off)
        rec['fit_initial_fraction']=float(ok.mean())
        if ok.sum()<12 or ok.mean()<.90:
            rec['status']='fit_conflict';continue
        off={m:np.median(d[m][ok].mean(1),axis=0) for m in MODES}
        rec['fit_result']=evaluate(a,off,cy)
        rec['gate_result']=evaluate(b,off,cy)
        if rec['fit_result']['inlier_fraction']<.90:
            rec['status']='fit_conflict';continue
        if rec['gate_result']['inlier_fraction']<.90:
            rec['status']='gate_conflict';continue
        rec['status']='qualified'
        e.update(off=off,n=int(ok.sum()))
        accepted.append(e)
    return accepted,records

def path_offset(tree,u,v,T):
    q=deque([(u,{m:np.zeros(T) for m in MODES})]);seen={u}
    while q:
        a,off=q.popleft()
        if a==v:return off
        for b,delta in tree[a]:
            if b not in seen:
                seen.add(b);q.append((b,{m:off[m]+delta[m] for m in MODES}))
    return None

def graph(accepted,vertices,T):
    # Maximum support forest; check each additional edge against its existing path.
    # Audit cohort never determines graph topology.
    tree=defaultdict(list);kept=[]
    for e in sorted(accepted,key=lambda e:(-e['n'],e['u'],e['v'])):
        u,v=e['u'],e['v'];p=path_offset(tree,u,v,T)
        if p is None:
            tree[u].append((v,e['off']))
            tree[v].append((u,{m:-e['off'][m] for m in MODES}))
            e['rec']['status']='tree';kept.append(e)
        else:
            r={m:stats(e['off'][m]-p[m]) for m in MODES}
            e['rec']['closure_mm']=r
            if r['total']['rms']<=.25 and r['total']['max_abs']<=1. and r['corrected']['rms']<=.5 and r['corrected']['max_abs']<=2.:
                e['rec']['status']='redundant';kept.append(e)
            else:e['rec']['status']='closure_conflict'
    lab={};off={}
    for v in sorted(vertices):
        if v in lab:continue
        component=len(set(lab.values()))
        q=deque([(v,{m:np.zeros(T) for m in MODES})]);lab[v]=component
        while q:
            a,s=q.popleft();off[a]=s
            for b,d in tree[a]:
                if b not in lab:
                    lab[b]=component;q.append((b,{m:s[m]+d[m] for m in MODES}))
    return lab,off,kept

def signed_integer(delta,cycle):
    k=np.rint(delta/cycle).astype('int64')
    err=delta-k*cycle
    # Exact PS raw solution difference, not just a near-cycle sample.
    if rms(err)>.05 or np.max(abs(err))>.2:return None
    if not np.array_equal(k[0],k[1]) or np.any(k[:,0]):return None
    return k

def repairs(obs,lab,off,cycle):
    counts=Counter();proposal=[];epoch=defaultdict(set)
    for key,oo in sorted(obs.items()):
        if key[2]!=0 or cohort(key)!=2:continue
        by=defaultdict(list)
        for a in oo:
            by[lab[a['v']]].append(dict(a,**{m:a[m]+off[a['v']][m] for m in MODES}))
        for g,items in by.items():
            direct=[a for a in items if a['v'][0]=='direct']
            linked=[a for a in items if a['v'][0]=='linked']
            if not direct or not linked:continue
            counts['audit_mixed_ps']+=1
            if len({a['v'][1] for a in direct})<2:
                counts['insufficient_direct_tiles']+=1;continue
            # All Direct witnesses must agree in both raw and corrected quantities.
            if any(np.max(abs(a['total']-b['total']))>.2 or rms(a['total']-b['total'])>.05
                   or rms(a['corrected']-b['corrected'])>1.
                   for a,b in itertools.combinations(direct,2)):
                counts['direct_disagreement']+=1;continue
            target=np.median(np.stack([a['total'] for a in direct]),axis=0)
            good=[a for a in linked if rms(a['total']-target)<=.05 and np.max(abs(a['total']-target))<=.2]
            for a in linked:
                delta=target-a['total'];k=signed_integer(delta,cycle)
                if k is None:
                    if np.max(abs(delta))>.4*cycle:counts['nonpure_integer_or_split']+=1
                    continue
                if not np.any(k):continue
                counts['exact_integer_candidates']+=1
                if not any(b['v'][1]!=a['v'][1] for b in good):
                    counts['no_agreeing_linked_witness']+=1;continue
                # This proposes a RAW LOS correction, never an M1 or integer-potential update.
                assert rms(a['total']+k*cycle-target)<=.05
                counts['proposed_occurrences']+=1
                proposal.append(dict(key=key,component=g,v=a['v'],i=a['i'],cycles=k,
                                     before=rms(delta),after=rms(delta-k*cycle)))
                for j in np.flatnonzero(k[0]):epoch[int(j)].add(key)
    counts['proposed_unique_ps']=len({r['key'] for r in proposal})
    return proposal,dict(counts),epoch

def run(obs,dates,cycle):
    vertices={o['v'] for oo in obs.values() for o in oo}
    accepted,records=fit_edges(groups(obs),cycle)
    lab,off,kept=graph(accepted,vertices,len(dates))
    counts=Counter()
    for e in records:
        r=e['rec'];counts[r['status']]+=1
        if lab[e['u']]==lab[e['v']]:
            shift={m:off[e['v']][m]-off[e['u']][m] for m in MODES}
            r['graph_audit']=evaluate(e['audit'],shift,cycle)
        if 'off' in e:r['local_audit']=evaluate(e['audit'],e['off'],cycle)
    sizes=Counter(lab.values())
    coverage=Counter();audit_keys=set();audit_bad=set()
    for key,oo in obs.items():
        labels={lab[o['v']] for o in oo}
        coverage[str(key[2])+'_unique']+=1
        if len(labels)==1:coverage[str(key[2])+'_single_gauge']+=1
        else:coverage[str(key[2])+'_multiple_gauges']+=1
        if any(len({o['v'][0] for o in oo if lab[o['v']]==g})==2 for g in labels):
            coverage[str(key[2])+'_both_rep_same_gauge']+=1
    for e in kept:
        shift=off[e['v']]['total']-off[e['u']]['total']
        for key,a,b in e['audit']:
            audit_keys.add(key)
            z=(a['total']-b['total']-shift)/cycle;q=np.rint(z)
            if np.any((abs(q)>=1)&(abs(z-q)<=.1)):audit_bad.add(key)
    prop,qc,epochs=repairs(obs,lab,off,cycle)
    linked_audit=[e['rec']['graph_audit'] for e in kept if e['rec'].get('graph_audit',{}).get('nodes',0)]
    s=dict(vertices=len(vertices),components=len(sizes),largest=max(sizes.values(),default=0),
           kept_edges=len(kept),cycle_count=len(kept)-len(vertices)+len(sizes),
           edges=dict(counts),coverage=dict(coverage),audit_unique_ps=len(audit_keys),audit_unique_cycle_ps=len(audit_bad),audit_pair_nodes=sum(r['nodes'] for r in linked_audit),
           audit_cycle_pair_nodes=sum(r['cycle_nodes'] for r in linked_audit),
           audit_inlier_pair_nodes=sum(r['inlier_nodes'] for r in linked_audit),repairs=qc)
    return s,records,lab,off,prop,epochs

def selftest():
    T=5;cy=28.;obs={}
    vs=[('direct',0,1),('direct',1,2),('linked',2,3),('linked',3,4)]
    keys=[(x*16,y*16,0) for x in range(10) for y in range(10)]
    bad=next(k for k in keys if cohort(k)==2)
    for i,key in enumerate(keys):
        obs[key]=[]
        for j,v in enumerate(vs):
            s=np.array([[0.,1.,2.,3.,4.]]*2)+np.arange(T)*j
            if key==bad and j==3:s[:,2]+=cy
            obs[key].append(dict(v=v,i=i,total=s,corrected=s.copy()))
    s,records,lab,off,p,e=run(obs,np.arange(T),cy)
    assert s['components']==1 and s['cycle_count']==3 and len(p)==1
    assert p[0]['v']==vs[3] and p[0]['cycles'][0,2]==-1 and p[0]['after']<1e-10
    # Without an agreeing Linked witness, no integer correction is proposed.
    obs[bad]=[a for a in obs[bad] if a['v']!=vs[2]]
    assert len(run(obs,np.arange(T),cy)[4])==0
    # Gate rejects a systematic error not seen in fit; audit isn't consulted for fit.
    for key in keys:
        if cohort(key)==1:
            for a in obs[key]:
                if a['v']==vs[3]:a['total'][:,2]+=cy;a['corrected'][:,2]+=cy
    s,_,lab,_,_,_=run(obs,np.arange(T),cy)
    assert lab[vs[3]]!=lab[vs[0]] and s['edges']['gate_conflict']==3
    print('[PASS R64 SELFTEST]',flush=True)

