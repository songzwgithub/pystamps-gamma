#!/usr/bin/env python3
"""R65: conservative gauge-separated LOS products, using R60 observations and R64 offsets.
No APS, no integer modification, no averaging conflicting Direct/Linked branches.
"""
import argparse,itertools,json,time,sys,csv
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
MODES=('total','corrected')
def emit(tag,r):print('['+tag+']',json.dumps(r,allow_nan=False),flush=True)
def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
def stat(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    return dict(n=len(x),rms=rms(x),p95_abs=float(np.quantile(abs(x),.95))) if len(x) else dict(n=0)
def time_basis(dates):
    d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates.astype('U8')])
    t=(d-d[0]).astype(float)/365.2425
    w=t-t.mean();w/=w@w
    A=np.column_stack([np.ones(len(t)),t,np.sin(2*np.pi*t),np.cos(2*np.pi*t)])
    assert np.linalg.matrix_rank(A)==4
    return w,np.linalg.pinv(A)[1]
def quality(a,w):
    x=a['corrected'][0]-a['corrected'][1]
    return rms(x),abs(float(x@w))
def qualified(a,w,kind):
    s,v=quality(a,w)
    return s<=2.5 and v<=1.5
def compatible(a,b,kind,cycle):
    t=a['total']-b['total'];c=a['corrected']-b['corrected']
    if kind==0:return rms(t)<=.25 and np.max(abs(t))<=1 and rms(c)<=1 and np.max(abs(c))<=3
    return rms(c)<=2 and np.max(abs(t))<=.4*cycle and np.max(abs(c))<=.4*cycle
def consistent(oo,kind,cycle):
    return all(compatible(a,b,kind,cycle) for a,b in itertools.combinations(oo,2))
def pick(oo,w):
    c=np.stack([a['corrected'] for a in oo]);med=np.median(c,axis=0)
    return min(oo,key=lambda a:(rms(a['corrected']-med),quality(a,w),a['v'],a['i']))
def branch(oo,w,kind,cycle):
    # Do not hide contradictory copies by quality-filtering first.
    if not oo:return None,'absent'
    if not consistent(oo,kind,cycle):return None,'within_rep_conflict'
    valid=[a for a in oo if qualified(a,w,kind)]
    if not valid:return None,'support_disagreement'
    return pick(valid,w),'valid'
def proposal_id(a):return (*a['v'],a['i'])
def choose(oo,w,kind,cycle,proposals):
    d=[a for a in oo if a['v'][0]=='direct'];l=[a for a in oo if a['v'][0]=='linked']
    # A proposed Linked occurrence is quarantined, never numerically modified.
    bad=[a for a in l if proposal_id(a) in proposals]
    ll=[a for a in l if proposal_id(a) not in proposals]
    D,ds=branch(d,w,kind,cycle);L,ls=branch(ll,w,kind,cycle)
    if bad:
        if kind==0 and D is not None and L is not None and consistent(d+ll,kind,cycle) and len({a['v'][1] for a in d if qualified(a,w,kind)})>=2:
            return D,'ps_direct_witness_excludes_integer_copy',D,L,ds,ls
        return None,'integer_proposal_unresolved',D,L,ds,ls
    if D is not None and L is not None:
        if not consistent(d+ll,kind,cycle):return None,'cross_rep_conflict',D,L,ds,ls
        # Prefer actual Direct copy for PS, otherwise choose by support agreement.
        v=D if kind==0 else min((D,L),key=lambda a:(quality(a,w),a['v'],a['i']))
        return v,'joint_agree',D,L,ds,ls
    if D is not None and ls=='absent':return D,'direct_only',D,L,ds,ls
    if L is not None and ds=='absent':return L,'linked_only',D,L,ds,ls
    return None,'branch_conflict_or_quality',D,L,ds,ls
def consolidate(obs,lab,off,w,cycle,proposals):
    rows=[]
    for key,oo in sorted(obs.items()):
        by=defaultdict(list)
        for a in oo:
            v=a['v'];by[lab[v]].append(dict(a,**{m:a[m]+off[v][m] for m in MODES}))
        for g,items in sorted(by.items()):
            v,status,d,l,ds,ls=choose(items,w,key[2],cycle,proposals)
            rows.append(dict(key=key,gauge=g,gauge_count=len(by),copies=len(items),selected=v,status=status,direct=d,linked=l,direct_status=ds,linked_status=ls))
    # Select dominant gauge by accepted PS coverage, not arbitrary vertex number.
    ps=Counter(r['gauge'] for r in rows if r['key'][2]==0 and r['selected'] is not None)
    n=Counter(r['gauge'] for r in rows if r['selected'] is not None)
    main=min(n,key=lambda g:(-ps[g],-n[g],g)) if n else -1
    return rows,main
def load(a,site):
    import h5py
    with np.load(a.r64/f'site_{site}_native_gauge.npz',allow_pickle=False) as z:
        vs=[(str(r),int(t),int(f)) for r,t,f in zip(z['vertex_rep'],z['vertex_tile'],z['vertex_ref'])]
        lab=dict(zip(vs,map(int,z['gauge_component'])))
        off={v:{m:z[m+'_offset_mm'][i] for m in MODES} for i,v in enumerate(vs)}
        dates=z['dates'].astype('S8')
    with np.load(a.r64/f'site_{site}_integer_proposals.npz',allow_pickle=False) as z:
        assert np.array_equal(z['dates'],dates)
        props={(str(r),int(t),int(f),int(i)):tuple(map(int,k)) for r,t,f,i,k in zip(z['source_rep'],z['source_tile'],z['source_ref'],z['source_index'],z['radar_xy_kind'])}
        cycle=float(z['cycle_mm'])
    obs=defaultdict(list);xy={};seen_proposals=set()
    if not a.radar_only:
        sys.path.insert(0,str(a.repo))
        from pystamps.measurement import solver
    for j in range(4):
        tile=a.source/f'site_{site}_tile_{j}'
        with h5py.File(tile/'physical.h5','r') as h:
            assert np.array_equal(h['dates'][:].astype('S8'),dates)
            assert np.isclose(abs(float(h.attrs['los_factor_mm_per_rad']))*2*np.pi,cycle)
            rad=h['radar_xy'][:]
            assert np.all(rad==np.rint(rad))
            coords=None
            if not a.radar_only:
                archive=tile/'native/observations.h5'
                if j==0 and not archive.is_file():archive=a.root/f'hengshui_r53_realdata_20261219_110559/baseline_{site}/observations.h5'
                assert archive.is_file(),archive
                ax,q=solver.load_nodes(archive)
                assert np.array_equal(q['rad'],rad) and np.array_equal(ax.dates.astype('S8'),dates)
                coords=np.asarray(q['xy'],float).copy();assert coords.shape==rad.shape and np.isfinite(coords).all()
                native_kind=np.asarray(q['kind']).copy()
                del ax,q
            for rep in ('direct','linked'):
                g=h[rep];kind=g['kind'][:];ref=g['reference_index'][:];total=g['total_los_mm'][:];corr=g['M1']['conditional_height_corrected_los_mm'][:]
                if coords is not None:assert np.array_equal(native_kind,kind)
                assert total.shape==corr.shape==(len(rad),2,len(dates))
                valid=g['candidate'][:].astype(bool)&(ref>=0)&(ref!=np.arange(len(ref)))
                valid &=np.isfinite(total).all((1,2))&np.isfinite(corr).all((1,2))
                for i in np.flatnonzero(valid):
                    k=tuple(map(int,rad[i]))+(int(kind[i]),);v=(rep,j,int(ref[i]))
                    assert v in lab,v
                    o=dict(v=v,i=int(i),total=total[i].astype(float),corrected=corr[i].astype(float))
                    if proposal_id(o) in props:
                        assert props[proposal_id(o)]==k
                        seen_proposals.add(proposal_id(o))
                    obs[k].append(o)
                    if coords is not None:
                        if k in xy:assert np.linalg.norm(xy[k]-coords[i])<=.5,(k,xy[k],coords[i])
                        else:xy[k]=coords[i]
    assert seen_proposals==set(props)
    return obs,lab,off,dates,cycle,props,xy
def write_h5(path,rows,dates,main,xy,w,wh):
    import h5py
    T=len(dates);n=len(rows)
    with h5py.File(path,'x') as h:
        h.attrs.update(status='provisional_pre_APS_relative_LOS',main_gauge=main,
                        units='mm',xy_status='native_xy_m' if xy else 'radar_only',
                        integer_proposals='excluded_copy_not_modified',rate_definition='OLS on conditional height-corrected LOS; seasonal rate includes annual terms')
        h.create_dataset('dates',data=dates)
        h.create_dataset('radar_xy_kind',data=np.array([r['key'] for r in rows],int).reshape(-1,3))
        for k in ('gauge','gauge_count','copies'):h.create_dataset(k,data=np.array([r[k] for r in rows],int))
        for k in ('status','direct_status','linked_status'):h.create_dataset(k,data=np.array([r[k] for r in rows],dtype='S48'))
        if xy:h.create_dataset('xy_m',data=np.stack([xy[r['key']] for r in rows]))
        for name in ('selected','direct','linked'):
            g=h.create_group(name);vv=[r[name] for r in rows]
            valid=np.array([v is not None for v in vv],bool)
            g.create_dataset('valid',data=valid)
            g.create_dataset('source_rep',data=np.array([v['v'][0] if v else '' for v in vv],dtype='S6'))
            for k,j in [('source_tile',1),('source_ref',2)]:
                g.create_dataset(k,data=np.array([v['v'][j] if v else -1 for v in vv],int))
            g.create_dataset('source_index',data=np.array([v['i'] if v else -1 for v in vv],int))
            for m in MODES:
                x=np.array([v[m] if v else np.full((2,T),np.nan) for v in vv]).reshape(n,2,T)
                g.create_dataset(m+'_los_mm',data=x,compression='gzip',shuffle=True)
                if m=='corrected':
                    y=x.mean(1)
                    g.create_dataset('los_mm',data=y,compression='gzip',shuffle=True)
                    g.create_dataset('linear_rate_mm_yr',data=y@w)
                    g.create_dataset('annual_adjusted_rate_mm_yr',data=y@wh)
                    g.create_dataset('split_rms_mm',data=np.sqrt(np.mean((x[:,0]-x[:,1])**2,axis=1)))
                    g.create_dataset('split_rate_difference_mm_yr',data=(x[:,0]-x[:,1])@w)
def summarize(rows,main,w):
    accepted=[r for r in rows if r['selected'] is not None]
    mm=[r for r in accepted if r['gauge']==main]
    return dict(physical_keys=len({r['key'] for r in rows}),gauge_rows=len(rows),status=dict(Counter(r['status'] for r in rows)),
                accepted_gauge_rows=len(accepted),accepted_unique_keys=len({r['key'] for r in accepted}),
                main_gauge=main,main_points=len(mm),main_ps=sum(r['key'][2]==0 for r in mm),main_ds=sum(r['key'][2]==1 for r in mm),
                main_split_rms_mm=stat([quality(r['selected'],w)[0] for r in mm]),
                main_rate_split_mm_yr=stat([quality(r['selected'],w)[1] for r in mm]),
                integer_excluded_recovered=sum(r['status']=='ps_direct_witness_excludes_integer_copy' for r in accepted),
                direct_branch_rows=sum(r['direct'] is not None for r in rows),linked_branch_rows=sum(r['linked'] is not None for r in rows))
def selftest():
    dates=np.array(['20180101','20180401','20180701','20181001','20190101','20190401'],dtype='S8')
    w,wh=time_basis(dates);cy=28.;x=np.zeros((2,len(dates)))
    vs=[('direct',0,1),('direct',1,2),('linked',2,3),('linked',3,4)]
    obs={}
    for k in [(1,2,0),(2,3,1),(3,4,0)]:
        oo=[dict(v=v,i=5,total=x.copy(),corrected=x.copy()) for v in vs]
        if k[0]==1:oo[-1]['total'][:,2]+=cy;oo[-1]['corrected'][:,2]+=cy
        if k[0]==2:
            for o in oo[2:]:o['total'][:,2:]+=8;o['corrected'][:,2:]+=8
        obs[k]=oo
    lab={v:0 for v in vs};off={v:{m:np.zeros(len(dates)) for m in MODES} for v in vs}
    # Proposal identity is a unique source occurrence.
    r,main=consolidate({(1,2,0):obs[1,2,0]},lab,off,w,cy,{(*vs[3],5)})
    assert r[0]['status']=='ps_direct_witness_excludes_integer_copy' and main==0
    r,main=consolidate({(2,3,1):obs[2,3,1]},lab,off,w,cy,set())
    assert r[0]['status']=='cross_rep_conflict' and r[0]['selected'] is None and r[0]['direct'] and r[0]['linked']
    lab[vs[3]]=1
    r,main=consolidate({(3,4,0):obs[3,4,0]},lab,off,w,cy,set())
    assert len(r)==2 and all(v['gauge_count']==2 for v in r)
    print('[PASS R65 SELFTEST]',flush=True)
