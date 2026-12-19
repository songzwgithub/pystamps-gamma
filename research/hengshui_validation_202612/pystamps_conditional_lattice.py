#!/usr/bin/env python3
"""Install candidate conditional integer kernel; compare on cached Hengshui arcs.
No raw raster reads, no GNSS fitting, no rectangle processing, no production replacement.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,sys,time,types,zipfile
from pathlib import Path
import h5py,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
KERNEL='"""Conditional Gaussian integer search on a complete acquisition basis.\nExact two-best lattice enumeration when completed; covariance is an explicit prior,\nnot calibrated measurement noise. No automatic fixing or deformation publication.\n"""\nimport numpy as np\nfrom scipy.linalg import cholesky, solve_triangular\nTAU=2*np.pi\n\ndef require(c,m):\n    if not c: raise ValueError(m)\n\ndef wrapped(x): return np.angle(np.exp(1j*np.asarray(x)))\n\ndef covariance(t,hu,hv,f,nonlinear=True):\n    t=np.asarray(t,float);hu=np.asarray(hu,float);hv=np.asarray(hv,float)\n    require(t.ndim==1 and hu.shape==hv.shape==t.shape and np.all(np.diff(t)>0) and np.isfinite(np.r_[t,hu,hv,f]).all() and f!=0,\'geometry/time\')\n    # Proper marginal Gaussian model on total phase (NOT deformation truth).\n    # Explicit, uncalibrated scales in mm, m and years.\n    a=np.diff(t)/f;u=np.diff(hu);v=np.diff(hv);D=np.diff(np.eye(len(t)),axis=0)\n    Q=50.**2*np.outer(a,a)+20.**2*(np.outer(u,u)+np.outer(v,v))+(2./abs(f))**2*(D@D.T)\n    if nonlinear:\n        d=np.sqrt(3)*abs(t[:,None]-t[None,:])/(90/365.2425);K=(6./abs(f))**2*(1+d)*np.exp(-d);Q+=D@K@D.T\n    return (Q+Q.T)*.5\n\ndef search(w,Q,max_states=20000):\n    """Two-best sphere search using lower Cholesky sequential conditionals.\n    No arbitrary integer bounds; finite radius from two feasible seeds. Exhaustion\n    certifies two-best for this SPD Q, not a physical truth or fixed probability.\n    """\n    w=np.asarray(w,float);Q=np.asarray(Q,float);n=len(w)\n    require(w.ndim==1 and n>0 and Q.shape==(n,n) and np.isfinite(w).all() and np.isfinite(Q).all() and np.allclose(Q,Q.T,atol=1e-10) and max_states>=1,\'invalid lattice problem\')\n    L=cholesky(Q,lower=True,check_finite=False);k=np.zeros(n,np.int64);z=np.zeros(n);best=[]\n    def add(kk,score):\n        if any(np.array_equal(kk,x[1]) for x in best):return\n        best.append((float(score),kk.copy()));best.sort(key=lambda x:x[0]);del best[2:]\n    def greedy(pivot=-1,step=0):\n        kk=np.zeros(n,np.int64);zz=np.zeros(n)\n        for i in range(n):\n            mu=L[i,:i]@zz[:i];kk[i]=int(np.rint((mu-w[i])/TAU))+(step if i==pivot else 0);zz[i]=(w[i]+TAU*kk[i]-mu)/L[i,i]\n        return kk,float(zz@zz)\n    kk,c=greedy();add(kk,c)\n    # A finite second seed; other pivots tighten the initial search sphere.\n    for i in range(n):\n        for s in (-1,1):\n            kk,c=greedy(i,s);add(kk,c)\n    visited=0;capped=False\n    def recurse(i,partial):\n        nonlocal visited,capped\n        if capped:return\n        if i==n:add(k,partial);return\n        mu=L[i,:i]@z[:i];center=(mu-w[i])/TAU;tol=1e-10*max(1.,best[1][0]);remaining=best[1][0]+tol-partial\n        if remaining<0:return\n        width=np.sqrt(remaining)*L[i,i]/TAU;lo=int(np.ceil(center-width));hi=int(np.floor(center+width));a=int(np.floor(center));b=a+1\n        while a>=lo or b<=hi:\n            if a>=lo and (b>hi or abs(a-center)<=abs(b-center)):j=a;a-=1\n            else:j=b;b+=1\n            v=(w[i]+TAU*j-mu)/L[i,i];cost=partial+v*v\n            if cost>best[1][0]+1e-10*max(1.,best[1][0]):break\n            if visited>=max_states:capped=True;return\n            visited+=1;k[i]=j;z[i]=v;recurse(i+1,cost)\n            if capped:return\n    recurse(0,0.)\n    # Independently recompute returned objective values.\n    vals=[float(np.sum(solve_triangular(L,w+TAU*x[1],lower=True,check_finite=False)**2)) for x in best];order=np.argsort(vals);vals=np.asarray(vals)[order];ks=np.stack([best[i][1] for i in order]);return dict(k=ks[0],second=ks[1],cost=float(vals[0]),gap=float(vals[1]-vals[0]),complete=not capped,visited=visited,epoch=np.r_[0.,np.cumsum(w+TAU*ks[0])])\n\ndef lift_edges(epoch,raw,pairs):\n    epoch=np.asarray(epoch);raw=np.asarray(raw);pairs=np.asarray(pairs,int);v=epoch[pairs[:,1]]-epoch[pairs[:,0]];k=np.rint((v-raw)/TAU).astype(np.int32);err=float(np.max(abs(v-raw-TAU*k)));require(err<1e-4,\'epoch/edge congruence failed\');return k,err\n\ndef selftest():\n    from itertools import product\n    rng=np.random.default_rng(42)\n    for _ in range(12):\n        n=4;A=rng.normal(size=(n,n));Q=A@A.T+.4*np.eye(n);w=rng.uniform(-np.pi,np.pi,n);r=search(w,Q);grid=np.array(list(product(range(-5,6),repeat=n)));L=cholesky(Q,lower=True);obj=np.sum(solve_triangular(L,(w+TAU*grid).T,lower=True)**2,axis=0);v=np.sort(obj)[:2];assert r[\'complete\'];np.testing.assert_allclose([r[\'cost\'],r[\'cost\']+r[\'gap\']],v,atol=1e-8)\n    r=search(np.array([np.pi]),np.eye(1));assert r[\'complete\'] and r[\'gap\']<1e-10\n    r=search(np.array([1.,2.,3.]),np.eye(3),1);assert not r[\'complete\']\n    ep=np.array([0.,6.9,12.7,-3.]);p=np.array([(i,j) for i in range(4) for j in range(i+1,4)]);raw=wrapped(ep[p[:,1]]-ep[p[:,0]]);k,err=lift_edges(ep,raw,p);assert err<1e-12\n    t=np.arange(20)*12/365.2425;h=np.sin(t*5)*.05;Q=covariance(t,h,h,-4.4);cholesky(Q);r=search(wrapped(np.diff(2*t)),Q);assert r[\'complete\'] and np.all(r[\'k\']==0)\n    return [\'two-best exhaustive parity\',\'exact tie\',\'search cap explicit\',\'redundant edge propagation\',\'proper nonlinear covariance\']\n\ndef adaptive_basis(Q):\n    """Minimum predicted increment variance tree; integer-unimodular change of\n    coordinates, not new independent observations. Orient outwards from epoch 0.\n    """\n    from scipy.sparse.csgraph import minimum_spanning_tree\n    n=len(Q)+1;A=np.tril(np.ones((n,n-1)),k=-1);C=A@Q@A.T\n    v=np.diag(C);V=np.maximum(v[:,None]+v[None,:]-2*C,0.);np.fill_diagonal(V,0.)\n    T=minimum_spanning_tree(V).toarray();G=(T+T.T)>0;seen={0};queue=[0];pairs=[]\n    while queue:\n        u=queue.pop(0)\n        for j in sorted(np.flatnonzero(G[u]),key=lambda j:V[u,j]):\n            if int(j) not in seen:seen.add(int(j));queue.append(int(j));pairs.append((u,int(j)))\n    require(len(pairs)==n-1,\'basis disconnected\');pairs=np.array(pairs,int);M=A[pairs[:,1]]-A[pairs[:,0]]\n    return pairs,M\n\ndef solve(w,Q,max_states=20000,adaptive=True):\n    if not adaptive:return search(w,Q,max_states)\n    w=np.asarray(w,float);pairs,M=adaptive_basis(Q);wt=wrapped(M@w);r=search(wt,M@Q@M.T,max_states)\n    def back(k):\n        y=np.zeros(len(w)+1);val=wt+TAU*k\n        for i,(u,v) in enumerate(pairs):y[v]=y[u]+val[i]\n        kk=np.rint((np.diff(y)-w)/TAU).astype(np.int64);require(np.max(abs(np.diff(y)-w-TAU*kk))<1e-7,\'tree integer transform\');return kk,y\n    k,y=back(r[\'k\']);s,_=back(r[\'second\']);r.update(k=k,second=s,epoch=y,tree=pairs)\n    L=cholesky(Q,lower=True,check_finite=False);cost=lambda k:float(np.sum(solve_triangular(L,w+TAU*k,lower=True,check_finite=False)**2));a,b=cost(k),cost(s);require(abs(a-r[\'cost\'])<1e-6*max(1,a) and abs(b-a-r[\'gap\'])<1e-6*max(1,b),\'basis objective not invariant\');r[\'cost\']=a;r[\'gap\']=max(0.,b-a);return r\n'
BASE=Path.home()/'software/pystamps-v2-validation';REPO=Path.home()/'software/pystamps-gamma-v2'

def req(c,m):
    if not c:raise RuntimeError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stats(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)];return dict(n=int(a.size),median=float(np.median(a)),rms=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.quantile(abs(a),.95))) if a.size else dict(n=0)
def save(f,p):f.tight_layout();f.savefig(p,dpi=160,bbox_inches='tight');plt.close(f);emit('LATTICE_FIGURE',file=str(p))
def time_axis(d):
    d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in np.asarray(d).astype('U8')]);return (d-d[0]).astype(float)/365.2425

def select(e,kind,reason,n,seed):
    rng=np.random.default_rng(seed);code=kind[e].sum(1);out=[]
    for r in (0,4,5,7,9,23):
        for k in (0,1,2):
            ix=np.flatnonzero((reason==r)&(code==k));out.extend(rng.choice(ix,min(n,len(ix)),replace=False).tolist())
    return np.array(sorted(out),int)

def read(a):
    arc=a.base/'hengshui_continuous_backbone_v1/observations.h5';sol=arc.parent/'solve/solutions.h5';req(not (arc.parent/'WORKFLOW_INCOMPLETE').exists() and not (sol.parent/'INCOMPLETE').exists(),'unfinished source')
    with h5py.File(arc,'r') as h,h5py.File(sol,'r') as s:
        req(h.attrs['schema']=='pystamps.measurement.v1' and h.attrs['status']=='complete_observation_migration','archive schema/status');req(s.attrs['schema']=='pystamps.measurement.r2.v1' and s.attrs['status']=='complete_candidate_adjustment' and Path(s.attrs['source']).resolve()==arc.resolve(),'R2 source/schema');g=s['linked'];e=s['catalog/e'][:];rad=s['catalog/rad'][:];xy=s['catalog/xy'][:];kind=s['catalog/kind'][:];occ=s['catalog/occ'][:];reason=g['local_reason'][:];d=h['axis/dates'][:].astype('U8');p=h['axis/pairs'][:];tr=h['axis/train_mask'][:].astype(bool);f=float(h.attrs['los_factor_mm_per_rad']);req(np.array_equal(e,h['legacy_arcs/edges'][:]) and np.array_equal(occ,h['legacy_arcs/catalog_occurrence_index'][:]) and np.array_equal(rad,h['legacy_arcs/radar_xy'][:]) and np.array_equal(kind,h['legacy_arcs/kind'][:]),'node/edge identity');req(np.array_equal(d,s['axis/dates'][:].astype('U8')) and np.array_equal(p,s['axis/pairs'][:]) and np.array_equal(tr,s['axis/train_mask'][:].astype(bool)) and f==float(s.attrs['los_factor_mm_per_rad']),'axis mismatch')
        ids=select(e,kind,reason,a.per_stratum,713);req(len(ids)>0,'no selected arcs');nodes,inv=np.unique(e[ids],return_inverse=True);ee=inv.reshape(-1,2);cat=h['catalog'];oc=occ[nodes];src=cat['source_id'][:][oc];ix=cat['source_index'][:][oc];kk=kind[nodes];paths={tuple(k):v.decode() if isinstance(v,bytes) else str(v) for k,v in zip(cat['source_group_ids'][:],cat['source_group_paths'][:])};ep=np.full((len(nodes),2,len(d)),np.nan+1j*np.nan,complex);he=np.full(ep.shape,np.nan,float);coh=np.full((len(nodes),2,len(p)),np.nan);geom=np.zeros((len(nodes),2));valid=np.zeros((len(nodes),2),bool)
        for key in sorted(paths):
            j=np.flatnonzero((src==key[0])&(kk==key[1]));
            if not len(j):continue
            ui,iv=np.unique(ix[j],return_inverse=True)
            for b in (0,1):
                path=paths[key] if key[1]==0 else paths[key]+'/'+('a' if b==0 else 'b');z=h[path];req(np.array_equal(z['radar_xy'][ui][iv],rad[nodes[j]]),'block identity');ep[j,b]=z['epoch_phasor'][ui][iv];he[j,b]=z['height_epoch_rad_per_m'][ui][iv];coh[j,b]=abs(z['direct_complex'][ui][iv]);valid[j,b]=z['epoch_valid'][ui][iv];
                if key[1]==1:geom[j,b]=z['quality/geometry_bound_rad_50m'][ui][iv]
        ii=g['local_arc_index'][:];lookup={int(x):j for j,x in enumerate(ii)};old=np.full((len(ids),2,int(tr.sum())),np.iinfo(np.int32).min,np.int32);j=np.flatnonzero(reason[ids]==0);loc=np.array([lookup[int(ids[i])] for i in j]);order=np.argsort(loc)
        if len(j):old[j[order]]=g['local_integer_offsets'][loc[order]]
        req(np.isfinite(he).all() and np.isfinite(geom).all(),'invalid geometry')
        return dict(arc=str(arc),solution=str(sol),ids=ids,edges=e[ids],xy=xy[e[ids]].mean(1),kind=kind[e[ids]].sum(1),rad=rad[nodes],nodes=nodes,ee=ee,ep=ep,he=he,coh=coh,geom=geom,valid=valid,reason=reason[ids],old=old,dates=d,pairs=p,train=tr,f=f)

def relative(z,u,v,b,p):
    # Match R2: raw node phase differences, not rewrapped arc angle.
    a=z[u,b]/abs(z[u,b]);c=z[v,b]/abs(z[v,b]);raw=np.angle(c[p[:,1]]*c[p[:,0]].conj())-np.angle(a[p[:,1]]*a[p[:,0]].conj());r=c*a.conj();w=np.angle(r[1:]*r[:-1].conj());return w,raw

def run_real(a,core,q):
    t=time_axis(q['dates']);p=q['pairs'][q['train']];adj=np.flatnonzero(p[:,1]-p[:,0]==1);req(np.array_equal(p[adj],np.column_stack((np.arange(len(t)-1),np.arange(1,len(t))))),'adjacent basis missing');n=len(q['ids']);m=len(t)-1;K=np.full((n,2,2,2,m),np.iinfo(np.int32).min,np.int32);edges=np.full((n,2,2,len(p)),np.iinfo(np.int32).min,np.int32);epochs=np.full((n,2,2,len(t)),np.nan);complete=np.zeros((n,2,2),bool);gap=np.full((n,2,2),np.nan);cost=gap.copy();visited=np.zeros((n,2,2),int);err=gap.copy();old_epoch=np.full((n,2,len(t)),np.nan);eligible=np.zeros(n,bool);split=np.full((n,2),np.nan);rate=split.copy();agreement=np.zeros((n,2),bool);tw=t-t.mean();tw/=tw@tw;start=time.monotonic()
    for i,(u,v) in enumerate(q['ee']):
        if not (q['valid'][[u,v]].all() and np.isfinite(q['ep'][[u,v]]).all() and np.all(abs(q['ep'][[u,v]])>0)):continue
        # Retain geometry constraint; cannot trade geometry for apparent coherence.
        hdelta=q['he'][u]-q['he'][v];edge_delta=hdelta[:,p[:,1]]-hdelta[:,p[:,0]]
        if np.max(50*np.max(abs(edge_delta),axis=1)+q['geom'][u]+q['geom'][v])>.3:continue
        eligible[i]=True
        for b in (0,1):
            w,raw=relative(q['ep'],u,v,b,p)
            if q['reason'][i]==0:
                x=raw+core.TAU*q['old'][i,b];oe=np.r_[0.,np.cumsum(x[adj])];req(np.max(abs(oe[p[:,1]]-oe[p[:,0]]-x))<1e-4,'baseline linked closure');old_epoch[i,b]=oe
            for j in (0,1):
                Q=core.covariance(t,q['he'][u,b],q['he'][v,b],q['f'],bool(j));r=core.solve(w,Q,a.max_states,adaptive=True);K[i,j,b,0]=r['k'];K[i,j,b,1]=r['second'];complete[i,j,b]=r['complete'];gap[i,j,b]=r['gap'];cost[i,j,b]=r['cost'];visited[i,j,b]=r['visited'];epochs[i,j,b]=r['epoch'];edges[i,j,b],err[i,j,b]=core.lift_edges(r['epoch'],raw,p)
        for j in (0,1):
            delta=(epochs[i,j,0]-epochs[i,j,1])*q['f'];split[i,j]=np.sqrt(np.mean(delta**2));rate[i,j]=abs(delta@tw);agreement[i,j]=bool(complete[i,j].all() and split[i,j]<=3 and rate[i,j]<=2 and np.max(abs(delta))<np.pi*abs(q['f']))
        if (i+1)%100==0:emit('LATTICE_PROGRESS',completed=i+1,total=n,seconds=round(time.monotonic()-start,2))
    reports={}
    for j,name in enumerate(('linear','nonlinear')):
        r={};ok=eligible&complete[:,j].all(1);old=ok&(q['reason']==0);d=(epochs[old,j]-old_epoch[old])*q['f'];
        for key in np.unique(q['reason']):
            mask=q['reason']==key;r[str(key)]=dict(sample=int(mask.sum()),eligible=int((mask&eligible).sum()),two_best_complete=int((mask&ok).sum()),split_consistent=int((mask&agreement[:,j]).sum()),split_mm=stats(split[mask&ok,j]),gap=stats(gap[mask&ok,j]))
        reports[name]=dict(by_old_reason=r,complete=int(ok.sum()),split_consistent=int(agreement[:,j].sum()),old_common=int(old.sum()),old_branch_difference_arcs=int(np.any(abs(d)>abs(q['f'])*np.pi,axis=(1,2)).sum()) if len(d) else 0,old_difference_mm=stats(d),visited=stats(visited[eligible,j]),max_edge_congruence_rad=float(np.nanmax(err[:,j])) if eligible.any() else None)
    return dict(K=K,edge_offsets=edges,epochs=epochs,complete=complete,gap=gap,cost=cost,visited=visited,edge_congruence=err,eligible=eligible,split=split,rate=rate,agreement=agreement,old_epoch=old_epoch,reports=reports)

def synthetic(a,c,q):
    rng=np.random.default_rng(20261218);t=time_axis(q['dates']);f=q['f'];valid=np.flatnonzero(q['valid'][q['ee']].all((1,2)));req(len(valid),'no geometry for simulations');rows=[];ex=None
    for scenario in ('linear','seasonal','transition','step','pulse'):
        for i in range(a.sim_per_scenario):
            z=int(rng.choice(valid));u,v=q['ee'][z];hu,hv=q['he'][u,0],q['he'][v,0];base=t*rng.uniform(-80,80)+f*(hv*rng.uniform(-25,25)-hu*rng.uniform(-25,25));margin=min(8,max(1,len(t)//4));j=int(rng.integers(margin,len(t)-margin));amp=rng.uniform(8,28)*rng.choice([-1,1]);
            if scenario=='seasonal':base+=rng.uniform(6,18)*np.sin(2*np.pi*t+rng.uniform(-np.pi,np.pi))
            if scenario=='transition':base+=rng.uniform(-50,50)*np.maximum(0,t-t[j])
            if scenario=='step':base+=amp*(np.arange(len(t))>=j)
            if scenario=='pulse':base[j]+=amp
            truth=(base+rng.normal(0,2.,len(t)))/f;truth-=truth[0];w=c.wrapped(np.diff(truth));k=np.rint((np.diff(truth)-w)/c.TAU).astype(int)
            for model in (0,1):
                Q=c.covariance(t,hu,hv,f,bool(model));r=c.solve(w,Q,a.max_states);correct=bool(np.array_equal(k,r['k']));rows.append((scenario,model,r['complete'],correct,r['gap'],r['visited'],float(np.sqrt(np.mean(((r['epoch']-truth)*f)**2)))))
                if scenario=='step' and model==1 and ex is None:ex=(t,truth*f,r['epoch']*f,r['complete'],correct)
    names=('scenario','model','complete','correct','gap','visited','rms_mm');dtype=[('scenario','U12'),('model','i4'),('complete','?'),('correct','?'),('gap','f8'),('visited','i8'),('rms_mm','f8')];x=np.array(rows,dtype=dtype);rep={}
    for j,name in enumerate(('linear','nonlinear')):
        rep[name]={}
        for scen in ('all','linear','seasonal','transition','step','pulse'):
            y=x[(x['model']==j)&((x['scenario']==scen) if scen!='all' else True)];ok=y['complete'];rep[name][scen]=dict(n=len(y),complete=int(ok.sum()),correct_complete=int((ok&y['correct']).sum()),incorrect_complete=int((ok&~y['correct']).sum()),rms_mm=stats(y['rms_mm'][ok]),gap_correct=stats(y['gap'][ok&y['correct']]),gap_wrong=stats(y['gap'][ok&~y['correct']]))
    return x,rep,ex

def figures(out,q,r,syn,ex):
    fig=out/'figures';fig.mkdir();names=['Linear prior','Nonlinear prior'];reasons=sorted(set(q['reason']));x=np.arange(len(reasons));f,aa=plt.subplots(1,2,figsize=(12,4));
    for j in (0,1):
        complete=r['complete'][:,j].all(1);vals=[np.sum(complete&(q['reason']==k)) for k in reasons];passed=[np.sum(r['agreement'][:,j]&(q['reason']==k)) for k in reasons];aa[0].bar(x+(j-.5)*.35,vals,.35,label=names[j]);aa[1].bar(x+(j-.5)*.35,passed,.35,label=names[j])
    for a,title in zip(aa,('Certified two-best searches','Certified + split-consistent candidates')):a.set(xticks=x,xticklabels=reasons,xlabel='Original R2 reason',ylabel='Sampled arcs',title=title);a.legend()
    save(f,fig/'01_real_arc_search.png');f,aa=plt.subplots(1,2,figsize=(11,6));
    for j,a in enumerate(aa):
        ok=r['eligible'];a.scatter(*q['xy'][ok].T/1000,s=6,c='0.8',label='Eligible');m=r['agreement'][:,j];a.scatter(*q['xy'][m].T/1000,s=9,label='Complete + split-consistent');a.set_aspect('equal');a.set(xlabel='Easting (km)',ylabel='Northing (km)',title=names[j]);a.legend()
    save(f,fig/'02_spatial_candidate_arcs.png');f,aa=plt.subplots(1,2,figsize=(12,4));scens=['linear','seasonal','transition','step','pulse'];x=np.arange(len(scens))
    for j in (0,1):
        good=[];wrong=[]
        for k in scens:
            a=syn[(syn['scenario']==k)&(syn['model']==j)];good.append(np.mean(a['complete']&a['correct']));wrong.append(np.mean(a['complete']&~a['correct']))
        aa[0].bar(x+(j-.5)*.35,good,.35,label=names[j]);aa[1].bar(x+(j-.5)*.35,wrong,.35,label=names[j])
    for a,title in zip(aa,('Correct and search-complete','Wrong despite search completion')):a.set(xticks=x,xticklabels=scens,ylim=(0,1),ylabel='Fraction of all simulations',title=title);a.tick_params(axis='x',rotation=20);a.legend()
    save(f,fig/'03_known_integer_recovery.png');f,aa=plt.subplots(1,2,figsize=(11,4));
    for j in (0,1):
        y=syn[(syn['model']==j)&syn['complete']];aa[j].scatter(y['gap'][y['correct']],y['rms_mm'][y['correct']],s=10,label='Correct');aa[j].scatter(y['gap'][~y['correct']],y['rms_mm'][~y['correct']],s=14,label='Wrong');aa[j].set(xlabel='Conditional objective gap',ylabel='LOS error (mm)',title=names[j]);aa[j].legend()
    save(f,fig/'04_gap_reliability.png');f,aa=plt.subplots(1,2,figsize=(12,4));
    for j in (0,1):
        mask=r['complete'][:,j].all(1)&(q['reason']==0);d=(r['epochs'][mask,j]-r['old_epoch'][mask])*q['f'];aa[0].hist(np.sqrt(np.mean(d*d,axis=(1,2))),bins=30,histtype='step',label=names[j]) if len(d) else None
    aa[0].set(xlabel='LOS difference vs R2 (mm)',ylabel='Sampled arcs',title='Fixed accepted arc cohort');aa[0].legend();t,truth,est,complete,correct=ex;aa[1].plot(t,truth,label='Known simulated phase-equivalent LOS');aa[1].plot(t,est,'--',label='Conditional lattice result');aa[1].set(xlabel='Years',ylabel='LOS (mm)',title=f'Step example: complete={complete}, correct={correct}');aa[1].legend(fontsize=8);save(f,fig/'05_fixed_comparison_and_step.png')

def selftest(c):
    checks=c.selftest();rng=np.random.default_rng(928);A=rng.normal(size=(6,6));Q=A@A.T+np.eye(6)*.3;w=rng.uniform(-np.pi,np.pi,6);a=c.solve(w,Q,adaptive=False);b=c.solve(w,Q);req(a['complete'] and b['complete'] and abs(a['cost']-b['cost'])<1e-8 and abs(a['gap']-b['gap'])<1e-8,'tree parity');checks.append('adaptive temporal basis two-best parity');e=np.array([[0,1],[1,2],[0,2]]);k=np.array([0,1,0]);r=np.array([0,5,5]);req(len(select(e,k,r,3,1))==3,'stratified sample');return checks+['stratified cached arc selection']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--out',type=Path);p.add_argument('--per-stratum',type=int,default=24);p.add_argument('--sim-per-scenario',type=int,default=40);p.add_argument('--max-states',type=int,default=20000);p.add_argument('--selftest',action='store_true');a=p.parse_args();req(a.per_stratum>0 and a.sim_per_scenario>0 and a.max_states>0,'invalid sample budget');c=types.ModuleType('conditional_lattice');exec(KERNEL,c.__dict__);emit('LATTICE_SELFTEST',checks=selftest(c))
    if a.selftest:return
    path=a.repo/'pystamps/measurement/conditional_lattice.py';req(path.parent.is_dir(),'R1-R3 package absent');payload=KERNEL.encode();req(not path.exists() or path.read_bytes()==payload,'different installed module; preserve it');
    if not path.exists():tmp=path.with_suffix('.tmp');tmp.write_bytes(payload);os.replace(tmp,path)
    emit('LATTICE_INSTALL',path=str(path),sha256=hashlib.sha256(payload).hexdigest());q=read(a);out=a.out or a.base/('hengshui_conditional_lattice_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();start=time.monotonic();emit('LATTICE_INPUT',arcs=len(q['ids']),dates=len(q['dates']),source=q['arc'],old_reasons={str(k):int(np.sum(q['reason']==k)) for k in np.unique(q['reason'])},prior=dict(rate_std_mm_yr=50,height_std_m=20,epoch_noise_mm=2,nonlinear_std_mm=6,nonlinear_length_days=90),policy='fixed conditional Gaussian priors; no GNSS, no calibrated covariance, no promotion');r=run_real(a,c,q);emit('LATTICE_REAL',**r['reports']);syn,rep,ex=synthetic(a,c,q);emit('LATTICE_SYNTHETIC',**rep);figures(out,q,r,syn,ex)
    np.savez_compressed(out/'arc_candidates.npz',arc_index=q['ids'],edges=q['edges'],xy_m=q['xy'],kind=q['kind'],old_reason=q['reason'],dates=q['dates'],pairs=q['pairs'],train_mask=q['train'],los_factor=q['f'],**{k:v for k,v in r.items() if k!='reports'});np.savez_compressed(out/'synthetic.npz',records=syn);summary=dict(source=q['arc'],solution=q['solution'],real=r['reports'],synthetic=rep,publication_allowed=False,production_solver_changed=False,sar_raster_reads=0,limitations=['conditional Gaussian prior, not calibrated likelihood or deterministic ILS','search caps explicitly unresolved','A/B share acquisitions and are not truth','real arcs selected from R2 reason strata; not representative population','no spatial integer synchronization or new phase link substitution']);(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));zpath=out/'hengshui_conditional_lattice_figures.zip';
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for f in [*sorted((out/'figures').glob('*.png')),out/'summary.json']:z.write(f,str(f.relative_to(out)))
    (out/'INCOMPLETE').unlink();emit('LATTICE_DONE',output=str(out),archive=str(zpath),seconds=time.monotonic()-start,publication_allowed=False,production_solver_changed=False,sar_raster_reads=0)
if __name__=='__main__':main()
