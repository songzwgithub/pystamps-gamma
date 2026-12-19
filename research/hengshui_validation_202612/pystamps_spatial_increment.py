#!/usr/bin/env python3
"""Regional incremental integer network, with R4 component contraction.
Reads only the verified observation and solution HDF5 files. No SAR raster I/O,
no GNSS fitting, no changes to R4. Conditional spatial-gradient prior; NOT a
certified physical deformation solution. Each connected integer L1 LP uses a
network incidence matrix and integral right-hand side. Rejected/unfinished
LPs and disconnected gauges stay unresolved.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse, csv, hashlib, json, shutil, time, zipfile
from pathlib import Path
import numpy as np
import h5py
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack
from scipy.sparse.csgraph import connected_components, breadth_first_order
from scipy.optimize import linprog
from pyproj import Transformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TAU=2*np.pi
BASE=Path.home()/'software/pystamps-v2-validation'
REPO=Path.home()/'software/pystamps-gamma-v2'
SITES=np.array([[115.549,37.997],[115.735,37.494]])
NAMES=['HS01','HS02']

def req(c,m):
    if not c: raise RuntimeError(m)
def emit(tag,**d): print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return dict(n=int(x.size),rms=float(np.sqrt(np.mean(x*x))),median=float(np.median(x)),p95_abs=float(np.quantile(abs(x),.95))) if x.size else dict(n=0)
def wrap(x): return np.angle(np.exp(1j*x))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def date64(d): return np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in np.asarray(d).astype('U8')])
def rate(d,y):
    t=(date64(d)-date64(d)[0]).astype(float)/365.2425; t-=t.mean(); return y@ (t/(t@t))
def fp(p): return [p.stat().st_size,p.stat().st_mtime_ns]

def lp_integer(n,e,k,w,root,limit=30.):
    """One optimum of weighted graph L1 integer discrepancy, on root CC.
    LP has a TU constraint matrix, integer RHS. Check returned solution and
    primal/dual objective parity; does not establish uniqueness or correctness.
    """
    e=np.asarray(e,int).reshape(-1,2); k=np.asarray(k,int); w=np.asarray(w,float)
    req(len(e)==len(k)==len(w) and (w>0).all() and np.isfinite(w).all(),'invalid LP data')
    req(0<=root<n and np.all(e>=0) and np.all(e<n) and np.all(e[:,0]!=e[:,1]),'invalid LP nodes')
    ans=np.full(n,np.nan); ans[root]=0
    if not len(e): return ans,dict(status='anchor_only',groups=1,arcs=0,cost=0.,gap=0.)
    G=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr(); _,lab=connected_components(G,directed=False)
    ids=np.flatnonzero(lab==lab[root]); use=lab[e[:,0]]==lab[root]; ee=e[use]; kk=k[use]; ww=w[use]
    if len(ids)==1: return ans,dict(status='anchor_only',groups=1,arcs=0,cost=0.,gap=0.)
    # Fast exact zero-cost path. On a consistent graph any tree gives the
    # same integer offsets. Duplicate constraints are used only for checking.
    tree=coo_matrix((np.ones(2*len(ee)),(np.r_[ee[:,0],ee[:,1]],np.r_[ee[:,1],ee[:,0]])),shape=(n,n)).tocsr()
    order,pred=breadth_first_order(tree,root,directed=False,return_predecessors=True)
    first={}
    for (u,v),kv in zip(ee,kk):
        first.setdefault((int(u),int(v)),int(kv));first.setdefault((int(v),int(u)),-int(kv))
    trial=np.full(n,np.nan);trial[root]=0
    for v in order[1:]:
        u=int(pred[v]);trial[v]=trial[u]+first[(u,int(v))]
    if np.array_equal(trial[ee[:,1]]-trial[ee[:,0]],kk):
        return trial,dict(status='optimal_one_solution',groups=int(len(ids)),arcs=int(use.sum()),cost=0.,gap=0.,integrality=0.,method='exact_zero_cost_tree')
    # Collapse identical constraints, preserving total weight and exact objective.
    # Canonical orientation permits parallel-edge aggregation.
    flip=ee[:,0]>ee[:,1]; ee=np.sort(ee,axis=1); kk=np.where(flip,-kk,kk)
    tab,iv=np.unique(np.column_stack((ee,kk)),axis=0,return_inverse=True); ww=np.bincount(iv,weights=ww); ee=tab[:,:2]; kk=tab[:,2]
    inv=np.full(n,-1,int); free=ids[ids!=root]; inv[free]=np.arange(len(free)); m=len(ee)
    rr=np.repeat(np.arange(m),2); cc=inv[ee].ravel(); vv=np.tile([-1.,1.],m); keep=cc>=0
    B=coo_matrix((vv[keep],(rr[keep],cc[keep])),shape=(m,len(free))).tocsr(); I=eye(m,format='csr')
    A=hstack((B,-I,I),format='csr'); c=np.r_[np.zeros(len(free)),ww,ww]
    # Bounds are integral, with no arbitrary cycle-range truncation.
    r=linprog(c,A_eq=A,b_eq=kk.astype(float),bounds=[(None,None)]*len(free)+[(0,None)]*(2*m),method='highs-ds',options={'time_limit':float(limit)})
    if not r.success: return ans,dict(status='unresolved_'+str(r.status),groups=int(len(ids)),arcs=int(use.sum()),message=str(r.message)[:180])
    x=r.x[:len(free)]; xi=np.rint(x); err=float(np.max(abs(x-xi),initial=0)); cost=float(ww@abs(B@xi-kk)); dual=float(kk@r.eqlin.marginals); gap=abs(cost-dual)
    if err>1e-6 or gap>1e-6*max(1.,cost,abs(dual)) or abs(cost-r.fun)>1e-6*max(1.,cost):
        return ans,dict(status='unresolved_numeric',groups=int(len(ids)),arcs=int(use.sum()),integrality=err,gap=gap)
    ans[free]=xi
    return ans,dict(status='optimal_one_solution',groups=int(len(ids)),arcs=int(use.sum()),unique_constraints=m,cost=cost,gap=gap,integrality=err)

def base_increment(ep,Y,ok,ref,f):
    ph=np.angle(ep[:,:,1:].astype('c16')*ep[:,:,:-1].conj()); out=ph.copy(); ids=np.flatnonzero(ok)
    req(np.all(ok[ref[ids]]) and np.isfinite(Y[ids]).all(),'R4 reference/series incomplete')
    out[ids]=np.diff(Y[ids],axis=2)/f+ph[ref[ids]]
    err=float(np.max(abs(wrap(out[ids]-ph[ids])),initial=0.))
    req(err<2e-4,'R4 linked increment not congruent: '+str(err))
    return out,ph,err

def load(base):
    arc=base/'hengshui_continuous_backbone_v1/observations.h5'; sol=base/'hengshui_r4_integrated_v1/solve/solutions.h5'; full=sol.parent.parent/'full_support_candidates.h5'
    for p in (arc,sol,full): req(p.is_file(),'missing '+str(p))
    for root in (arc.parent,sol.parent,sol.parent.parent):
        req(not (root/'INCOMPLETE').exists() and not (root/'WORKFLOW_INCOMPLETE').exists(),'unfinished source '+str(root))
    # Exact baseline file identity and provenance from the installed R4 runner.
    manifest=json.loads((sol.parent.parent/'manifest.json').read_text());req(Path(manifest['archive']).resolve()==arc.resolve() and manifest['archive_identity']==fp(arc),'R4 source fingerprint')
    with h5py.File(arc,'r') as h,h5py.File(sol,'r') as s,h5py.File(full,'r') as r:
        req(h.attrs['schema']=='pystamps.measurement.v1' and h.attrs['status']=='complete_observation_migration','archive status/schema');req(s.attrs['schema']=='pystamps.measurement.r2.v1' and s.attrs['status']=='complete_candidate_adjustment' and Path(s.attrs['source']).resolve()==arc.resolve(),'R4 solution provenance');req(r.attrs['schema']=='pystamps.measurement.r4.full_support.v1' and r.attrs['status']=='complete_candidate' and Path(r.attrs['source']).resolve()==sol.resolve(),'full support provenance')
        e=s['catalog/e'][:].astype(int);rad=s['catalog/rad'][:];xy=s['catalog/xy'][:];kind=s['catalog/kind'][:];occ=s['catalog/occ'][:];d=s['axis/dates'][:].astype('U8');p=s['axis/pairs'][:];f=float(s.attrs['los_factor_mm_per_rad']);g=s['linked'];ok=g['candidate'][:].astype(bool);comp=g['component'][:].astype(int);ref=g['reference_index'][:].astype(int);Y=g['total_los_mm'][:].astype(float);fc=r['full_candidate'][:].astype(bool);F=r['total_los_mm'][:].astype(float);fe=r['full_native_canonical_phasor'][:]
        for a,b in [(e,h['legacy_arcs/edges'][:]),(occ,h['legacy_arcs/catalog_occurrence_index'][:]),(rad,h['catalog/radar_xy'][:][occ]),(kind,h['catalog/kind'][:][occ]),(d,h['axis/dates'][:].astype('U8')),(p,h['axis/pairs'][:]),(rad,r['radar_xy'][:]),(xy,r['xy_m'][:]),(kind,r['kind'][:]),(comp,r['component'][:]),(ref,r['reference_index'][:]),(ok,r['split_candidate'][:].astype(bool)),(d,r['dates'][:].astype('U8'))]: np.testing.assert_array_equal(a,b)
        req(f==float(h.attrs['los_factor_mm_per_rad'])==float(r.attrs['los_factor_mm_per_rad']),'LOS factor mismatch'); req(np.all(~fc|ok),'full candidate outside split'); req(np.isfinite(Y[ok]).all(),'nonfinite R4')
        adj=np.flatnonzero(p[:,1]-p[:,0]==1);np.testing.assert_array_equal(p[adj],np.column_stack((np.arange(len(d)-1),np.arange(1,len(d)))))
        n=len(rad); cat=h['catalog']; src=cat['source_id'][:][occ]; ix=cat['source_index'][:][occ]; paths={tuple(k):v.decode() for k,v in zip(cat['source_group_ids'][:],cat['source_group_paths'][:])};ep=np.full((n,2,len(d)),np.nan+1j*np.nan,'c8'); raw=np.full((n,2,len(adj)),np.nan+1j*np.nan,'c8');valid=np.zeros((n,2),bool);geom=np.zeros((n,2))
        for key in sorted(paths):
            j=np.flatnonzero((src==key[0])&(kind==key[1]));
            if not len(j):continue
            ui,iv=np.unique(ix[j],return_inverse=True)
            for b in (0,1):
                z=h[paths[key] if key[1]==0 else paths[key]+'/'+('a' if b==0 else 'b')];np.testing.assert_array_equal(z['radar_xy'][ui][iv],rad[j]);ep[j,b]=z['epoch_phasor'][ui][iv];raw[j,b]=z['direct_complex'][ui][iv][:,adj];valid[j,b]=z['epoch_valid'][ui][iv].astype(bool)
                if key[1]==1: geom[j,b]=z['quality/geometry_bound_rad_50m'][ui][iv]
        req(np.isfinite(geom).all(),'invalid geometry bound');good=valid.all(1)&np.isfinite(ep).all((1,2))&(abs(ep)>0).all((1,2));req(np.all(good[ok]),'R4 candidate without linked phase')
    return dict(e=e,rad=rad,xy=xy,kind=kind,d=d,f=f,ok=ok,comp=comp,ref=ref,Y=Y,fc=fc,F=F,fe=fe,ep=ep,raw=raw,good=good,geom=geom,arc=str(arc),sol=str(sol),full=str(full))

def solve(q,limit=30.,verbose=True):
    e=q['e'];xy=q['xy'];kind=q['kind'];ok=q['ok'];ref=q['ref'];comp=q['comp'];Y=q['Y'];f=q['f'];n=len(ok);T=len(q['d']);base,ph,err=base_increment(q['ep'],Y,ok,ref,f)
    # Old components contracted; other nodes have independent integer variables.
    labels=np.where(ok,comp,n+np.arange(n)); _,group=np.unique(labels,return_inverse=True);ng=int(group.max()+1)
    refs=np.unique(ref[ok]);psrefs=refs[kind[refs]==0];req(len(psrefs)>0,'no PS datum'); sizes=np.bincount(group[ok],minlength=ng);r=int(sorted(psrefs,key=lambda i:(-sizes[group[i]],int(i)))[0]);root=int(group[r]);req(np.allclose(Y[r],0,atol=1e-7),'reference not zero')
    u,v=e.T; gu,gv=group[u],group[v];dist=np.linalg.norm(xy[u]-xy[v],axis=1)
    use=(gu!=gv)&q['good'][u]&q['good'][v]&(q['geom'][u].max(1)<=.3)&(q['geom'][v].max(1)<=.3)&(dist>0)&((dist<=200.001)|((kind[u]==0)&(kind[v]==0)&(dist<=800.001)))
    # Held-out arcs are deterministic and never added to their own fit.
    fold=np.random.default_rng(20261218).integers(0,5,len(e));inc=np.full((n,2,T-1),np.nan); potentials=np.full((ng,2,T-1),np.nan); holdseen=np.zeros((len(e),2),bool);holdn=np.zeros((ng,2),int);holdbad=np.zeros((ng,2),int);logs=[]
    direct=q['raw'];coh=abs(direct); ps=kind==0
    req(np.max(abs(wrap(np.angle(direct[ps])-ph[ps]))[np.isfinite(direct[ps])],initial=0)<2e-4,'PS canonical sign mismatch')
    if verbose:emit('INCREMENT_INPUT',nodes=n,old_valid=int(ok.sum()),groups=ng,old_components=len(set(comp[ok])),reference=r,reference_group=root,eligible_spatial_arcs=int(use.sum()),previously_unqualified_eligible_nodes=int((q['good']&~ok).sum()),base_congruence_max_rad=err,policy='R4 internal integers fixed; temporal increment spatial-gradient prior; no GNSS fit')
    for t in range(T-1):
        z=base[:,:,t]; raw_ok=np.isfinite(direct[:,:,t]).all(1)&(coh[:,:,t].min(1)>=.35)&(abs(wrap(np.angle(direct[:,:,t])-ph[:,:,t])).max(1)<=.8)
        # Proxy weights, not calibrated covariance; both raw supports required.
        dd=z[v]-z[u]; small=wrap(dd); qedge=use&raw_ok[u]&raw_ok[v]&(abs(wrap(small[:,0]-small[:,1]))<=.5)&(abs(small).max(1)<np.pi-.35)
        weight=np.minimum(coh[u,:,t].min(1),coh[v,:,t].min(1))**2*np.minimum(1,100/np.maximum(dist,1))*np.maximum(.15,1-np.max(abs(small),axis=1)/np.pi)
        row=dict(epoch=t+1,date=str(q['d'][t+1]),eligible=int(qedge.sum()),branches=[])
        for b in (0,1):
            train=qedge&(fold!=b);ids=np.flatnonzero(train);kk=-np.rint(dd[ids,b]/TAU).astype(int); gg=np.column_stack((gu[ids],gv[ids]));P,report=lp_integer(ng,gg,kk,weight[ids],root,limit);potentials[:,b,t]=P
            inc[:,b,t]=z[:,b]+TAU*P[group]-z[r,b];inc[~q['good'],b,t]=np.nan
            test=np.flatnonzero(qedge&(fold==b)&np.isfinite(P[gu])&np.isfinite(P[gv]));holdseen[test,b]=True
            if len(test):
                want=-np.rint(dd[test,b]/TAU).astype(int);bad=P[gv[test]]-P[gu[test]]!=want
                for gidx in (gu[test],gv[test]):np.add.at(holdn[:,b],gidx,1);np.add.at(holdbad[:,b],gidx,bad.astype(int))
            report.update(heldout=int(len(test)),heldout_conflict=int(bad.sum()) if len(test) else 0,reachable_nodes=int(np.isfinite(inc[:,b,t]).sum()));row['branches'].append(report)
        logs.append(row)
        if verbose and (t%5==0 or t==T-2):emit('INCREMENT_EPOCH',**row)
    both=np.isfinite(inc).all((1,2));Z=np.concatenate((np.zeros((n,2,1)),np.cumsum(inc,axis=2)),axis=2)*f;Z[~both]=np.nan
    delta=Z[:,0]-Z[:,1];rms=np.full(n,np.nan);rr=np.full(n,np.nan);mx=np.full(n,np.nan);rms[both]=np.sqrt(np.mean(delta[both]**2,axis=1));rr[both]=abs(rate(q['d'],delta[both]));mx[both]=abs(delta[both]).max(1)
    # Group-level holdout: require evidence in both folds, <=5% nearest-branch
    # disagreement. This is a fixed spatial-prior check, not calibrated risk.
    distinct=np.zeros((ng,2),int)
    for b in (0,1):
        ids=np.flatnonzero(holdseen[:,b]);np.add.at(distinct[:,b],gu[ids],1);np.add.at(distinct[:,b],gv[ids],1)
    hg=(distinct>=2).all(1)&(holdn>0).all(1)&(holdbad<=.05*holdn).all(1);hg[root]=True
    nodepass=both&(rms<=3)&(rr<=2)&(mx<np.pi*abs(f));gp=np.ones(ng,bool);np.logical_and.at(gp,group[ok],nodepass[ok]);candidate=nodepass&hg[group]&gp[group];candidate[group==root]=ok[group==root]&nodepass[group==root]
    # The candidate is root-referenced only. R4 untouched; no filling other gauges.
    check=ok&candidate; ids=np.flatnonzero(check); same=float(np.max(abs((Z[ids]-Z[ref[ids]])-Y[ids]),initial=0.)) if len(ids) else 0.; req(same<1e-5,'changed R4 internal phase')
    # Full-support phase for existing DS only: lift raw full relative phase to
    # split A datum; require same full series branch in original comp and avoid
    # half-cycle ambiguity. Do not invent full support for new nodes.
    Q=np.full((n,T),np.nan); ff=candidate&q['fc'];j=np.flatnonzero(ff);anchor=q['fe'][r].astype('c16');
    if np.isfinite(anchor).all() and np.all(abs(anchor)>0) and len(j):
        ep=q['fe'][j].astype('c16'); w=wrap(np.angle(ep*anchor.conj())-np.angle(ep[:,:1]*anchor[0].conj())); a=Z[j,0]/f; x=w+TAU*np.rint((a-w)/TAU); qok=(abs(x-a).max(1)<np.pi-.35)&np.isfinite(x).all(1);Q[j[qok]]=x[qok]*f
    # Full-support estimates must preserve the prior full-support internal
    # reference, not merely be congruent to a split-support branch.
    j=np.flatnonzero(np.isfinite(Q).all(1)); full_internal=0.
    if len(j):
        check=np.isfinite(Q[ref[j]]).all(1); jj=j[check]; diff=np.max(abs(Q[jj]-Q[ref[jj]]-q['F'][jj]),axis=1) if len(jj) else np.empty(0); bad_groups=set(group[j[~check]])|set(group[jj[diff>1e-5]]);
        if bad_groups:Q[np.isin(group,list(bad_groups))]=np.nan
        j=np.flatnonzero(np.isfinite(Q).all(1));full_internal=float(np.max(abs(Q[j]-Q[ref[j]]-q['F'][j]),initial=0.)) if len(j) else 0.
    rep=dict(reference=r,anchor_group=root,geometric_nodes=n,root_old_nodes=int((ok&(group==root)).sum()),all_epoch_both=int(both.sum()),split_consistent=int(nodepass.sum()),root_candidate_nodes=int(candidate.sum()),newly_qualified=int((candidate&~ok).sum()),old_components_connected=len(set(comp[candidate&ok])),old_internal_max_change_mm=same,full_support_root_nodes=int(np.isfinite(Q).all(1).sum()),full_internal_max_change_mm=full_internal,group_holdout_pass=int(hg.sum()),lp_success_count=sum(a['status'] in ('optimal_one_solution','anchor_only') for l in logs for a in l['branches']),lp_count=2*(T-1),publication_allowed=False,scope='root-referenced total LOS conditional on local R4 and short-arc spatial prior; LP optimal solution not unique or physical truth')
    return dict(Z=Z,full=Q,candidate=candidate,both=both,group=group,root=root,reference=r,holdn=holdn,holdbad=holdbad,distinct=distinct,logs=logs,report=rep,potentials=potentials,rms=rms,rate_diff=rr)

def save(fig,path):fig.tight_layout();fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig);emit('INCREMENT_FIGURE',file=str(path))
def plotmap(ax,q,mask,val,title,sites,cmap='viridis'):
    ax.scatter(*q['xy'].T/1000,s=.25,c='.88');j=np.flatnonzero(mask);v=np.asarray(val)
    if len(j):im=ax.scatter(*q['xy'][j].T/1000,c=v[j],s=4,linewidths=0,cmap=cmap);ax.figure.colorbar(im,ax=ax,shrink=.7)
    for name,p in zip(NAMES,sites/1000):ax.plot(*p,'k*',ms=10);ax.annotate(name,p,xytext=(4,4),textcoords='offset points')
    ax.set(title=title,xlabel='Easting (km)',ylabel='Northing (km)');ax.set_aspect('equal',adjustable='datalim')

def figures(q,z,out,truth):
    fig=out/'figures';fig.mkdir(); sites=np.column_stack(Transformer.from_crs(4326,32650,always_xy=True).transform(*SITES.T));ok=q['ok'];c=z['candidate'];both=z['both'];group=z['group'];r=z['reference'];n=len(c);d=q['d'];Z=z['Z'];F=z['full'];mask=np.isfinite(F).all(1)
    f,aa=plt.subplots(1,2,figsize=(12,7));plotmap(aa[0],q,ok,q['comp']%20,'R4 independent components (cyclic colors)',sites,'tab20');plotmap(aa[1],q,both,np.where(c,2,1),'All-epoch reachable: 2 passes, 1 unresolved',sites,'viridis');save(f,fig/'01_spatial_network.png')
    f,aa=plt.subplots(2,1,figsize=(11,7),sharex=True);x=date64(d[1:]);aa[0].plot(x,[l['eligible'] for l in z['logs']],label='Measured eligible arcs');aa[0].legend()
    for b in (0,1):aa[1].plot(x,[l['branches'][b]['reachable_nodes'] for l in z['logs']],label='Support '+str(b+1));aa[1].legend();aa[1].set(ylabel='Root-reachable nodes')
    save(f,fig/'02_epoch_connectivity.png')
    f,aa=plt.subplots(1,2,figsize=(12,7));plotmap(aa[0],q,both,z['rms'],'A/B total LOS difference RMS (mm)',sites,'magma');bad=z['holdbad'].sum(1)/np.maximum(z['holdn'].sum(1),1);plotmap(aa[1],q,both,bad[group],'Held-out integer discrepancy fraction',sites,'magma');save(f,fig/'03_reliability.png')
    f,aa=plt.subplots(1,2,figsize=(12,7));v=np.full(n,np.nan);v[c]=rate(d,Z[c,0]);v2=np.full(n,np.nan);v2[mask]=rate(d,F[mask]);plotmap(aa[0],q,c,v,'Root-referenced split A total LOS rate (mm/yr)',sites,'RdBu_r');plotmap(aa[1],q,mask,v2,'Full support total LOS rate (mm/yr)',sites,'RdBu_r');save(f,fig/'04_deformation.png')
    # Geometry-only station support. Do not select nodes based on GNSS residuals.
    dist=np.linalg.norm(q['xy'][:,None,:]-sites[None,:,:],axis=2);ix=[];support=[];f,aa=plt.subplots(1,2,figsize=(11,5))
    for j in (0,1):
        ps=(q['kind']==0)&c; ids=np.flatnonzero(ps&(dist[:,j]<=100));ids=ids[np.argsort(dist[ids,j],kind='stable')[:5]];ix.append(ids);support.append(dict(site=NAMES[j],candidate_ps_within_100m=int((ps&(dist[:,j]<=100)).sum()),selected_ps=len(ids),nearest_candidate_ps_m=float(dist[ps,j].min()) if ps.any() else None));a=aa[j];k=dist[:,j]<=2500;a.scatter(*((q['xy'][k]-sites[j])/1000).T,c='.8',s=2);k=k&ps;a.scatter(*((q['xy'][k]-sites[j])/1000).T,c='tab:blue',s=8);a.plot(0,0,'k*');a.add_patch(plt.Circle((0,0),.1,fill=False));a.set(title=NAMES[j],xlabel='East (km)',ylabel='North (km)');a.set_aspect('equal')
    save(f,fig/'05_gnss_support.png');rep=dict(status='blocked_no_common_root_candidate',support=support,metrics={},policy='approximate GNSS coordinates; fixed 100 m PS selection; total LOS only; no fit')
    f,aa=plt.subplots(2,1,figsize=(11,7),sharex=True)
    if truth.is_file():
        with truth.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        req(rows and {'date','gnss_mm'}<=set(rows[0]),'GNSS cache schema mismatch');gd=np.array([v['date'].replace('-','') for v in rows]);gy=np.array([float(v['gnss_mm']) for v in rows]);m=np.isfinite(gy);gd=gd[m];gy=gy[m];req(len(np.unique(gd))==len(gd),'duplicate GNSS dates');common,di,gi=np.intersect1d(d,gd,return_indices=True)
        if len(common):
            gy=gy[gi]-gy[gi][0];aa[0].plot(date64(common),gy,'k-',label='GNSS HS01-HS02')
            if all(len(i)>0 for i in ix) and len(common)>=10:
                rep['status']='exploratory_root_referenced_GNSS_differential';
                for name,V in [('Split A',Z[:,0]),('Split B',Z[:,1]),('Full support',F)]:
                    if not all(np.isfinite(V[i]).all() for i in ix):continue
                    y=np.median(V[ix[0]][:,di],axis=0)-np.median(V[ix[1]][:,di],axis=0);y-=y[0];res=y-gy;aa[0].plot(date64(common),y,label=name);aa[1].plot(date64(common),res,label=name);rep['metrics'][name]=dict(los_mm=stat(res),increment_mm=stat(np.diff(res)),rate_bias_mm_yr=float(rate(common,res)))
            else:aa[1].text(.5,.5,'No common qualified root support',ha='center',transform=aa[1].transAxes)
    else:rep['status']='missing_GNSS_csv';aa[0].text(.5,.5,'GNSS file not supplied',ha='center',transform=aa[0].transAxes)
    for a in aa:
        if a.get_legend_handles_labels()[0]:a.legend()
    aa[0].set(ylabel='Relative LOS (mm)',title='Independent GNSS (not used for fitting)');aa[1].set(ylabel='InSAR - GNSS (mm)',xlabel='Date');save(f,fig/'06_gnss_validation.png');return rep

def selftest():
    e=np.array([[0,1],[1,2],[0,2],[3,4]]);k=np.array([2,-1,0,1]);w=np.array([3.,3.,1.,1.]);P,r=lp_integer(5,e,k,w,0);np.testing.assert_array_equal(P[:3],[0,2,1]);req(np.isnan(P[3:]).all() and r['cost']==1,'LP optimality or disconnected datum')
    # Exhaustive finite small-grid comparison, including ambiguous optima.
    from itertools import product
    rng=np.random.default_rng(44)
    for _ in range(10):
        k=rng.integers(-2,3,3);w=rng.integers(1,5,3).astype(float);P,r=lp_integer(3,e[:3],k,w,0);cost=min(float(w@abs(np.array([a,b-a,b])-k)) for a,b in product(range(-6,7),repeat=2));req(abs(r['cost']-cost)<1e-7,'exhaustive parity')
    # Two local components with exact increments + two nonqualified singleton
    # nodes; raw phases cross principal branch but short spatial gradients small.
    n=8;T=9;d=np.array([(np.datetime64('2018-01-03')+np.timedelta64(12*i,'D')).astype(str).replace('-','') for i in range(T)]);xy=np.column_stack((np.arange(n)*20.,np.zeros(n)));inc=np.arange(n)*.35+2.6;true=np.outer(inc,np.arange(T));ep=np.repeat(np.exp(1j*true)[:,None,:],2,axis=1);raw=ep[:,:,1:]*ep[:,:,:-1].conj();ok=np.arange(n)<6;comp=np.array([0,0,0,3,3,3,-1,-1]);ref=np.array([0,0,0,3,3,3,-1,-1]);f=-4.4;Y=np.full((n,2,T),np.nan);Y[ok]=np.repeat(((true[ok]-true[ref[ok]])*f)[:,None,:],2,axis=1);edges=np.array(list(__import__('itertools').combinations(range(n),2)));F=Y[:,0].copy();q=dict(e=edges,xy=xy,kind=np.zeros(n,int),ok=ok,comp=comp,ref=ref,Y=Y,f=f,d=d,ep=ep,raw=raw,good=np.ones(n,bool),geom=np.zeros((n,2)),fc=ok,F=F,fe=ep[:,0]);z=solve(q,5,False);np.testing.assert_allclose(z['Z'][:,0],(true-true[0])*f,atol=1e-10);req(z['report']['old_internal_max_change_mm']<1e-8,'internal datum changed');np.testing.assert_allclose(z['full'][np.isfinite(z['full']).all(1)],((true-true[0])*f)[np.isfinite(z['full']).all(1)],atol=1e-9)
    emit('INCREMENT_SELFTEST',checks=['LP brute-force optimum','disconnected gauge unresolved','phase wrapping recovery','R4 internal preservation','full support reference lift'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--out',type=Path);p.add_argument('--lp-time-limit',type=float,default=30.);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    start=time.monotonic();module=a.repo/'pystamps/measurement/spatial_increment.py';req(module.parent.is_dir(),'measurement package missing');src=Path(__file__).read_bytes();req(not module.exists() or module.read_bytes()==src,'different module already exists: '+str(module));
    if not module.exists():module.write_bytes(src)
    emit('INCREMENT_INSTALL',path=str(module),sha256=sha(module));q=load(a.base);out=(a.out or a.base/('hengshui_spatial_increment_'+time.strftime('%Y%m%d_%H%M%S'))).resolve();out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();z=solve(q,a.lp_time_limit);emit('INCREMENT_RESULT',**z['report']);gnss=figures(q,z,out,a.base/'hengshui_s61_ultimate_aps_v1/station_differential.csv');emit('INCREMENT_GNSS',**gnss)
    with h5py.File(out/'root_candidates.h5','x') as h:
        h.attrs.update(schema='pystamps.measurement.spatial_increment.v1',source=q['arc'],r4_source=q['sol'],r4_full_source=q['full'],status='complete_candidate',los_factor_mm_per_rad=q['f'],publication_allowed=False,reference_index=z['reference']);
        for k,v in dict(dates=q['d'].astype('S8'),radar_xy=q['rad'],xy_m=q['xy'],kind=q['kind'],old_component=q['comp'],old_candidate=q['ok'],root_candidate=z['candidate'],all_epoch_reachable=z['both'],group=z['group'],total_los_mm=np.where(z['candidate'][:,None,None],z['Z'],np.nan),full_total_los_mm=z['full'],integer_potential=z['potentials'],heldout_test_count=z['holdn'],heldout_conflict_count=z['holdbad'],heldout_distinct_arcs=z['distinct']).items():h.create_dataset(k,data=v,compression='lzf')
    report=dict(result=z['report'],gnss=gnss,epochs=z['logs'],seconds=time.monotonic()-start,sar_raster_reads=0,publication_allowed=False,production_solver_changed=False);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));archive=out/'hengshui_increment_figures.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zf:
        for file in [*sorted((out/'figures').glob('*.png')),out/'summary.json']:zf.write(file,str(file.relative_to(out)))
    (out/'INCOMPLETE').unlink();emit('INCREMENT_DONE',output=str(out),archive=str(archive),seconds=report['seconds'],sar_raster_reads=0,publication_allowed=False)
if __name__=='__main__':main()
