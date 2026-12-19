#!/usr/bin/env python3
"""Conservative quotient-graph integer synchronization, cached linked observations.
Original validated components are immutable internally. Multiple observed arc hypotheses
can support or veto a relative integer datum; no synthetic connection or GNSS fitting.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import argparse, csv, json, hashlib, time, zipfile, shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
import h5py
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
TAU=2*np.pi
BASE=Path.home()/'software/pystamps-v2-validation'
REPO=Path.home()/'software/pystamps-gamma-v2'

def req(c,m):
    if not c: raise ValueError(m)
def emit(tag,**kw): print('['+tag+'] '+json.dumps(kw,allow_nan=False),flush=True)
def dates64(d): return np.array([np.datetime64(x[:4]+'-'+x[4:6]+'-'+x[6:]) for x in np.asarray(d).astype('U8')])
def slope(d):
    x=(dates64(d)-dates64(d)[0]).astype(float)/365.2425;x-=x.mean();return x/(x@x)
def stats(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];return dict(n=int(x.size),rms=float(np.sqrt(np.mean(x*x))),p95_abs=float(np.quantile(abs(x),.95))) if len(x) else dict(n=0)
def matches(pairs):
    """Maximum number of endpoint-disjoint measured ties (not independent noise)."""
    if not pairs:return 0
    a,b=np.asarray(list(pairs),int).T;_,i=np.unique(a,return_inverse=True);_,j=np.unique(b,return_inverse=True)
    G=csr_matrix((np.ones(len(i),np.int8),(i,j)),shape=(i.max()+1,j.max()+1));return int(np.sum(maximum_bipartite_matching(G,perm_type='column')>=0))
def key(k):return np.ascontiguousarray(k,dtype='<i4').tobytes()
def decode(k,shape):return np.frombuffer(k,dtype='<i4').reshape(shape).astype('i8')
def split_ok(y,f,w):
    d=y[0]-y[1];return bool(np.isfinite(y).all() and np.sqrt(np.mean(d*d))<=3 and abs(d@w)<=2 and np.max(abs(d))<np.pi*abs(f))

def lattice_hypotheses(z,p,f,w):
    """Retain full integer offsets relative to R2 raw node phase difference.
    First/second are integer vectors on the chronological adjacent basis. The
    second solution is propagated to all actual training edges, never rounded
    independently on redundant edges. Candidate A/B combinations need split QC.
    Primary new evidence requires BOTH prior models to choose the same best vector.
    All other admissible hypotheses serve as alternatives/veto, not primary votes.
    """
    K=z['K'];base=z['edge_offsets'];Y=z['epochs'];complete=z['complete'];agree=z['agreement'];out={}
    for i,aid in enumerate(z['arc_index']):
        choices={};best=[]
        for m in range(2):
            if not complete[i,m].all():continue
            for a in (0,1):
                for b in (0,1):
                    kk=base[i,m].astype('i8').copy();y=Y[i,m].copy()*f
                    for s,c in enumerate((a,b)):
                        if c:
                            delta=np.r_[0,np.cumsum(K[i,m,s,1].astype('i8')-K[i,m,s,0].astype('i8'))]
                            kk[s]+=delta[p[:,1]]-delta[p[:,0]];y[s]+=TAU*f*delta
                    if not split_ok(y,f,w):continue
                    k=key(kk);choices[k]=kk
                    if a==b==0 and agree[i,m]:best.append(k)
        primary=best[0] if len(best)==2 and best[0]==best[1] else None
        out[int(aid)]=(choices,primary)
    return out

def make_votes(e,comp,P,valid,old_ids,old_K,lat):
    """Group measured arcs by unordered original component pair and integer gauge.
    Each physical arc contributes at most one vote to a given hypothesis.
    """
    votes=defaultdict(dict);internal=[];cross=set();eligible=set();oldmap={int(a):j for j,a in enumerate(old_ids)}
    for aid in sorted(set(oldmap)|set(lat)):
        u,v=map(int,e[aid]);
        if not (valid[u] and valid[v]):continue
        c,d=int(comp[u]),int(comp[v]);hyp,primary=lat.get(aid,({},None));opts={k:(a,k==primary) for k,a in hyp.items()}
        if aid in oldmap:
            a=old_K[oldmap[aid]];opts[key(a)]=(a,True)
        if not opts:continue
        eligible.add(aid)
        if c==d:
            if any(np.array_equal(a,P[v]-P[u]) for a,_ in opts.values()):internal.append(aid)
            continue
        cross.add(aid)
        for a,best in opts.values():
            delta=a.astype('i8')-(P[v]-P[u]);i,j=u,v;cc,dd=c,d
            if cc>dd:cc,dd=dd,cc;i,j=j,i;delta=-delta
            req(np.max(abs(delta),initial=0)<2**31,'integer offset overflow');k=key(delta)
            z=votes[(cc,dd)].setdefault(k,dict(all={},primary={}))
            z['all'][aid]=(i,j)
            if best:z['primary'][aid]=(i,j)
    return votes,internal,cross,eligible

def select_ties(votes,shape,min_ties=3):
    accepted=[];records=[]
    for (c,d),v in sorted(votes.items()):
        rank=[]
        for k,r in v.items():rank.append((matches(r['primary'].values()),matches(r['all'].values()),k,r))
        rank.sort(key=lambda x:(-x[0],-x[1],x[2]));first=rank[0];alt=max((r[1] for r in rank[1:]),default=0)
        ok=first[0]>=min_ties and alt<2
        rec=dict(c=c,d=d,primary_disjoint=first[0],all_disjoint=first[1],alternative_disjoint=alt,hypotheses=len(rank),arc_count=len(first[3]['primary']),status='candidate' if ok else 'ambiguous' if alt>=2 else 'insufficient_redundancy')
        records.append(rec)
        if ok:accepted.append(dict(c=c,d=d,k=decode(first[2],shape),ids=sorted(first[3]['primary']),strength=first[0],rec=rec))
    return accepted,records

def quotient(n,links,shape):
    """Exact gauge propagation within a consistent quotient block. Reject ALL
    links in any inconsistent quotient block; no claim of global optimum."""
    adj=[[] for _ in range(n)]
    for i,l in enumerate(links):
        c,d=l['c'],l['d'];adj[c].append((d,i,1));adj[d].append((c,i,-1))
    lab=np.arange(n);P=np.zeros((n,)+shape,'i8');seen=np.zeros(n,bool);used=np.zeros(len(links),bool);bad_blocks=0
    for start in range(n):
        if seen[start]:continue
        seen[start]=True;stack=[start];nodes=[start];edges=set();bad=False
        while stack:
            u=stack.pop()
            for v,i,s in adj[u]:
                edges.add(i);want=P[u]+s*links[i]['k']
                if seen[v]:bad|=not np.array_equal(P[v],want);continue
                P[v]=want;seen[v]=True;nodes.append(v);stack.append(v)
        if bad:bad_blocks+=1;P[nodes]=0
        else:
            lab[nodes]=start;used[list(edges)]=True
    return lab,P,used,bad_blocks

def re_reference(Y,comp,ref,P,raw,lab,S,p,f,w):
    """Exact re-referencing of free linked epoch solutions. The original
    within-component series never change. Reject any entire merge whose raw
    temporal closure or A/B gates do not hold for all old valid nodes."""
    n=len(Y);good=np.isfinite(Y).all((1,2));result=Y.copy();labels=comp.copy();newref=ref.copy();nmerge=0;rejected=[];offsets={}
    adj=np.flatnonzero(p[:,1]-p[:,0]==1);req(np.array_equal(p[adj],np.column_stack((np.arange(Y.shape[2]-1),np.arange(1,Y.shape[2])))),'adjacent basis')
    for g in np.unique(lab):
        cc=np.flatnonzero(lab==g)
        if len(cc)<2:continue
        idx=np.flatnonzero(good&np.isin(comp,cc));r0=int(ref[idx[np.argmax(np.bincount(comp[idx],minlength=len(lab))[comp[idx]])]])
        c0=int(comp[r0]);trial=Y[idx].copy();ok=True;off={}
        for c in cc:
            ii=np.flatnonzero(comp[idx]==c);r=int(ref[idx[ii[0]]]);k=P[r]-P[r0]+S[c]-S[c0];u=raw[r]-raw[r0]+TAU*k;ep=np.column_stack((np.zeros(2),np.cumsum(u[:,adj],axis=1)))
            if np.max(abs(ep[:,p[:,1]]-ep[:,p[:,0]]-u))>1e-4:ok=False;break
            off[int(c)]=ep*f;trial[ii]+=ep*f
        if ok:ok=all(split_ok(y,f,w) for y in trial)
        if not ok:rejected.append(int(g));continue
        result[idx]=trial;labels[idx]=c0;newref[idx]=r0;nmerge+=len(cc)-1;offsets.update(off)
    return result,labels,newref,nmerge,rejected,offsets

def load_inputs(base,lattice):
    root=base/'hengshui_continuous_backbone_v1';arc=root/'observations.h5';sol=root/'solve/solutions.h5';req(not (root/'WORKFLOW_INCOMPLETE').exists() and not (root/'INCOMPLETE').exists() and not (sol.parent/'INCOMPLETE').exists(),'incomplete baseline');req(not (lattice/'INCOMPLETE').exists(),'incomplete lattice')
    with h5py.File(arc) as h,h5py.File(sol) as s,np.load(lattice/'arc_candidates.npz',allow_pickle=False) as z:
        req(h.attrs['schema']=='pystamps.measurement.v1' and h.attrs['status']=='complete_observation_migration','archive schema');req(s.attrs['schema']=='pystamps.measurement.r2.v1' and s.attrs['status']=='complete_candidate_adjustment' and Path(s.attrs['source']).resolve()==arc.resolve(),'solution provenance');req(Path(json.loads((lattice/'summary.json').read_text())['source']).resolve()==arc.resolve(),'lattice provenance')
        e=s['catalog/e'][:];rad=s['catalog/rad'][:];xy=s['catalog/xy'][:];occ=s['catalog/occ'][:];kind=s['catalog/kind'][:];g=s['linked'];d=s['axis/dates'][:].astype('U8');pairs=s['axis/pairs'][:];tr=s['axis/train_mask'][:].astype(bool);p=pairs[tr];f=float(s.attrs['los_factor_mm_per_rad']);w=slope(d)
        req(np.array_equal(e,h['legacy_arcs/edges'][:]) and np.array_equal(rad,h['catalog/radar_xy'][:][occ]) and np.array_equal(kind,h['catalog/kind'][:][occ]) and np.array_equal(occ,h['legacy_arcs/catalog_occurrence_index'][:]) and np.array_equal(d,h['axis/dates'][:].astype('U8')) and np.array_equal(pairs,h['axis/pairs'][:]) and np.array_equal(tr,h['axis/train_mask'][:].astype(bool)) and f==float(h.attrs['los_factor_mm_per_rad']),'archive identity');req(np.array_equal(z['dates'].astype('U8'),d) and np.array_equal(z['pairs'],pairs) and np.array_equal(z['train_mask'],tr) and np.array_equal(z['edges'],e[z['arc_index']]) and abs(float(z['los_factor'])-f)<1e-12,'lattice identity');req(np.array_equal(z['old_reason'],g['local_reason'][:][z['arc_index']]),'lattice old reason')
        old_ids=g['local_arc_index'][:];old_K=g['local_integer_offsets'][:];P=g['node_integer_potential'][:];orig=g['component'][:];ref=g['reference_index'][:];valid=g['candidate'][:].astype(bool);Y=g['total_los_mm'][:];keep=g['sync_keep'][:].astype(bool);req(np.isfinite(Y[valid]).all(),'candidate finite')
        Y[~valid]=np.nan;labels,inv=np.unique(orig[valid],return_inverse=True);comp=np.full(len(orig),-1,int);comp[valid]=inv;refs=np.unique(ref[valid]);req(np.all(valid[refs]) and np.array_equal(comp[valid],comp[ref[valid]]) and np.allclose(Y[refs],0,atol=1e-7),'reference identities')
        u,v=e[old_ids[keep]].T;req(np.array_equal(P[v]-P[u],old_K[keep]),'original kept arc integer parity')
        cat=h['catalog'];paths={tuple(k):v.decode() for k,v in zip(cat['source_group_ids'][:],cat['source_group_paths'][:])};src=cat['source_id'][:][occ];ix=cat['source_index'][:][occ];raw={}
        for r in refs:
            path=paths[(src[r],kind[r])];ep=[]
            for b in (0,1):
                gg=h[path if kind[r]==0 else path+'/'+('a' if b==0 else 'b')];req(np.array_equal(gg['radar_xy'][ix[r]],rad[r]),'reference observation identity');zz=gg['epoch_phasor'][ix[r]];req(np.isfinite(zz).all() and np.all(abs(zz)>0),'invalid reference');zz=zz.astype('c16')/abs(zz.astype('c16'));ep.append(np.angle(zz[p[:,1]]*zz[p[:,0]].conj()))
            raw[int(r)]=np.asarray(ep)
        lat=lattice_hypotheses(z,p,f,w)
    return locals() | dict(lat=lat,shape=P.shape[1:])

def selftest():
    # Two internally consistent components; three independent endpoint ties.
    comp=np.repeat(np.arange(2),4);P=np.zeros((8,2,3),'i8');e=np.array([[0,4],[1,5],[2,6],[3,7]]);K=np.repeat(np.array([[[1,0,1],[1,0,1]]]),4,axis=0);K[-1]=0
    v,*_=make_votes(e,comp,P,np.ones(8,bool),np.arange(4),K,{})
    l,r=select_ties(v,(2,3));req(len(l)==1 and l[0]['strength']==3,'redundant consensus');lab,S,used,bad=quotient(2,l,(2,3));req(lab[0]==lab[1] and np.array_equal(S[1],K[0]) and used.all() and not bad,'integer datum')
    # Four observations sharing a single endpoint cannot masquerade as redundancy.
    req(matches([(0,4),(0,5),(0,6),(0,7)])==1,'endpoint redundancy')
    # Rival with two independent endpoints vetoes consensus.
    e2=np.vstack((e,[[0,6]]));k2=np.concatenate((K,np.zeros((1,2,3),int)));v,*_=make_votes(e2,comp,P,np.ones(8,bool),np.arange(5),k2,{});req(not select_ties(v,(2,3))[0],'alternative veto')
    # Redundant quotient loop conflict rejects merge, not original components.
    q=[dict(c=0,d=1,k=np.ones((2,3),int)),dict(c=1,d=2,k=np.ones((2,3),int)),dict(c=0,d=2,k=np.zeros((2,3),int))];a,_,b,c=quotient(3,q,(2,3));req(np.array_equal(a,np.arange(3)) and not b.any() and c==1,'quotient conflict')
    # Exact reference offset from measured phase and node integer potential.
    p=np.array([[0,1],[1,2],[0,2]]);y=np.zeros((8,2,3));ref=np.repeat([0,4],4);raw={0:np.zeros((2,3)),4:np.zeros((2,3))};res,lab,rr,n,bad,_=re_reference(y,comp,ref,P,raw,np.array([0,0]),S,p,-4.4,np.array([-1,0,1.]));req(n==1 and not bad and np.allclose(res[4],np.tile([0,-4.4*TAU,-4.4*TAU],(2,1))),'exact gauge re-reference')
    # Contradictory split gauge rejected; original data unchanged.
    Sbad=S.copy();Sbad[1,1]=0;res,lab,rr,n,bad,_=re_reference(y,comp,ref,P,raw,np.array([0,0]),Sbad,p,-4.4,np.array([-1,0,1.]));req(n==0 and np.array_equal(res,y) and bad,'split guard')
    emit('COMP_SYNC_SELFTEST',checks=['three endpoint-disjoint ties','shared endpoint not redundancy','competing gauge veto','quotient conflict rejection','exact linked reference propagation','split preservation'])

def figures(out,q,records,links,used,newlab,Y,report):
    xy=q['xy']/1000;valid=q['valid'];old=q['comp'];e=q['e'];fig=out/'figures';fig.mkdir();
    def save(f,name):f.tight_layout();f.savefig(fig/name,dpi=160,bbox_inches='tight');plt.close(f);emit('COMP_SYNC_FIGURE',file=str(fig/name))
    f,aa=plt.subplots(1,2,figsize=(12,7))
    for a,l,t in zip(aa,[old,newlab],['Original valid components','Candidate datum synchronization']):a.scatter(*xy[valid].T,c=l[valid]%20,s=2,cmap='tab20');a.set_aspect('equal');a.set(title=t,xlabel='Easting (km)',ylabel='Northing (km)')
    ids=[i for j,l in enumerate(links) if used[j] for i in l['ids']];
    if ids:aa[1].add_collection(LineCollection(xy[e[ids]],colors='black',linewidths=.5,alpha=.65))
    save(f,'01_component_sync.png');f,aa=plt.subplots(1,2,figsize=(12,5));x=[r['primary_disjoint'] for r in records];y=[r['alternative_disjoint'] for r in records];aa[0].scatter(x,y,s=12,alpha=.6);aa[0].axvline(3,ls='--');aa[0].axhline(2,ls='--');aa[0].set(xlabel='Primary endpoint-disjoint ties',ylabel='Competing endpoint-disjoint ties',title='Relative integer datum evidence');names=['insufficient_redundancy','ambiguous','retained','rejected_quotient_or_split'];aa[1].bar(['Insufficient','Ambiguous','Retained','Rejected'],[sum(r['status']==s for r in records) for s in names]);aa[1].set(ylabel='Component pairs',title='Quotient tie decisions');save(f,'02_integer_hypotheses.png')
    f,aa=plt.subplots(1,2,figsize=(12,7));delta=(Y[valid,0]-q['Y'][valid,0])@q['w'];z=aa[0].scatter(*xy[valid].T,c=delta,s=3,cmap='coolwarm');f.colorbar(z,ax=aa[0],label='Datum change (mm/yr)');z=aa[1].scatter(*xy[valid].T,c=np.sqrt(np.mean((Y[valid,0]-Y[valid,1])**2,axis=1)),s=3,cmap='viridis');f.colorbar(z,ax=aa[1],label='A/B RMS (mm)');
    for a,t in zip(aa,['Candidate reference shift only','Post-merge repeatability']):a.set_aspect('equal');a.set(title=t,xlabel='Easting (km)',ylabel='Northing (km)')
    save(f,'03_reference_and_split.png')
    # GNSS values are read only after all graph and candidate decisions.
    from pyproj import Transformer
    sites=np.column_stack(Transformer.from_crs(4326,32650,always_xy=True).transform([115.549,115.735],[37.997,37.494]));dist=np.linalg.norm(q['xy'][:,None,:]-sites[None,:,:],axis=2);m=[valid&(q['kind']==0)&(dist[:,i]<=100) for i in range(2)];shared=set(newlab[m[0]])&set(newlab[m[1]]);f,aa=plt.subplots(1,2,figsize=(11,5));
    for j,a in enumerate(aa):
        s=valid&(dist[:,j]<=2500);a.scatter(*(q['xy'][s]-sites[j]).T/1000,c=newlab[s]%20,s=4,cmap='tab20');a.plot(0,0,'k*');a.add_patch(plt.Circle((0,0),.1,fill=False));a.set_aspect('equal');a.set(title='HS0'+str(j+1),xlabel='East offset (km)',ylabel='North offset (km)')
    save(f,'04_gnss_support.png');truth=q['base']/'hengshui_s61_ultimate_aps_v1/station_differential.csv';gn=dict(status='blocked_no_common_component',station_ps=[int(x.sum()) for x in m],common_components=sorted(map(int,shared)),note='Approximate GNSS coordinates, total LOS only, GNSS not used for selection')
    f,aa=plt.subplots(2,1,figsize=(10,7),sharex=True);gd=np.array([],dtype='U8');gy=np.array([])
    if truth.is_file():
        with truth.open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h));gd=np.array([r['date'].replace('-','') for r in rows]);gy=np.array([float(r['gnss_mm']) for r in rows]);req(len(np.unique(gd))==len(gd),'duplicate GNSS dates')
        z=np.isfinite(gy)
        if np.any(z):aa[0].plot(dates64(gd[z]),gy[z]-gy[z][0],label='GNSS HS01-HS02')
    if shared and len(gd):
        c=min(shared,key=lambda j:(-min(np.sum(s&(newlab==j)) for s in m),j));ix=[]
        for j in range(2):
            k=np.flatnonzero(m[j]&(newlab==c));ix.append(k[np.argsort(dist[k,j],kind='stable')[:5]])
        dd,ia,ib=np.intersect1d(q['d'],gd[np.isfinite(gy)],return_indices=True);yy=gy[np.isfinite(gy)][ib];pred=np.median(Y[ix[0],0],axis=0)[ia]-np.median(Y[ix[1],0],axis=0)[ia]
        if len(dd)<10:gn['status']='insufficient_common_dates'
        if len(dd)>=10:
            yy-=yy[0];pred-=pred[0];err=pred-yy;aa[0].clear();aa[0].plot(dates64(dd),yy,label='GNSS');aa[0].plot(dates64(dd),pred,label='Candidate total LOS');aa[1].plot(dates64(dd),err);gn.update(status='exploratory_differential',component=int(c),dates=len(dd),los=stats(err),rate_bias_mm_yr=float(err@slope(dd)),radar_xy=[q['rad'][i].tolist() for i in ix])
    elif shared:gn['status']='missing_gnss_csv'
    if gn['status']!='exploratory_differential':aa[1].text(.5,.5,gn['status'],ha='center',transform=aa[1].transAxes)
    if aa[0].lines:aa[0].legend()
    aa[0].set(ylabel='Relative LOS (mm)');aa[1].set(ylabel='InSAR - GNSS (mm)',xlabel='Date');save(f,'05_gnss_validation.png');report['gnss']=gn;emit('COMP_SYNC_GNSS',**gn)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--base',type=Path,default=BASE);a.add_argument('--repo',type=Path,default=REPO);a.add_argument('--lattice',type=Path);a.add_argument('--out',type=Path);a.add_argument('--selftest',action='store_true');a=a.parse_args();selftest()
    if a.selftest:return
    start=time.monotonic();module=a.repo/'pystamps/measurement/component_sync.py';req(module.parent.is_dir(),'measurement module missing');src=Path(__file__).read_bytes();req(not module.exists() or module.read_bytes()==src,'different installed candidate; not overwritten');
    if not module.exists():module.write_bytes(src)
    emit('COMP_SYNC_INSTALL',path=str(module),sha256=hashlib.sha256(src).hexdigest());lat=a.lattice or a.base/'hengshui_conditional_lattice_20261218_182750';q=load_inputs(a.base,lat);q['base']=a.base
    out=a.out or a.base/('hengshui_component_sync_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();shape=q['shape'];n=len(q['labels']);v,internal,cross,eligible=make_votes(q['e'],q['comp'],q['P'],q['valid'],q['old_ids'],q['old_K'],q['lat']);links,recs=select_ties(v,shape);lab,S,used,bad=quotient(n,links,shape);Y,newlab,newref,nmerge,reject,offsets=re_reference(q['Y'],q['comp'],q['ref'],q['P'],q['raw'],lab,S,q['p'],q['f'],q['w']);
    for j,l in enumerate(links):
        used[j]&=lab[l['c']] not in reject;l['rec']['status']='retained' if used[j] else 'rejected_quotient_or_split'
    # Validate every retained integer gauge against the actual supported hypotheses.
    for j,l in enumerate(links):
        if used[j]:req(np.array_equal(S[l['d']]-S[l['c']],l['k']),'retained quotient integer mismatch')
    # Verify exact original internal relative series.
    for c in range(n):
        idx=np.flatnonzero(q['valid']&(q['comp']==c));r=int(q['ref'][idx[0]]);req(np.max(abs(Y[idx]-Y[r]-q['Y'][idx]))<1e-7,'old relative LOS changed')
    rec=dict(valid_nodes=int(q['valid'].sum()),old_components=n,new_components=int(len(np.unique(newlab[q['valid']]))),merged_components=nmerge,old_local_arcs=len(q['old_ids']),lattice_sample_arcs=len(q['lat']),eligible_arcs=len(eligible),cross_component_arcs=len(cross),component_pairs=len(v),consistent_internal_arcs=len(internal),candidate_links=len(links),retained_links=int(used.sum()),inconsistent_quotient_blocks=bad,split_or_closure_rejected_blocks=len(reject),publication_allowed=False,production_solver_changed=False,scope='candidate total LOS datum transfer only; no absolute accuracy or full ILS claim');emit('COMP_SYNC_RESULT',**rec)
    with h5py.File(out/'candidate.h5','x') as h:
        h.attrs.update(schema='pystamps.component_sync.v1',source=str(q['sol']),publication_allowed=False);h['dates']=q['d'].astype('S8');h['radar_xy']=q['rad'];h['xy_m']=q['xy'];h['kind']=q['kind'];h['valid']=q['valid'];h['original_component']=q['orig'];h['candidate_component']=newlab;h['candidate_reference_index']=newref;h.create_dataset('candidate_total_los_mm',data=Y,compression='gzip');h['component_original_labels']=q['labels'];h['quotient_integer_shift']=S;h['quotient_group']=lab;h['retained_link_pairs']=np.asarray([[l['c'],l['d']] for j,l in enumerate(links) if used[j]],int).reshape(-1,2);h['retained_link_arc_ids']=np.asarray([i for j,l in enumerate(links) if used[j] for i in l['ids']],int);h['retained_link_arc_indptr']=np.r_[0,np.cumsum([len(l['ids']) for j,l in enumerate(links) if used[j]])].astype(int)
    (out/'tie_decisions.json').write_text(json.dumps(recs,indent=2));figures(out,q,recs,links,used,newlab,Y,rec);(out/'summary.json').write_text(json.dumps(rec,indent=2));zpath=out/'hengshui_component_sync_figures.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in [*sorted((out/'figures').glob('*.png')),out/'summary.json',out/'tie_decisions.json']:z.write(p,p.relative_to(out))
    (out/'INCOMPLETE').unlink();emit('COMP_SYNC_DONE',output=str(out),archive=str(zpath),seconds=time.monotonic()-start,sar_raster_reads=0,publication_allowed=False,production_solver_changed=False)
if __name__=='__main__':main()
