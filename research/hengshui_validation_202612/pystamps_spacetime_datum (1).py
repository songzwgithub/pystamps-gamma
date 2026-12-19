#!/usr/bin/env python3
"""Multi-baseline spatial-temporal R4 component datum candidate.
Uses all cached measured lag edges, two edge-disjoint spatial folds and two
supports. Joint reduced integer L1 adjustment; LP certificate or integer
feasibility at the LP bound. Only identifiable contrasts on the optimal face
are exported. No new SAR I/O, no GNSS fit, no change to R4 internal solutions.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse, csv, hashlib, importlib, json, sys, time, zipfile
from pathlib import Path
import numpy as np
import h5py
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack
from scipy.sparse.csgraph import connected_components, breadth_first_order
from scipy.sparse.linalg import splu, lsmr
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.linalg import svd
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
    if not c:raise RuntimeError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def wrap(x):return np.angle(np.exp(1j*x))
def stat(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];return dict(n=int(len(x)),rms=float(np.sqrt(np.mean(x*x))),median=float(np.median(x)),p95_abs=float(np.quantile(abs(x),.95))) if len(x) else dict(n=0)
def dates64(d):return np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in np.asarray(d).astype('U8')])
def rate(d,y):
    t=(dates64(d)-dates64(d)[0]).astype(float)/365.2425;t-=t.mean();return y@(t/(t@t))
def labels(n,e):
    e=np.asarray(e,int).reshape(-1,2);return connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr(),directed=False)[1]

def load(a,old):
    q=old.load(a.base)
    with h5py.File(q['arc'],'r') as h,h5py.File(q['sol'],'r') as s:
        p=s['axis/pairs'][:].astype(int);np.testing.assert_array_equal(p,h['axis/pairs'][:]);occ=s['catalog/occ'][:];cat=h['catalog'];src=cat['source_id'][:][occ];ix=cat['source_index'][:][occ];paths={tuple(k):v.decode() for k,v in zip(cat['source_group_ids'][:],cat['source_group_paths'][:])};raw=np.full((len(occ),2,len(p)),np.nan+1j*np.nan,'c8')
        for key in sorted(paths):
            j=np.flatnonzero((src==key[0])&(q['kind']==key[1]));
            if not len(j):continue
            ui,iv=np.unique(ix[j],return_inverse=True)
            for b in (0,1):
                g=h[paths[key] if key[1]==0 else paths[key]+'/'+('a' if b==0 else 'b')];np.testing.assert_array_equal(g['radar_xy'][ui][iv],q['rad'][j]);raw[j,b]=g['direct_complex'][ui][iv]
        adj=np.flatnonzero(p[:,1]-p[:,0]==1);np.testing.assert_array_equal(raw[:,:,adj],q['raw']);q['raw']=raw;q['pairs']=p
    return q

def prepare(q):
    n=len(q['ok']);ok=q['ok'];ref=q['ref'];kind=q['kind'];comp=q['comp'];ep=q['ep'];Y=q['Y'];f=q['f'];T=len(q['d'])
    theta=np.angle(ep.astype('c16')*ep[:,:,:1].conj());z=theta.copy();ids=np.flatnonzero(ok);z[ids]=Y[ids]/f+theta[ref[ids]]
    err=float(np.max(abs(wrap(z[ids]-theta[ids])),initial=0));req(err<2e-4,'R4 epoch congruence failed')
    # Contract all R4 valid components, including DS-referenced ones for
    # spatial path calculation. Only PS-referenced gauges enter cross-support
    # equality factors (identical reference phase in A and B).
    _,group=np.unique(np.where(ok,comp,n+np.arange(n)),return_inverse=True);ng=int(group.max()+1);refs=np.unique(ref[ok]);psrefs=refs[kind[refs]==0];req(len(psrefs)>0,'no PS reference');req(np.all(ok[refs]),'bad reference')
    sizes=np.bincount(group[ok],minlength=ng);gref=group[psrefs];order=np.argsort(gref);psrefs=psrefs[order];gref=gref[order];req(len(np.unique(gref))==len(gref),'duplicate reference group');req(np.max(abs(wrap(theta[psrefs,0]-theta[psrefs,1])),initial=0)<2e-4,'PS support phase mismatch');G=len(gref);root=int(np.argmax(sizes[gref]));rid=int(psrefs[root]);gmap=np.full(ng,-1,int);gmap[gref]=np.arange(G);cg=gmap[group]
    u,v=q['e'].T;dist=np.linalg.norm(q['xy'][v]-q['xy'][u],axis=1);use=(group[u]!=group[v])&q['good'][u]&q['good'][v]&(q['geom'][u].max(1)<=.3)&(q['geom'][v].max(1)<=.3)&(dist>0)&((dist<=200.001)|((kind[u]==0)&(kind[v]==0)&(dist<=800.001)))
    # Disjoint spatial arc identity sets; not statistically independent pixels.
    fold=np.random.default_rng(20261218).integers(0,2,len(u));return dict(z=z,theta=theta,group=group,ng=ng,refs=psrefs,gref=gref,gmap=gmap,cg=cg,G=G,root=root,rid=rid,sizes=sizes[gref],u=u,v=v,dist=dist,use=use,fold=fold,err=err,T=T)

def path_solve(old,ng,e,k,w,gref,limit):
    # One numerical gauge per spatial CC; dummy root only fixes its offset.
    # No factor is formed between distinct original CCs. Certify relative
    # offsets on the *optimal face*, not just one arbitrary optimal LP vertex.
    lab=labels(ng,e);cnt=np.bincount(lab[gref],minlength=ng);use=cnt[lab[e[:,0]]] >= 2;ee=e[use];kk=k[use];ww=w[use];P=np.full(ng,np.nan);empty=np.full(ng,-1,int)
    if not len(ee):return P,empty,dict(status='no_cross_group_paths',arcs=0,groups=0,conflict=0,forced_arcs=0)
    gs=gref[cnt[lab[gref]]>=2];_,idx=np.unique(lab[gs],return_index=True);anchors=gs[idx];dummy=ng
    E=np.vstack((ee,np.column_stack((np.full(len(anchors),dummy),anchors))));K=np.r_[kk,np.zeros(len(anchors),int)];W=np.r_[ww,np.ones(len(anchors))]
    # Consistent graph: exact zero-cost forest, all actual constraints forced.
    G=coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(ng+1,ng+1)).tocsr();order,pred=breadth_first_order(G,dummy,directed=False,return_predecessors=True);first={}
    for (u,v),z in zip(E,K):first.setdefault((int(u),int(v)),int(z));first.setdefault((int(v),int(u)),-int(z))
    trial=np.full(ng+1,np.nan);trial[dummy]=0
    for v in order[1:]:u=int(pred[v]);trial[v]=trial[u]+first[(u,int(v))]
    if np.array_equal(trial[E[:,1]]-trial[E[:,0]],K):
        P=trial[:ng];lab2=labels(ng,ee);lab2[~np.isfinite(P)]=-1
        return P,lab2,dict(status='optimal_one_solution',arcs=int(len(ee)),groups=int(np.isfinite(P[gref]).sum()),conflict=0,forced_arcs=int(len(ee)),method='zero_cost_forest')
    flip=E[:,0]>E[:,1];E=np.sort(E,axis=1);K=np.where(flip,-K,K);tab,iv=np.unique(np.column_stack((E,K)),axis=0,return_inverse=True);W=np.bincount(iv,weights=W);E=tab[:,:2];K=tab[:,2];free=np.sort(order[1:]);index=np.full(ng+1,-1,int);index[free]=np.arange(len(free));m=len(E);rr=np.repeat(np.arange(m),2);cc=index[E].ravel();vv=np.tile([-1.,1.],m);keep=cc>=0
    B=coo_matrix((vv[keep],(rr[keep],cc[keep])),shape=(m,len(free))).tocsr();I=eye(m,format='csr');M=hstack((B,-I,I),format='csr');c=np.r_[np.zeros(len(free)),W,W]
    r=linprog(c,A_eq=M,b_eq=K.astype(float),bounds=[(None,None)]*len(free)+[(0,None)]*(2*m),method='highs-ds',options={'time_limit':float(limit)})
    if not r.success:return P,empty,dict(status='spatial_lp_unresolved',arcs=int(len(ee)),groups=0,conflict=0,forced_arcs=0)
    dual=r.eqlin.marginals;x=np.rint(r.x[:len(free)]);err=B@x-K;cost=float(W@abs(err));lb=float(K@dual);tol=1e-6*max(1.,cost,abs(lb));cert=(np.max(abs(x-r.x[:len(free)]),initial=0)<1e-6 and abs(cost-lb)<tol and abs(cost-r.fun)<tol and np.max(abs(B.T@dual),initial=0)<1e-6 and np.max(abs(dual)-W,initial=0)<1e-7)
    if not cert:return P,empty,dict(status='spatial_lp_uncertified',arcs=int(len(ee)),groups=0,conflict=0,forced_arcs=0)
    P[free]=x;force=(abs(dual)<W-np.maximum(1e-9,1e-7*W))&(err==0);actual=force[iv[:len(ee)]]
    lab2=labels(ng,ee[actual]);lab2[~np.isfinite(P)]=-1;bad=P[ee[:,1]]-P[ee[:,0]]!=kk
    return P,lab2,dict(status='optimal_one_solution',arcs=int(len(ee)),groups=int(np.isfinite(P[gref]).sum()),conflict=int(bad.sum()),forced_arcs=int(actual.sum()),method='strict_dual_face')

def factors(q,b,old,limit):
    z=b['z'];theta=b['theta'];u,v=b['u'],b['v'];group=b['group'];gref=b['gref'];ng=b['ng'];P=q['pairs'];rows=[];logs=[];start=time.monotonic()
    for t,(a,c) in enumerate(P):
        delta=z[:,:,c]-z[:,:,a];ph=wrap(theta[:,:,c]-theta[:,:,a]);r=q['raw'][:,:,t];coh=abs(r);rok=np.isfinite(r).all(1)&(coh.min(1)>=.35)&(abs(wrap(np.angle(r)-ph)).max(1)<=.8)
        dd=delta[v]-delta[u];small=wrap(dd);ok=b['use']&rok[u]&rok[v]&(abs(wrap(small[:,0]-small[:,1]))<=.5)&(abs(small).max(1)<np.pi-.35)
        w=np.minimum(coh[u].min(1),coh[v].min(1))**2*np.minimum(1,100/np.maximum(b['dist'],1))*np.maximum(.15,1-np.max(abs(small),axis=1)/np.pi)
        ans=[];ll=[];reports=[]
        for s in (0,1):
            i=np.flatnonzero(ok&(b['fold']==s));ee=np.column_stack((group[u[i]],group[v[i]]));kk=-np.rint(dd[i,s]/TAU).astype(int);X,L,report=path_solve(old,ng,ee,kk,w[i],gref,limit);ans.append(X[gref]);ll.append(L[gref]);reports.append(report)
        # For PS-reference gauges, reference phase is common across A/B.
        # A/B relative integers agree iff P_A-P_B is constant within a class.
        eligible=np.isfinite(ans).all(0)&(np.asarray(ll)>=0).all(0);j=np.flatnonzero(eligible);nfac=0;classes=0
        if len(j):
            key=np.column_stack((ll[0][j],ll[1][j],np.rint(ans[0][j]-ans[1][j]).astype(int)));_,inv=np.unique(key,axis=0,return_inverse=True)
            for cidx in np.unique(inv):
                js=j[inv==cidx]
                if len(js)<2:continue
                classes+=1;h=int(js[np.argmax(b['sizes'][js])]);
                # A star is a basis for the relative offsets, not independent
                # observations. All factors get unit weight; no VCE claim.
                for g in js:
                    if g==h:continue
                    k=int(round(ans[0][g]-ans[0][h]));req(k==int(round(ans[1][g]-ans[1][h])),'A/B class error');rows.append((h,int(g),int(a),int(c),k));nfac+=1
        rec=dict(edge=t,dates=[str(q['d'][a]),str(q['d'][c])],lag=int(c-a),eligible_arcs=int(ok.sum()),classes=classes,factors=nfac,branches=reports);logs.append(rec)
        if t%12==0 or t==len(P)-1:emit('ST_DATUM_EDGE',**rec,seconds=round(time.monotonic()-start,2))
    return np.asarray(rows,int).reshape(-1,5),logs

def design(rows,G,T,root):
    # k[root,t]=k[g,0]=0. Each factor is a four-term space-time difference.
    idx=np.full((G,T),-1,int);mask=np.ones((G,T),bool);mask[root]=False;mask[:,0]=False;idx[mask]=np.arange(mask.sum());rr=[];cc=[];vv=[]
    for i,(u,v,a,b,k) in enumerate(rows):
        for g,t,s in ((v,b,1),(v,a,-1),(u,b,-1),(u,a,1)):
            j=idx[g,t]
            if j>=0:rr.append(i);cc.append(j);vv.append(s)
    A=coo_matrix((vv,(rr,cc)),shape=(len(rows),int(mask.sum())),dtype=float).tocsr();A.eliminate_zeros();return A,idx

def optimal_l1(A,b,limit=120.):
    m,n=A.shape
    if not m or not n:return None,None,dict(status='no_factors')
    I=eye(m,format='csr');M=hstack((A,-I,I),format='csr');w=np.ones(m);c=np.r_[np.zeros(n),w,w];lo=np.r_[np.full(n,-np.inf),np.zeros(2*m)];hi=np.full(n+2*m,np.inf)
    r=linprog(c,A_eq=M,b_eq=b,bounds=list(zip(lo,hi)),method='highs-ds',options={'time_limit':float(limit)})
    if not r.success:return None,None,dict(status='lp_unresolved',message=str(r.message)[:160])
    dual=r.eqlin.marginals;lb=float(b@dual);cert=abs(lb-r.fun)<1e-6*max(1.,abs(lb)) and np.max(abs(A.T@dual),initial=0)<1e-6 and np.max(abs(dual),initial=0)<=1+1e-7;
    if not cert:return None,None,dict(status='joint_lp_uncertified');
    x=np.rint(r.x[:n]);cost=float(abs(A@x-b).sum());method='integer_LP_optimum'
    if abs(cost-lb)>1e-6:
        # LP matrix not TU; try integer feasibility at the certified LP bound.
        C=vstack((M,csr_matrix(c[None,:])),format='csr');lower=np.r_[b,-np.inf];upper=np.r_[b,lb+1e-7];res=milp(np.zeros_like(c),integrality=np.r_[np.ones(n),np.zeros(2*m)],bounds=Bounds(lo,hi),constraints=LinearConstraint(C,lower,upper),options={'time_limit':float(limit)})
        if res.x is None:return None,None,dict(status='no_certified_integer_at_LP_bound',lp_bound=lb,mip_status=int(res.status))
        x=np.rint(res.x[:n]);cost=float(abs(A@x-b).sum());method='integer_feasible_at_LP_bound'
        if abs(cost-lb)>1e-6:return None,None,dict(status='no_certified_integer_at_LP_bound',lp_bound=lb,integer_cost=cost)
    # For ALL optimal solutions: dual-strict residual rows must be exactly zero.
    # A zero objective forces every row. This is a sufficient certificate,
    # not a claim that the remaining coordinates are necessarily ambiguous.
    res=A@x-b;forced=(abs(r.eqlin.marginals)<1-1e-7)&(res==0)
    if cost==0:forced[:]=True
    req(np.all(res[forced]==0),'forced equality not satisfied')
    return x,A[forced].tocsr(),dict(status=method,lp_bound=lb,integer_cost=cost,violated_factors=int(np.count_nonzero(res)),factors=m,forced_equalities=int(forced.sum()),variables=n)

def identify(A,x):
    """Numerical sufficient uniqueness test for individual coordinates.
    Row-space tests and full-rank normal-block pivots; rank-deficient large
    blocks remain unresolved. No smoothing or zero-filling unknown gauges.
    """
    m,n=A.shape;known=np.zeros(n,bool);active=np.diff(A.tocsc().indptr)>0
    if not m:return known,dict(full_rank_blocks=0,rank_deficient_blocks=0,peeled=0)
    # Single-coordinate rows and iterative elimination of known coordinates.
    while True:
        co=A.tocoo();keep=~known[co.col];count=np.bincount(co.row[keep],minlength=m);new=co.col[keep&(count[co.row]==1)];prev=known.sum();known[new]=True
        if known.sum()==prev:break
    peeled=int(known.sum());free=np.flatnonzero(active&~known);full=deficient=0
    if len(free):
        B=A[:,free].tocsr();gram=(B.T@B).tocsc();_,lab=connected_components(gram,directed=False)
        for g in np.unique(lab):
            ids=np.flatnonzero(lab==g);H=gram[ids][:,ids].tocsc();cert=False
            try:
                lu=splu(H);diag=abs(lu.U.diagonal());cert=diag.min()>1e-9*max(1.,diag.max())
                if cert:
                    # Confirm two deterministic inverse checks in original matrix.
                    for v in (np.ones(len(ids)),np.random.default_rng(43).normal(size=len(ids))):
                        s=lu.solve(v);cert=cert and np.max(abs(H@s-v))<1e-6
            except RuntimeError:cert=False
            if cert:known[free[ids]]=True;full+=1;continue
            deficient+=1
            # Dense local nullspace only for bounded small blocks.
            if len(ids)<=512:
                C=B[:,ids];C=C[np.diff(C.indptr)>0].toarray();_,s,Vh=svd(C,full_matrices=C.shape[0]<C.shape[1]);rank=int((s>1e-9*max(1.,s[0] if len(s) else 0)).sum());null=Vh[rank:];good=np.linalg.norm(null,axis=0)<1e-8;known[free[ids[good]]]=True
    return known,dict(full_rank_blocks=full,rank_deficient_blocks=deficient,peeled=peeled,known=int(known.sum()),active=int(active.sum()))

def contrast(A,known,c,limit=3000):
    # Certify a contrast directly, even if neither individual gauge is known.
    j=np.flatnonzero(c)
    if not len(j) or known[j].all():return True,0.
    if not A.shape[0]:return False,1.
    # A.T w = c is the row-space condition. Residual explicitly checked.
    w=lsmr(A.T,c,atol=1e-11,btol=1e-11,maxiter=limit)[0];err=float(np.max(abs(A.T@w-c)));return err<1e-7,err

def reconstruct(q,b,rows,limit):
    G,T,root=b['G'],b['T'],b['root'];A,idx=design(rows,G,T,root);rhs=rows[:,4].astype(float);x,forced,rep=optimal_l1(A,rhs,limit);n=len(q['ok']);K=np.full((G,T),np.nan);fixed=idx<0;K[fixed]=0;Z=np.full((n,2,T),np.nan);F=np.full((n,T),np.nan);known=np.zeros(A.shape[1],bool);solution=np.full(A.shape[1],np.nan)
    if x is None:
        forced=csr_matrix((0,A.shape[1]));info=dict(known=0,active=int(np.count_nonzero(np.diff(A.tocsc().indptr))))
    else:
        known,info=identify(forced,x);solution=x;K[~fixed]=np.where(known,x,np.nan)
    ids=np.flatnonzero(q['ok']&(b['cg']>=0));g=b['cg'][ids];z=b['z'];r=b['rid'];Z[ids]=(z[ids]+TAU*K[g,None,:]-z[r])*q['f']
    # Full support lift only at old PS-reference groups and certified dates.
    j=ids[q['fc'][ids]];g=b['cg'][j];ref=q['ref'][j];ph=np.angle(q['fe'][ref].astype('c16')*q['fe'][ref,:1].conj());pr=np.angle(q['fe'][r].astype('c16')*q['fe'][r,0].conj());F[j]=q['F'][j]+q['f']*(ph+TAU*K[g]-pr)
    # Existing group-internal full/split differences must be unchanged wherever
    # both the node and its reference are determined.
    for V,oldV in ((Z,q['Y']),(F,q['F'])):
        j=ids[np.isfinite(V[ids]).all(tuple(range(1,V.ndim)))];
        if len(j):req(np.max(abs(V[j]-V[q['ref'][j]]-oldV[j]),initial=0)<1e-5,'internal datum changed')
    rep.update(info,root_reference=int(r),ps_reference_groups=G,all_date_groups=int(np.isfinite(K).all(1).sum()),full_split_nodes=int(np.isfinite(Z).all((1,2)).sum()),full_support_nodes=int(np.isfinite(F).all(1).sum()),partial_group_epochs=int(np.isfinite(K).sum()),scope='joint reduced L1 candidate; fixed R4 internal gauges, two disjoint arc sets, proxy weights; not physical truth')
    return dict(K=K,Z=Z,F=F,report=rep,forced=forced,idx=idx,known=known,x=solution,rows=rows)

def temporal_check(q,b,rows,limit):
    # Lag2 factors are excluded from this separate fit. Full-fit results use
    # all lags. Linked covariance used all epochs; not independent raw SAR.
    lag=rows[:,3]-rows[:,2];tr=rows[lag!=2];te=rows[lag==2];A,idx=design(tr,b['G'],b['T'],b['root']);x,F,rep=optimal_l1(A,tr[:,4].astype(float),limit)
    report=dict(train_factors=len(tr),heldout_factors=len(te),fit=rep,policy='lag2 excluded from reduced datum fit only; shared linked observations')
    if x is None:return report
    known,info=identify(F,x);B,_=design(te,b['G'],b['T'],b['root']);C=B.tocoo();bad=np.bincount(C.row[~known[C.col]],minlength=len(te));valid=bad==0;err=(B@x-te[:,4])[valid];report.update(rank=info,testable=int(valid.sum()),integer_disagreements=int(np.count_nonzero(err)),cycles=stat(err));return report

def gnss(q,b,z,truth):
    sites=np.column_stack(Transformer.from_crs(4326,32650,always_xy=True).transform(*SITES.T));dist=np.linalg.norm(q['xy'][:,None,:]-sites[None,:,:],axis=2);sel=[];groups=[];sup=[];n=len(q['ok']);T=b['T'];rep=dict(status='blocked_no_identifiable_contrast',support=sup,metrics={},policy='fixed geometry-only 100 m PS; one component per site chosen by number and distance, GNSS never fitted; total LOS only')
    for j in (0,1):
        ids=np.flatnonzero(q['ok']&q['fc']&(q['kind']==0)&(b['cg']>=0)&(dist[:,j]<=100));gg=b['cg'][ids];gs=np.unique(gg)
        if len(gs):
            g=int(sorted(gs,key=lambda g:(-int((gg==g).sum()),float(dist[ids[gg==g],j].min()),int(g)))[0]);ids=ids[gg==g];ids=ids[np.argsort(dist[ids,j],kind='stable')[:5]]
        else:g=-1
        sel.append(ids);groups.append(g);sup.append(dict(site=NAMES[j],selected_ps=int(len(ids)),group=g,nearest_m=float(dist[ids,j].min()) if len(ids) else None))
    y=np.full(T,np.nan);gmask=np.zeros(T,bool);errors=np.full(T,np.nan);A=z['forced'];idx=z['idx'];x=z['x'];
    if all(len(i)>0 for i in sel) and (np.isfinite(x).all() or groups[0]==groups[1]):
        u,v=groups;ru,rv=b['refs'][[u,v]];base=np.median(q['F'][sel[0]],axis=0)-np.median(q['F'][sel[1]],axis=0);ph=lambda j:np.angle(q['fe'][j].astype('c16')*q['fe'][j,0].conj());base+=q['f']*(ph(ru)-ph(rv))
        for t in range(T):
            c=np.zeros(len(x));
            if idx[u,t]>=0:c[idx[u,t]]+=1
            if idx[v,t]>=0:c[idx[v,t]]-=1
            good,err=contrast(A,z['known'],c);errors[t]=err
            if good:gmask[t]=True;y[t]=base[t]+q['f']*TAU*(float(c@x) if np.any(c) else 0.)
    rep.update(identifiable_dates=int(gmask.sum()),total_dates=T,contrast_residual=stat(errors));gd=np.empty(0,'U8');gy=np.empty(0);matched=np.empty(0,int);res=np.empty(0)
    if truth.is_file():
        with truth.open(encoding='utf-8-sig',newline='') as f:rr=list(csv.DictReader(f));req(rr and {'date','gnss_mm'}<=set(rr[0]),'GNSS cache schema mismatch');gd=np.array([v['date'].replace('-','') for v in rr]);gy=np.array([float(v['gnss_mm']) for v in rr]);good=np.isfinite(gy);gd=gd[good];gy=gy[good];req(len(np.unique(gd))==len(gd),'duplicate GNSS dates')
        common,di,gi=np.intersect1d(q['d'],gd,return_indices=True);use=gmask[di];matched=di[use];obs=gy[gi[use]]
        if len(matched)>=10:
            pred=y[matched]-y[matched][0];res=pred-(obs-obs[0]);rep['status']='exploratory_identifiable_GNSS_differential';rep['metrics']=dict(dates=len(matched),start=str(q['d'][matched[0]]),end=str(q['d'][matched[-1]]),los_mm=stat(res),rate_bias_mm_yr=float(rate(q['d'][matched],res)))
    else:rep['status']='missing_GNSS_csv'
    return dict(report=rep,sites=sites,sel=sel,groups=groups,y=y,mask=gmask,errors=errors,gd=gd,gy=gy,matched=matched,res=res)

def save(fig,p):fig.tight_layout();fig.savefig(p,dpi=150,bbox_inches='tight');plt.close(fig);emit('ST_DATUM_FIGURE',file=str(p))
def figures(q,b,z,g,logs,out):
    d=out/'figures';d.mkdir();p=q['pairs'];n=len(q['d']);x=dates64(q['d']);sites=g['sites']/1000;f,aa=plt.subplots(2,1,figsize=(11,7));M=np.full((n,n),np.nan)
    for (a,c),l in zip(p,logs):M[a,c]=M[c,a]=l['factors']
    im=aa[0].imshow(M,origin='lower',aspect='auto');f.colorbar(im,ax=aa[0],label='Agreed component factors');aa[0].set(title='All measured temporal edges',xlabel='Epoch',ylabel='Epoch');aa[1].plot([l['eligible_arcs'] for l in logs],label='Eligible spatial arcs');aa[1].set(xlabel='Temporal edge index');aa[1].legend();save(f,d/'01_multibaseline_observations.png')
    f,aa=plt.subplots(1,2,figsize=(12,7));xy=q['xy']/1000;ok=q['ok'];cg=b['cg'];j=np.flatnonzero(ok&(cg>=0));k=np.isfinite(z['K']).sum(1)
    for ax,val,title in [(aa[0],q['comp']%20,'R4 independent components'),(aa[1],np.where(cg>=0,k[np.maximum(cg,0)],0),'Identifiable epochs per PS-reference component')]:
        ax.scatter(*xy.T,s=.3,c='.88');im=ax.scatter(*xy[j].T,c=val[j],s=4,linewidths=0);f.colorbar(im,ax=ax,shrink=.7);ax.scatter(*sites.T,marker='*',c='k');ax.set(title=title,xlabel='Easting (km)',ylabel='Northing (km)');ax.set_aspect('equal')
    save(f,d/'02_spatial_datum_coverage.png')
    f,aa=plt.subplots(2,1,figsize=(11,7));aa[0].imshow(np.isfinite(z['K']),aspect='auto',interpolation='nearest',vmin=0,vmax=1);aa[0].set(title='Component-by-epoch certified datum',ylabel='Component index');aa[1].plot(x,np.isfinite(z['K']).sum(0),label='Identifiable groups');aa[1].plot(x,g['mask']*b['G'],label='Station contrast identifiable (scaled)');aa[1].legend();save(f,d/'03_joint_identifiability.png')
    f,aa=plt.subplots(1,2,figsize=(12,7));forV=[z['Z'][:,0],z['F']]
    for ax,V,title in zip(aa,forV,['Split A total LOS rate','Full support total LOS rate']):
        good=np.isfinite(V).all(1);ax.scatter(*xy.T,c='.88',s=.3)
        if good.any():im=ax.scatter(*xy[good].T,c=rate(q['d'],V[good]),cmap='RdBu_r',s=4,linewidths=0);f.colorbar(im,ax=ax,label='mm/yr',shrink=.7)
        ax.scatter(*sites.T,marker='*',c='k');ax.set(title=title,xlabel='Easting (km)',ylabel='Northing (km)');ax.set_aspect('equal')
    save(f,d/'04_root_referenced_deformation.png')
    f,aa=plt.subplots(2,1,figsize=(11,7),sharex=True)
    if len(g['gd']):aa[0].plot(dates64(g['gd']),g['gy']-g['gy'][0],label='GNSS HS01-HS02',c='k')
    if g['mask'].any():aa[0].scatter(x[g['mask']],g['y'][g['mask']]-g['y'][g['mask']][0],s=14,label='Identifiable total LOS candidate')
    if len(g['res']):aa[1].plot(x[g['matched']],g['res'],'o-',ms=3)
    else:aa[1].text(.5,.5,g['report']['status'],ha='center',transform=aa[1].transAxes)
    if aa[0].get_legend_handles_labels()[0]:aa[0].legend()
    aa[0].set(ylabel='Relative LOS (mm)',title='GNSS never used for fit');aa[1].set(ylabel='InSAR - GNSS (mm)',xlabel='Date');save(f,d/'05_gnss_contrast.png')

def selftest():
    # Joint constraints may transfer a datum through different component/time
    # paths, not necessarily an adjacent-edge chain for the same component.
    G,T,root=3,4,0;K=np.array([[0,0,0,0],[0,2,3,5],[0,-1,4,2]]);r=[]
    for u,v,a,b in [(0,1,0,2),(0,1,1,3),(0,2,0,1),(0,2,1,2),(0,2,2,3),(1,2,0,3),(1,2,1,2)]:r.append((u,v,a,b,int(K[v,b]-K[v,a]-K[u,b]+K[u,a])))
    A,idx=design(np.array(r),G,T,root);x,F,rep=optimal_l1(A,np.array(r)[:,4],10);req(x is not None and rep['integer_cost']==0,'joint optimum');np.testing.assert_array_equal(x,K[idx>=0]);known,_=identify(F,x);req(known.all(),'joint rank certificate')
    # A contrast can be identifiable with both absolute variables unresolved.
    A=csr_matrix([[1.,-1.]]);x,F,rep=optimal_l1(A,np.array([2.]),10);known,_=identify(F,x);req(not known.any(),'independent datum falsely known');req(contrast(F,known,np.array([1.,-1.]))[0],'contrast lost');req(not contrast(F,known,np.array([1.,0.]))[0],'false absolute datum')
    # Conflicting equally weighted factors: no unique coordinate at optimum.
    A=csr_matrix([[1.],[1.]]);x,F,rep=optimal_l1(A,np.array([0.,2.]),10);req(rep['integer_cost']==2,'robust L1 objective');known,_=identify(F,x);req(not known.any(),'nonunique optimum promoted')
    # A four-term network need not be TU; reject if LP bound unattainable by integers.
    A=csr_matrix([[1.,1.],[1.,-1.]]);x,F,rep=optimal_l1(A,np.array([1.,0.]),5);req(x is None,'fractional LP optimum promoted')
    P,L,R=path_solve(None,2,np.array([[0,1],[0,1]]),np.array([0,2]),np.ones(2),np.array([0,1]),5);req(L[0]!=L[1] and R['forced_arcs']==0,'spatial nonunique offset promoted');P,L,R=path_solve(None,3,np.array([[0,1],[1,2],[0,2]]),np.array([1,2,3]),np.ones(3),np.array([0,2]),5);req(L[0]==L[2] and P[2]-P[0]==3,'spatial unique path lost');
    emit('ST_DATUM_SELFTEST',checks=['spatial optimal-face path uniqueness','multi-lag joint exact recovery','rootless identifiable contrast','nonunique L1 optimum rejection','fractional LP rejection'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--out',type=Path);p.add_argument('--spatial-time-limit',type=float,default=30);p.add_argument('--joint-time-limit',type=float,default=120);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    sys.path.insert(0,str(a.repo));old=importlib.import_module('pystamps.measurement.spatial_increment');q=load(a,old);b=prepare(q);out=(a.out or a.base/('hengshui_spacetime_datum_'+time.strftime('%Y%m%d_%H%M%S'))).resolve();out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();start=time.monotonic();module=a.repo/'pystamps/measurement/spacetime_datum.py';src=Path(__file__).read_bytes();req(not module.exists() or module.read_bytes()==src,'different module already exists')
    if not module.exists():module.write_bytes(src)
    emit('ST_DATUM_INPUT',nodes=len(q['ok']),arcs=len(q['e']),temporal_edges=len(q['pairs']),ps_reference_groups=b['G'],all_r4_groups=int(len(np.unique(q['comp'][q['ok']]))),root=b['rid'],congruence_rad=b['err'],policy='disjoint spatial arc folds; all measured lags; no GNSS fit');rows,logs=factors(q,b,old,a.spatial_time_limit);np.savez_compressed(out/'quotient_factors.npz',factors=rows,reference_indices=b['refs'],pairs=q['pairs']);emit('ST_DATUM_FACTORS',total=len(rows),by_lag={str(i):int(np.count_nonzero(rows[:,3]-rows[:,2]==i)) for i in np.unique(q['pairs'][:,1]-q['pairs'][:,0])});cv=temporal_check(q,b,rows,a.joint_time_limit);emit('ST_DATUM_TEMPORAL_CHECK',**cv);z=reconstruct(q,b,rows,a.joint_time_limit);emit('ST_DATUM_JOINT',**z['report']);g=gnss(q,b,z,a.base/'hengshui_s61_ultimate_aps_v1/station_differential.csv');emit('ST_DATUM_GNSS',**g['report']);figures(q,b,z,g,logs,out)
    with h5py.File(out/'datum_candidates.h5','x') as h:
        h.attrs.update(schema='pystamps.measurement.spacetime_datum.v1',source=q['arc'],r4_source=q['sol'],r4_full_source=q['full'],status='complete_candidate',publication_allowed=False,reference_index=b['rid'],los_factor_mm_per_rad=q['f']);
        for k,v in dict(dates=q['d'].astype('S8'),radar_xy=q['rad'],xy_m=q['xy'],kind=q['kind'],old_component=q['comp'],ps_reference_group=b['cg'],reference_indices=b['refs'],integer_datum=z['K'],total_los_mm=z['Z'],full_total_los_mm=z['F'],station_contrast_mm=g['y'],station_contrast_identifiable=g['mask']).items():h.create_dataset(k,data=v,compression='lzf')
    rep=dict(joint=z['report'],temporal_check=cv,gnss=g['report'],epochs=logs,seconds=time.monotonic()-start,sar_raster_reads=0,publication_allowed=False,production_solver_changed=False);(out/'summary.json').write_text(json.dumps(rep,indent=2,allow_nan=False));archive=out/'hengshui_spacetime_datum_figures.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zf:
        for f in [*sorted((out/'figures').glob('*.png')),out/'summary.json']:zf.write(f,str(f.relative_to(out)))
    (out/'INCOMPLETE').unlink();emit('ST_DATUM_DONE',output=str(out),archive=str(archive),seconds=rep['seconds'],publication_allowed=False,sar_raster_reads=0)
if __name__=='__main__':main()
