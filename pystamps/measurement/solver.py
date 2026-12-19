"""Unified R2/R4 native candidate solver (integer algorithms frozen).
Set exact_temporal_propagation=True for R4 exact redundant-edge propagation;
default False preserves exact R2 behavior for existing callers.
Uses existing geodetic_arc bounded multi-seed GLS; no globally certified ILS.
All covariance scales are explicit proxies, not calibrated precision estimates.
"""
from pathlib import Path
import json,time
import h5py
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from .store import read_axis,put,emit,stats,SCHEMA
from .model import require,unit
from .integer_graph import synchronize
from .joint import fit as joint_fit,inverse
TAU=2*np.pi
SIGMA=.25


def load_nodes(path):
    with h5py.File(path,'r') as h:
        require(h.attrs.get('schema')==SCHEMA and h.attrs.get('status')=='complete_observation_migration','incomplete R1 archive');ax=read_axis(h);lg=h['legacy_arcs'];cat=h['catalog'];occ=lg['catalog_occurrence_index'][:];e=lg['edges'][:].astype(int);n=len(occ);kind=cat['kind'][:][occ];src=cat['source_id'][:][occ];ix=cat['source_index'][:][occ];rad=cat['radar_xy'][:][occ];xy=cat['xy_m'][:][occ];site=lg['site'][:];old=lg['accepted'][:];paths={tuple(k):v.decode() for k,v in zip(cat['source_group_ids'][:],cat['source_group_paths'][:])}
        require(np.array_equal(rad,lg['radar_xy'][:]) and np.array_equal(kind,lg['kind'][:]) and np.array_equal(src,lg['tile_source'][:]) and np.array_equal(ix,lg['source_index'][:]),'R1 exact identity mismatch');require(len(np.unique(occ))==n and len(np.unique(np.column_stack((rad,kind)),axis=0))==n,'duplicate arc nodes');require(np.all(e>=0) and np.all(e<n) and np.all(e[:,0]!=e[:,1]) and len(np.unique(np.sort(e,axis=1),axis=0))==len(e),'invalid physical arcs')
        c=np.empty((n,2,ax.E),'c8');H=np.empty((n,2,ax.E));ep=np.full((n,2,ax.T),np.nan+1j*np.nan,'c8');valid=np.zeros((n,2),bool);geom=np.zeros((n,2));rank=np.empty(n)
        for k in sorted(paths):
            j=np.flatnonzero((src==k[0])&(kind==k[1]));
            if not len(j):continue
            p=paths[k];a=ix[j]
            for b in (0,1):
                g=h[p if k[1]==0 else p+'/'+('a' if b==0 else 'b')];require(np.array_equal(g['radar_xy'][:][a],rad[j]),'block identity mismatch');c[j,b]=g['direct_complex'][:][a];H[j,b]=g['height_edge_rad_per_m'][:][a];ep[j,b]=g['epoch_phasor'][:][a];valid[j,b]=g['epoch_valid'][:][a];rank[j]=g['rank'][:][a]
                if k[1]==1:geom[j,b]=g['quality/geometry_bound_rad_50m'][:][a]
        require(np.isfinite(H).all() and np.isfinite(geom).all() and np.isfinite(rank).all(),'invalid geometry or rank');return ax,dict(c=c,H=H,ep=ep,valid=valid,geom=geom,rank=rank,kind=kind,site=site,rad=rad,xy=xy,occ=occ,e=e,old=old)


def weight(g):
    g=np.clip(np.asarray(g,float),0,.999);return np.clip(g*g/np.maximum(1-g*g,1e-6),.02,4.)


def node_q(D,g,kind,representation,epoch_scale=None):
    """Explicit uncalibrated covariance proxy, valid basis required.
    Single-look/linked edges have only epoch noise; direct DS has additional
    edge residual variance. Mixed arcs sum the two endpoint proxies.
    """
    if representation=='linked' and kind==1:
        scale=1/max(float(np.median(weight(g))) if epoch_scale is None else epoch_scale,.02)
    else:scale=1.
    Q=SIGMA**2*scale*(D@D.T)
    if representation=='direct' and kind==1:Q+=np.diag(SIGMA**2/weight(g))
    return Q


def project(y,D,Q):
    WA=cho_solve(cho_factor(Q,lower=True,check_finite=False),D,check_finite=False);return np.linalg.solve(D.T@WA,WA.T@y)


def lifted_from_model(phi,model):
    k=np.rint((model-phi)/TAU).astype(np.int32);return phi+TAU*k,k


def arc_fit(phi,H,g,kind,u,v,b,D,tv,adj,representation,config,kernel,white,grams,weights_cache,scale_cache,base_white,*,exact_temporal_propagation=False):
    # phi is raw node phase, not wrapped arc phase; preserve exact integer
    # offsets relative to raw node difference for spatial synchronization.
    closing=representation=='linked' or (kind[u]==0 and kind[v]==0);ix=adj if closing else np.arange(len(D));raw=phi[v,b]-phi[u,b];w=np.angle(np.exp(1j*raw));hu=H[u,b];hv=H[v,b];h=(hu+hv)/2
    if closing:
        scale=float(scale_cache[u,b]+scale_cache[v,b]);Q=grams[1]*scale;W=base_white(scale)
    else:
        Q=grams[0]*2.;Q.flat[::len(Q)+1]+=SIGMA**2*((kind[u]==1)/weights_cache[u,b]+(kind[v]==1)/weights_cache[v,b]);W=white(Q)
    r=kernel(w[ix],hu[ix],hv[ix],tv[ix],W,config)
    if r.status!=0:return None,int(r.status)
    dh,rate=r.parameters;model=h*dh+tv*rate;lift,k=lifted_from_model(raw,model)
    # Keep kernel-selected integers exactly on the fit basis. Do not recover
    # them from LOS or substitute a new rounding branch at boundary ties.
    k[ix]=np.rint((r.unwrapped-raw[ix])/TAU).astype(np.int32);lift=raw+TAU*k
    ep=np.linalg.solve(D[ix,1:],lift[ix]) if closing else project(lift[ix],D[ix,1:],Q)
    if closing and exact_temporal_propagation:
        # R4: every redundant edge is determined by the independent temporal
        # integer basis. Never round it again against the linear model.
        prediction=D[:,1:]@ep
        k=np.rint((prediction-raw)/TAU).astype(np.int32)
        lift=raw+TAU*k
        res=lift-prediction
        if np.max(abs(res))>1e-4:return None,9
    elif closing:
        res=lift-D[:,1:]@ep
        if np.max(abs(res))>1e-4:return None,9
    else:
        res=lift-D[:,1:]@ep
        if np.sqrt(np.mean(res*res))>.7:return None,9
    return dict(k=k,ep=np.r_[0.,ep],dh=float(dh),rate=float(rate),score=float(r.model_score),gap=float(r.objective_gap),hypotheses=int(r.tested_hypotheses)),0


def estimate_arcs(ax,q,representation,*,progress=True,exact_temporal_propagation=False):
    from pystamps.phase.geodetic_arc import fit_geodetic_arc,ArcFitConfig,ArcVelocityGrid
    from pystamps.estimation.stochastic import MaskWhitening,ScaledWhitening
    tr=ax.train;D=ax.D[tr];p=ax.pairs[tr];adj=np.flatnonzero(p[:,1]-p[:,0]==1);require(len(adj)==ax.T-1 and np.linalg.matrix_rank(D[adj,1:])==ax.T-1,'adjacent training basis absent');d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in ax.dates]);t=(d-d[0]).astype(float)/365.2425;tw=t-t.mean();tw/=tw@tw;tv=D@t/ax.factor_mm
    z=q['c'][:,:,tr] if representation=='direct' else ax.edges_from_epoch(q['ep'])[:,:,tr];phi=np.angle(z.astype('c16'));g=abs(q['c'][:,:,tr]);H=q['H'][:,:,tr];kind=q['kind'];e=q['e'];valid=np.isfinite(z).all((1,2))&(abs(z)>0).all((1,2))
    config=ArcFitConfig(height_bound_m=50.,height_step_m=2.5,velocity_bound_mm_yr=150.,velocity_step_mm_yr=7.5,max_abs_node_height_m=50.,max_geometry_error_rad=.3,min_coherence=.85,min_objective_gap=4.,min_observations=8,max_seeds=8)
    grams=(SIGMA**2*(D@D.T),SIGMA**2*(D[adj]@D[adj].T));wc=weight(g);sc=np.ones((len(kind),2));
    if representation=='linked':sc[kind==1]=1/np.maximum(np.median(wc[kind==1],axis=2),.02)
    base=MaskWhitening(grams[1]);base_white=lambda scale:ScaledWhitening(base,scale);grids={len(D):ArcVelocityGrid(tv,config,work_bytes=64*1024**2),len(adj):ArcVelocityGrid(tv[adj],config,work_bytes=64*1024**2)}
    def kernel(w,hu,hv,v,W,c):return fit_geodetic_arc(w,hu,hv,v,W,c,velocity_grid=grids[len(v)])
    ids=[];ks=[];quality=[];params=[];gaps=[];hyp=[];reason=np.full(len(e),255,np.uint8);start=time.monotonic()
    for i,(u,v) in enumerate(e):
        if progress and i%10000==0:emit('R2_ARC_PROGRESS',representation=representation,completed=i,total=len(e),local_candidates=len(ids),seconds=round(time.monotonic()-start,2))
        if not (valid[u] and valid[v]):reason[i]=20;continue
        if np.count_nonzero(np.minimum(g[u],g[v]).min(0)>=.35)<20:reason[i]=21;continue
        if np.max(50*np.max(abs(H[u]-H[v]),axis=1)+q['geom'][u]+q['geom'][v])>.3:reason[i]=22;continue
        a,ra=arc_fit(phi,H,g,kind,u,v,0,D,tv,adj,representation,config,kernel,MaskWhitening,grams,wc,sc,base_white,exact_temporal_propagation=exact_temporal_propagation)
        if a is None:reason[i]=ra;continue
        if kind[u]==kind[v]==0:b=a;rb=0
        else:b,rb=arc_fit(phi,H,g,kind,u,v,1,D,tv,adj,representation,config,kernel,MaskWhitening,grams,wc,sc,base_white,exact_temporal_propagation=exact_temporal_propagation)
        if b is None:reason[i]=rb;continue
        delta=(a['ep']-b['ep'])*ax.factor_mm
        if np.sqrt(np.mean(delta**2))>3 or np.max(abs(delta))>=np.pi*abs(ax.factor_mm) or abs(delta@tw)>2 or abs(a['dh']-b['dh'])>10:reason[i]=23;continue
        reason[i]=0;ids.append(i);ks.append(np.stack((a['k'],b['k'])));quality.append(min(a['score'],b['score']));params.append([[a['dh'],a['rate']],[b['dh'],b['rate']]]);gaps.append([a['gap'],b['gap']]);hyp.append([a['hypotheses'],b['hypotheses']])
    ids=np.asarray(ids,int);K=np.asarray(ks,np.int32).reshape(-1,2,len(D));quality=np.asarray(quality,float);params=np.asarray(params,float).reshape(-1,2,2);gaps=np.asarray(gaps,float).reshape(-1,2);hyp=np.asarray(hyp,int).reshape(-1,2)
    report=dict(representation=representation,arcs=len(e),candidates=len(ids),legacy_overlap=int(q['old'][ids].sum()),reasons={str(int(k)):int(v) for k,v in zip(*np.unique(reason,return_counts=True))},hypotheses=stats(hyp),objective_gap=stats(gaps),seconds=time.monotonic()-start);emit('R2_LOCAL',**report)
    return dict(ids=ids,K=K,quality=quality,params=params,gaps=gaps,hyp=hyp,reason=reason,phi=phi,g=g,H=H,D=D,adj=adj,t=t,tw=tw,tv=tv,report=report)


def solve_component(ax,q,a,s,ids,reference,representation,b):
    D=a['D'];adj=a['adj'];f=ax.factor_mm;E=len(D);full=np.arange(E);kind=q['kind'];phi=a['phi'][:,b];H=a['H'][:,b];g=a['g'][:,b];P=s['potential'][:,b];others=ids[ids!=reference];basis=lambda i:adj if representation=='linked' or kind[i]==0 else full
    ri=basis(reference);qr=node_q(D[ri],g[reference,ri],kind[reference],representation,float(np.median(weight(g[reference]))));
    # M maps reference's independent noise coordinates into the node basis.
    expand=D[:,1:]@np.linalg.inv(D[adj,1:]);Mfull=expand if len(ri)==len(adj) else np.eye(E)
    ys=[];Qs=[];Ms=[];As=[];Bs=[];ok=[]
    for i in others:
        ix=basis(i);y=phi[i]-phi[reference]+TAU*(P[i]-P[reference])
        # For two closing endpoints the entire training network must be
        # temporally consistent in integer space, not merely modulo 2*pi.
        if len(ix)==len(adj) and len(ri)==len(adj):
            if np.max(abs(y-expand@y[adj]))>1e-4:continue
        Q=node_q(D[ix],g[i,ix],kind[i],representation,float(np.median(weight(g[i]))));ys.append(y[ix]);Qs.append(Q);Ms.append(Mfull[ix]);As.append(D[ix,1:]);Bs.append(np.column_stack((H[i,ix],a['tv'][ix])));ok.append(i)
    n=len(ids);total=np.full((n,ax.T),np.nan);cond=total.copy();std=total.copy();height=np.full(n,np.nan);heightstd=height.copy();rate=height.copy();closure=height.copy();refpos=int(np.flatnonzero(ids==reference)[0]);total[refpos]=0;cond[refpos]=0;std[refpos]=0;height[refpos]=heightstd[refpos]=rate[refpos]=closure[refpos]=0
    if not ok:return dict(total=total,conditional=cond,std=std,height=height,height_std=heightstd,rate=rate,closure=closure)
    free=joint_fit(ys,As,Qs,Ms,qr);phys=joint_fit(ys,Bs,Qs,Ms,qr);height_projector=np.linalg.pinv(D[:,1:])
    for j,i in enumerate(ok):
        row=int(np.searchsorted(ids,i));ep=free['beta'][j];r=free['residual'][j];closure[row]=float(np.sqrt(np.mean(r*r)))
        # Report candidates but do not output large temporal inconsistency.
        if not np.isfinite(ep).all() or closure[row]>.7 or np.max(abs(r))>np.pi:continue
        total[row]=f*np.r_[0.,ep];std[row]=abs(f)*np.r_[0.,np.sqrt(np.maximum(np.diag(free['covariance'][j]),0))];h,v=phys['beta'][j]
        if np.isfinite(h) and abs(h)<=50:
            # Exact endpoint coefficient, conditional reference height=0.
            he=height_projector@H[i];height[row]=h;heightstd[row]=np.sqrt(max(0,phys['covariance'][j][0,0]));rate[row]=v;cond[row]=total[row]-f*np.r_[0.,he*h]
    return dict(total=total,conditional=cond,std=std,height=height,height_std=heightstd,rate=rate,closure=closure)


def solve_branch(ax,q,out,representation,*,exact_temporal_propagation=False):
    a=estimate_arcs(ax,q,representation,exact_temporal_propagation=exact_temporal_propagation);n=len(q['rad']);e=q['e'][a['ids']];s=synchronize(n,e,a['K'],a['quality']);lab=s['component'];size=s['size'];red=s['redundancy'];keep=s['keep'];components=np.flatnonzero(size>1);degree=np.bincount(e[keep].ravel(),minlength=n);emit('R2_SYNC',representation=representation,local_arcs=len(e),conflicting_chords=s['conflicting_chords'],conflict_arcs=int(s['conflict'].sum()),bridge_arcs=int(s['bridge'].sum()),cycle_consistent_arcs=int(keep.sum()),components=int(len(size)),redundant_components=int(len(components)),nodes_in_redundant_components=int(size[components].sum()),largest_component=int(size.max()),cycle_count=int(red.sum()),cross_site_components=int(len(np.intersect1d(lab[q['site']==1],lab[q['site']==2]))))
    total=np.full((n,2,ax.T),np.nan);cond=total.copy();std=total.copy();height=np.full((n,2),np.nan);heightstd=height.copy();rate=height.copy();closure=height.copy();references=np.full(n,-1,int)
    for j,k in enumerate(components):
        ids=np.flatnonzero(lab==k);ref=int(ids[np.lexsort((ids,-degree[ids],-q['rank'][ids],q['kind'][ids]))[0]]);references[ids]=ref
        for b in (0,1):
            r=solve_component(ax,q,a,s,ids,ref,representation,b);total[ids,b]=r['total'];cond[ids,b]=r['conditional'];std[ids,b]=r['std'];height[ids,b]=r['height'];heightstd[ids,b]=r['height_std'];rate[ids,b]=r['rate'];closure[ids,b]=r['closure']
        if (j+1)%100==0:emit('R2_COMPONENT_PROGRESS',representation=representation,completed=j+1,total=len(components))
    split=total[:,0]-total[:,1];rms=np.sqrt(np.mean(split**2,axis=1));rd=abs(split@a['tw']);good=(references>=0)&np.isfinite(total).all((1,2))&(rms<=3)&(rd<=2)&(np.max(abs(split),axis=1)<np.pi*abs(ax.factor_mm));# reference alone is not a measurement; require other candidate in its component
    count=np.bincount(lab[good],minlength=len(size));good&=count[lab]>=2
    hold=np.full((n,2,int((~ax.train).sum())),np.nan);Dho=ax.D[~ax.train];raw=q['c'][:,:,~ax.train]
    for b in (0,1):
        ix=np.flatnonzero(good);r=references[ix];j=1-b;zz=raw[ix,j]*raw[r,j].conj();ok=(abs(raw[ix,j])>=.35)&(abs(raw[r,j])>=.35)&np.isfinite(zz);pred=total[ix,b]@Dho.T/ax.factor_mm;hold[ix,b]=np.where(ok,np.angle(zz*np.exp(-1j*pred)),np.nan)
    # No holdout selection: metrics are reported after all candidate decisions.
    m=good&(np.arange(n)!=references);rep=dict(representation=representation,candidate_nodes=int(m.sum()),reference_nodes=int((good&~m).sum()),ps=int((m&(q['kind']==0)).sum()),ds=int((m&(q['kind']==1)).sum()),split_total_los_rms_mm=stats(rms[m]),split_rate_mm_yr=stats(rd[m]),opposite_support_holdout_rad=stats(hold[m]),temporal_closure_rad=stats(closure[m]),conditional_height_m=stats(height[m]),proxy_los_std_mm=stats(std[m]),legacy_candidates=a['report']['legacy_overlap'],covariance_status='uncalibrated_proxy',holdout_status='direct training excludes lag2; linked EMI computed from full covariance; neither independent ground truth')
    emit('R2_ADJUST',**rep)
    g=out.create_group(representation);g.attrs.update(status='candidate_only',representation=representation,spatial_datum='independent_physical_component',covariance_status='uncalibrated_proxy',total_contains='residual DEM, APS, orbit and scattering bias; not corrected deformation',height_datum='conditional reference residual height zero; linear physical model',integer_status=('cycle_consistent bounded local candidates; exact temporal propagation; not globally certified ILS' if exact_temporal_propagation else 'cycle_consistent bounded local candidates; not globally certified ILS'),local_reason_codes='0 candidate; 1..8 existing geodetic_arc statuses; 9 temporal closure; 20 invalid data; 21 inadequate training strong edges; 22 geometry envelope; 23 A/B disagreement')
    for k,v in dict(local_arc_index=a['ids'],local_integer_offsets=a['K'],local_model_score=a['quality'],local_height_rate=a['params'],local_objective_gap=a['gaps'],local_tested_hypotheses=a['hyp'],local_reason=a['reason'],sync_keep=keep,sync_conflict=s['conflict'],sync_bridge=s['bridge'],node_integer_potential=s['potential'],component=lab,component_size=size,component_redundancy=red,reference_index=references,candidate=good,total_los_mm=total,conditional_height_corrected_los_mm=cond,proxy_los_std_mm=std,conditional_height_m=height,proxy_height_std_m=heightstd,conditional_model_rate_mm_yr=rate,temporal_closure_rad=closure,opposite_holdout_rad=hold).items():put(g,k,v)
    return rep



def raw_closure(ax,q):
    p=ax.pairs;lookup={tuple(x):i for i,x in enumerate(p)};tri=[]
    for i,j in p:
        for k in range(j+1,min(ax.T,j+4)):
            if (j,k) in lookup and (i,k) in lookup:tri.append((lookup[i,j],lookup[j,k],lookup[i,k]))
    if not tri:return
    u,v,w=np.array(tri).T;z=q['c'];a=z[:,:,u];b=z[:,:,v];c=z[:,:,w];r=np.angle(a*b*c.conj());valid=(np.minimum.reduce([abs(a),abs(b),abs(c)])>=.35)&np.isfinite(r)
    for name,k in [('PS',0),('DS',1)]:
        m=valid&(q['kind']==k)[:,None,None];emit('R2_RAW_CLOSURE',kind=name,triangles=len(tri),phase_rad=stats(r[m]),note='strong-edge raw closure; noise and scattering bias are not separated')


def compare_branches(h,ax,q):
    a,b=h['direct'],h['linked'];ok=a['candidate'][:]&b['candidate'][:];da=a['component'][:];db=b['component'][:];ya=a['total_los_mm'][:,0];yb=b['total_los_mm'][:,0];ids=np.flatnonzero(ok);diff=[];rate=[];anchors=[];groups=0
    d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in ax.dates]);t=(d-d[0]).astype(float)/365.2425;tw=t-t.mean();tw/=tw@tw
    if len(ids):
        keys=np.column_stack((da[ids],db[ids]));_,inv=np.unique(keys,axis=0,return_inverse=True)
        for j in np.unique(inv):
            ix=ids[inv==j]
            if len(ix)<2:continue
            ref=int(ix[np.lexsort((ix,-q['rank'][ix],q['kind'][ix]))[0]]);ix=ix[ix!=ref];r=(ya[ix]-ya[ref])-(yb[ix]-yb[ref]);diff.append(r);rate.append(r@tw);anchors.append(ref);groups+=1
    rep=dict(common_candidate_nodes=int(ok.sum()),comparison_groups=groups,common_nonreference_nodes=sum(len(x) for x in diff),total_los_difference_mm=stats(np.concatenate(diff) if diff else []),rate_difference_mm_yr=stats(np.concatenate(rate) if rate else []),note='same physical component intersection and common reference; not independent ground truth')
    emit('R2_COMPARE',**rep);return rep

def run(path,out,representations=('direct','linked'),*,exact_temporal_propagation=False):
    path=Path(path);out=Path(out);require(not out.exists(),'new output required');start=time.monotonic();ax,q=load_nodes(path);emit('R2_INPUT',archive=str(path),nodes=len(q['rad']),arcs=len(q['e']),dates=ax.T,train_edges=int(ax.train.sum()),holdout_edges=int((~ax.train).sum()),representations=list(representations),covariance_sigma_proxy_rad=SIGMA);out.mkdir(parents=True);(out/'INCOMPLETE').touch();reports=[];raw_closure(ax,q);comparison=None
    with h5py.File(out/'solutions.h5','x') as h:
        h.attrs.update(schema='pystamps.measurement.r2.v1',source=str(path),status='incomplete',covariance_status='uncalibrated_proxy',los_factor_mm_per_rad=ax.factor_mm);g=h.create_group('axis');put(g,'dates',ax.dates);put(g,'pairs',ax.pairs);put(g,'train_mask',ax.train);g=h.create_group('catalog');
        for k in ('rad','xy','occ','kind','site','e'):put(g,k,q[k])
        for representation in representations:reports.append(solve_branch(ax,q,h,representation,exact_temporal_propagation=exact_temporal_propagation));h.flush()
        if set(representations)=={'direct','linked'}:comparison=compare_branches(h,ax,q)
        h.attrs['status']='complete_candidate_adjustment'
    result=dict(status=('R4_candidate_adjustment_complete' if exact_temporal_propagation else 'R2_candidate_adjustment_complete'),exact_temporal_propagation=bool(exact_temporal_propagation),output=str(out),reports=reports,comparison=comparison,raster_read_calls=0,seconds=time.monotonic()-start,limitations=['bounded multi-seed grid not complete ILS; no calibrated fix probability','cycle consistency not proof of correct integers','all covariance scales proxy; overlapping supports correlated but not modeled','reference height zero conditional model, no automatic DEM/APS/orbit separation','direct and linked alternatives, not pooled; linked EMI uses full stack','no GNSS or deformation publication']);(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('R2_DONE',**result);return result
