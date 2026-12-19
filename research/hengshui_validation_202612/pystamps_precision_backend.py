#!/usr/bin/env python3
"""Component-aware precision backend candidate, independent of historical products.
Install as pystamps.measurement.precision_backend; no changes to R2 integer solution.
PS epoch MCF is a disagreement flag, not a truth label. Protected local APS is
cross-fitted, with no free linear velocity field subtraction. No raster reads.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k,'1')
import argparse, hashlib, json, sys, time, tempfile
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial import cKDTree, QhullError

BASE=Path('/home/s/software/pystamps-v2-validation')
REPO=Path('/home/s/software/pystamps-gamma-v2')
ALETSCH='pystamps_r3_precision_20261218_122037/native_project/solve/solutions.h5'
HENGSHUI='pystamps_rebuild_r2_20261218_112710/solutions.h5'
CHAIN='pystamps_precision_chain_20261218_123621/fixed_chain.npz'
OFF='aletsch_fast_audit_20261216-101713-518631/official_reference.h5'
DEMO=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc')
TAU=2*np.pi

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),rms=float(np.sqrt(np.mean(a*a))),median=float(np.median(a)),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a)))) if a.size else dict(n=0)
def key(p):return tuple(map(int,p))
def put(g,k,v):
    v=np.asarray(v);v=v.astype('S') if v.dtype.kind=='U' else v
    g.create_dataset(k,data=v,compression='lzf' if v.size and v.ndim else None)
def dates(d):return np.asarray(d).astype('U8')
def time_axis(d):
    d=dates(d);t=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in d]);t=(t-t[0]).astype(float)/365.2425;req(len(t)>=8 and np.all(np.diff(t)>0),'date axis');w=t-t.mean();return t,w/(w@w)
def basis(t):
    # Fix these modes before looking at any comparison data. Annual terms
    # are not identifiable over a short pilot; protect quadratic in both cases.
    x=(t-t.mean())/np.ptp(t);X=[np.ones(len(t)),x,x*x];names=['constant','linear','quadratic']
    if np.ptp(t)>=2:
        for k in (1,2):X.extend([np.sin(TAU*k*t),np.cos(TAU*k*t)]);names.extend([f'sin_{k}_per_year',f'cos_{k}_per_year'])
    X=np.column_stack(X);Q,R=np.linalg.qr(X);req(np.linalg.matrix_rank(X)==len(names),'temporal protection rank');return Q,names

def project_residual(y,Q):return y-(y@Q)@Q.T

def read_input(solution):
    with h5py.File(solution,'r') as s:
        req(s.attrs.get('schema')=='pystamps.measurement.r2.v1' and s.attrs.get('status')=='complete_candidate_adjustment','R2 solution status');d=dates(s['axis/dates'][:]);rad=s['catalog/rad'][:];xy=s['catalog/xy'][:];kind=s['catalog/kind'][:];occ=s['catalog/occ'][:];f=float(s.attrs['los_factor_mm_per_rad']);src=Path(s.attrs['source']);g=s['linked'];ok=g['candidate'][:].astype(bool);comp=g['component'][:];ref=g['reference_index'][:];total=g['total_los_mm'][:];cond=g['conditional_height_corrected_los_mm'][:];height=g['conditional_height_m'][:];p=s['axis/pairs'][:]
    n=len(rad);req(total.shape==cond.shape==(n,2,len(d)) and xy.shape==rad.shape==(n,2) and len(occ)==n and np.all(np.isfinite(total[ok])) and np.all(ref[ok]>=0) and np.array_equal(comp[ok],comp[ref[ok]]) and np.allclose(total[ref[ok]],0,atol=1e-6),'solution identity/reference')
    req(len(np.unique(np.column_stack((rad,kind)),axis=0))==n,'duplicate identities');req(src.is_file() and not (src.parent/'INCOMPLETE').exists(),'source observation archive missing/incomplete')
    h0=np.full((n,2),np.nan);ep=np.full((n,len(d)),np.nan+1j*np.nan,'c8')
    with h5py.File(src,'r') as a:
        req(a.attrs.get('schema')=='pystamps.measurement.v1' and a.attrs.get('status')=='complete_observation_migration','archive schema/status');np.testing.assert_array_equal(dates(a['axis/dates'][:]),d);np.testing.assert_array_equal(a['axis/pairs'][:],p);req(abs(f+float(a.attrs['wavelength_m'])*1000/(4*np.pi))<1e-8,'wavelength mismatch');c=a['catalog'];np.testing.assert_array_equal(c['radar_xy'][:][occ],rad);np.testing.assert_array_equal(c['kind'][:][occ],kind);sid=c['source_id'][:][occ];ix=c['source_index'][:][occ];paths={tuple(k):v.decode() for k,v in zip(c['source_group_ids'][:],c['source_group_paths'][:])}
        for (u,k),path in paths.items():
            j=np.flatnonzero((sid==u)&(kind==k)&ok)
            if not len(j):continue
            for b in (0,1):
                q=a[path if k==0 else path+'/'+('a' if b==0 else 'b')];np.testing.assert_array_equal(q['radar_xy'][:][ix[j]],rad[j]);h0[j,b]=q['initial_height_m'][:][ix[j]]
                if k==0 and b==0:ep[j]=q['epoch_phasor'][:][ix[j]]
    req(np.isfinite(h0[ok]).all() and np.isfinite(ep[ok&(kind==0)]).all(),'invalid native source values')
    return dict(d=d,rad=rad,xy=xy,kind=kind,ok=ok,comp=comp,ref=ref,total=total,cond=cond,height=height,h0=h0,ep=ep,f=f,source=str(src))

def integer_classes(y,u,f,tol=2e-4):
    # y and u must have the same physical datum up to a common epoch offset.
    delta=(y-y[0])/f-(u-u[0]);k=np.rint(delta/TAU).astype('i8');rem=delta-TAU*k;good=np.max(abs(rem),axis=1)<=tol
    if not good.all():return None,stat(rem),[]
    _,inv,counts=np.unique(k,axis=0,return_inverse=True,return_counts=True);major=int(np.argmax(counts));return (inv!=major if counts[major]>=.8*len(y) else None),stat(rem),sorted(map(int,counts),reverse=True)

def mcf_review(q,mesh_factory=None):
    # Two predeclared overlapping 500-m tilings. Local MCF uses native PS
    # observations, never R2 as a model; same SLC, not independent accuracy.
    if mesh_factory is None:
        from pystamps.phase.point_inversion import PointMCF
        mesh_factory=PointMCF
    n=len(q['rad']);tested=np.zeros(n,'i2');flag=np.zeros(n,'i2');ambig=np.zeros(n,'i2');rms=[];groups=skips=fail=0;reasons={};xy=q['xy'];y=q['total'][:,0];f=q['f'];d=q['d'];ps=q['ok']&(q['kind']==0)
    for c in np.unique(q['comp'][ps]):
        ids=np.flatnonzero(ps&(q['comp']==c));base=xy[ids].min(0)
        for shift in (0.,250.):
            blocks=np.floor((xy[ids]-base+shift)/500).astype(int);_,inv=np.unique(blocks,axis=0,return_inverse=True)
            for k in np.unique(inv):
                j=ids[inv==k]
                if len(j)<12 or np.linalg.matrix_rank(xy[j]-xy[j].mean(0))<2:skips+=1;continue
                if len(np.unique(xy[j],axis=0))!=len(j):skips+=1;continue
                try:
                    mesh=mesh_factory(xy[j]);edges=np.asarray(mesh.edges);dist=np.linalg.norm(xy[j[edges[:,1]]]-xy[j[edges[:,0]]],axis=1)
                    if np.max(dist,initial=0)>600:skips+=1;continue
                    ph=np.angle(q['ep'][j].astype('c16')*q['ep'][j,:1].conj());u=np.zeros((len(j),len(d)))
                    for e in range(1,len(d)):
                        # Short arcs incur higher cost for a whole-cycle adjustment.
                        u[:,e],_=mesh.unwrap(ph[:,e],reference=0,costs=100/np.maximum(dist,10))
                    u-=u[:,:1].copy();m,res,counts=integer_classes(y[j],u,f);groups+=1
                    if m is None:ambig[j]+=1;continue
                    tested[j]+=1;flag[j]+=m;rms.append(res['rms'])
                except (ValueError,RuntimeError,QhullError,np.linalg.LinAlgError) as e:
                    fail+=1;msg=type(e).__name__+': '+str(e)[:120];reasons[msg]=reasons.get(msg,0)+1
    report=dict(groups=groups,skipped_small_or_geometry=skips,failed_groups=fail,failure_reasons=reasons,ps=int(ps.sum()),tested_ps=int((tested>0).sum()),minority_disagreement_ps=int((flag>0).sum()),repeated_disagreement_ps=int((flag>=2).sum()),ambiguous_ps=int((ambig>0).sum()),congruence_rms_rad=stat(rms),note='MCF disagreement flags only; no integer repair or truth label')
    return tested,flag,ambig,report

def predictor(xy,h,r,blocks,controls,targets,*,scale=300.,radius=600.,guard=50.,max_neighbors=48):
    # Leave entire 100-m spatial block out, plus a target-centered guard.
    # Height regression only inside the sampled height range. A shared temporal
    # weighting across epochs is used, so protected modes remain orthogonal.
    out=np.full((len(targets),r.shape[1]),np.nan);count=np.zeros(len(targets),'i2');strat=np.zeros(len(targets),bool)
    if len(controls)<8:return out,count,strat
    tree=cKDTree(xy[controls]);neigh=tree.query_ball_point(xy[targets],radius)
    for a,(i,ls) in enumerate(zip(targets,neigh)):
        j=controls[np.asarray(ls,int)];dist=np.linalg.norm(xy[j]-xy[i],axis=1);keep=(dist>=guard)&np.any(blocks[j]!=blocks[i],axis=1);j=j[keep];dist=dist[keep]
        if len(j)<8:continue
        o=np.argsort(dist,kind='stable')[:max_neighbors];j=j[o];dist=dist[o];z=r[j];w=np.exp(-.5*(dist/scale)**2);center=np.median(z,axis=0);s=np.sqrt(np.mean((z-center)**2,axis=1));m=max(float(np.median(s)),.2);w*=np.minimum(1,2.5*m/np.maximum(s,1e-9))
        if w.sum()<=0 or (w.sum()**2/(w@w))<6:continue
        dh=h[j]-h[i];Z=np.ones((len(j),1));use=np.ptp(h[j])>=20 and np.min(dh)<=0<=np.max(dh) and np.std(dh)>=5
        if use:
            ZZ=np.column_stack((np.ones(len(j)),dh/50));G=ZZ.T@(w[:,None]*ZZ)
            if np.linalg.cond(G)<100:Z=ZZ;strat[a]=True
        pred=np.linalg.solve(Z.T@(w[:,None]*Z),Z.T@(w[:,None]*z))[0];out[a]=pred;count[a]=len(j)
    return out,count,strat

def block_cv(r,pred,blocks,valid):
    # Gauge-free score on held-out intra-block spatial residuals. Same blocks
    # are used for raw and corrected, no external comparator selection.
    raw=[];cor=[];better=0;nb=0;nn=0
    if not np.any(valid):return dict(blocks=0,points=0,passed=False)
    _,inv=np.unique(blocks,axis=0,return_inverse=True)
    for k in np.unique(inv[valid]):
        j=np.flatnonzero(valid&(inv==k))
        if len(j)<3:continue
        a=r[j]-r[j].mean(0);b=r[j]-pred[j];b-=b.mean(0);ra=float(np.mean(a*a));rb=float(np.mean(b*b));raw.append(ra);cor.append(rb);nb+=1;nn+=len(j);better+=int(rb<ra)
    if not nb:return dict(blocks=0,points=0,passed=False)
    ra=float(np.sqrt(np.mean(raw)));rb=float(np.sqrt(np.mean(cor)));ratio=rb/ra if ra>1e-12 else None
    return dict(blocks=nb,points=nn,raw_block_rms_mm=ra,corrected_block_rms_mm=rb,ratio=ratio,improved_blocks=better,passed=bool(nb>=5 and nn>=15 and ratio is not None and ratio<=.95 and better/nb>=.6))

def aps_candidate(q,tested,flag,ambig):
    t,w=time_axis(q['d']);Q,names=basis(t);n=len(q['rad']);xy=q['xy'];valid=q['ok'];y=q['total'];mean=y.mean(1);r=project_residual(mean,Q);h=q['h0'].mean(1);pred=np.full_like(mean,np.nan);cor=np.full_like(mean,np.nan);count=np.zeros(n,'i2');strat=np.zeros(n,bool);gated=np.zeros(n,bool);reports=[]
    for c in np.unique(q['comp'][valid]):
        j=np.flatnonzero(valid&(q['comp']==c));ref=int(q['ref'][j[0]]);req(ref in j and np.all(q['ref'][j]==ref),'component reference');control=j[(q['kind'][j]==0)&(flag[j]==0)&(ambig[j]==0)];block=np.floor((xy[j]-xy[j].min(0))/100).astype(int);# local index within component
        local_control=np.flatnonzero(np.isin(j,control));z,ct,st=predictor(xy[j],h[j],r[j],block,local_control,np.arange(len(j)));z=project_residual(z,Q);pred[j]=z;count[j]=ct;strat[j]=st;cv=block_cv(r[j],z,block,np.isin(j,control)&np.isfinite(z).all(1));a=int(np.flatnonzero(j==ref)[0]);supported=np.isfinite(z).all(1)&np.isfinite(z[a]).all()
        if supported.any():
            cc=z[supported]-z[a];cc-=cc[:,:1].copy();cor[j[supported]]=cc;gated[j[supported]]=cv['passed']
        reports.append(dict(component=int(c),points=len(j),ps_controls=len(control),mcf_tested_controls=int((tested[control]>0).sum()),supported=int(supported.sum()),elevation_models=int(st.sum()),reference_supported=bool(np.isfinite(z[a]).all()),cv=cv))
    # Candidate retains raw total and both support realizations. No automatic
    # residual DEM estimate is subtracted; same APS applied to A and B.
    supported=np.isfinite(cor).all(1)&valid;corr=y-cor[:,None,:];req(np.max(abs(cor[supported]@w),initial=0)<1e-8,'linear trend altered');req(np.max(abs(project_residual(cor[supported],Q)-cor[supported]+np.mean(cor[supported],axis=1,keepdims=True)),initial=0)<1e-7 if len(cor[supported]) else True,'protected subspace altered')
    # Rate and higher protected coefficients after temporal rebasing (constant may change).
    return dict(correction=cor,corrected=corr,supported=supported,gated=gated,count=count,strat=strat,basis=names,components=reports,report=dict(protected_modes=names,valid=int(valid.sum()),supported=int(supported.sum()),cv_gated=int(gated.sum()),components=len(reports),cv_pass_components=sum(x['cv']['passed'] for x in reports),correction_mm=stat(cor[supported]),rate_effect_mm_yr=stat(cor[supported]@w),note='candidate correction, not calibrated APS; internal block score assesses spatial residual gradients only; no linear field subtraction, no external comparator used'))

def gamma_comparison(base,demo,q,result):
    # Comparison occurs only after estimates are serialized. Fixed historical
    # pair cohort, exact identity and dates, same pairs for all tested methods.
    file=base/CHAIN;index=base/OFF;rr=demo/'results';ff=rr/'Aletsch_final_result';paths=[file,index,rr/'pt',rr/'pmask_multilook',ff/'pt',ff/'pmask_070A',ff/'pdisp_ts2']
    if not all(p.is_file() for p in paths):return dict(status='missing_comparator',missing=[str(p) for p in paths if not p.is_file()])
    with np.load(file,allow_pickle=False) as a:
        np.testing.assert_array_equal(dates(a['dates']),q['d']);rad=a['radar_xy'];pairs=a['gamma_pairs']
    with h5py.File(index,'r') as a:
        np.testing.assert_array_equal(dates(a['dates'][:]),q['d']);pt=a['radar_xy'][:];ty=a['support_type'][:]
    def raw(path,shape,typ):
        req(path.stat().st_size==int(np.prod(shape))*np.dtype(typ).itemsize,'GAMMA file size mismatch');return np.memmap(path,mode='r',dtype=typ,shape=shape)
    n=len(pt);np.testing.assert_array_equal(raw(rr/'pt',(n,2),'>i4'),pt);np.testing.assert_array_equal(raw(ff/'pt',(n,2),'>i4'),pt);np.testing.assert_array_equal(raw(rr/'pmask_multilook',(n,),'u1'),ty);m=(ty==0)&(raw(ff/'pmask_070A',(n,),'u1')==1);a={key(pt[i]):i for i in np.flatnonzero(m)};b={key(q['rad'][i]):i for i in np.flatnonzero(q['ok']&(q['kind']==0))};ok=np.array([key(p) in a and key(p) in b for p in rad]);j=np.flatnonzero(ok);ii=np.full(len(rad),-1,int);ii[j]=[b[key(rad[k])] for k in j];jj=np.full(len(rad),-1,int);jj[j]=[a[key(rad[k])] for k in j];p=pairs[ok[pairs].all(1)];p=p[q['comp'][ii[p[:,0]]]==q['comp'][ii[p[:,1]]]];g=raw(ff/'pdisp_ts2',(len(q['d']),n),'>f4');_,w=time_axis(q['d']);out={}
    for label,mask in [('all',q['ok']),('supported',result['supported']),('cv_gated',result['gated'])]:
        pp=p[mask[ii[p]].all(1)];left,right=ii[pp].T;ga=(np.asarray(g[:,jj[pp[:,1]]],float)-np.asarray(g[:,jj[pp[:,0]]],float)).T*1000;ga-=ga[:,:1].copy();stages={'total':q['total'][:,0],'conditional_height':q['cond'][:,0]}
        if label!='all':stages['protected_aps']=result['corrected'][:,0]
        metrics={}
        for name,y in stages.items():
            keep=np.isfinite(y[left]).all(1)&np.isfinite(y[right]).all(1);e=y[right[keep]]-y[left[keep]]-ga[keep];e-=e[:,:1].copy();metrics[name]=dict(pairs=int(keep.sum()),los_mm=stat(e),rate_mm_yr=stat(e@w))
        out[label]=dict(pairs=len(pp),points=int(len(np.unique(pp))),metrics=metrics)
    return dict(status='fixed_IPTA_algorithm_comparison_not_ground_truth',cohorts=out)

def run(solution,out,base,demo,compare=False,skip_mcf=False):
    start=time.monotonic();q=read_input(solution);out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();n=len(q['rad']);tested=flag=ambig=np.zeros(n,'i2');mr={'status':'explicitly_skipped'}
    if not skip_mcf:tested,flag,ambig,mr=mcf_review(q)
    emit('PRECISION_MCF',**mr);a=aps_candidate(q,tested,flag,ambig);emit('PRECISION_APS',**a['report'])
    for x in a['components']:
        if x['points']>=50:emit('PRECISION_COMPONENT',**x)
    with h5py.File(out/'precision_candidates.h5','x') as h:
        h.attrs.update(schema='pystamps.measurement.precision_candidate.v1',source=str(solution),publication_allowed=False,integer_policy='MCF flags only; R2 integers unchanged',correction_policy='component-local crossfit APS candidate; protected modes retained')
        for k,v in dict(dates=q['d'],radar_xy=q['rad'],xy_m=q['xy'],kind=q['kind'],component=q['comp'],reference_index=q['ref'],candidate=q['ok'],total_los_mm=q['total'],conditional_height_los_mm=q['cond'],mcf_tests=tested,mcf_disagreements=flag,mcf_ambiguous=ambig,protected_aps_mm=a['correction'],protected_los_mm=a['corrected'],aps_supported=a['supported'],aps_cv_gated=a['gated'],aps_control_count=a['count'],aps_elevation_model=a['strat']).items():put(h,k,v)
    cmp=gamma_comparison(base,demo,q,a) if compare else dict(status='not_supplied')
    emit('PRECISION_IPTA',**cmp);rep=dict(mcf=mr,aps=a['report'],components=a['components'],comparison=cmp,seconds=time.monotonic()-start,raster_read_calls=0,publication_allowed=False);(out/'summary.json').write_text(json.dumps(rep,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('PRECISION_BACKEND_DONE',output=str(out),seconds=rep['seconds'],publication_allowed=False);return rep

def selftest():
    rng=np.random.default_rng(42);d=np.array([(np.datetime64('2018-01-01')+np.timedelta64(12*i,'D')).astype(str).replace('-','') for i in range(84)]);t,w=time_axis(d);Q,names=basis(t);xy=np.array([(x,y) for x in range(0,600,25) for y in range(0,600,25)],float);n=len(xy);h=xy[:,0]/5;v=xy[:,0]*.05-xy[:,1]*.03;weather=project_residual(np.sin(t*21)[None,:],Q)[0];y=v[:,None]*t+(xy[:,0,None]/100+xy[:,1,None]/200)*weather;y-=y[:,:1].copy();y-=y[0].copy();q=dict(d=d,rad=xy.astype(int),xy=xy,kind=np.zeros(n,int),ok=np.ones(n,bool),comp=np.zeros(n,int),ref=np.zeros(n,int),total=np.stack((y,y),axis=1),h0=np.stack((h,h),axis=1));flags=np.zeros(n,int);a=aps_candidate(q,flags,flags,flags);req(a['supported'].sum()>500,'synthetic APS support');np.testing.assert_allclose(a['corrected'][a['supported'],0]@w,y[a['supported']]@w,atol=1e-9);np.testing.assert_allclose(a['corrected'][0],0,atol=1e-9);b=a['correction'];inj=v[:,None]*(t+t*t+np.sin(TAU*t)+.5*np.cos(2*TAU*t));inj-=inj[:,:1].copy();inj-=inj[0].copy();q['total']+=np.stack((inj,inj),axis=1);a2=aps_candidate(q,flags,flags,flags);np.testing.assert_allclose(b,a2['correction'],atol=1e-9,equal_nan=True);np.testing.assert_allclose((a2['corrected']-a['corrected'])[:,0],inj,atol=1e-9);u=np.zeros((12,8));z=np.zeros_like(u);z[-1,3]=-4.4*TAU;bad,_,cls=integer_classes(z,u,-4.4);req(cls==[11,1] and bad[-1] and bad.sum()==1,'integer class');bad,_,_=integer_classes(z+.1*np.arange(12)[:,None],u,-4.4);req(bad is None,'noncongruent rejection');emit('PRECISION_BACKEND_SELFTEST',passed=True,checks=['protected linear and seasonal subspace','gauge zero','linear, quadratic and annual/semiannual injection invariance','integer equivalence classes','noncongruence rejection'],synthetic_supported=int(a['supported'].sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--demo-root',type=Path,default=DEMO);p.add_argument('--out',type=Path);p.add_argument('--solution',type=Path);p.add_argument('--selftest',action='store_true');p.add_argument('--skip-mcf',action='store_true');p.add_argument('--aletsch-only',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    repo=a.repo.resolve();dest=repo/'pystamps/measurement/precision_backend.py';req((dest.parent/'solver.py').is_file(),'R2 module missing');src=Path(__file__).resolve();content=src.read_bytes()
    if dest.exists():req(dest.read_bytes()==content,'different installed precision_backend.py; refusing overwrite')
    else:
        with dest.open('xb') as f:f.write(content)
    sys.path.insert(0,str(repo));base=a.base.resolve();out=a.out or base/('pystamps_precision_backend_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();emit('PRECISION_BACKEND_INSTALL',module=str(dest),sha256=hashlib.sha256(content).hexdigest(),output=str(out))
    jobs=[('custom',a.solution,False)] if a.solution else [('aletsch',base/ALETSCH,True)]+([] if a.aletsch_only else [('hengshui',base/HENGSHUI,False)])
    for name,sol,compare in jobs:emit('PRECISION_BACKEND_START',dataset=name,solution=str(sol));run(sol,out/name,base,a.demo_root,compare,a.skip_mcf)
    (out/'INCOMPLETE').unlink();emit('PRECISION_BACKEND_ALL_DONE',output=str(out),datasets=[x[0] for x in jobs],publication_allowed=False,production_solver_changed=False)
if __name__=='__main__':main()
