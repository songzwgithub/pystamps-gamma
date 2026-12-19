#!/usr/bin/env python3
"""Fixed S48 seed replay and exact stage attribution for R3. Read-only inputs.
No reference product enters estimation. No automatic promotion or correction.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import h5py
BASE=Path('/home/s/software/pystamps-v2-validation')
REPO=Path('/home/s/software/pystamps-gamma-v2')
R3='pystamps_r3_precision_20261218_122037/native_project'
S48='aletsch_s48_native_scene_v1'
S34='aletsch_s34_native_release_v1/point_deformation.h5'

def req(c,m):
    if not c: raise ValueError(m)
def emit(tag,**d): print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),rms=float(np.sqrt(np.mean(a*a))),median=float(np.median(a)),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a)))) if a.size else dict(n=0)
def key(p):return tuple(map(int,p))
def lookup(rad):
    r={key(p):i for i,p in enumerate(rad)};req(len(r)==len(rad),'duplicate radar coordinates');return r
def zero(y):return y-y[:,:1]
def rate_w(d):
    t=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in np.asarray(d).astype('U8')]);x=(t-t[0]).astype(float)/365.2425;x-=x.mean();return x/(x@x)
def groups(*labels):
    m={}
    for i,k in enumerate(zip(*labels)):m.setdefault(k,[]).append(i)
    return [np.asarray(v,int) for v in m.values() if len(v)>1]
def pair_index(gg):
    a=[];b=[]
    for g in gg:
        i,j=np.triu_indices(len(g),1);a.append(g[i]);b.append(g[j])
    return (np.concatenate(a),np.concatenate(b)) if a else (np.empty(0,int),np.empty(0,int))
def diff(y,ij):return y[ij[1]]-y[ij[0]]
def metric(y,w):return dict(los_mm=stat(y),rate_mm_yr=stat(y@w))
def cycles(a,b,f,tol=.02):
    # Both inputs must be total, same deterministic geometry and same datum.
    # Phase-congruence is tested, not assumed. No snapping of products.
    r=(a-b)/f;k=np.rint(r/(2*np.pi));res=r-2*np.pi*k
    ok=np.max(abs(res),axis=1)<=tol if len(r) else np.empty(0,bool)
    return dict(pairs=len(r),congruent_pairs=int(ok.sum()),different_integer_pairs=int(np.any(k[ok]!=0,axis=1).sum()),different_integer_epoch_fraction=float(np.mean(k[ok]!=0)) if ok.any() else None,integer_los_mm=stat(k[ok]*2*np.pi*f),noninteger_remainder_rad=stat(res),max_residual_rad_per_pair=stat(np.max(abs(res),axis=1) if len(res) else [])),k,ok

def replay(root,out):
    from pystamps.workflows.native_ps_network import load
    from pystamps.phase import native_ps_network as n,point_inversion as k
    src=root/'ps_observations';q=load(src/'observations.h5',src/'geometry.npz');ids=q['point_id'];rad=q['radar_xy'];d=q['dates'].astype('U8');p=q['ifg_pairs'];z=q['raw_complex'];h=q['initial_height_m'];H=q['hc'];xy=q['xy'];wave=float(q['wave']);f=-wave*1000/(4*np.pi)
    seed,ref,held,score=n.seed_selection(xy,ids,q['amplitude_dispersion'],z,p,adi_max=.32,arc_min=.55,cap=1400)
    req(len(seed)==769 and int(ids[seed[ref]])==6232273,'S48 seed selection changed: cannot claim historical stage parity')
    dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in d]);A,D,I,P,t,x,v=k.design(p,dt)
    raw=np.angle(z[:,seed].astype('c16')*z[:,seed[ref],None].conj());raw[:,ref]=0.
    b,r=k.solve(raw,xy[seed],h[seed],H[:,seed],A,D,I,P,t,x,v,wave,ref,2)
    ok=k.quality(r);req(ok.sum()==646 and ok[ref],'S48 replay quality count/reference differs')
    def los(y):return (f*np.vstack((np.zeros(y.shape[1]),I@y))).T
    raw0=los(b['unwrapped']);raw2=los(r['unwrapped']);height=los(H[:,seed]*r['height']);aps=los(r['aps']);corrected=r['los'].T
    np.testing.assert_allclose(raw2-height-aps,corrected,atol=1e-8,rtol=0)
    with h5py.File(root/'point_deformation.h5','r') as g:
        req(np.array_equal(g['dates'][:].astype('U8'),d),'S48 dates mismatch');m=(g['support_type'][:]==0)&g['quality'][:].astype(bool);pid=g['point_id'][:][m];coords=g['radar_xy'][:][m];yy=g['los_mm'][:].T[m];lk={int(j):i for i,j in enumerate(pid)};req(len(lk)==len(pid)==646 and set(lk)==set(map(int,ids[seed][ok])),'S48 primary identity mismatch');j=np.array([lk[int(i)] for i in ids[seed][ok]]);np.testing.assert_array_equal(coords[j],rad[seed][ok]);par=corrected[ok]-zero(yy[j]);req(np.max(abs(par))<=1e-6,'historical S48 replay differs: no stage attribution')
    s=dict(rad=rad[seed][ok],d=d,f=f,p=p,raw_mcf=raw0[ok],iterated_total=raw2[ok],height=height[ok],aps=aps[ok],corrected=corrected[ok],unwrapped_raw=b['unwrapped'][:,ok].T,unwrapped_iter=r['unwrapped'][:,ok].T,initial_height_m=h[seed][ok],height_coefficient=H[:,seed][:,ok].T,raw_complex=z[:,seed][:,ok].T,xy=xy[seed][ok]);np.savez_compressed(out/'s48_stage_replay.npz',**s);s['lookup']=lookup(s['rad']);emit('BACKEND_REPLAY',seed=len(seed),primary=int(ok.sum()),reference_id=int(ids[seed[ref]]),parity_mm=stat(par),raw_closure_rad=stat(b['rms'][ok]),iterated_closure_rad=stat(r['rms'][ok]),height_effect=metric(height[ok],rate_w(d)),aps_effect=metric(aps[ok],rate_w(d)),note='S48 source observation cache; no reference product used in solve')
    return s

def report_cohort(label,sols,st,old,raw,out):
    common=set(st['lookup'])&set(old['lookup'])&set(raw['lookup'])
    for s in sols.values():common &=set(s['lookup'])
    keys=sorted(common);req(len(keys)>0,'no common exact PS identities')
    ix={name:np.array([s['lookup'][p] for p in keys],int) for name,s in sols.items()};j=np.array([st['lookup'][p] for p in keys]);k=np.array([old['lookup'][p] for p in keys]);a=np.array([raw['lookup'][p] for p in keys]);d=st['d'];w=rate_w(d);f=st['f'];req(np.array_equal(raw['p'],st['p']) and abs(raw['f']-f)<1e-8,'raw axis mismatch')
    # Independently confirm same deterministic phase for every PS used in attribution.
    ph=np.angle(raw['z'][a]*st['raw_complex'][j].conj());valid=(np.max(abs(ph),axis=1)<=2e-5)&(abs(raw['h'][a]-st['initial_height_m'][j])<=1e-6)&(np.max(abs(raw['H'][a]-st['height_coefficient'][j]),axis=1)<=1e-8)
    keys=[key for key,v in zip(keys,valid) if v];j=j[valid];k=k[valid];ix={name:i[valid] for name,i in ix.items()};gg=groups(*(s['comp'][ix[name]] for name,s in sols.items()));ij=pair_index(gg);req(len(ij[0])>0,'no same-geometry pairs in common components')
    stages={name:diff(st[name][j],ij) for name in ('raw_mcf','iterated_total','height','aps','corrected')};histor=diff(old['y'][k],ij)
    rows={};raws={};saved={}
    for name,s in sols.items():
        y=diff(s['y'][ix[name]],ij);c=diff(s['conditional'][ix[name]],ij);raws[name]=y
        terms={'integer_and_temporal_inversion_difference':y-stages['iterated_total'],'s48_height_removed':stages['height'],'s48_aps_removed':stages['aps'],'remaining_s48_minus_s34':stages['corrected']-histor};full=y-histor;closure=full-sum(terms.values());req(np.max(abs(closure))<1e-7,'stage identity failure')
        cyc,kk,ok=cycles(y,stages['iterated_total'],f);cyc0,_,_=cycles(y,stages['raw_mcf'],f);rates={n:z@w for n,z in terms.items()};# correlated contributions: signed covariance share, not sum of separate RMS
        def share(values,target):
            den=float(np.sum(target*target));return {n:float(np.sum(v*target)/den) for n,v in values.items()} if den>0 else None
        rows[name]=dict(total_minus_s34=metric(full,w),conditional_minus_s34=metric(c-histor,w),total_minus_s48_corrected=metric(y-stages['corrected'],w),total_minus_s48_iterated_total=metric(terms['integer_and_temporal_inversion_difference'],w),terms={n:metric(v,w) for n,v in terms.items()},signed_rate_squared_error_shares=share(rates,full@w),signed_los_squared_error_shares=share(terms,full),integer_comparison_iterated=cyc,integer_comparison_raw=cyc0,stage_identity_max_mm=float(np.max(abs(closure))))
        # Pairwise edge integer comparison on actual MCF unwrapped edges, not just projected time series.
        p=st['p'];D=np.eye(len(d))[p[:,1]]-np.eye(len(d))[p[:,0]];ue=diff(st['unwrapped_iter'][j],ij);er=y@D.T/f-ue;integer=np.rint(er/(2*np.pi));res=er-2*np.pi*integer;ok_edge=np.max(abs(res),axis=1)<=.02;rows[name]['edge_integer_comparison']=dict(pairs=len(er),congruent_pairs=int(ok_edge.sum()),different_integer_pairs=int(np.any(integer[ok_edge]!=0,axis=1).sum()),remainder_rad=stat(res));saved[name+'_integer_epoch']=kk;saved[name+'_integer_valid']=ok;saved[name+'_total_los_mm']=s['y'][ix[name]];saved[name+'_conditional_los_mm']=s['conditional'][ix[name]]
        # Localize disagreement by epoch without fitting or replacing any branch.
        ee=terms['integer_and_temporal_inversion_difference'];rows[name]['largest_epoch_differences']=[dict(date=str(d[q]),rms_mm=float(np.sqrt(np.mean(ee[:,q]**2))),integer_fraction=float(np.mean(kk[ok,q]!=0)) if ok.any() else None) for q in np.argsort(np.mean(ee*ee,axis=0))[-5:][::-1]]
    report=dict(label=label,common_ps=len(keys),used_ps=sum(map(len,gg)),groups=len(gg),pairs=len(ij[0]),s48_minus_s34=metric(stages['corrected']-histor,w),s48_iteration_integer_effect=metric(stages['iterated_total']-stages['raw_mcf'],w),branches=rows,note='same fixed PS pair set; shares can be negative due to cross terms; S34/S48 not independent truth; no correction selected')
    if len(raws)==2:report['direct_minus_linked_total']=metric(raws['direct']-raws['linked'],w)
    emit('BACKEND_ATTRIBUTION',**report);np.savez_compressed(out/f'{label}_fixed_pairs.npz',dates=d,radar_xy=np.array(keys),pair_indices=np.column_stack(ij),s34_los_mm=old['y'][k],s48_raw_mcf_mm=st['raw_mcf'][j],s48_iterated_total_mm=st['iterated_total'][j],s48_height_mm=st['height'][j],s48_aps_mm=st['aps'][j],s48_corrected_mm=st['corrected'][j],**saved);return report

def selftest():
    d=np.array(['20200101','20200113','20200125']);w=rate_w(d);f=-4.4;z=np.array([[0,1,2],[0,2,4.]],float);k=np.array([[0,1,0],[0,0,-1]]);r,kk,ok=cycles(z+2*np.pi*f*k,z,f);req(ok.all() and r['different_integer_pairs']==2 and np.array_equal(kk,k),'known integer detection');r,_,ok=cycles(z+.2,z,f);req(not ok.any(),'noncongruent observation accepted');g=groups([0,0,1,1],[0,0,0,1]);a,b=pair_index(g);np.testing.assert_array_equal(a,[0]);np.testing.assert_array_equal(b,[1]);x=np.arange(12.).reshape(4,3);np.testing.assert_allclose(diff(x+np.array([2,4,8]),(a,b)),diff(x,(a,b)));h=x*.1;aps=x*.2;ref=x*.4;y=x*.8;corr=x-h-aps;np.testing.assert_allclose(y-ref,(y-x)+h+aps+(corr-ref));emit('BACKEND_SELFTEST',passed=True,checks=['known integer offset','noncongruence rejection','physical component intersection','pairwise gauge invariance','exact additive stage identity'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    sys.path.insert(0,str(a.repo));from pystamps.measurement.precision_audit import raw_archive,historical,solution
    start=time.monotonic();out=a.out or a.base/('pystamps_backend_precision_'+time.strftime('%Y%m%d_%H%M%S'));root=a.base/R3;archive=root/'prepare/observations.h5';sol=root/'solve/solutions.h5';req(not out.exists() and all(x.is_file() for x in (archive,sol,a.base/S34,a.base/S48/'point_deformation.h5')),'missing input or existing output');out.mkdir(parents=True);(out/'INCOMPLETE').touch()
    st=replay(a.base/S48,out);raw=raw_archive(archive);old=historical(a.base/S34,st['d']);ss={name:solution(sol,st['d'],name) for name in ('direct','linked')};reports=[]
    for name,s in ss.items():reports.append(report_cohort(name,{name:s},st,old,raw,out))
    reports.append(report_cohort('both',ss,st,old,raw,out));rep=dict(status='stage_attribution_only',output=str(out),reports=reports,raster_read_calls=0,seconds=time.monotonic()-start,production_solver_changed=False,publication_allowed=False);(out/'summary.json').write_text(json.dumps(rep,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('BACKEND_DONE',output=str(out),seconds=rep['seconds'],status=rep['status'],raster_read_calls=0)
if __name__=='__main__':main()
