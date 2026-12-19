#!/usr/bin/env python3
"""Bounded multi-hypothesis PS integer review and DS differential covariance.
Independent of S34/IPTA during estimation. No raster reads, no production changes.
Exact finite candidate set (single epoch/suffix ±1/2, not general ILS).
No correction is promoted: calibration is conditional synthetic evidence.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse, json, time, sys, hashlib
from pathlib import Path
import numpy as np
import h5py
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
BASE=Path('/home/s/software/pystamps-v2-validation');REPO=Path('/home/s/software/pystamps-gamma-v2')
JOBS={'aletsch':'pystamps_r3_precision_20261218_122037/native_project/solve/solutions.h5','hengshui':'pystamps_rebuild_r2_20261218_112710/solutions.h5'}
PREC='pystamps_precision_backend_20261218_132314';TAU=2*np.pi

def require(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d): print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stats(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];return dict(n=int(x.size),rms=float(np.sqrt(np.mean(x*x))),median=float(np.median(x)),p95_abs=float(np.quantile(abs(x),.95))) if x.size else dict(n=0)
def time_axis(d):
    d=np.asarray(d).astype('U8');dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in d]);t=(dt-dt[0]).astype(float)/365.2425;require(len(t)>=8 and np.all(np.diff(t)>0),'date axis');return t

def candidates(T):
    # First epoch is the gauge; the all-ones vector covers a slip there.
    a=[np.zeros(T-1,dtype=np.int8)]
    for i in range(T-1):
        for amp in (-2,-1,1,2):
            v=np.zeros(T-1,'i1');v[i]=amp;a.append(v);v=np.zeros(T-1,'i1');v[i:]=amp;a.append(v)
    a=np.unique(np.array(a),axis=0);z=np.flatnonzero(np.all(a==0,axis=1));return np.concatenate((a[z],np.delete(a,z,axis=0)))

def model(t,h,rich):
    x=t/t[-1];cols=[h[1:]-h[0],x[1:]]
    if rich:
        cols.append(x[1:]**2)
        if t[-1]>=2:
            for k in (1,2):cols.extend([np.sin(TAU*k*t[1:]),np.cos(TAU*k*t[1:])-1])
    X=np.column_stack(cols);scale=np.linalg.norm(X,axis=0);X=X[:,scale>1e-10]/scale[scale>1e-10];return X

def evaluate(y,t,h,C,K):
    # Q = sigma²(I+11^T) for differences against first epoch. For a PS arc
    # the sigma supplied is the *differential epoch* noise, not each node's.
    L=np.linalg.cholesky(C);W=solve_triangular(L,np.eye(len(C)),lower=True,check_finite=False);yw=W@y;sh=TAU*(K@W.T);records=[]
    for rich in (False,True):
        X=W@model(t,h,rich);U,s,_=np.linalg.svd(X,full_matrices=False);rank=int((s>s[0]*1e-8).sum());U=U[:,:rank];r=yw-U@(U.T@yw);a=sh-(sh@U)@U.T;score=np.sum((a+r)**2,axis=1);order=np.argsort(score,kind='stable');i,j=order[:2];records.append((int(i),float(score[0]-score[i]),float(score[j]-score[i]),float(score[i]/max(len(y)-rank,1))))
    return records

def propose(rec,K,min_gap=12.,max_residual=4.,restricted=True):
    a,b=rec
    if a[0]!=b[0] or min(a[2],b[2])<min_gap or max(a[3],b[3])>max_residual:return -1
    if restricted and a[0]>0:
        nz=np.flatnonzero(K[a[0]])
        # Persistent steps and boundary epochs are inseparable from real
        # displacement without external evidence. Preserve as unresolved.
        if len(nz)!=1 or nz[0] in (0,K.shape[1]-1):return -1
    return a[0]

def epoch_height(ax,q):
    D=ax.D[:,1:];require(np.linalg.matrix_rank(D)==ax.T-1,'rank deficient');h=q['H'];hp=np.einsum('te,nbe->nbt',np.linalg.pinv(D),h);return np.concatenate((np.zeros((len(h),2,1)),hp),axis=2)

def split_covariance(ax,q,out):
    # A-B includes different scatterer supports, potentially correlated errors
    # and residual height differences. It estimates differential repeatability,
    # not absolute phase covariance. Spatially separated train/test blocks.
    z=q['ep'];g=abs(q['c']);m=(q['kind']==1)&q['valid'].all(1)&np.isfinite(z).all((1,2))&(np.median(g,axis=2).min(1)>=.35);ids=np.flatnonzero(m);xy=q['xy'];r=np.angle(z[ids,0].astype('c16')*z[ids,1].conj());r=np.angle(np.exp(1j*(r-r[:,:1])))[:,1:];good=np.max(abs(r),axis=1)<np.pi/2;ids=ids[good];r=r[good];report=dict(eligible=int(m.sum()),unambiguous_split=int(len(ids)),note='conditional A-B differential covariance; no assumption of independent supports or absolute PS/DS precision')
    if len(ids)<80:return report|dict(status='insufficient_split_samples')
    cells=np.floor(xy[ids]/100).astype('i8');_,ii=np.unique(cells,axis=0,return_index=True);ids=ids[ii];r=r[ii];blocks=np.floor(xy[ids]/500).astype('i8');test=(blocks[:,0]+2*blocks[:,1])%4==0;train=~test;report.update(train=int(train.sum()),test=int(test.sum()))
    if train.sum()<max(40,ax.T) or test.sum()<20:return report|dict(status='insufficient_spatial_blocks')
    mu=r[train].mean(0);C=(r[train]-mu).T@(r[train]-mu)/max(int(train.sum())-1,1);floor=max(float(np.trace(C)/len(C))*1e-4,1e-8);C=.75*C+.25*np.diag(np.diag(C))+floor*np.eye(len(C));L=np.linalg.cholesky(C);norm=solve_triangular(L,(r[test]-mu).T,lower=True).T;scale=np.sqrt(np.diag(C));diag=(r[test]-mu)/scale;np.savez_compressed(out/'split_differential_covariance.npz',dates=ax.dates,mean_rad=mu,covariance_rad2=C,train_radar_xy=q['rad'][ids[train]],test_radar_xy=q['rad'][ids[test]],test_residual_rad=r[test]);return report|dict(status='differential_covariance_estimated',heldout_raw_rad=stats(r[test]),heldout_whitened=stats(norm),heldout_diagonal_standardized=stats(diag),marginal_std_rad=stats(scale),condition=float(np.linalg.cond(C)))

def select_pairs(q,p,flags):
    # PS controls: successful MCF review, never flagged or ambiguous. Exact
    # R2 component, <=200 m, independent 50 m cells; exclude reference target.
    ok=p['candidate']&(q['kind']==0);good=ok&(flags['mcf_tests']>0)&(flags['mcf_disagreements']==0)&(flags['mcf_ambiguous']==0);groups={}
    for c in np.unique(p['component'][ok]):
        ids=np.flatnonzero(good&(p['component']==c));targets=np.flatnonzero(ok&(p['component']==c)&(np.arange(len(ok))!=p['reference_index']))
        if len(ids)<4:continue
        tree=cKDTree(q['xy'][ids]);ls=tree.query_ball_point(q['xy'][targets],200.)
        for i,j in zip(targets,ls):
            j=ids[np.asarray(j,int)];j=j[j!=i];dist=np.linalg.norm(q['xy'][j]-q['xy'][i],axis=1);order=np.argsort(dist,kind='stable');j=j[order];cells=set();use=[]
            for k in j:
                c0=tuple(np.floor(q['xy'][k]/50).astype(int))
                if c0 not in cells:cells.add(c0);use.append(int(k))
                if len(use)==4:break
            if len(use)==4:groups[int(i)]=use
    return groups

def simulate(t,h,K,seed,number):
    # Draw independently simulated integer errors and genuine signal variants.
    # Tests conditional on model and proxy noise; not actual fix probability.
    rng=np.random.default_rng(seed);T=len(t);scenarios=('linear','seasonal_or_curve','transition','physical_step','physical_pulse');rows=[]
    for j in range(number):
        h0=h[j%len(h)];sig=(.25,.5,.9)[j%3];C=sig**2*(np.eye(T-1)+1);x=t/t[-1];y=h0*rng.uniform(-25,25)+x*rng.uniform(-8,8);scene=scenarios[j%len(scenarios)]
        if scene=='seasonal_or_curve':y+=rng.uniform(-4,4)*x*x+(rng.uniform(-2,2)*np.sin(TAU*t) if t[-1]>=2 else 0)
        if scene=='transition':y+=rng.uniform(-4,4)*np.tanh((x-.55)/.12)
        if scene=='physical_step':y+=rng.choice([-1,1])*rng.uniform(2,7)*(x>=.55)
        if scene=='physical_pulse':y+=rng.uniform(-5,5)*np.exp(-.5*((x-.55)/.035)**2)
        noise=rng.normal(0,sig,T);y=(y+noise)[1:]-(y+noise)[0];truth=int(rng.integers(1,len(K))) if (j//len(scenarios))%2==0 else 0
        # Additional two-epoch errors outside finite set. They must not count
        # as exact recovery unless the whole vector equals the injected truth.
        k=K[truth].astype(int).copy();outside=(j%11==0 and truth!=0)
        if outside:k[(j*7)%(T-1)]+=1
        rec=evaluate(y-TAU*k,t,h0,C,K);rows.append((scene,sig,k,rec))
    return rows

def score(rows,K,gap,restricted=True):
    n=len(rows);changed=wrong=correct=inj=untouched=clean=badclean=0;by={}
    for scene,sig,k,rec in rows:
        i=propose(rec,K,gap,restricted=restricted);nonzero=np.any(k);inj+=int(nonzero);clean+=int(not nonzero);changed+=int(i>0);right=i>=0 and np.array_equal(K[i],k);correct+=int(nonzero and right);wrong+=int(i>0 and not right);badclean+=int(not nonzero and i>0);untouched+=int(i==0 and not nonzero);b=by.setdefault(scene,[0,0,0,0]);b[0]+=1;b[1]+=int(nonzero);b[2]+=int(nonzero and right);b[3]+=int(i>0 and not right)
    return dict(n=n,injected=inj,changed=changed,exact_recovery=correct,wrong_nonzero=wrong,clean=clean,clean_changed=badclean,clean_confirmed=untouched,wrong_fraction_given_change=wrong/changed if changed else None,zero_failure_one_sided_95_upper=(1-.05**(1/changed)) if changed and wrong==0 else None,recovery_fraction=correct/inj if inj else None,scenarios={k:dict(n=v[0],injected=v[1],recovered=v[2],wrong=v[3]) for k,v in by.items()})

def real_review(t,h,K,q,p,groups,gap):
    y=p['total_los_mm'][:,0]/p['factor'];# same R2 gauge within each component
    C=.5**2*(np.eye(len(t)-1)+1);rows=[];alt=[];counts=[];details=[]
    for i,js in groups.items():
        votes=[];rec_all=[]
        for j in js:
            # exact geometry check for relative-height approximation at 50 m
            if np.max(abs(q['H'][i,0]-q['H'][j,0]))*50>.3:votes.append(-1);rec_all.append(None);continue
            v=y[i]-y[j];rec=evaluate(v[1:]-v[0],t,(h[i,0]+h[j,0])/2,C,K);votes.append(propose(rec,K,gap));rec_all.append(rec)
        # Four distinct cells, all four must agree. Reference/anchor errors may
        # still be shared; this is a candidate, not an accepted integer fix.
        choice=votes[0] if votes[0]>=0 and len(set(votes))==1 else -1
        rows.append(i);counts.append(votes);alt.append(choice);details.append(rec_all)
    rows=np.asarray(rows,int);alt=np.asarray(alt,int);counts=np.asarray(counts,int).reshape(-1,4);moves=np.zeros((len(rows),len(t)),int);m=alt>0;moves[m,1:]=K[alt[m]];return rows,alt,counts,moves,details

def selftest():
    t=np.arange(12)*.08;h=np.sin(9*t)*.2;K=candidates(len(t));C=.1**2*(np.eye(len(t)-1)+1);k=np.zeros(len(t)-1,int);k[4]=1;y=h[1:]*6+t[1:]*2-TAU*k;rec=evaluate(y,t,h,C,K);i=propose(rec,K);require(i>0 and np.array_equal(K[i],k),'known slip recovery');r=evaluate(h[1:]*6+t[1:]*2,t,h,C,K);require(propose(r,K)==0,'clean baseline');require(len(np.unique(K,axis=0))==len(K),'duplicate candidates');require(np.array_equal(K[0],np.zeros(len(t)-1)),'zero candidate');emit('INTEGER_RELIABILITY_SELFTEST',passed=True,checks=['known integer recovery','no clean false change','unique finite search','explicit gauge'])

def run(name,solution,prior,out,nsim):
    from pystamps.measurement.solver import load_nodes
    start=time.monotonic();out.mkdir();(out/'INCOMPLETE').touch()
    with h5py.File(solution,'r') as s:
        require(s.attrs['schema']=='pystamps.measurement.r2.v1' and s.attrs['status']=='complete_candidate_adjustment','solution schema');src=Path(s.attrs['source']);p={k:s['linked'][k][:] for k in ('candidate','component','reference_index','total_los_mm')};p['factor']=float(s.attrs['los_factor_mm_per_rad']);rad=s['catalog/rad'][:];d=s['axis/dates'][:];kind=s['catalog/kind'][:]
    ax,q=load_nodes(src);np.testing.assert_array_equal(q['rad'],rad);np.testing.assert_array_equal(q['kind'],kind);np.testing.assert_array_equal(np.asarray(ax.dates).astype('U8'),d.astype('U8'));require(abs(ax.factor_mm-p['factor'])<1e-9,'factor')
    with h5py.File(prior,'r') as a:
        require(a.attrs['schema']=='pystamps.measurement.precision_candidate.v1' and Path(a.attrs['source']).resolve()==solution.resolve(),'prior source mismatch');np.testing.assert_array_equal(a['radar_xy'][:],rad);np.testing.assert_array_equal(a['kind'][:],kind);flags={k:a[k][:] for k in ('mcf_tests','mcf_disagreements','mcf_ambiguous')}
    t=time_axis(d);K=candidates(len(t));h=epoch_height(ax,q);cv=split_covariance(ax,q,out);emit('RELIABILITY_SPLIT_COVARIANCE',dataset=name,**cv);groups=select_pairs(q,p,flags)
    if not groups:
        rep=dict(status='insufficient_four_control_neighborhoods',reviewed=0,publication_allowed=False);emit('RELIABILITY_REAL_INTEGER',dataset=name,**rep);(out/'summary.json').write_text(json.dumps(dict(covariance=cv,real=rep),indent=2));(out/'INCOMPLETE').unlink();return
    # Geometry for simulations uses separate 500m spatial blocks for development
    # and test if available. A real location contributes only geometry, not LOS.
    ix=np.array(list(groups));xy=q['xy'];blocks=np.floor(xy[ix]/500).astype(int);test=(blocks[:,0]+2*blocks[:,1])%4==0
    def gh(sel):return np.array([(h[i,0]+h[groups[int(i)][0],0])/2 for i in ix[sel]])
    a,b=gh(~test),gh(test)
    if len(a)==0 or len(b)==0:
        rep=dict(status='insufficient_separate_geometry_blocks',reviewed=0,eligible_neighborhoods=len(groups),publication_allowed=False);emit('RELIABILITY_REAL_INTEGER',dataset=name,**rep);(out/'summary.json').write_text(json.dumps(dict(covariance=cv,real=rep),indent=2));(out/'INCOMPLETE').unlink();return
    dev=simulate(t,a,K,4201,nsim);hold=simulate(t,b,K,8209,nsim);trials={str(g):score(dev,K,g) for g in (8.,12.,16.,24.,32.)};# fixed threshold selection on synthetic development only
    eligible=[float(g) for g,s in trials.items() if s['changed']>=20 and s['wrong_nonzero']==0 and s['clean_changed']==0];gap=min(eligible,key=lambda v:(-trials[str(v)]['exact_recovery'],v)) if eligible else 32.;testscore=score(hold,K,gap);synthetic_gate=bool(eligible and testscore['changed']>=20 and testscore['wrong_nonzero']==0);cal=dict(geometry_train=len(a),geometry_test=len(b),candidate_count=len(K),development=trials,selected_gap=gap,development_gate_met=bool(eligible),synthetic_gate_met=synthetic_gate,independent_synthetic=testscore,unrestricted_synthetic=score(hold,K,gap,restricted=False),note='synthetic only; includes out-of-model transitions/steps and multi-slip errors; not calibrated actual probability');emit('RELIABILITY_INTEGER_CALIBRATION',dataset=name,**cal)
    rows,choice,votes,moves,detail=real_review(t,h,K,q,p,groups,gap);f=p['factor'];delta=moves*f;conf=(flags['mcf_disagreements'][rows]>0);candidate=choice>0;raw_hypotheses=np.full((len(rows),4,2,4),np.nan);
    for i,rr in enumerate(detail):
        for j,r in enumerate(rr):
            if r is not None:raw_hypotheses[i,j]=np.asarray(r)
    np.savez_compressed(out/'integer_hypotheses.npz',dates=d,node_index=rows,radar_xy=rad[rows],reference_index=p['reference_index'][rows],control_index=np.array([groups[int(i)] for i in rows]),candidate_index=choice,control_votes=votes,unrestricted_model_top=raw_hypotheses,integer_epoch_change=moves,los_change_mm=delta,mcf_disagreements=flags['mcf_disagreements'][rows],hypothesis_table=K)
    # Exact modulo phase invariance for proposed shifts; never overwrite R2.
    require(np.max(abs(np.angle(np.exp(1j*delta/f))),initial=0)<1e-10,'phase congruence');rep=dict(reviewed=len(rows),unresolved=int((choice<0).sum()),zero_consensus=int((choice==0).sum()),nonzero_consensus=int(candidate.sum()),synthetic_gate_met=synthetic_gate,mcf_flagged_reviewed=int(conf.sum()),mcf_flagged_nonzero=int((conf&candidate).sum()),proposed_los_change_mm=stats(delta[candidate]),publication_allowed=False,applied=False,note='four control cells agree under two models; interior singleton only; steps and endpoints unresolved; common errors possible; no DS repair or automatic integer promotion');emit('RELIABILITY_REAL_INTEGER',dataset=name,**rep);(out/'summary.json').write_text(json.dumps(dict(covariance=cv,calibration=cal,real=rep,seconds=time.monotonic()-start),indent=2,allow_nan=False));(out/'INCOMPLETE').unlink()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');p.add_argument('--simulations',type=int,default=480);a=p.parse_args();selftest()
    if a.selftest:return
    require(a.simulations>=100,'simulation budget');repo=a.repo.resolve();sys.path.insert(0,str(repo));dest=repo/'pystamps/measurement/integer_reliability.py';require((dest.parent/'solver.py').is_file(),'R2 installation absent');content=Path(__file__).read_bytes()
    if dest.exists():require(dest.read_bytes()==content,'installed module differs')
    else:
        with dest.open('xb') as f:f.write(content)
    out=a.out or a.base/('pystamps_integer_reliability_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();emit('RELIABILITY_INSTALL',module=str(dest),sha256=hashlib.sha256(content).hexdigest(),output=str(out))
    for name,pth in JOBS.items():run(name,a.base/pth,a.base/PREC/name/'precision_candidates.h5',out/name,a.simulations)
    (out/'INCOMPLETE').unlink();emit('RELIABILITY_DONE',output=str(out),production_solver_changed=False,raster_read_calls=0,publication_allowed=False)
if __name__=='__main__':main()
