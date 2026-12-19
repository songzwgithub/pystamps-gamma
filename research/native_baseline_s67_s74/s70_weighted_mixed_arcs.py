#!/usr/bin/env python3
"""S70: frozen-cache DS gate audit and weighted mixed-arc experiment.
No RSLC reads, no GNSS, no production modification. Both branches use the
same training/held-out edges and PS panels; only coherence weighting changes.
Weights are proxies, not calibrated covariance or integer fix probabilities.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve
BASE=Path('/home/s/software/pystamps-v2-validation')
PS='hengshui_s68_native_control_20261217_224843'
DS='hengshui_s69_native_ds_20261218_072030'

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)),p95=float(np.percentile(a,95)),rms=float(np.sqrt(np.mean(a*a)))) if a.size else dict(n=0)
def wrap(a):return np.angle(np.exp(1j*a))
def weights(g,mode):
    if mode=='uniform':return np.ones_like(g,dtype=float)
    g=np.clip(np.asarray(g,float),0,.999)
    return np.clip(g*g/np.maximum(1-g*g,1e-6),.02,4.)
def rmsw(r,w):return np.sqrt(np.sum(r*r*w,axis=-1)/np.sum(w,axis=-1))
def meanw(r,w):return np.sum(r*w,axis=-1)/np.sum(w,axis=-1)
def time_axis(d):
    t=(np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in d.astype('U8')])-np.datetime64(d[0][:4]+'-'+d[0][4:6]+'-'+d[0][6:])).astype(float)/365.2425
    w=t-t.mean();return t,w/(w@w)

def grid(rel,h,v,center,w,tr):
    # Fit only training edges. Average the three anchor phasors, do not
    # count them as independent measurements in the score.
    a=rel[:,tr].mean(0);hh=np.linspace(-50,50,41);vv=np.linspace(-150,150,41)+center
    h0=h[tr];v0=v[tr];ww=w[tr]/w[tr].sum();obs=a*ww
    def score(hg,vg):return (np.exp(-1j*hg[:,None]*h0)*(obs[None,:]))@np.exp(-1j*v0[:,None]*vg[None,:])
    s=score(hh,vv).real;i,j=np.unravel_index(np.argmax(s),s.shape);h1=hh[i];v1=vv[j];far=(abs(hh[:,None]-h1)>=30)|(abs(vv[None,:]-v1)>=45);margin=float(s[i,j]-np.max(s[far]));boundary=i in (0,len(hh)-1) or j in (0,len(vv)-1)
    for dh,dv in ((.5,1.5),(.1,.3)):
        hg=h1+dh*np.arange(-2,3);vg=v1+dv*np.arange(-2,3);s2=score(hg,vg).real;s2[(abs(hg)>50)[:,None]|(abs(vg-center)>150)[None,:]]=-np.inf;i,j=np.unravel_index(np.argmax(s2),s2.shape);h1=hg[i];v1=vg[j]
    return float(h1),float(v1),margin,bool(boundary or abs(h1)>=49.999 or abs(v1-center)>=149.999)

def panel_fit(rel,h,g,center,D,t,f,tr,mode):
    # Model lift and weighted temporal fit; do not use holdout for estimation.
    v=D@t[1:]/f;w=weights(g,mode);dh,rate,margin,boundary=grid(rel,h,v,center,w,tr);model=h*dh+v*rate
    e=wrap(np.angle(rel)-model);lift=model+e;corr=lift-h*dh
    d=D[tr];wt=w[tr];normal=d.T@(wt[:,None]*d);ep=solve(normal,d.T@(wt[:,None]*corr[:,tr].T),assume_a='pos').T
    los=f*np.c_[np.zeros(len(rel)),ep];pred=ep@D.T;ho=~tr
    # For scientific comparability report both raw and weighted metrics.
    train=rmsw(e[:,tr],wt).max();rho=meanw(np.cos(e[:,tr]),wt).min();closure=rmsw(corr[:,tr]-pred[:,tr],wt).max();hold=rmsw(wrap(corr[:,ho]-pred[:,ho]),w[ho]).max();anchor=float(np.sqrt(np.mean((los-los[:1])**2,axis=1)).max())
    # Same S44/S46 nominal thresholds; weights are NOT a calibrated test.
    gates=np.array([not boundary,margin>=.02,rho>=.85,train<=.75,closure<=.7,hold<=.85,anchor<=3.])
    return dict(ok=bool(gates.all()),gates=gates,los=los[0],dh=dh,margin=margin,train=float(train),hold=float(hold),closure=float(closure),rho=float(rho),anchor=anchor,rate=rate)

GATES=['interior','margin','circular_fit','train_rms','closure','holdout','anchor_agreement']

def old_audit(folder):
    for method in ('direct_a','direct_b','emi_a'):
        z=load(folder/(method+'.npz'));s=z['supported'];p=z['panel_pass'];counts={}
        # S46 saved metrics even for failed fitted panels; boundary/coherence
        # are not saved, so these counts are overlapping diagnostic flags.
        for k,lim,op in [('margin',.02,'min'),('train_rms',.75,'max'),('holdout_rms',.85,'max'),('closure_rad',.7,'max'),('holdout_prediction_rad',.85,'max'),('anchor_epoch_agreement_mm',3.,'max')]:
            a=z[k];m=s&np.isfinite(a);bad=m&((a<lim) if op=='min' else (a>lim));counts[k]=dict(tested=m.sum(1).tolist(),failed=bad.sum(1).tolist())
        emit('S70_OLD_GATES',method=method,targets=len(z['index']),supported=s.sum(1).tolist(),panel_pass=p.sum(1).tolist(),accepted=int(z['accepted'].sum()),flags=counts,note='overlapping flags, not causal attribution; boundary/coherence not cached')

def agreement(a,b,w):
    d=a['los']-b['los'];r=np.sqrt(np.mean(d*d,axis=1));v=abs(d@w);h=abs(a['height']-b['height']);return a['ok']&b['ok']&(r<=3)&(v<=2)&(h<=10),r,v,h

def evaluate_branch(zs,hcs,h0,ps,ids,panels,ix,D,t,tw,f,tr,mode):
    T=len(t);N=len(ix);ret=dict(ok=np.zeros(N,bool),los=np.full((N,T),np.nan),height=np.full(N,np.nan),panel_ok=np.zeros((N,2),bool),gates=np.zeros((N,2,len(GATES)),bool),panel_los_rms=np.full(N,np.nan),panel_rate_diff=np.full(N,np.nan),panel_height_diff=np.full(N,np.nan));
    for k,i in enumerate(ix):
        sols=[]
        for p,(j,ok) in enumerate(panels):
            if not ok[k]:continue
            ai=j[k];rel=zs[i][None,:]/abs(zs[i])[None,:]*ps['raw'][ai].conj()*np.exp(1j*ps['model'][ai]);q=panel_fit(rel,hcs[i],abs(zs[i]),float(np.median(ps['rate'][ai])),D,t,f,tr,mode);ret['panel_ok'][k,p]=q['ok'];ret['gates'][k,p]=q['gates'];sols.append(q)
        if len(sols)!=2:continue
        a,b=sols;dl=a['los']-b['los'];r=float(np.sqrt(np.mean(dl*dl)));v=float(abs(dl@tw));h=abs(a['dh']-b['dh']);ret['panel_los_rms'][k]=r;ret['panel_rate_diff'][k]=v;ret['panel_height_diff'][k]=h;ret['los'][k]=a['los'];ret['height'][k]=h0[i]+a['dh'];ret['ok'][k]=a['ok'] and b['ok'] and r<=3 and v<=5 and h<=10
    return ret

def opposite(z,hc,h0,ref,r,D,f,ix,tr):
    pred=r['los'][:,1:]@D.T/f+(r['height']-h0[ix])[:,None]*hc[ix];phase=np.angle(z[ix]*ref.conj());valid=(abs(z[ix])>=.35)&(~tr)[None,:];return np.where(valid,wrap(phase-pred),np.nan)

def run_site(site,control,ds,out):
    from pystamps.phase import native_ps_network as n
    folder=ds/site;old_audit(folder);o=load(control/site/'observations.npz');r=load(control/site/'iterative.npz');q=load(folder/'ds_observations.npz');old=load(folder/'consensus.npz');dates=o['dates'].astype('U8');p=o['pairs'].astype(int);tr=o['train_mask'].astype(bool);t,tw=time_axis(dates);A=np.eye(len(t))[p[:,1]]-np.eye(len(t))[p[:,0]];D=A[:,1:];f=-float(o['wavelength_m'])*1000/(4*np.pi);ref=int(o['reference_index'])
    for a in (q,r):np.testing.assert_array_equal(a['dates'].astype('U8'),dates)
    np.testing.assert_array_equal(q['pairs'],p);np.testing.assert_array_equal(o['radar_xy'],r['radar_xy']);req(ref==int(q['reference_index'])==int(r['reference_index']) and r['quality'][ref],'reference mismatch');req(np.linalg.matrix_rank(D[tr])==len(t)-1,'training rank')
    epaps=np.vstack((np.zeros(len(r['quality'])),np.linalg.pinv(D[tr])@r['aps']));total=r['los']+f*epaps;good=r['quality']&np.isfinite(total).all(0)&np.isfinite(r['height']);raw=o['raw_complex'].T.astype(complex);raw/=abs(raw);model=o['height_coefficient_rad_per_m'].T*r['height'][:,None]+total.T@A.T/f
    ps=dict(raw=raw[good],model=model[good],rate=total[:,good].T@tw);xy=o['xy_m'][good];adi=o['adi'][good];ix=np.flatnonzero(q['direct_eligible']);np.testing.assert_array_equal(q['radar_xy'][ix],old['radar_xy']);req(len(ix)>0,'no original direct cohort');rep=n.representatives(xy,adi,50.);cells=n.blocks(xy[rep],50.);which=(cells[:,0]+cells[:,1])%2;panels=[]
    for k in (0,1):
        ids=rep[which==k];req(len(ids)>=3,'insufficient controls');j,ok=n.nearest(q['xy_m'][ix],xy[ids],50.,200.);j=np.asarray(j,int);ok=np.asarray(ok,bool);req(j.shape==(len(ix),3) and ok.shape==(len(ix),),'anchor adapter mismatch');jj=np.zeros_like(j);jj[ok]=ids[j[ok]];panels.append((jj,ok))
    allres={};report={};za=q['direct_a'];zb=q['direct_b'];ha=q['height_coefficient_a'];hb=q['height_coefficient_b'];h0a=q['initial_height_a'];h0b=q['initial_height_b'];refz=raw[ref];
    emit('S70_COHORT',site=site,centers=len(q['radar_xy']),original_eligible=len(ix),old_direct_consensus=int(old['direct_consensus'].sum()),panel_supported=[int(ok.sum()) for j,ok in panels],train_edges=int(tr.sum()),holdout_edges=int((~tr).sum()))
    for mode in ('uniform','coherence'):
        a=evaluate_branch(za,ha,h0a,ps,ix,panels,ix,D,t,tw,f,tr,mode);b=evaluate_branch(zb,hb,h0b,ps,ix,panels,ix,D,t,tw,f,tr,mode);ok,dr,dv,dh=agreement(a,b,tw);ra=opposite(zb,hb,h0b,refz,a,D,f,ix,tr);rb=opposite(za,ha,h0a,refz,b,D,f,ix,tr);both=a['ok']&b['ok'];# Fixed quality checks on opposite-look heldout data, not used in fit.
        def cross_pass(x):
            m=np.isfinite(x);ct=m.sum(1);ss=np.sum(np.where(m,x*x,0),1);return (ct>=20)&(np.sqrt(ss/np.maximum(ct,1))<=.85)
        passed=ok&cross_pass(ra)&cross_pass(rb);allres[mode]=(a,b,passed,ra,rb)
        flags={look:{g:[int(np.sum(panels[p][1]&~res['gates'][:,p,k])) for p in (0,1)] for k,g in enumerate(GATES)} for look,res in [('a',a),('b',b)]}
        report[mode]=dict(accepted_a=int(a['ok'].sum()),accepted_b=int(b['ok'].sum()),both=int(both.sum()),split_consensus=int(ok.sum()),cross_holdout_pass=int(passed.sum()),split_los_mm=stat(dr[both]),split_rate_mm_yr=stat(dv[both]),opposite_holdout_rad=stat(np.r_[ra[passed].ravel(),rb[passed].ravel()]),flags=flags);emit('S70_BRANCH',site=site,method=mode,**report[mode])
    a,b,u,ra,rb=allres['uniform'];c,d,v,rc,rd=allres['coherence'];common=u&v;added=v&~u;lost=u&~v;oldok=old['direct_consensus'];same=np.isfinite(ra)&np.isfinite(rc)&common[:,None];sameb=np.isfinite(rb)&np.isfinite(rd)&common[:,None];r0=np.r_[ra[same],rb[sameb]];r1=np.r_[rc[same],rd[sameb]];rep=dict(common=int(common.sum()),added=int(added.sum()),lost=int(lost.sum()),old_consensus_retained=int((v&oldok).sum()),old_consensus_lost=int((~v&oldok).sum()),common_opposite_holdout_uniform=stat(r0),common_opposite_holdout_coherence=stat(r1),new_only_opposite_holdout=stat(np.r_[rc[added].ravel(),rd[added].ravel()]),common_los_difference_mm=stat((a['los']-c['los'])[common]),common_rate_difference_mm_yr=stat(((a['los']-c['los'])@tw)[common]));emit('S70_COMPARE',site=site,**rep)
    dest=out/site;dest.mkdir();np.savez_compressed(dest/'weighted_candidates.npz',dates=dates,radar_xy=q['radar_xy'][ix],reference_radar_xy=o['radar_xy'][ref],old_consensus=oldok,uniform_accept=u,coherence_accept=v,uniform_los_mm=a['los'],coherence_los_mm=c['los'],uniform_height_m=a['height'],coherence_height_m=c['height'],uniform_split_los_mm=b['los'],coherence_split_los_mm=d['los'],uniform_holdout_a=ra,uniform_holdout_b=rb,coherence_holdout_a=rc,coherence_holdout_b=rd,**{mode+'_'+look+'_gates':rr['gates'] for mode,(aa,bb,*_) in allres.items() for look,rr in [('a',aa),('b',bb)]});return dict(branches=report,comparison=rep)

def selftest():
    rng=np.random.default_rng(70);T=30;t=np.arange(T)*12/365.2425;p=np.array([(i,j) for i in range(T) for j in range(i+1,min(T,i+4))]);A=np.eye(T)[p[:,1]]-np.eye(T)[p[:,0]];D=A[:,1:];tr=p[:,1]-p[:,0]!=2;f=-4.4;h=A@rng.normal(0,.15,T);dh=12.;v=20.;model=h*dh+A@t*v/f;rel=np.broadcast_to(np.exp(1j*model),(3,len(p)));q=panel_fit(rel,h,np.full(len(p),.8),0.,D,t,f,tr,'coherence');req(abs(q['dh']-dh)<.5 and abs(q['rate']-v)<1,'physical model recovery');np.testing.assert_allclose(q['los'],t*v,atol=.25);bad=rel.copy();bad[:,~tr]*=np.exp(2j);b=panel_fit(bad,h,np.full(len(p),.8),0.,D,t,f,tr,'coherence');np.testing.assert_array_equal(q['los'],b['los']);req(b['hold']>q['hold']+1,'holdout leakage');g=np.full(len(p),.9);g[tr&((p[:,0]%4)==0)]=.1;noisy=rel.copy();noisy[:,g<.2]*=np.exp(1.0j);u=panel_fit(noisy,h,g,0,D,t,f,tr,'uniform');w=panel_fit(noisy,h,g,0,D,t,f,tr,'coherence');req(np.sqrt(np.mean((w['los']-t*v)**2))<np.sqrt(np.mean((u['los']-t*v)**2)),'weighted weak-edge synthetic gain');emit('S70_SELFTEST',passed=True,checks=['height/rate recovery','holdout does not enter estimate','weak-edge synthetic weighting'])

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--base',type=Path,default=BASE);a.add_argument('--control',type=Path);a.add_argument('--ds',type=Path);a.add_argument('--out',type=Path);a.add_argument('--selftest',action='store_true');a=a.parse_args();selftest()
    if a.selftest:return
    control=a.control or a.base/PS;ds=a.ds or a.base/DS;out=a.out or a.base/('hengshui_s70_weighted_mixed_'+time.strftime('%Y%m%d_%H%M%S'));req(not out.exists() and not (control/'INCOMPLETE').exists() and not (ds/'INCOMPLETE').exists(),'invalid output or incomplete inputs');out.mkdir(parents=True);(out/'INCOMPLETE').touch();start=time.monotonic();reports={}
    for site in ('HS01','HS02'):reports[site]=run_site(site,control,ds,out)
    (out/'summary.json').write_text(json.dumps(reports,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S70_DONE',seconds=time.monotonic()-start,raster_read_calls=0,output=str(out),status='diagnostic_no_promotion',reports=reports)
if __name__=='__main__':main()
