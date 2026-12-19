"""Local-gauge APS candidate, promoted from R67/R70/R71 validation."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
ALPHA=.15

def stat(x):
    x=np.asarray(x,float).ravel();x=x[np.isfinite(x)]
    if not x.size:return dict(n=0)
    return dict(n=int(x.size),median=float(np.median(x)),rms=float(np.sqrt(np.mean(x*x))),
                p95_abs=float(np.quantile(abs(x),.95)))

def emit(tag,d):print('['+tag+']',json.dumps(d,allow_nan=False),flush=True)

def time_ops(dates,sigma):
    d=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates.astype('U8')])
    days=(d-d[0]).astype(float);t=days/365.2425
    B=np.column_stack((np.ones(len(t)),t,t*t,np.sin(2*np.pi*t),np.cos(2*np.pi*t)))
    U,s,V=np.linalg.svd(B,full_matrices=False)
    assert sum(s>s[0]*1e-10)==5
    P=np.eye(len(t))-U@U.T
    K=np.exp(-.5*((days[:,None]-days[None,:])/sigma)**2);K/=K.sum(1,keepdims=True)
    # Reproject after high-pass: exactly preserve all protected coefficients.
    return days,B,P,P@(np.eye(len(t))-K.T)@P

def fold_ids(xy,blocks):
    lo=xy.min(0);hi=xy.max(0);span=hi-lo
    i=np.minimum(np.floor((xy-lo)/np.maximum(span,1e-6)*blocks).astype(int),blocks-1)
    return i[:,0]+blocks*i[:,1]

def scenarios(xy,refxy,scale,days,HP):
    """Factorized deformation test suite: 6 spatial bowls x 6 temporal forms.
    Return spatial shapes (relative to fixed ref), temporal forms and HP versions.
    """
    centers=[np.median(xy,axis=0),np.quantile(xy,.25,axis=0)]
    ss=[];sn=[]
    for c,center in enumerate(centers):
        for width in (.12,.25,.5):
            s=np.exp(-.5*(np.linalg.norm(xy-center,axis=1)/(width*scale))**2)
            ref=np.exp(-.5*(np.linalg.norm(refxy-center)/(width*scale))**2)
            ss.append(s-ref);sn.append(f'bowl{c}_{width:g}')
    tt=[];tn=[];mid=np.median(days)
    for duration in (15.,35.,70.):
        tt.append(10*np.exp(-.5*((days-mid)/duration)**2));tn.append(f'pulse{duration:g}d')
    for duration in (10.,35.):
        tt.append(10/(1+np.exp(np.clip(-(days-mid)/duration,-100,100))));tn.append(f'step{duration:g}d')
    tt.append(10*np.clip((days-mid)/90,0,1));tn.append('ramp90d')
    tt=np.array(tt);tt-=tt[:,[0]];ht=tt@HP;ht-=ht[:,[0]]
    return np.column_stack(ss),sn,tt,ht,tn

def risks(spatial,pred,tt,ht,sn,tn):
    """Worst waveform change and signed projection across tested scenarios."""
    s2=np.sum(spatial*spatial,axis=0);t2=np.sum(tt*tt,axis=1)
    p2=np.sum(pred*pred,axis=0);h2=np.sum(ht*ht,axis=1)
    denom=s2[:,None]*t2[None,:]
    valid=denom>1e-12
    if not valid.any():return None
    r=np.where(valid,np.sqrt(p2[:,None]*h2[None,:]/np.maximum(denom,1e-12)),np.nan)
    v=np.where(valid,np.sum(spatial*pred,axis=0)[:,None]*np.sum(tt*ht,axis=1)[None,:]/np.maximum(denom,1e-12),np.nan)
    ix=np.unravel_index(np.nanargmax(r),r.shape)
    ip=np.unravel_index(np.nanargmax(abs(v)),v.shape)
    return dict(rms_fraction=float(r[ix]),projection_abs_fraction=float(abs(v[ip])),
                signed_projection_at_worst=float(v[ip]),rms_scenario=sn[ix[0]]+'_'+tn[ix[1]],
                projection_scenario=sn[ip[0]]+'_'+tn[ip[1]],scenarios=int(valid.sum()))

def uk(train,predict,scale):
    cen=train.mean(0)
    F=np.column_stack((np.ones(len(train)),(train-cen)/scale))
    G=np.column_stack((np.ones(len(predict)),(predict-cen)/scale))
    if np.linalg.cond(F)>1e4:return None
    C=np.exp(-cdist(train,train)/(.8*scale))
    C.flat[::len(C)+1]+=.15
    cf=cho_factor(C,lower=True,check_finite=False)
    CiF=cho_solve(cf,F,check_finite=False)
    W=cho_solve(cf,np.exp(-cdist(predict,train)/(.8*scale)).T,check_finite=False).T
    W+=(G-W@F)@np.linalg.solve(F.T@CiF,CiF.T)
    assert np.max(abs(W@F-G))<1e-6
    return W

def firstzero(x):
    return x-x[..., :1]

def crossfit(xy,refxy,rootxy,Y,control,dates):
    days,B,P,HP=time_ops(dates,45.)
    high=Y.mean(1)@HP
    fold=fold_ids(xy,3)
    scale=float(np.max(np.ptp(xy,axis=0)))
    assert scale>0
    spatial,sn,tt,ht,tn=scenarios(xy,rootxy,scale,days,HP)
    n,T=len(xy),len(dates)
    screen=np.zeros((n,T));local=np.zeros_like(screen)
    response=np.zeros_like(spatial);done=np.zeros(n,bool);details=[]
    for k in np.unique(fold):
        te=np.flatnonzero(fold==k);tr=np.flatnonzero((fold!=k)&control)
        info=dict(fold=int(k),targets=len(te),controls=len(tr),tested=0)
        details.append(info)
        if len(te)<3 or len(tr)<24:continue
        # Evaluate each unique local reference and the global root with the same
        # training operator, then difference in the appropriate datum.
        refs,inverse=np.unique(refxy[te],axis=0,return_inverse=True)
        targets=np.vstack([xy[te],refs,rootxy[None]])
        W=uk(xy[tr],targets,scale)
        if W is None:continue
        nearest=cdist(targets,xy[tr]).min(1)
        refidx=len(te)+inverse
        good=(nearest[:len(te)]<=.6*scale)&(nearest[refidx]<=.6*scale)&(nearest[-1]<=.6*scale)
        ids=te[good]
        if not len(ids):continue
        WG=ALPHA*(W[:len(te)][good]-W[-1])
        WL=ALPHA*(W[:len(te)][good]-W[refidx[good]])
        screen[ids]=firstzero(WG@high[tr])
        local[ids]=firstzero(WL@high[tr])
        response[ids]=WG@spatial[tr]
        done[ids]=True;info['tested']=len(ids)
    return dict(screen=screen,local=local,done=done,fold=fold,details=details,
                spatial=spatial,response=response,sn=sn,tt=tt,ht=ht,tn=tn,B=B,scale=scale)

def edge_masks(pairs):
    a,b=(pairs//12).T
    return (a==b)&(a%2==0),(a==b)&(a%2==1)

def audit_summary(before,after,done,kind,edges):
    out={}
    for name,nodes in [('all',done),('ps',done&(kind==0)),('ds',done&(kind==1))]:
        a=before[nodes][:,:,edges];b=after[nodes][:,:,edges]
        mask=np.isfinite(a)&np.isfinite(b)
        s,t=stat(a[mask]),stat(b[mask])
        ratio=t['rms']/s['rms'] if s['n'] and s['rms']>0 else None
        out[name]=dict(before=s,after=t,ratio=ratio,nodes=int(np.any(mask,axis=(1,2)).sum()))
    return out

def phase_gate(summary,gain):
    # Every group needs evidence; equal sample mask for before/after.
    return all(summary[k]['nodes']>=12 and summary[k]['ratio'] is not None
               for k in ('all','ps','ds')) and summary['all']['ratio']<=1-gain and all(
               summary[k]['ratio']<=1.01 for k in ('ps','ds'))

def read_site(a,site):
    import h5py
    from pystamps.measurement import solver
    src=a.source/f'site_{site}_los.h5'
    with h5py.File(src,'r') as h:
        main=int(h.attrs['main_gauge']);g=h['selected']
        ids=np.flatnonzero(g['valid'][:].astype(bool)&(h['gauge'][:]==main))
        dates=h['dates'][:].astype('S8');keys=h['radar_xy_kind'][ids]
        xy=h['xy_m'][ids];Y=g['corrected_los_mm'][ids];total=g['total_los_mm'][ids]
        reps=g['source_rep'][ids].astype('U6');tiles=g['source_tile'][ids];refs=g['source_ref'][ids];inds=g['source_index'][ids]
        status=h['status'][ids]
        rate=g['linear_rate_mm_yr'][ids];annual=g['annual_adjusted_rate_mm_yr'][ids]
    assert len(keys)==len(np.unique(keys,axis=0)) and np.isfinite(Y).all()
    assert np.isfinite(xy).all() and np.max(abs(Y[:,:,0]))<1e-5
    with np.load(a.source/f'site_{site}_native_gauge.npz',allow_pickle=False) as z:
        assert np.array_equal(z['dates'].astype('S8'),dates)
        vs=[(str(r),int(t),int(f)) for r,t,f in zip(z['vertex_rep'],z['vertex_tile'],z['vertex_ref'])]
        gs=z['gauge_component'];off=z['corrected_offset_mm']
        vg={v:(int(gs[i]),off[i]) for i,v in enumerate(vs)}
    root=min(v for v in vs if vg[v][0]==main)
    assert np.max(abs(vg[root][1]))<1e-10
    refxy=np.empty_like(xy);rootxy=None;ref_keys=set()
    before=None;pairs=None;f=None
    for j in sorted(set(tiles.tolist())|{root[1]}):
        tile=a.source/f'site_{site}_tile_{j}'
        archive=tile/'native/observations.h5'
        if not archive.is_file():
            archive=a.archives.get((site,j), archive)
        ax,q=solver.load_nodes(archive)
        rad=np.asarray(q['rad']);coords=np.asarray(q['xy'],float);kinds=np.asarray(q['kind'])
        assert np.array_equal(ax.dates.astype('S8'),dates)
        if j==root[1]:
            rootxy=coords[root[2]].copy();ref_keys.add(tuple(rad[root[2]]))
        with h5py.File(tile/'physical.h5','r') as h:
            assert np.array_equal(rad,h['radar_xy'][:]) and np.array_equal(h['dates'][:].astype('S8'),dates)
            train=h['train_mask'][:].astype(bool);p=h['pairs'][:][~train]
            ff=float(h.attrs['los_factor_mm_per_rad'])
            if pairs is None:
                pairs=p;f=ff;before=np.full((len(keys),2,len(pairs)),np.nan)
            assert np.array_equal(p,pairs) and np.isclose(f,ff)
            for rep in ('direct','linked'):
                rows=np.flatnonzero((tiles==j)&(reps==rep))
                if not len(rows):continue
                i=inds[rows];r=refs[rows];g=h[rep];m=g['M1']
                assert np.array_equal(g['reference_index'][:][i],r)
                assert np.array_equal(keys[rows,:2],rad[i]) and np.array_equal(keys[rows,2],kinds[i])
                assert np.max(np.linalg.norm(xy[rows]-coords[i],axis=1))<=.5
                offsets=np.stack([vg[(rep,j,int(v))][1] for v in r])
                assert all(vg[(rep,j,int(v))][0]==main for v in r)
                assert np.allclose(Y[rows],m['conditional_height_corrected_los_mm'][:][i]+offsets[:,None,:],atol=1e-5,rtol=0)
                refxy[rows]=coords[r];ref_keys.update(map(tuple,rad[r]))
                hh=m['physical_holdout_rad'][:][i]
                before[rows]=np.stack([hh[:,0,1],hh[:,1,0]],axis=1)
        del ax,q
    assert rootxy is not None and np.isfinite(refxy).all()
    control=np.array([tuple(k[:2]) not in ref_keys for k in keys],bool)
    return dict(main=main,dates=dates,keys=keys,xy=xy,Y=Y,total=total,reps=reps,
                tiles=tiles,refs=refs,inds=inds,status=status,rate=rate,annual=annual,
                refxy=refxy,rootxy=rootxy,root=root,control=control,before=before,pairs=pairs,f=f)

def baseline_aps(a,site,out):
    import h5py
    d=read_site(a,site)
    xy,Y,dates,kind=d['xy'],d['Y'],d['dates'],d['keys'][:,2]
    z=crossfit(xy,d['refxy'],d['rootxy'],Y,d['control'],dates)
    done=z['done'];screen=z['screen'];local=z['local'];B=z['B']
    before=d['before'];p=d['pairs']
    Dh=np.eye(len(dates))[p[:,1]]-np.eye(len(dates))[p[:,0]]
    after=np.angle(np.exp(1j*(before-(local@Dh.T/d['f'])[:,None,:])))
    sel,audit=edge_masks(p);assert sel.any() and audit.any()
    selection=audit_summary(before,after,done,kind,sel)
    audit_result=audit_summary(before,after,done,kind,audit)
    risk={}
    for name,mask in [('all',done),('ps',done&(kind==0)),('ds',done&(kind==1))]:
        risk[name]=risks(z['spatial'][mask],z['response'][mask],z['tt'],z['ht'],z['sn'],z['tn'])
    risk_ok=all(r is not None and r['rms_fraction']<=.2 and r['projection_abs_fraction']<=.1 for r in risk.values())
    coverage={name:float(done[m].mean()) if m.any() else 0. for name,m in
              [('all',np.ones(len(kind),bool)),('ps',kind==0),('ds',kind==1)]}
    # Gates are predeclared transfer criteria, not an independent truth assessment.
    gates=dict(coverage=min(coverage.values())>=.90,injection=risk_ok,
               selection=phase_gate(selection,.02),audit_transfer=phase_gate(audit_result,0.))
    accepted=all(gates.values())
    applied=screen if accepted else np.zeros_like(screen)
    corrected=Y-applied[:,None,:]
    candidate=Y-screen[:,None,:]
    # Only the intercept may change after first-epoch referencing.
    pinv=np.linalg.pinv(B)
    protected=float(np.max(abs(screen@pinv.T)[:,1:]))
    assert protected<1e-8 and np.max(abs(screen[:,0]))<1e-10
    w=B[:,1]-B[:,1].mean();w/=w@w
    wh=np.linalg.pinv(B[:,[0,1,3,4]])[1]
    assert np.allclose(Y.mean(1)@w,d['rate'],atol=1e-7,rtol=0)
    assert np.allclose(Y.mean(1)@wh,d['annual'],atol=1e-7,rtol=0)
    rate_error=float(np.max(abs(corrected.mean(1)@w-d['rate'])))
    annual_error=float(np.max(abs(corrected.mean(1)@wh-d['annual'])))
    split_error=float(np.max(abs((corrected[:,0]-corrected[:,1])-(Y[:,0]-Y[:,1]))))
    assert max(rate_error,annual_error,split_error)<1e-7
    report=dict(site=site,main_gauge=d['main'],root_vertex=list(d['root']),points=len(kind),
                controls=int(d['control'].sum()),tested=int(done.sum()),applied_nodes=int(done.sum()) if accepted else 0,
                coverage=coverage,gates=gates,status='weak_APS_crossfit_candidate' if accepted else 'retain_R66',
                selection=selection,audit=audit_result,injection=risk,folds=z['details'],
                proposed_screen_mm=stat(screen[done]),protected_coefficient_max_abs=protected,
                rate_change_max_mm_yr=rate_error,annual_rate_change_max_mm_yr=annual_error,
                support_difference_change_max_mm=split_error)
    with h5py.File(out/f'site_{site}_los.h5','x') as h:
        h.attrs.update(status=report['status'],main_gauge=d['main'],units='mm',source=str(a.source),
                       aps_model='uk80_0.15_crossfit',aps_scope='main_gauge_only',root_vertex=json.dumps(d['root']),
                       validation='internal spatial crossfit, lag2 physical residual; not external truth')
        arrays=dict(dates=dates,radar_xy_kind=d['keys'],xy_m=xy,source_rep=d['reps'].astype('S6'),
                    source_tile=d['tiles'],source_ref=d['refs'],source_index=d['inds'],source_status=d['status'],
                    original_total_los_mm=d['total'],pre_aps_los_mm=Y,proposed_screen_mm=screen,
                    proposed_local_reference_screen_mm=local,applied_screen_mm=applied,
                    candidate_los_mm=candidate,corrected_los_mm=corrected,los_mm=corrected.mean(1),
                    linear_rate_mm_yr=corrected.mean(1)@w,annual_adjusted_rate_mm_yr=corrected.mean(1)@wh,
                    crossfit_tested=done,aps_applied=done&accepted,fold=z['fold'],control_eligible=d['control'],
                    lag2_pairs=p,selection_edge_mask=sel,audit_edge_mask=audit,
                    lag2_before_rad=before,lag2_candidate_after_rad=after)
        for k,v in arrays.items():h.create_dataset(k,data=v,compression='gzip' if v.ndim>=2 else None)
    (out/f'site_{site}_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    emit('R67_RESULT',report)

def kernel(d,scale,model):
    r=d/scale
    return np.exp(-r) if model=='exp' else (1+np.sqrt(3)*r)*np.exp(-np.sqrt(3)*r)

def predict71(xy,refs,root,control,weight,values,fold,scale,model,weighted,loo):
    n=len(xy); G=np.zeros_like(values); L=G.copy(); done=np.zeros(n,bool)
    for k in ([-1] if loo else np.unique(fold)):
        te=np.arange(n) if loo else np.flatnonzero(fold==k)
        tr=np.flatnonzero(control if loo else control&(fold!=k))
        if len(tr)<24:continue
        x=xy[tr]; cen=x.mean(0); span=max(np.ptp(xy,axis=0)); F=np.column_stack([np.ones(len(x)),(x-cen)/span])
        C=kernel(cdist(x,x),scale,model); C.flat[::len(x)+1]+=.15/(weight[tr] if weighted else 1.)
        cf=cho_factor(C,lower=True); U=cho_solve(cf,F); M=np.linalg.inv(F.T@U)
        rr,inv=np.unique(refs[te],axis=0,return_inverse=True); target=np.vstack([xy[te],rr,root[None]])
        H=np.column_stack([np.ones(len(target)),(target-cen)/span]); W=cho_solve(cf,kernel(cdist(x,target),scale,model)).T; W+=(H-W@F)@M@U.T
        assert np.max(abs(W@F-H))<1e-6
        wg=W[:len(te)]-W[-1]; wl=W[:len(te)]-W[len(te)+inv]
        g=wg@values[tr]; l=wl@values[tr]
        if loo:
            Q=cho_solve(cf,np.eye(len(tr)))-U@M@U.T
            residual=(Q@values[tr])/np.diag(Q)[:,None]
            g[tr]-=wg[tr,np.arange(len(tr)),None]*residual
            l[tr]-=wl[tr,np.arange(len(tr)),None]*residual
        G[te]=g; L[te]=l; done[te]=True
    return G,L,done

def candidate_aps(a,site,out):
    import h5py
    d=read_site(a,site); xy=d['xy']; Y=d['Y']; dates=d['dates']; kind=d['keys'][:,2]; n=len(xy); T=len(dates)
    with h5py.File(a.r67/f'site_{site}_los.h5','r') as h:
        assert np.array_equal(h['radar_xy_kind'][:],d['keys']) and np.array_equal(h['dates'][:],dates)
        assert np.allclose(h['pre_aps_los_mm'][:],Y,atol=1e-8,rtol=0)
        base=h['applied_screen_mm'][:]; base_local=h['proposed_local_reference_screen_mm'][:] if h['aps_applied'][:].any() else np.zeros_like(base)
        fold=h['fold'][:]
    with np.load(a.r70/f'site_{site}_controls.npz') as z:
        assert np.array_equal(z['radar_xy_kind'],d['keys']) and np.array_equal(z['xy_m'],xy) and np.array_equal(z['fold'],fold)
        weight=z['relative_weight']; assert np.isfinite(weight).all() and (weight>=0).all()
    control=(weight>0)&d['control']; days,B,P,HP=time_ops(dates,45.); span=float(np.max(np.ptp(xy,axis=0)))
    spatial,sn,tt,ht,tn=scenarios(xy,d['rootxy'],span,days,HP); values=np.column_stack([Y.mean(1)@HP,spatial]); p=d['pairs']; sel,aud=edge_masks(p); before=d['before']; Dh=np.eye(T)[p[:,1]]-np.eye(T)[p[:,0]]
    def phase(local):return np.angle(np.exp(1j*(before-(local@Dh.T/d['f'])[:,None,:])))
    def summary(local,edges):return audit_summary(before,phase(local),np.ones(n,bool),kind,edges)
    base_sel=summary(base_local,sel); records=[]; best=None
    for model,weighted in [('exp',False),('exp',True),('matern32',True)]:
        for scale in [span*.8]:
            block=predict71(xy,d['refxy'],d['rootxy'],control,weight,values,fold,scale,model,weighted,False)
            loo=predict71(xy,d['refxy'],d['rootxy'],control,weight,values,fold,scale,model,weighted,True)
            for alpha in [.05,.15,.30]:
                checks=[]
                for G,L,done in (block,loo):
                    screen=firstzero(alpha*G[:,:T]); local=firstzero(alpha*L[:,:T]); risk={name:risks(spatial[m],alpha*G[m,T:],tt,ht,sn,tn) for name,m in [('all',done),('ps',done&(kind==0)),('ds',done&(kind==1))]}; s=summary(local,sel)
                    ok=done.all() and phase_gate(s,.02) and all(r is not None and r['rms_fraction']<=.2 and r['projection_abs_fraction']<=.1 for r in risk.values())
                    checks.append((ok,s,risk,screen,local))
                score=max(c[1]['all']['ratio'] for c in checks); ok=all(c[0] for c in checks) and score<=base_sel['all']['ratio']
                rec=dict(model=model,weighted=weighted,scale_m=scale,alpha=alpha,eligible=bool(ok),score=score,block_selection=checks[0][1],loo_selection=checks[1][1],block_risk=checks[0][2],loo_risk=checks[1][2]);records.append(rec)
                if ok and (best is None or score<best[0]):best=(score,rec,checks[1][3],checks[1][4])
    baseline_audit=summary(base_local,aud); chosen=None; screen=base; audit=None
    if best is not None:
        _,chosen,candidate,local=best; audit=summary(local,aud)
        if phase_gate(audit,0.) and all(audit[k]['ratio']<=baseline_audit[k]['ratio'] for k in ('all','ps','ds')):screen=candidate
    accepted=screen is not base; corrected=Y-screen[:,None,:]; protected=float(np.max(abs(screen@np.linalg.pinv(B).T)[:,1:])); assert protected<1e-8
    assert np.allclose(corrected[:,0]-corrected[:,1],Y[:,0]-Y[:,1],atol=1e-8,rtol=0)
    report=dict(site=site,points=n,controls=int(control.sum()),status='R71_candidate' if accepted else 'retain_R67',chosen=chosen,baseline_selection=base_sel,baseline_audit=baseline_audit,candidate_audit=audit,protected_max=protected,candidates=records)
    (out/f'site_{site}_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)); np.savez_compressed(out/f'site_{site}_candidate.npz',radar_xy_kind=d['keys'],dates=dates,applied_screen_mm=screen,corrected_los_mm=corrected)
    emit('R71_RESULT',dict(site=site,points=n,controls=int(control.sum()),status=report['status'],eligible=sum(r['eligible'] for r in records),chosen=None if chosen is None else {k:chosen[k] for k in ('model','weighted','alpha','score')},baseline_audit_ratio=baseline_audit['all']['ratio'],candidate_audit_ratio=None if audit is None else audit['all']['ratio'],protected_max=protected))

def selftest71():
    rng=np.random.default_rng(9); xy=rng.uniform(0,1000,(40,2)); refs=np.repeat(xy[:1],40,0); root=xy[0]; w=np.ones(40); control=np.ones(40,bool); v=rng.normal(size=(40,3)); fold=np.arange(40)%3
    G,L,done=predict71(xy,refs,root,control,w,v,fold,800,'matern32',True,True)
    for i in (0,7,25):
        c=control.copy();c[i]=False; g,l,_=predict71(xy,refs,root,c,w,v,fold,800,'matern32',True,True); assert np.allclose(G[i],g[i],atol=1e-9) and np.allclose(L[i],l[i],atol=1e-9)
    print('[PASS R71 SELFTEST]',flush=True)
