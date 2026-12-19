"""Fixed-PS-control DS short arcs. Direct nonclosing IFG observations.
No external InSAR runtime; candidate-only cross-support densification.
"""
import numpy as np
from . import native_ps_network as n


def edge_axis(pairs,t):
    pairs=np.asarray(pairs); t=np.asarray(t,float)
    n.req(pairs.ndim==2 and pairs.shape[1]==2 and np.issubdtype(pairs.dtype,np.integer) and np.all(pairs[:,0]>=0) and np.all(pairs[:,1]<len(t)) and np.all(pairs[:,0]<pairs[:,1]) and len(np.unique(pairs,axis=0))==len(pairs),'invalid edge axis')
    u,v=pairs.T; A=np.eye(len(t))[v]-np.eye(len(t))[u]; D=A[:,1:]
    # Hold the lag-2 edges; adjacent and lag-3 edges constrain the solution.
    train=np.flatnonzero(v-u!=2); hold=np.flatnonzero(v-u==2)
    n.req(len(train)>=3 and len(hold)>=2 and np.linalg.matrix_rank(D[train])==len(t)-1,'disconnected training network or missing holdout')
    return A,D,np.linalg.pinv(D),train,hold


def fit_edges(z,hc,az,ac,t,f,center,pairs,axis=None):
    """z: BxE; az,ac: Bx3xE. ac=anchor height+deformation phase.
    Fit model on training edges, screen held-out edges, then reconstruct all
    IFGs and invert into epoch LOS. Virtual zero is ONLY the edge-fit origin;
    it is not an acquisition or a new interferogram.
    """
    A,D,I,tr,ho=edge_axis(pairs,t) if axis is None else axis
    z=np.asarray(z,complex); az=np.asarray(az,complex); ac=np.asarray(ac,float); hc=np.asarray(hc,float)
    B,E=z.shape
    n.req(az.shape==ac.shape==(B,3,E) and hc.shape==z.shape and np.isfinite(z).all() and np.isfinite(az).all() and np.isfinite(ac).all() and np.isfinite(hc).all() and np.all(abs(z)>0) and np.all(abs(az)>0),'invalid arc inputs')
    z=z/abs(z);az=az/abs(az);v=A@t
    # Reuse the validated S45 grid search without interpreting edge indices as dates.
    r=n.fit(np.pad(z,((0,0),(1,0)),constant_values=1),np.pad(hc,((0,0),(1,0))),np.r_[0.,v],f,center,tr+1,ho+1,np.pad(az,((0,0),(0,0),(1,0)),constant_values=1),np.pad(ac,((0,0),(0,0),(1,0))))
    dh=r['height_correction_m']; model=hc*dh[:,None]+v[None,:]*r['model_rate'][:,None]/f
    relative=z[:,None,:]*az.conj()*np.exp(1j*ac)
    lifted=model[:,None,:]+np.angle(relative*np.exp(-1j*model[:,None,:]))
    np.testing.assert_allclose(np.exp(1j*lifted),relative,atol=1e-10)
    corr=lifted-hc[:,None,:]*dh[:,None,None]
    ep=corr@I.T;closure=np.sqrt(np.mean((corr-ep@D.T)**2,axis=-1)).max(1)
    los=f*np.concatenate((np.zeros((B,3,1)),ep),axis=2)
    agreement=np.sqrt(np.mean((los-los[:,:1])**2,axis=-1)).max(1)
    # Held-out prediction from training-only free epoch phases (no refit).
    pred=(corr[:,:,tr]@np.linalg.pinv(D[tr]).T)@D[ho].T
    hold_rms=np.sqrt(np.mean(np.angle(np.exp(1j*(corr[:,:,ho]-pred)))**2,axis=-1)).max(1)
    ok=r['ok']&(closure<=.7)&(agreement<=3.)&(hold_rms<=.85)
    return dict(ok=ok,los_mm=los[:,0],height_correction_m=dh,closure_rad=closure,holdout_prediction_rad=hold_rms,anchor_epoch_agreement_mm=agreement,margin=r['margin'],train_rms=r['train_rms'],holdout_rms=r['holdout_rms'])


def densify_ds(xy,z,hc,h0,psxy,psids,psadi,psz,pshc,psh0,psheight,pslos,t,f,pairs,*,block=50.,radius=200.,batch=128):
    """Each of two disjoint spatial panels provides three PS-DS arcs.
    Primary PS observations and products remain fixed. DS has no independent
    offset fit. A common PS reference is transferred by direct mixed arcs.
    """
    axis=edge_axis(pairs,t);A=axis[0];w=t-t.mean();w/=w@w
    rep=n.representatives(psxy,psadi,block);cell=n.blocks(psxy[rep],block);panel=(cell[:,0]+cell[:,1])%2
    ac=pshc*(psheight-psh0)[:,None]+(pslos@A.T)/f; av=pslos@w
    N=len(xy);q=np.zeros((2,N),bool);supported=q.copy();ll=np.full((2,N,len(t)),np.nan);hh=np.full((2,N),np.nan);anchors=np.full((2,N,3),-1,dtype='i8')
    metrics={k:np.full((2,N),np.nan) for k in ('closure_rad','holdout_prediction_rad','anchor_epoch_agreement_mm','margin','train_rms','holdout_rms')}
    for p in (0,1):
        a=rep[panel==p];n.req(len(a)>=3,'insufficient PS controls for mixed arcs');j,ok=n.nearest(xy,psxy[a],block,radius);supported[p]=ok;ix=np.flatnonzero(ok)
        for start in range(0,len(ix),batch):
            ii=ix[start:start+batch];ai=a[j[ii]];r=fit_edges(z[ii],hc[ii],psz[ai],ac[ai],t,f,np.median(av[ai],axis=1),pairs,axis=axis)
            q[p,ii]=r['ok'];ll[p,ii]=r['los_mm'];hh[p,ii]=r['height_correction_m'];anchors[p,ii]=psids[ai]
            for k in metrics:metrics[k][p,ii]=r[k]
    both=q.all(0);diff=ll[0]-ll[1];rms=np.sqrt(np.mean(diff**2,axis=1));rate=abs(diff@w);height=abs(hh[0]-hh[1]);accepted=both&(rms<=3)&(rate<=5)&(height<=10)
    out=np.full((N,len(t)),np.nan);out[accepted]=ll[0,accepted];dh=np.full(N,np.nan);dh[accepted]=hh[0,accepted]
    return dict(accepted=accepted,supported=supported,panel_pass=q,panel_counts=np.bincount(panel,minlength=2),los_mm=out,height_m=h0+dh,panel_los_rms_mm=rms,panel_rate_diff_mm_yr=rate,panel_height_diff_m=height,anchor_ids=anchors,**metrics)
