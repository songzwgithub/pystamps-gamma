"""Bounded tiled native RSLC observation preparation.
Promoted numerical kernels from verified S69/S72/S73. No research-script imports.
Requires registered GAMMA RSLC, reference orbit and explicitly aligned radar DEM.
"""
import numpy as np
import time
from .store import stats as stat
from .model import require as req

def parse(p):return {k.strip():v.strip() for line in p.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}

def split_support(idx,mask,width,excluded):
    # Interleaved spatially disjoint looks, no PS control pixel in either set.
    use=mask & ~excluded[idx];parity=(idx//width+idx%width)%2
    a=use&(parity==0);b=use&(parity==1)
    req(not np.any(a&b) and not np.any((a|b)&excluded[idx]),'support leakage')
    return a,b

def direct(z,idx,mask,pairs,epoch_h,he,batch=32):
    T=z.shape[0];N=len(idx);flat=z.reshape(T,-1);C=np.full((N,len(pairs)),np.nan+1j*np.nan,'c8');H=np.full((N,T),np.nan);h=np.full(N,np.nan);spread=np.full(N,np.nan)
    for i in range(0,N,batch):
        s=slice(i,min(i+batch,N));k=idx[s];m=mask[s];v=flat[:,k].transpose(1,0,2).astype('c16');m=m&np.all(np.isfinite(v)&(abs(v)>0),axis=1);v=np.where(m[:,None,:],v,0);count=m.sum(1);den=np.maximum(count,1);g=v@v.conj().swapaxes(1,2);power=g.diagonal(axis1=1,axis2=2).real;aa,bb=pairs.T;norm=np.sqrt(power[:,aa]*power[:,bb]);cc=np.divide(g[:,aa,bb],norm,out=np.full(norm.shape,np.nan+1j*np.nan),where=norm>0);C[s]=cc
        # Mean geometric derivative of the declared support; report its spread.
        gh=epoch_h[:,k].transpose(1,0,2);mean=np.sum(np.where(m[:,None,:],gh,0),axis=2)/den[:,None];H[s]=mean;h[s]=np.sum(np.where(m,he[k],0),axis=1)/den
        # Max difference of per-edge coefficients, not simply epoch coefficients.
        # Bound edge difference by 2*maximum epoch departure; conservative.
        spread[s]=2*np.max(np.where(m[:,None,:],abs(gh-mean[:,:,None]),0),axis=(1,2))
    return C,H,h,spread

def temporal_bottleneck(pairs,coh,T):
    """For each point, maximum threshold retaining all T dates connected.
    Descending Kruskal, vectorized across points; -1 if finite graph disconnected.
    """
    E,N=coh.shape;req(pairs.shape==(E,2),'temporal shape mismatch')
    g=np.where(np.isfinite(coh),coh,-1).T;order=np.argsort(-g,axis=1,kind='stable')
    par=np.broadcast_to(np.arange(T,dtype=np.int32),(N,T)).copy();cnt=np.full(N,T,dtype=np.int32);out=np.full(N,-1.);i=np.arange(N)
    def root(a):
        while True:
            b=par[i,a]
            if np.array_equal(a,b):return a
            par[i,a]=par[i,b];a=par[i,a]
    for k in range(E):
        e=order[:,k];w=g[i,e];u=root(pairs[e,0].copy());v=root(pairs[e,1].copy());ok=(u!=v)&(w>=0)
        par[i[ok],u[ok]]=v[ok];cnt[ok]-=1;new=ok&(cnt==1);out[new]=w[new]
        if np.all(cnt==1):break
    return out

def split_stats(a,b,tr):
    """Opposite-look wrapped comparison only; strong edges in both sets."""
    ok=np.isfinite(a)&np.isfinite(b)&(abs(a)>=.35)&(abs(b)>=.35)&(~tr)[None,:]
    r=np.where(ok,np.angle(a*b.conj()),0.);n=ok.sum(1)
    rms=np.sqrt(np.divide(np.sum(r*r,axis=1),n,out=np.full(len(n),np.nan),where=n>0));return rms,n

def screen(ca,cb,ea,eb,va,vb,sa,sb,ha,hb,pairs,tr,T):
    """Keep nested quality tiers; no physical ambiguity certification."""
    E=len(pairs);N=len(ca);req(ca.shape==cb.shape==ea.shape==eb.shape==(N,E),'edge shape mismatch')
    finite=np.isfinite(ca).all(1)&np.isfinite(cb).all(1)&(abs(ca)>0).all(1)&(abs(cb)>0).all(1)
    base=finite&(np.median(abs(ca),axis=1)>=.35)&(np.median(abs(cb),axis=1)>=.35)&(ha*50<=.3)&(hb*50<=.3)
    ta=temporal_bottleneck(pairs[tr],abs(ca[:,tr]).T,T);tb=temporal_bottleneck(pairs[tr],abs(cb[:,tr]).T,T)
    na=(abs(ca[:,tr])>=.35).sum(1);nb=(abs(cb[:,tr])>=.35).sum(1)
    temporal=(ta>=.35)&(tb>=.35)&(na>=T-1+20)&(nb>=T-1+20)
    s,n=split_stats(ca,cb,tr);a,an=split_stats(ea,cb,tr);b,bn=split_stats(eb,ca,tr)
    # EMI uses all acquisitions, so these are cross-support checks, NOT
    # independent temporal prediction. Use the actual observed coherence to
    # decide eligible edges in EMI comparisons (EMI phasors have unit modulus).
    # ea and eb are masked before this call on low coherence in own support.
    em=va&vb&(sa>=.55)&(sb>=.55)&(an>=20)&(bn>=20)&(a<=.45)&(b<=.45)
    cross=base&(n>=20)&(s<=.45)&em
    return dict(direct_eligible=base,temporal_eligible=base&temporal,cross_support_eligible=cross,strict_eligible=cross&temporal,temporal_bottleneck_a=ta,temporal_bottleneck_b=tb,strong_train_a=na,strong_train_b=nb,split_holdout_rms=s,split_holdout_n=n,emi_a_vs_b_rms=a,emi_b_vs_a_rms=b,emi_a_vs_b_n=an,emi_b_vs_a_n=bn)

def tile_centers(x,y,w,h):
    # Globally aligned center lattice, 29 x 15 pixel halo. 8 range x 4 azimuth stride.
    xx=np.arange(((x+14+7)//8)*8,x+w-14,8)-x;yy=np.arange(((y+7+3)//4)*4,y+h-7,4)-y
    Y,X=np.meshgrid(yy,xx,indexing='ij');return np.column_stack((Y.ravel(),X.ravel())).astype(int)

def process_tile(win,readers,pars,orbs,scene,dem,dates,pairs,tr,wave,device,batch,geo,utm,fast,o,RasterWindow,amplitude_dispersion,amplitude_power,support,BatchEMI):
    x,y,w,h=win;T=len(dates);A=np.eye(T)[pairs[:,1]]-np.eye(T)[pairs[:,0]];t0=time.monotonic()
    rw=RasterWindow(*win);z=np.stack([r.read(rw) for r in readers]).astype('c8',copy=False);read_s=time.monotonic()-t0
    adi,amp,gain,complete=amplitude_dispersion(z);ps=(np.isfinite(adi)&(adi<=.32)&complete).ravel();pidx=np.flatnonzero(ps)
    pts=tile_centers(x,y,w,h);idx,mask=support(amplitude_power(z),pts,T,half=(7,14),alpha=.001);ma,mb=split_support(idx,mask,w,ps);center=pts[:,0]*w+pts[:,1];good=(ma.sum(1)>=40)&(mb.sum(1)>=40)&~ps[center];ncent=len(pts);idx=idx[good];ma=ma[good];mb=mb[good];center=center[good]
    yy,xx=np.indices((h,w));pt=np.column_stack((xx.ravel()+x,yy.ravel()+y));he=np.asarray(dem[y:y+h,x:x+w],float).ravel();req(np.isfinite(he).all() and np.all((he>-1000)&(he<9000)),'invalid DEM tile');J=np.empty((T,len(pt)),float);metric=np.empty((len(pt),2));diag=[];flat=z.reshape(T,-1);ts=time.monotonic();near=o.scalar(pars[0],'near_range_slc');dr=o.scalar(pars[0],'range_pixel_spacing');err=0.
    for i in range(0,len(pt),4096):
        j=min(i+4096,len(pt));p=pt[i:j].astype(float);hh=he[i:j];r,xyz,_=fast.sim_points(p,hh,pars,orbs,0,scene,'poly8',diagnostics=diag);rp,_,_=fast.sim_points(p,hh+1,pars,orbs,0,scene,'poly8',diagnostics=diag);rm,_,_=fast.sim_points(p,hh-1,pars,orbs,0,scene,'poly8',diagnostics=diag);err=max(err,float(np.max(abs(r[0]-near-dr*p[:,0]))));flat[:,i:j]*=np.exp(1j*4*np.pi/wave*(r[1:]-r[:1])).astype('c8');J[:,i:j]=(4*np.pi/wave)*((rp[1:]-rm[1:])-(rp[1:2]-rm[1:2]))/2;lon,lat,_=geo.transform(*xyz.T);metric[i:j]=np.column_stack(utm.transform(lon,lat))
    req(err<.003 and np.isfinite(metric).all(),'native geometry failure');geom_s=time.monotonic()-ts
    pz=flat[:,pidx].T.astype('c8');pz/=abs(pz);u,v=pairs.T
    data=dict(window=np.array(win),dates=dates,pairs=pairs,train_mask=tr,wavelength_m=wave,ps_radar_xy=pt[pidx],ps_utm=metric[pidx],ps_adi=adi.ravel()[pidx],ps_initial_height=he[pidx],ps_phase=pz,ps_edge=pz[:,u]*pz[:,v].conj(),ps_height_coefficient=J[:,pidx].T@A.T,ds_radar_xy=pt[center],ds_utm=metric[center],ds_look_indices=idx,ds_look_mask_a=ma,ds_look_mask_b=mb,ds_looks_a=ma.sum(1),ds_looks_b=mb.sum(1))
    ts=time.monotonic();N=len(center)
    if N:
        ca,ja,ha,spa=direct(z,idx,ma,pairs,J,he,batch);cb,jb,hb,spb=direct(z,idx,mb,pairs,J,he,batch)
        pa,la,va,ga,sa=BatchEMI(reference=0,regularization=.1,min_looks=40,device=device).run(z,idx,ma,batch=batch);pb,lb,vb,gb,sb=BatchEMI(reference=0,regularization=.1,min_looks=40,device=device).run(z,idx,mb,batch=batch)
        ea=pa[:,u]*pa[:,v].conj();eb=pb[:,u]*pb[:,v].conj();sc=screen(ca,cb,np.where(abs(ca)>=.35,ea,np.nan+1j*np.nan),np.where(abs(cb)>=.35,eb,np.nan+1j*np.nan),va,vb,sa,sb,spa,spb,pairs,tr,T)
        data.update(ds_direct_a=ca,ds_direct_b=cb,ds_emi_phase_a=pa,ds_emi_phase_b=pb,ds_emi_valid_a=va,ds_emi_valid_b=vb,ds_emi_score_a=sa,ds_emi_score_b=sb,ds_emi_gap_a=ga,ds_emi_gap_b=gb,ds_initial_height_a=ha,ds_initial_height_b=hb,ds_height_coefficient_a=ja@A.T,ds_height_coefficient_b=jb@A.T,ds_geometry_bound_a=spa*50,ds_geometry_bound_b=spb*50,**sc)
    else:
        for k in ('direct_eligible','temporal_eligible','cross_support_eligible','strict_eligible'):data[k]=np.zeros(0,bool)
        for k in ('ds_direct_a','ds_direct_b'):data[k]=np.empty((0,len(pairs)),'c8')
        for k in ('ds_emi_phase_a','ds_emi_phase_b'):data[k]=np.empty((0,T),'c8')
        for k in ('ds_height_coefficient_a','ds_height_coefficient_b'):data[k]=np.empty((0,len(pairs)),float)
        for k in ('ds_emi_valid_a','ds_emi_valid_b'):data[k]=np.empty(0,bool)
        for k in ('split_holdout_rms','ds_emi_score_a','ds_emi_score_b','ds_emi_gap_a','ds_emi_gap_b','ds_initial_height_a','ds_initial_height_b','ds_geometry_bound_a','ds_geometry_bound_b','temporal_bottleneck_a','temporal_bottleneck_b','emi_a_vs_b_rms','emi_b_vs_a_rms'):data[k]=np.empty(0,float)
        for k in ('strong_train_a','strong_train_b','split_holdout_n','emi_a_vs_b_n','emi_b_vs_a_n'):data[k]=np.empty(0,int)
    rep=dict(ps=len(pidx),ds_centers=ncent,split_support=N,direct=int(data['direct_eligible'].sum()),temporal=int(data['temporal_eligible'].sum()),cross_support=int(data['cross_support_eligible'].sum()),strict=int(data['strict_eligible'].sum()),split_holdout_rad=stat(data['split_holdout_rms']),read_seconds=read_s,geometry_seconds=geom_s,ds_seconds=time.monotonic()-ts,geometry_fallbacks=sum(int(q['fallback']) for q in diag),range_error_m=err)
    return data,rep
