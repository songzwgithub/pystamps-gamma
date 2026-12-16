"""S14D validated point kernels. Independent IPTA-style heuristic, not GAMMA parity."""
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linprog
from scipy.sparse.csgraph import breadth_first_order
from pystamps.phase.point_mcf import PointMCF as OriginalPointMCF, wrap
from pystamps.phase.point_aps import spatial_average, shared_epoch_aps
TAU=2*np.pi
def require(c,m):
    if not c: raise ValueError(m)
def read(p,typ,shape):
    require(p.is_file() and p.stat().st_size==int(np.prod(shape))*np.dtype(typ).itemsize,f'wrong size: {p}')
    return np.memmap(p,mode='r',dtype=typ,shape=shape)
def emit(k,v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)
def stats(a):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]
    return dict(n=len(a),median=float(np.median(a)),rmse=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a)))) if len(a) else dict(n=0)
def neighbors(xy,k,radius):
    d,j=cKDTree(xy).query(xy,k=min(k,len(xy)),workers=4)
    if d.ndim==1: d=d[:,None];j=j[:,None]
    w=np.exp(-.5*(d/max(radius/2,1))**2)*(d<=radius)
    return j,w

def eligible_neighbors(xy,mask,k,radius):
    """Apply eligibility BEFORE nearest-neighbor cap. Same Gaussian and radius."""
    ids=np.flatnonzero(mask)
    if not len(ids):
        return np.zeros((len(xy),1),dtype=np.int64),np.zeros((len(xy),1))
    d,j=cKDTree(xy[ids]).query(xy,k=min(k,len(ids)),workers=4)
    if d.ndim==1: d=d[:,None];j=j[:,None]
    return ids[j],np.exp(-.5*(d/max(radius/2,1))**2)*(d<=radius)

class PointMCF(OriginalPointMCF):
    """Same dual LP and costs as S13; reuse tree and integrate by pointer doubling."""
    def __init__(self,xy):
        super().__init__(xy)
        self._tree_cache={}
        self._keys=self.edges[:,0].astype(np.int64)*self.n+self.edges[:,1]
        require(np.all(np.diff(self._keys)>0),'unexpected edge order')

    def _tree(self,reference):
        if reference not in self._tree_cache:
            order,pred=breadth_first_order(self.graph,reference,directed=False,return_predecessors=True)
            require(len(order)==self.n,'disconnected mesh')
            parent=np.asarray(pred,dtype=np.int64);parent[reference]=reference
            child=np.arange(self.n);key=np.minimum(parent,child)*self.n+np.maximum(parent,child)
            e=np.searchsorted(self._keys,key);e[reference]=0
            nonroot=child!=reference
            require(np.all(e[nonroot]<len(self._keys)) and np.array_equal(self._keys[e[nonroot]],key[nonroot]),'missing tree edge')
            signs=np.where(parent<child,1.,-1.);signs[reference]=0
            jumps=[];p=parent.copy()
            while np.any(p!=reference):
                jumps.append(p);p=p[p]
            self._tree_cache[reference]=(e,signs,jumps)
        return self._tree_cache[reference]

    def unwrap(self,phase,reference=0,model=None,costs=None):
        phase=np.asarray(phase,float);reference=int(reference)
        require(phase.shape==(self.n,) and np.isfinite(phase).all() and 0<=reference<self.n,'invalid phase/reference')
        model=np.zeros(self.n) if model is None else np.asarray(model,float)
        require(model.shape==(self.n,) and np.isfinite(model).all(),'invalid model')
        z=wrap(phase-model);u,v=self.edges.T;d=wrap(z[v]-z[u]);circ=self.B@d;res=np.rint(circ/TAU).astype(np.int64)
        require(np.max(abs(circ-TAU*res),initial=0)<=1e-7,'invalid triangle residue')
        ne=len(u);c=np.ones(ne) if costs is None else np.asarray(costs,float)
        require(c.shape==(ne,) and np.isfinite(c).all() and np.all(c>0),'invalid costs')
        k=np.zeros(ne,np.int64)
        if np.any(res):
            lp=linprog(np.r_[c,c],A_eq=self.dual,b_eq=-res,bounds=(0,None),method='highs')
            if not lp.success:raise RuntimeError('dual flow failed: '+lp.message)
            kr=lp.x[:ne]-lp.x[ne:];k=np.rint(kr).astype(np.int64)
            require(np.max(abs(kr-k),initial=0)<=1e-5 and np.all(self.B@k==-res),'dual flow not integral/feasible')
        grad=d+TAU*k;e,sign,jumps=self._tree(reference);out=grad[e]*sign
        for parent in jumps:out=out+out[parent]
        err=float(np.max(abs(out[v]-out[u]-grad),initial=0));out+=model-model[reference]
        congr=float(np.max(abs(wrap(out-(phase-phase[reference]))),initial=0))
        require(err<=1e-6 and congr<=1e-6,f'integration inconsistency {err} {congr}')
        return out,dict(residue_triangles=int(np.count_nonzero(res)),flow_edges=int(np.count_nonzero(k)),flow_cost=float(c@abs(k)),edge_closure_max_rad=err,congruence_max_rad=congr)


def gate_counts(o):
    # Mutually exclusive sequential rejects, plus independent marginals.
    a=np.isfinite(o['rms'])&(o['rms']<=.7);b=np.asarray(o['support'],bool);c=np.isfinite(o['local_coherence'])&(o['local_coherence']>=.7)
    return dict(total=len(a),closure_pass=int(a.sum()),model_support=int(b.sum()),local_coherence_pass=int(c.sum()),local_coherence_available=int(np.isfinite(o['local_coherence']).sum()),reject_closure=int((~a).sum()),reject_support_after_closure=int((a&~b).sum()),reject_coherence_after_support=int((a&b&~c).sum()),accepted=int((a&b&c).sum()))

def smooth(a,j,w,mask=None,min_count=1):
    a=np.asarray(a); one=a.ndim==1
    if one:a=a[None,:]
    ww=w if mask is None else w*np.asarray(mask,dtype=bool)[j]
    den=ww.sum(1); ok=(np.count_nonzero(ww,axis=1)>=min_count)&(den>0)
    out=np.zeros(a.shape,dtype=np.result_type(a,np.float64))
    for i,x in enumerate(a): out[i,ok]=np.sum(x[j[ok]]*ww[ok],axis=1)/den[ok]
    return (out[0] if one else out),ok

def design(pairs,dates):
    A=np.zeros((len(pairs),len(dates)));A[np.arange(len(pairs)),pairs[:,0]]=-1;A[np.arange(len(pairs)),pairs[:,1]]=1
    D=A[:,1:]; require(np.linalg.matrix_rank(D)==len(dates)-1,'disconnected time network')
    t=(dates-dates[0]).astype(float)/365.2425; x=t-t.mean(); v=A@t
    pinv=np.linalg.pinv(D);P=np.eye(len(pairs))-D@pinv
    return A,D,pinv,P,t,x,v

def fit_height_velocity(u,hc,v,aps):
    # Linear deformation prior separates residual height from free epoch phase.
    y=u-aps; h=hc-v[:,None]*(v@hc/(v@v)); den=np.sum(h*h,axis=0)
    require(np.all(den>1e-10),'degenerate height model'); dh=np.sum(h*y,axis=0)/den
    speed=v@(y-hc*dh)/(v@v)
    return dh,speed

def temporal(u,hc,dh,aps,D,pinv,x,wave):
    y=u-hc*dh-aps; t=np.vstack((np.zeros(y.shape[1]),pinv@y)); rms=np.sqrt(np.mean((y-D@t[1:])**2,axis=0))
    mm=-wave/(4*np.pi)*1000*t; vel=x@mm/(x@x)
    return t,mm,vel,rms

def repair(u,model,corrected,P):
    """One unique integer candidate per point, supported by linear phase model.
    Diagnostic heuristic, not a statistically calibrated MHT.
    """
    r=P@corrected; lev=np.diag(P)[:,None]; k=np.clip(np.rint(r/(TAU*np.maximum(lev,1e-8))),-2,2)
    gain=2*TAU*k*r-(TAU*k)**2*lev
    dist=u-model; gain=np.where((lev>.1)&(abs(dist)-abs(dist-TAU*k)>np.pi)&(k!=0),gain,-np.inf)
    order=np.argsort(gain,axis=0); b=order[-1]; c=np.arange(u.shape[1]); best=gain[b,c]; second=gain[order[-2],c]
    ok=(best>4)&((best-np.where(np.isfinite(second),second,0))>1)
    out=u.copy();out[b[ok],c[ok]]-=TAU*k[b[ok],c[ok]]
    return out,int(ok.sum())

def solve(raw,xy,h0,hc,A,D,pinv,P,t,x,v,wave,reference,iterations):
    n=len(xy);mesh=PointMCF(xy);j,w=neighbors(xy,16,100);jh0,wh0=neighbors(xy,48,350);ja0,wa0=neighbors(xy,64,600)
    def local_coherence(un,dh,aps):
        y=un-hc*dh-aps; slope=v@y/(v@v); unit=np.exp(1j*(y-v[:,None]*slope))
        other=w*(j!=np.arange(n)[:,None]);avg,ok=smooth(unit,j,other,min_count=4)
        q=np.full(n,np.nan); valid=ok & np.all(abs(avg)>1e-8,axis=0)
        q[valid]=abs(np.mean(unit[:,valid]*np.conj(avg[:,valid]/abs(avg[:,valid])),axis=0))
        return q
    dh=np.zeros(n);aps=np.zeros_like(raw);vel_phase=np.zeros(n); model=np.zeros_like(raw)
    raw_u=[]; flows=0
    for k in range(len(raw)):
        u,d=mesh.unwrap(raw[k],reference);raw_u.append(u);flows+=d['flow_edges']
        if (k+1)%10==0 or k+1==len(raw):emit('MCF_PROGRESS',dict(stage='raw',record=k+1,total=len(raw)))
    u=np.array(raw_u); ts,mm,vel,rms=temporal(u,hc,dh,aps,D,pinv,x,wave)
    baseline=dict(unwrapped=u.copy(),height=dh.copy(),aps=aps.copy(),los=mm.copy(),velocity=vel.copy(),rms=rms.copy(),support=np.ones(n,dtype=bool),local_coherence=local_coherence(u,dh,aps))
    emit('S14_RAW',dict(points=n,mesh_edges=len(mesh.edges),flow_edges=flows,temporal_rms=stats(rms)))
    result=baseline
    for it in range(iterations):
        # Estimate high-spatial-frequency height from linear deformation model;
        # large-scale ambiguous height signal is not forced into the DEM.
        hr,_=fit_height_velocity(u,hc,v,aps); valid_h=np.isfinite(hr)&(abs(hr)<=200)
        jh,wh=eligible_neighbors(xy,valid_h,48,350)
        hs,hok=smooth(hr,jh,wh,min_count=4)
        old_h_ok=np.count_nonzero(wh0*valid_h[jh0],axis=1)>=4
        dh=np.where(valid_h&hok,hr-hs,0); dh-=dh[reference]
        # Epoch APS: remove per-point linear time trend, estimate height-correlated
        # and spatially correlated residuals on low-rate low-closure-error points.
        # Linear spatial deformation is preserved by construction.
        tt,mm0,v0,r0=temporal(u,hc,dh,np.zeros_like(aps),D,pinv,x,wave)
        stable=(abs(v0)<=30)&(r0<=.7)&valid_h
        require(stable.sum()>=20,'insufficient stable points for local APS')
        rr=tt-tt.mean(0)-x[:,None]*(x@tt/(x@x))[None,:]
        hh=h0-h0[reference]; hv=hh[stable]; design_h=np.column_stack((np.ones(len(hv)),hv)); coeff=np.linalg.lstsq(design_h,rr[:,stable].T,rcond=None)[0]
        trend=(np.column_stack((np.ones(n),hh))@coeff).T
        # robust second fit rejects large epoch-specific residuals; preserve temporal orthogonality below
        for k in range(len(tt)):
            residual=rr[k,stable]-design_h@coeff[:,k]; med=np.median(residual); scale=max(.05,1.4826*np.median(abs(residual-med)))
            good=abs(residual-med)<=3*scale
            if good.sum()>=20: trend[k]=np.column_stack((np.ones(n),hh))@np.linalg.lstsq(design_h[good],rr[k,stable][good],rcond=None)[0]
        ja,wa=eligible_neighbors(xy,stable,64,600)
        local,apsok=smooth(rr-trend,ja,wa,min_count=4)
        old_aps_ok=np.count_nonzero(wa0*stable[ja0],axis=1)>=4
        emit('ELIGIBLE_NEIGHBORS',dict(iteration=it+1,height_old=int(old_h_ok.sum()),height_new=int(hok.sum()),aps_old=int(old_aps_ok.sum()),aps_new=int(apsok.sum()),height_newly_supported=int((hok&~old_h_ok).sum()),aps_newly_supported=int((apsok&~old_aps_ok).sum()),reference_height_supported=bool(hok[reference]),reference_aps_supported=bool(apsok[reference])))
        epoch=trend+local;epoch-=epoch.mean(0);epoch-=x[:,None]*(x@epoch/(x@x))[None,:];epoch-=epoch[:,reference,None]
        aps=A@epoch; _,vel_phase=fit_height_velocity(u,hc,v,aps); vel_phase=v@(u-hc*dh-aps)/(v@v);vel_phase-=vel_phase[reference]
        model=hc*dh+aps+v[:,None]*vel_phase;model-=model[:,reference,None]
        # Spatially smooth complex residual only as a guide, retain raw phase in output.
        unit=np.exp(1j*wrap(raw-model)); guide,ok=smooth(unit,j,w,min_count=3); guide[:,~ok]=unit[:,~ok]
        uu=[];flows=0
        for k in range(len(raw)):
            # Re-reference the smoothed residual to the raw reference residual.
            ph=wrap(np.angle(guide[k])+model[k]);g,d=mesh.unwrap(ph,reference,model=model[k]); lifted=g+wrap(raw[k]-g);lifted-=lifted[reference];uu.append(lifted);flows+=d['flow_edges']
            if (k+1)%10==0 or k+1==len(raw):emit('MCF_PROGRESS',dict(stage='iteration',iteration=it+1,record=k+1,total=len(raw)))
        u=np.array(uu); u,changed=repair(u,model,u-hc*dh-aps,P);u[:,reference]=0
        require(np.max(abs(wrap(u-raw)))<1e-6,'integer correction broke raw congruence')
        ts,mm,vel,rms=temporal(u,hc,dh,aps,D,pinv,x,wave)
        result=dict(unwrapped=u.copy(),height=dh.copy(),aps=aps.copy(),los=mm.copy(),velocity=vel.copy(),rms=rms.copy(),support=apsok&valid_h&hok,local_coherence=local_coherence(u,dh,aps))
        emit('S14_ITER',dict(iteration=it+1,stable=int(stable.sum()),height_supported=int((valid_h&hok).sum()),aps_supported=int(apsok.sum()),flow_edges=flows,integer_repair_points=changed,height_m=stats(dh),aps_rad=stats(aps),temporal_rms=stats(rms),closure_pass=int((rms<=.7).sum()),raw_congruence_max=float(np.max(abs(wrap(u-raw))))))
    return baseline,result

def local_linear(xy,y,mask,radius,min_count=4):
    # Same triangular weights and exclusion as S14B, but bounded query batches.
    sel=np.flatnonzero(mask & np.isfinite(y)); ids=np.arange(len(y))
    if not len(sel):return np.full(len(y),np.nan),np.zeros(len(y),int)
    z,c=spatial_average(xy[sel],y[None,sel],xy,radius,min_count,ids[sel],ids)
    return z[0],c

def predict_slope(xy,velocity,quality,reference,radii,wave):
    # Official part 14e uses local speed and two successive local anomaly screens.
    # Convert phase-rate thresholds to mm/year; adapt to cached sparse sample.
    unit=wave*1000/(4*np.pi)
    local,c=local_linear(xy,velocity,quality,radii[0]); stable=quality&np.isfinite(local)&(abs(local)<=10*unit)
    counts=[int(stable.sum())]
    for threshold in (5,2.5):
        local,c=local_linear(xy,velocity,stable,radii[1]);stable &= np.isfinite(local)&(abs(velocity-local)<=threshold*unit);counts.append(int(stable.sum()))
    field,c=local_linear(xy,velocity,stable,radii[2]);ok=np.isfinite(field)
    if not ok[reference]:return np.zeros(len(xy)),np.zeros(len(xy),bool),stable,counts,c,False
    # The field is a slope contribution to the LOS series, not an offset fit to GAMMA.
    corr=np.where(ok,field-field[reference],0.0);corr[reference]=0
    return corr,ok,stable,counts,c,True


def quality(o):return (o['rms']<=.7)&o['support']&(o['local_coherence']>=.7)
def ifg_mm(y,I,wave):return -wave*1000/(4*np.pi)*np.vstack((np.zeros(y.shape[1]),I@y))
