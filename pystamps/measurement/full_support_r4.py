"""Full-support DS estimator; split supports only certify the integer branch.
Outputs total LOS (includes physical nuisance terms), never absolute deformation.
"""
import numpy as np


def relative_full(ep, phase_valid, split, candidate, ref, component, factor, dates):
    """Use a certified split branch to lift full-support relative phase.
    No cross-component transfers; no A/B statistical independence assumption.
    """
    ep=np.asarray(ep);pv=np.asarray(phase_valid,bool);Y=np.asarray(split,float);ok=np.asarray(candidate,bool);r=np.asarray(ref,int);c=np.asarray(component);n,T=ep.shape
    assert Y.shape==(n,2,T) and len(dates)==T and factor<0
    d=np.asarray(dates).astype('U8');dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in d]);t=(dt-dt[0]).astype(float)/365.2425;w=t-t.mean();w/=w@w
    out=np.full((n,T),np.nan);diag=np.full((n,3),np.nan);why=np.full(n,1,np.uint8)
    ids=np.flatnonzero(ok);assert np.all((r[ids]>=0)&(r[ids]<n)) and np.all(c[r[ids]]==c[ids]) and np.all(r[r[ids]]==r[ids]);assert np.isfinite(Y[ids]).all()
    ids=ids[pv[ids]&pv[r[ids]]];why[ids]=2
    if len(ids):
        a=Y[ids]/factor;target=a.mean(1);z=ep[ids]*ep[r[ids]].conj();z=z*z[:,:1].conj()
        full=target+np.angle(z*np.exp(-1j*target));delta=(full[:,None,:]-a)*factor
        rms=np.max(np.sqrt(np.mean(delta**2,axis=2)),axis=1);mx=np.max(abs(delta),axis=(1,2));rate=np.max(abs(delta@w),axis=1);diag[ids]=np.column_stack((rms,mx,rate));m=np.isfinite(full).all(1)&(rms<=3)&(mx<np.pi*abs(factor)-1e-5)&(rate<=2)
        j=ids[m];out[j]=factor*full[m];out[j]-=out[j,:1];why[j]=0
        assert np.max(abs(np.angle(np.exp(1j*out[j]/factor)*z[m].conj())),initial=0)<2e-5
    # A reference without another certified point is not a measurement.
    good=why==0;_,inv=np.unique(c,return_inverse=True);counts=np.bincount(inv[good],minlength=int(inv.max())+1);alone=good&(counts[inv]<2);why[alone]=3;out[alone]=np.nan
    return out,why,diag


def selftest():
    d=np.array(['20180101','20180201','20180301','20180401']);f=-4.4
    p=np.array([[0,0,0,0],[0,2,4,8],[0,-3,-5,-9],[0,0,0,0],[0,4,8,12.]])
    z=np.exp(1j*p/f);s=np.repeat(p[:,None],2,axis=1);r=np.array([0,0,0,3,3]);c=r.copy();ok=np.ones(5,bool)
    x,why,_=relative_full(z,ok,s,ok,r,c,f,d);np.testing.assert_allclose(x,p,atol=1e-12);assert (why==0).all()
    z[1,2]*=-1;x,why,_=relative_full(z,ok,s,ok,r,c,f,d);assert why[1]!=0 and np.isnan(x[1]).all()
    pv=ok.copy();pv[3]=False;x,why,_=relative_full(z,pv,s,ok,r,c,f,d);assert np.isnan(x[3:]).all()
    return ['reference gauge and exact full-support branch', 'half-cycle ambiguity veto', 'missing reference rejection']
