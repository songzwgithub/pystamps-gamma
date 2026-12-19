import numpy as np
import h5py
from pystamps.workflows.native_longwave_pilot import branches, project_field, propagate, write, compare_branches
from pystamps.phase import native_ps_network as n


def test_protected_rate_and_gauge():
    t=np.arange(12)*12/365.2425;w=t-t.mean();w/=w@w
    y=t[:,None]*np.array([2.,0.,4.,8.]);s=y+np.sin(t[:,None]*9)*np.array([.5,0,1.5,2.]);s-=t[:,None]*(w@(s-y));field=t[:,None]*np.array([1.,0.,3.,5.])+np.sin(t[:,None]*9)*np.array([.5,0,1.5,2.]);ok=np.array([True,True,True,False]);field[:,~ok]=np.nan
    out=branches(y,s,t,w,np.array([1.,0,3.,0.]),ok,field,ok,1)
    np.testing.assert_allclose(w@out['ps_field_protected'],w@y,atol=1e-10)
    np.testing.assert_allclose(w@out['slope'],[1,0,1,8],atol=1e-10)
    np.testing.assert_allclose(w@out['ps_field_full'][:,ok],(w@(s-field)) [ok],atol=1e-10)
    np.testing.assert_allclose(out['ps_field_full'][:,~ok],y[:,~ok]);assert all(np.allclose(a[:,1],0) for a in out.values())


def test_no_field_fallback():
    t=np.arange(8,dtype=float);w=t-t.mean();w/=w@w;y=t[:,None]*np.array([0.,2.]);fo=np.zeros(2,bool)
    a=branches(y,y,t,w,np.zeros(2),fo,np.full_like(y,np.nan),fo,0)
    for z in a.values():np.testing.assert_array_equal(z,y)


def test_propagation_and_strict_intersection(tmp_path):
    rng=np.random.default_rng(42);t=np.arange(25)*12/365.2425;w=t-t.mean();w/=w@w;f=-4.4;dt=np.datetime64('2019-01-01')+np.arange(25)*np.timedelta64(12,'D');dates=np.array([s.replace('-','') for s in dt.astype('U10')],dtype='S8')
    pairs=np.array([(i,j) for i in range(len(t)) for j in range(i+1,min(i+4,len(t)))],int);A=np.eye(len(t))[pairs[:,1]]-np.eye(len(t))[pairs[:,0]]
    xy=np.stack(np.meshgrid(np.arange(18)*25.,np.arange(18)*25.),-1).reshape(-1,2);N=len(xy);ids=np.arange(N)+100;h=rng.uniform(-.12,.12,(N,25));h[:,0]=0;dh=rng.uniform(-7,7,N);vel=xy[:,0]/100-xy[:,1]/200;adi=rng.uniform(.18,.31,N);los=t[None,:]*vel[:,None];ep=np.exp(1j*(h*dh[:,None]+los/f));z=(ep[:,pairs[:,1]]*ep[:,pairs[:,0]].conj()).T;hc=(h@A.T).T
    seed,ref,held,score=n.seed_selection(xy,ids,adi,z,pairs);rr=seed[ref];los-=los[rr].copy();ep=np.exp(1j*(h*dh[:,None]+los/f));z=(ep[:,pairs[:,1]]*ep[:,pairs[:,0]].conj()).T
    data=dict(point_id=ids,radar_xy=(xy/25).astype('i8'),xy=xy,amplitude_dispersion=adi,raw_complex=z,hc=hc,initial_height_m=np.full(N,100.));dxy=np.array([[180.,180.],[220.,220.],[170.,240.]]);dhe=rng.normal(0,.035,(3,25));dhe-=dhe[:,:1];dhc=(dhe@A.T).T;dl=t[None,:]*(dxy[:,0]/100-dxy[:,1]/200-vel[rr])[:,None];ddh=np.array([5.,-2.,4.]);dz=np.exp(1j*(dhc.T*ddh[:,None]+dl@A.T/f));ds=dict(point_id=np.arange(3)+10000,radar_xy=np.array([[7,7],[8,8],[6,9]]),xy=dxy,raw_complex=dz.T,hc=dhc,initial_height_m=np.full(3,100.))
    q=np.ones(len(seed),bool);a,b=propagate(data,ds,seed,q,dh[seed],los[seed].T,ep,h,t,f,pairs);assert a['accepted'].sum()>30 and b['accepted'].all();p=tmp_path/'a.h5';p2=tmp_path/'b.h5';write(p,data,ds,seed,q,dh[seed],los[seed].T,a,b,dates,w,ref,'a');write(p2,data,ds,seed,q,dh[seed],los[seed].T,a,b,dates,w,ref,'b')
    # Use the known synthetic product as comparison with every tier marked available.
    old=tmp_path/'ref.h5'
    with h5py.File(p,'r') as src,h5py.File(old,'w') as dst:
        for k in ('dates','radar_xy','support_type','los_mm'):dst[k]=src[k][:]
        dst['quality']=np.ones(len(src['point_id']),bool)
    with h5py.File(p2,'r+') as out:
        tier=out['quality_tier'][:];target=np.flatnonzero(tier==2)[0];out['quality_tier'][target]=0;out['quality_candidate'][target]=False
    r=compare_branches(dict(a=p,b=p2),old,dates,w,data['radar_xy'][rr]);assert r['ps_primary']['common']==len(seed);assert r['ps_candidate']['common']==a['accepted'].sum()-1;assert r['ds_candidate']['common']==3
    for group in r.values():
        for m in group['methods'].values():assert m['los_mm']['rmse']<1e-12
