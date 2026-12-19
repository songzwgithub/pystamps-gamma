import numpy as np
import pytest
from pystamps.phase.native_mixed_arcs import edge_axis,fit_edges,densify_ds

def fixture():
    rng=np.random.default_rng(42);t=np.arange(25)*12/365.2425;f=-4.4;pairs=np.array([(i,j) for i in range(len(t)) for j in range(i+1,min(i+4,len(t)))],int);A=edge_axis(pairs,t)[0];B=12;h=rng.normal(0,.035,(B,len(t)));h-=h[:,:1];hc=h@A.T;rate=rng.uniform(-18,20,B);dh=rng.uniform(-10,10,B);los=t*rate[:,None];z=np.exp(1j*(hc*dh[:,None]+(los@A.T)/f));ac=rng.normal(0,.5,(B,3,len(t)))@A.T;az=np.exp(1j*ac);return t,f,pairs,hc,rate,dh,los,z,ac,az

def test_edge_fit():
    t,f,p,hc,rate,dh,los,z,ac,az=fixture();r=fit_edges(z,hc,az,ac,t,f,rate,p);assert r['ok'].all();np.testing.assert_allclose(r['los_mm'],los,atol=.4);np.testing.assert_allclose(r['height_correction_m'],dh,atol=.5);assert r['closure_rad'].max()<1e-10

def test_nonclosing_edge_and_holdout():
    t,f,p,hc,rate,dh,los,z,ac,az=fixture();ho=edge_axis(p,t)[4];z[:,ho]*=np.exp(2j);r=fit_edges(z,hc,az,ac,t,f,rate,p);assert not r['ok'].any();assert np.min(r['holdout_prediction_rad'])>1.8

def test_panels():
    rng=np.random.default_rng(2);t,f,p,*_=fixture();A=edge_axis(p,t)[0];xx,yy=np.meshgrid(np.arange(8)*50.+25,np.arange(8)*50.+25);ps=np.column_stack((xx.ravel(),yy.ravel()));xy=np.array([[180.,180.],[220.,220.],[170.,240.]]);N=len(ps);B=len(xy);psh=(rng.normal(0,.035,(N,len(t))))@A.T;hc=(rng.normal(0,.035,(B,len(t))))@A.T;pslos=np.broadcast_to(t*5,(N,len(t))).copy();dh=np.array([5.,-2.,4.]);rate=np.array([8.,-3.,6.]);truth=rate[:,None]*t;psdh=np.linspace(-5,5,N);aps=rng.normal(0,.07,len(t))@A.T;psz=np.exp(1j*(psh*psdh[:,None]+pslos@A.T/f+aps));z=np.exp(1j*(hc*dh[:,None]+truth@A.T/f+aps));r=densify_ds(xy,z,hc,np.zeros(B),ps,np.arange(N),np.full(N,.2),psz,psh,np.zeros(N),psdh,pslos,t,f,p);assert r['accepted'].all();np.testing.assert_allclose(r['los_mm'],truth,atol=.4);assert all(not np.intersect1d(a,b).size for a,b in zip(*r['anchor_ids']))

def test_same_points(tmp_path):
    import h5py
    from pystamps.workflows.native_mixed_pilot import compare_ps_triple
    dates=np.array([b'20240101',b'20240201',b'20240301']);pt=np.array([[10,10],[20,20],[30,30]]);y=np.array([[0,1,2],[0,2,4],[0,3,6]],float)
    for name,ix,off in [('local',[2,0],4),('reference',[0,1,2],8)]:
        with h5py.File(tmp_path/name,'w') as q:
            q['dates']=dates;q['radar_xy']=pt[ix];q['support_type']=np.zeros(len(ix),'u1');q['quality']=np.ones(len(ix),bool);q['los_mm']=(y[ix]+np.array([0,off,off])).T
    r=compare_ps_triple(tmp_path/'local',tmp_path/'reference',dates,pt,y,pt[1]);assert r['common']==2 and not r['same_as_internal_reference'];assert r['s43']['los_mm']['rmse']==0 and r['s45']['los_mm']['rmse']==0
