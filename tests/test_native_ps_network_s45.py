import numpy as np
from pystamps.phase import native_ps_network as n

def fixture():
    rng=np.random.default_rng(42);xy=np.stack(np.meshgrid(np.arange(18)*25.,np.arange(18)*25.),-1).reshape(-1,2);N=len(xy);ids=np.arange(N)+100;t=np.arange(25)*12/365.2425;f=-4.4;h=rng.uniform(-.12,.12,(N,25));h[:,0]=0;dh=rng.uniform(-7,7,N);vel=xy[:,0]/100-xy[:,1]/200;los=t[None,:]*vel[:,None];ep=np.exp(1j*(h*dh[:,None]+los/f));pairs=np.array([(i,j) for i in range(25) for j in range(i+1,min(i+4,25))]);u,v=pairs.T;z=(ep[:,v]*ep[:,u].conj()).T;hc=(h[:,v]-h[:,u]).T;adi=rng.uniform(.18,.31,N);return xy,ids,t,f,h,dh,vel,los,ep,pairs,z,hc,adi

def test_seed_no_holdout_leak():
    xy,ids,t,f,h,dh,vel,los,ep,pairs,z,hc,adi=fixture();s,r,hold,score=n.seed_selection(xy,ids,adi,z,pairs);assert len(s)>=20 and not hold[s].any();z[:,hold]*=np.exp(1.7j);s2,r2,_,_=n.seed_selection(xy,ids,adi,z,pairs);np.testing.assert_array_equal(s,s2);assert r==r2

def test_epoch_and_two_panel_densification():
    xy,ids,t,f,h,dh,vel,los,ep,pairs,z,hc,adi=fixture();e,hh,_=n.epoch(z,hc,pairs,len(t));np.testing.assert_allclose(e,ep,atol=1e-12);np.testing.assert_allclose(hh,h,atol=1e-12);seed,ref,hold,_=n.seed_selection(xy,ids,adi,z,pairs);q=np.ones(len(seed),bool);d=n.densify(xy,ids,adi,e,hh,t,f,np.full(len(xy),100.),seed,los[seed].T,dh[seed],q);ok=d['accepted'];assert ok.sum()>=30;assert not np.isin(d['target'][ok],seed).any();i=d['target'][ok];err=d['los_mm'][ok]-los[i];de=d['height_m'][ok]-100-dh[i];assert np.sqrt(np.mean(err**2))<.1 and np.sqrt(np.mean(de**2))<.3 and np.max(abs(de))<1.;np.testing.assert_allclose(err,-f*h[i]*de[:,None],atol=1e-10);a=d['anchor_ids'][:,ok];assert not np.any(a[0,:,:,None]==a[1,:,None,:]);assert np.count_nonzero(hold[d['target'][ok]])>0

def test_holdout_corruption_rejected():
    xy,ids,t,f,h,dh,vel,los,ep,pairs,z,hc,adi=fixture();seed,ref,hold,_=n.seed_selection(xy,ids,adi,z,pairs);q=np.ones(len(seed),bool);bad=ep.copy();bad[np.ix_(hold,np.arange(3,25,3))]*=np.exp(2.4j);d=n.densify(xy,ids,adi,bad,h,t,f,np.full(len(xy),100.),seed,los[seed].T,dh[seed],q);assert not np.any(d['accepted']&hold[d['target']])

def test_explicit_input_and_same_point_comparison(tmp_path):
    import h5py
    from pystamps.workflows import native_ps_network as w
    xy,ids,t,f,h,dh,vel,los,ep,pairs,z,hc,adi=fixture();pt=(xy/25).astype('i8');dates=np.array([v.replace('-','') for v in (np.datetime64('2019-01-01')+np.arange(25)*np.timedelta64(12,'D')).astype('U10')],dtype='S8');obs=tmp_path/'obs.h5';geo=tmp_path/'geometry.npz';old=tmp_path/'old.h5'
    with h5py.File(obs,'w') as q:
        q.attrs.update(schema='pystamps.point_observations.v1',phase_orientation='master*conj(slave)')
        for k,v in dict(point_id=ids,radar_xy=pt,dates=dates,ifg_pairs=pairs,raw_complex=z,initial_height_m=np.ones(len(ids))*100,amplitude_dispersion=adi,support_type=np.zeros(len(ids),'u1')).items():q[k]=v
    np.savez(geo,point_id=ids,xy_m=xy,valid=np.ones(len(ids),bool),height_coefficient_rad_per_m=hc,wavelength_m=-f*4*np.pi/1000);d=w.load(obs,geo);np.testing.assert_array_equal(d['point_id'],ids)
    with h5py.File(old,'w') as q:
        for k,v in dict(radar_xy=pt[1:],dates=dates,support_type=np.zeros(len(ids)-1,'u1'),quality=np.ones(len(ids)-1,bool),los_mm=los[1:].T+7*t[:,None]).items():q[k]=v
    tier=np.ones(len(ids),'u1');tier[-10:]=2;r=w.compare(old,dates,pt,ids,adi,los,tier,0);assert not r['same_as_internal_reference'];assert r['primary']['los_mm']['rmse']<1e-12 and r['candidate']['rate_mm_yr']['rmse']<1e-12
