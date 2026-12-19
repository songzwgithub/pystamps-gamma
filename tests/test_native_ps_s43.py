import numpy as np
from pystamps.scatterers.native_ps import amplitude_dispersion,select_candidates,sample_radar_dem,network,observations


def test_adi_gain_and_invalid():
    rng=np.random.default_rng(43);z=np.exp(rng.normal(0,.15,(15,24,32))+1j*rng.uniform(-np.pi,np.pi,(15,24,32)));z[0,0,0]=0
    a,m,g,ok=amplitude_dispersion(z);b,_,_,ok2=amplitude_dispersion(z*np.linspace(.5,2,15)[:,None,None]);np.testing.assert_allclose(a,b,atol=1e-13,equal_nan=True);assert not ok[0,0] and np.array_equal(ok,ok2)
    p,n=select_candidates(a,m,cap=40,block=8,margin=2);assert n>40 and len(p)==40 and np.all(a[p[:,1],p[:,0]]<=.4);p2,_=select_candidates(a,m,cap=40,block=8,margin=2);np.testing.assert_array_equal(p,p2)


def test_dem_center():
    d=np.array([[100,190,280],[200,290,380.]])
    p=np.array([[4,0],[8,0],[13,1],[0,0],[26,1]])
    h,ok=sample_radar_dem(d,p,9);np.testing.assert_allclose(h,[100,140,290,np.nan,np.nan],equal_nan=True);assert ok.tolist()==[True,True,True,False,False]


def test_phase_and_height_sign():
    rng=np.random.default_rng(1);n=8;m=23;r=800000+rng.normal(0,100,(n,m));dr=rng.normal(0,.02,(n,m));dr[2]=0.;dh=rng.normal(0,2,m);wave=.055;K=4*np.pi/wave;phase=rng.normal(0,.4,(n,m));s=np.exp(1j*(phase-K*(r-r[2])-K*dr*dh));pairs=network(n,3);z,hc=observations(s,r,r+dr,r-dr,pairs,wave,2);i,j=pairs.T;np.testing.assert_allclose(hc,K*(dr[j]-dr[i]),atol=1e-7);np.testing.assert_allclose(z,np.exp(1j*(phase[i]-phase[j]+hc*dh)),atol=2e-6);assert len(pairs)==18
