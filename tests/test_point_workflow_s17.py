import numpy as np
import h5py
from pystamps.prep.spectral_points import score,mean_amplitude
from pystamps.phase.point_inversion import design,fit_height_velocity,PointMCF
from pystamps.workflows.point_workflow import export,compare,keys
from pystamps.phase.point_datum import axis

def test_spectral():
    z=np.zeros((128,128),'c8');z[44,38]=1+1j
    a,_=score(z);assert a[1][44,38]>.99
    m,c=mean_amplitude([z,z]);np.testing.assert_allclose(m,a[1],equal_nan=True);assert c[44,38]==2

def test_kernel():
    rng=np.random.default_rng(42);d=np.arange(6).astype('timedelta64[D]')+np.datetime64('2019-01-01');p=np.array([(i,j) for i in range(6) for j in range(i+1,6) if j-i<=3]);A,D,I,P,t,x,v=design(p,d);h=A@rng.normal(0,.1,(6,40));dh=rng.normal(0,5,40);s=rng.normal(0,20,40);m=h*dh+v[:,None]*s;hh,ss=fit_height_velocity(m,h,v,np.zeros_like(m));np.testing.assert_allclose(hh,dh,atol=1e-8);np.testing.assert_allclose(ss,s,atol=1e-8)
    xy=rng.uniform(0,100,(40,2));phi=xy[:,0]/100+xy[:,1]/100;u,_=PointMCF(xy).unwrap(phi,0);np.testing.assert_allclose(u,phi-phi[0],atol=1e-10)

def test_export(tmp_path):
    dates=np.array(['20190101','20190201','20190301'],dtype='S8');w=axis(dates);xy=np.array([[i*1000+j*2,0] for i in range(8) for j in range(4)],float);n=len(xy);pt=xy.astype('i4');s=[]
    base=np.array([0,1,2.])[:,None]*np.linspace(0,1,n);off=np.array([0,.5,1.])[:,None]
    for typ,y in enumerate([base,base-off]):
        y=y-y[:,typ,None];s.append(dict(dates=dates,point_id=np.arange(n)+typ*n,radar_xy=pt,xy_initial_m=xy,height_m=np.ones(n),quality=np.ones(n,bool),reference_id=typ*n+typ,slope_support=np.ones(n,bool),shared_support=np.ones(n,bool),B_los_mm=y,C_los_mm=y,B_velocity_mm_yr=w@y,C_velocity_mm_yr=w@y))
    cfg=dict(method='colocated_block_median',block_m=500,min_per_block=3,min_blocks=8,max_loo_mm=2,max_loo_rate=2)
    a=export(s,tmp_path,'replay',cfg,{})
    with h5py.File(a,'r') as f:np.testing.assert_allclose(f['B/los_mm'][:,:n],f['B/los_mm'][:,n:],atol=1e-10)
    compare(a,a)

def test_full_solve(tmp_path):
    from pystamps.workflows.point_workflow import solve
    rng=np.random.default_rng(42);n=40;dates=np.array(['20190101','20190113','20190125','20190206','20190218','20190302'],dtype='S8');dd=np.array(['2019-01-01','2019-01-13','2019-01-25','2019-02-06','2019-02-18','2019-03-02'],dtype='datetime64[D]');pairs=np.array([(i,j) for i in range(6) for j in range(i+1,6) if j-i<=3]);A,D,I,P,t,x,v=design(pairs,dd)
    xy0=rng.uniform(0,40,(n,2));xy=np.vstack([xy0,xy0]);pt=np.vstack([np.column_stack((np.arange(n),np.zeros(n,int)))]*2);ids=np.arange(2*n);types=np.repeat([0,1],n);hc=np.tile(A@rng.normal(0,.1,(6,1)),(1,2*n));wave=.055;vel=np.tile((xy0[:,0]-xy0[0,0])*.02,2);z=np.exp(-1j*4*np.pi/(wave*1000)*v[:,None]*vel)
    obs=tmp_path/'obs.h5';geo=tmp_path/'geo.npz';out=tmp_path/'solve';out.mkdir()
    with h5py.File(obs,'w') as f:
        f.attrs.update(schema='pystamps.point_observations.v1',phase_orientation='master*conj(slave)');f['point_id']=ids;f['radar_xy']=pt;f['support_type']=types;f['initial_height_m']=500+xy[:,0];f['dates']=dates;f['ifg_pairs']=pairs;f['raw_complex']=z
    np.savez(geo,point_id=ids,xy_m=xy,valid=np.ones(2*n,bool),height_coefficient_rad_per_m=hc,wavelength_m=wave)
    cfg=dict(reference_ids=[0,n],pixel_m=7.,iterations=2,aps_policy='protect_linear');s=solve(cfg,out,obs,geo)
    for r in s:
        assert r['quality'].all();np.testing.assert_allclose(r['B_velocity_mm_yr'],vel[:n],atol=1e-8);np.testing.assert_array_equal(r['B_los_mm'],r['C_los_mm'])
    s2=solve(cfg,out,obs,geo);np.testing.assert_array_equal(s2[0]['B_los_mm'],s[0]['B_los_mm'])
