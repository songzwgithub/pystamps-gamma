"""R3 adapter and acceptance tests; actual native raster/orbit run is separate."""
import tempfile,csv
from pathlib import Path
import h5py
import numpy as np
from .native_project import assemble,windows,RadarDEM
from .model import Axis
from .store import put,emit
from .native_frontend import direct,split_support
from .solver import load_nodes
from .acceptance import audit,truth_pairs,external_correction


def selftest():
    rng=np.random.default_rng(20261218);T=30;dates=np.char.replace((np.datetime64('2019-01-01')+np.arange(T)*np.timedelta64(12,'D')).astype('U10'),'-','');p=np.array([(i,j) for i in range(T) for j in range(i+1,min(i+4,T))]);tr=np.diff(p,axis=1).ravel()!=2;ax=Axis(dates,p,tr,.055465759531382094);E=ax.E;t=np.arange(T)*12/365.2425;native=np.exp(-1j*np.array([0.,1.,2.])[:,None]*t);c=ax.edges_from_epoch(ax.from_native_epoch(native));h=ax.D@rng.uniform(-.05,.05,T);rad=np.array([[100,100],[101,100],[102,100]]);xy=rad.astype(float)*10
    data=dict(window=np.array([90,90,64,32]),dates=dates,pairs=p,train_mask=tr,wavelength_m=ax.wavelength_m,ps_radar_xy=rad[:2],ps_utm=xy[:2],ps_adi=np.full(2,.2),ps_initial_height=np.zeros(2),ps_phase=native[:2],ps_edge=c[:2],ps_height_coefficient=np.tile(h,(2,1)),ds_radar_xy=rad[2:],ds_utm=xy[2:],ds_look_indices=np.array([[0,1,2,3]]),ds_look_mask_a=np.array([[True,False,True,False]]),ds_look_mask_b=np.array([[False,True,False,True]]),ds_looks_a=np.array([2]),ds_looks_b=np.array([2]))
    for k in ('a','b'):data.update({f'ds_direct_{k}':.9*c[2:],f'ds_emi_phase_{k}':native[2:],f'ds_emi_valid_{k}':np.ones(1,bool),f'ds_emi_score_{k}':np.ones(1),f'ds_emi_gap_{k}':np.ones(1),f'ds_initial_height_{k}':np.zeros(1),f'ds_height_coefficient_{k}':h[None,:],f'ds_geometry_bound_{k}':np.zeros(1)})
    assert len(windows([0,0,810,300]))==9
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);np.arange(12,dtype='>f4').tofile(tmp/'dem');r=RadarDEM(tmp/'dem',(3,12),(1,3));np.testing.assert_allclose(r[0:2,2:7],np.arange(2,7)[None,:]/3-1/3+np.array([[0],[4]]));np.testing.assert_array_equal(r[0:2,1:11][:,::3],[[0,1,2,3],[4,5,6,7]])
        # Both dimensions: bilinear affine ramp, no edge extrapolation.
        np.arange(12,dtype='>f4').tofile(tmp/'dem2');r2=RadarDEM(tmp/'dem2',(6,12),(2,3));yy=(np.arange(1,5)-.5)/2;xx=(np.arange(2,10)-1)/3;np.testing.assert_allclose(r2[1:5,2:10],4*yy[:,None]+xx[None,:])
        try:r2[0:1,2:3]
        except ValueError:pass
        else:raise AssertionError('unsupported DEM margin extrapolated')
        r3=RadarDEM(tmp/'dem2',(3,4),(1,1));np.testing.assert_array_equal(r3[0:3,0:4],np.arange(12).reshape(3,4))
        path=tmp/'archive.h5';assemble(path,ax,iter([data,data]),'EPSG:32650',cell=1);_,q=load_nodes(path);assert len(q['rad'])==3 and len(q['e'])==3
        # Complete numerical observations are stored in canonical axes.
        for i,k in enumerate(q['rad']):
            j=np.flatnonzero(np.all(rad==k,axis=1))[0];np.testing.assert_allclose(q['c'][i,0]/abs(q['c'][i,0]),c[j],atol=2e-6)
        n=3;edges=q['e'];pot=np.zeros((n,2,tr.sum()),int);y=np.broadcast_to(np.array([0.,1.,2.])[:,None,None]*t,(n,2,T)).copy();ref=np.zeros(n,int);comp=np.zeros(n,int);valid=np.ones(n,bool);kind=np.zeros(n,int)
        sol=tmp/'solutions.h5'
        with h5py.File(sol,'x') as f:
            f.attrs.update(schema='pystamps.measurement.r2.v1',status='complete_candidate_adjustment');g=f.create_group('axis');put(g,'dates',dates);g=f.create_group('catalog');
            for k,v in dict(rad=rad,xy=xy,kind=kind,e=edges).items():put(g,k,v)
            g=f.create_group('linked');
            for k,v in dict(candidate=valid,component=comp,reference_index=ref,total_los_mm=y,conditional_height_corrected_los_mm=y,proxy_los_std_mm=np.ones_like(y),local_arc_index=np.arange(len(edges)),sync_keep=np.ones(len(edges),bool),local_integer_offsets=pot[edges[:,1]]-pot[edges[:,0]],node_integer_potential=pot,local_tested_hypotheses=np.ones((len(edges),2),int),local_objective_gap=np.full((len(edges),2),np.nan)).items():put(g,k,v)
        truth=tmp/'truth.csv'
        with truth.open('w') as f:
            w=csv.writer(f);w.writerow(['radar_x','radar_y','date','los_mm']);w.writerows([*rad[i],d,y[i,0,j]+5*i+2*j] for i in range(n) for j,d in enumerate(dates))
        a=truth_pairs(truth,dates,rad,kind,comp,valid,y[:,0]);assert a['pairs']==2 and a['los_mm']['rms']<1e-12
        np.savez(tmp/'error.npz',dates=dates,radar_xy=rad,kind=kind,los_error_mm=y[:,0]);np.testing.assert_allclose(external_correction(tmp/'error.npz',dates,rad,kind,comp,ref,valid,y),0,atol=1e-12)
        rep=audit(sol,tmp/'quality',truth=truth,correction=tmp/'error.npz');assert not rep['publication_allowed'] and rep['reports'][0]['candidate_points']==2
        # Forward kernel parity on known complex stack with disjoint supports.
        yy,xx=np.indices((8,12));idx=np.arange(96)[None,:];mask=np.ones_like(idx,bool);exc=np.zeros(96,bool);exc[0]=True;ma,mb=split_support(idx,mask,12,exc);assert not np.any(ma&mb) and not (ma|mb)[0,0];s=np.exp(1j*t[:,None,None])*rng.uniform(.5,2,(1,8,12));hh=np.tile(t[:,None],(1,96));cc,j,h0,spread=direct(s,idx,ma,p,hh,np.ones(96));np.testing.assert_allclose(cc[0],np.exp(1j*(t[p[:,0]]-t[p[:,1]])),atol=2e-6);np.testing.assert_allclose(spread,0,atol=1e-10)
    emit('R3_SELFTEST',passed=True,checks=['tile overlap, bilinear DEM pixel centers and unsupported-margin rejection','native archive assembly and exact dedup','R2 identity adapter','integer and component datum audit','truth relative gauge without fitted offset','external prior reference conversion','release gate refuses unvalidated candidates','disjoint support/direct covariance parity'])
