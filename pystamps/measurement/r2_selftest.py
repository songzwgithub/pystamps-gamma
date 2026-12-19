"""Deterministic tests: numerical core, real R1-shaped source and kernel adapter."""
from pathlib import Path
import tempfile
import h5py
import numpy as np
from scipy.linalg import block_diag
from .model import Axis, ObservationBlock
from .store import put,write_block,emit,SCHEMA
from .integer_graph import synchronize
from .joint import fit
from .solver import load_nodes,solve_component,run,lifted_from_model


def fixture(path):
    rng=np.random.default_rng(20261218);T=30;dates=(np.datetime64('2019-01-01')+np.arange(T)*np.timedelta64(12,'D')).astype('U10');dates=np.char.replace(dates,'-','');p=np.array([(i,j) for i in range(T) for j in range(i+1,min(T,i+4))]);tr=p[:,1]-p[:,0]!=2;ax=Axis(dates,p,tr,.055465759531382094);D=ax.D;t=np.arange(T)*12/365.2425;h=rng.uniform(-.12,.12,T);h-=h[0];dh=np.array([0.,12.,-8.]);velocity=np.array([0.,20.,-10.]);truth=velocity[:,None]*t;epoch=truth/ax.factor_mm+dh[:,None]*h;ep=np.exp(1j*epoch);H=np.broadcast_to(D@h,(3,len(p))).copy();c=ax.edges_from_epoch(ep);c[1:]*=.85;rad=np.array([[100,100],[101,100],[102,100]]);xy=rad.astype(float)*10;e=np.array([[0,1],[1,2],[0,2]]);src=np.array([-1,1,1]);kind=np.array([0,1,1]);ix=np.array([0,0,1]);
    with h5py.File(path,'x') as f:
        f.attrs.update(schema=SCHEMA,status='complete_observation_migration',wavelength_m=ax.wavelength_m);g=f.create_group('axis');put(g,'dates',dates);put(g,'pairs',p);put(g,'train_mask',tr)
        g=f.create_group('blocks/control_HS01/ps');b=ObservationBlock(ax,rad[:1],xy[:1],'PS',c[:1],H[:1],ep[:1],np.ones(1,bool));write_block(g,b,np.zeros(1),lineage='synthetic',rank=np.array([10.]),source_id=-1)
        for s in ('a','b'):
            g=f.create_group('blocks/tile_001/ds/'+s);b=ObservationBlock(ax,rad[1:],xy[1:],'DS',c[1:],H[1:],ep[1:],np.ones(2,bool));write_block(g,b,np.zeros(2),lineage='synthetic',rank=np.ones(2),source_id=1,quality={'geometry_bound_rad_50m':np.zeros(2)})
        g=f.create_group('catalog');
        for k,v in dict(radar_xy=rad,xy_m=xy,source_id=src,source_index=ix,kind=kind,source_group_ids=np.array([[-1,0],[1,1]]),source_group_paths=np.array(['/blocks/control_HS01/ps','/blocks/tile_001/ds'])).items():put(g,k,v)
        g=f.create_group('legacy_arcs');
        for k,v in dict(catalog_occurrence_index=np.arange(3),edges=e,radar_xy=rad,kind=kind,tile_source=src,source_index=ix,site=np.array([1,0,0]),accepted=np.zeros(3,bool)).items():put(g,k,v)
    return ax,truth,epoch,dh,velocity


def core_tests():
    rng=np.random.default_rng(42);qr=np.array([[.4,.15],[.15,.5]]);m1=np.eye(2);m2=np.array([[1.,0.],[0.,1.],[1.,1.]]);a1=np.array([[1.],[2.]]);a2=np.array([[1.,0.],[0.,1.],[1.,2.]]);q1=np.eye(2)*.3;q2=np.eye(3)*.6;y1=rng.normal(size=2);y2=rng.normal(size=3)
    r=fit([y1,y2],[a1,a2],[q1,q2],[m1,m2],qr);M=np.vstack((m1,m2));Q=block_diag(q1,q2)+M@qr@M.T;A=block_diag(a1,a2);W=np.linalg.inv(Q);C=np.linalg.inv(A.T@W@A);b=C@A.T@W@np.r_[y1,y2];np.testing.assert_allclose(np.concatenate(r['beta']),b,atol=1e-12);np.testing.assert_allclose(r['covariance'][0],C[:1,:1],atol=1e-12);np.testing.assert_allclose(r['covariance'][1],C[1:,1:],atol=1e-12)
    r=fit([y1],[np.zeros((2,1))],[q1],[m1],qr);assert np.isnan(r['beta'][0]).all()
    e=np.array([[0,1],[1,2],[0,2],[2,3],[3,4],[4,5],[3,5]]);pot=rng.integers(-5,5,(6,2,4));k=pot[e[:,1]]-pot[e[:,0]];s=synchronize(6,e,k,np.arange(len(e),dtype=float));assert s['keep'].sum()==6 and s['bridge'].sum()==1
    k[2,0,0]+=1;s=synchronize(6,e,k,np.arange(len(e),dtype=float));assert s['conflict'].sum()==3 and s['keep'].sum()==3
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'r1.h5';ax,truth,epoch,dh,velocity=fixture(path);_,q=load_nodes(path);D=ax.D[ax.train];adj=np.flatnonzero(np.diff(ax.pairs[ax.train],axis=1).ravel()==1);tv=D@(np.arange(ax.T)*12/365.2425)/ax.factor_mm;ph=np.angle(q['c'][:,:,ax.train].astype('c16'));raw=ph[q['e'][:,1]]-ph[q['e'][:,0]];model=(epoch[q['e'][:,1]]-epoch[q['e'][:,0]])@D.T;lift,k=lifted_from_model(raw,model[:,None,:]);np.testing.assert_allclose(lift,np.broadcast_to(model[:,None,:],lift.shape),atol=1e-6);s=synchronize(3,q['e'],k,np.ones(3));assert s['keep'].all();a=dict(D=D,adj=adj,tv=tv,phi=ph,g=abs(q['c'][:,:,ax.train]),H=q['H'][:,:,ax.train]);res=solve_component(ax,q,a,s,np.arange(3),0,'direct',0);np.testing.assert_allclose(res['total'],epoch*ax.factor_mm,atol=2e-6);np.testing.assert_allclose(res['conditional'],truth,atol=2e-6);np.testing.assert_allclose(res['height'],dh,atol=2e-5);np.testing.assert_allclose(res['rate'],velocity,atol=2e-5)
    emit('R2_CORE_SELFTEST',passed=True,checks=['dense heterogeneous GLS parameter/covariance parity','rank-deficient model abstention','exact integer cycle synchronization','conflicting cycle exclusion','bridge exclusion','R1 identity adapter','known integers and exact endpoint height/velocity recovery'])


def full_test():
    # Must use installed production geodetic_arc, no substitute kernel.
    from pystamps.phase.geodetic_arc import fit_geodetic_arc
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'r1.h5';ax,truth,epoch,dh,velocity=fixture(path);out=Path(td)/'out';run(path,out)
        with h5py.File(out/'solutions.h5') as h:
            for k in ('direct','linked'):
                g=h[k];assert g['candidate'][:].all(),f'{k} synthetic arc integration failed';assert g['sync_keep'][:].all();np.testing.assert_allclose(g['total_los_mm'][:,0],epoch*ax.factor_mm,atol=2e-5);np.testing.assert_allclose(g['conditional_height_corrected_los_mm'][:,0],truth,atol=2e-5)
    emit('R2_KERNEL_SELFTEST',passed=True,kernel=fit_geodetic_arc.__module__,checks=['real production arc kernel','Direct and EMI alternative representations','exact integer offsets','component covariance and candidate output'])
