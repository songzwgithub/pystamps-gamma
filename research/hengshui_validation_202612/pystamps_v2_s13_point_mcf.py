#!/usr/bin/env python3
"""S13 additive point observations and irregular-point MCF pilot.
No production defaults changed. Installs only new files after synthetic tests.
Official archived map coordinates and APS/height are controlled diagnostics.
"""
from pathlib import Path
import argparse, subprocess, sys, tempfile, os, textwrap

POINTS = r'''"""Point observations: record identity is independent of radar coordinates."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PointObservations:
    point_id: np.ndarray
    radar_xy: np.ndarray
    support_type: np.ndarray   # 0 single look, 1 multilook
    complex_ifg: np.ndarray    # (interferogram, observation)
    pairs: np.ndarray          # directed, zero-based
    dates: np.ndarray
    height_m: np.ndarray

    def __post_init__(self):
        n=len(self.point_id); t=len(self.dates); e=len(self.pairs)
        if (n==0 or self.point_id.shape!=(n,) or len(np.unique(self.point_id))!=n
            or self.radar_xy.shape!=(n,2) or self.support_type.shape!=(n,)
            or self.height_m.shape!=(n,) or self.complex_ifg.shape!=(e,n)
            or self.pairs.shape!=(e,2) or self.dates.shape!=(t,)):
            raise ValueError('invalid point observation dimensions or IDs')
        if (not np.issubdtype(self.point_id.dtype,np.integer) or not np.issubdtype(self.radar_xy.dtype,np.integer)
            or not np.issubdtype(self.pairs.dtype,np.integer) or not np.iscomplexobj(self.complex_ifg)
            or np.any(self.radar_xy<0) or not np.all(np.isin(self.support_type,[0,1]))
            or not np.all(np.isfinite(self.height_m)) or np.any(self.pairs<0)
            or np.any(self.pairs>=t) or np.any(self.pairs[:,0]>=self.pairs[:,1])
            or len(np.unique(self.pairs,axis=0))!=e or np.any(self.dates[1:]<=self.dates[:-1])):
            raise ValueError('invalid observation types, coordinates, heights or directed dates')

    def select(self, indices):
        i=np.asarray(indices,dtype=np.int64)
        if i.ndim!=1 or np.any(i<0) or np.any(i>=len(self.point_id)) or len(np.unique(i))!=len(i):
            raise ValueError('invalid observation selection')
        return PointObservations(self.point_id[i],self.radar_xy[i],self.support_type[i],self.complex_ifg[:,i],self.pairs,self.dates,self.height_m[i])

    def valid(self):
        return np.isfinite(self.complex_ifg)&(np.abs(self.complex_ifg)>0)

    def type_reference_phase(self, reference_index):
        i=int(reference_index)
        if not 0<=i<len(self.point_id) or not np.all(self.valid()[:,i]):
            raise ValueError('invalid reference')
        if np.any(self.support_type!=self.support_type[i]):
            raise ValueError('mixed phase datum: calibrate cross-support offset before referencing')
        z=self.complex_ifg.astype(np.complex128)
        return np.where(self.valid(),np.angle(z*np.conj(z[:,i,None])),np.nan)
'''
MCF = r'''"""Irregular point minimum-cost-flow residual unwrap, independent implementation.
Uniform edge costs by default. Dual transshipment solved by sparse HiGHS LP;
integer feasibility is verified after rounding. Not a replica of GAMMA weights.
"""
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix, hstack
from scipy.optimize import linprog
from scipy.sparse.csgraph import breadth_first_order

TAU=2*np.pi

def wrap(x): return (x+np.pi)%TAU-np.pi

class PointMCF:
    def __init__(self, xy):
        xy=np.asarray(xy,dtype=float)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=len(xy):
            raise ValueError('need at least three finite unique noncollinear coordinates')
        self.n=len(xy); self.xy=xy
        tri=Delaunay(xy).simplices.copy(); p=xy[tri]
        cross=(p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])-(p[:,1,1]-p[:,0,1])*(p[:,2,0]-p[:,0,0]); bad=cross<0
        tri[bad]=tri[bad][:,[0,2,1]]
        if np.any(cross==0): raise ValueError('degenerate triangles')
        a=tri.ravel();b=np.roll(tri,-1,axis=1).ravel(); ee,inv=np.unique(np.sort(np.column_stack((a,b)),axis=1),axis=0,return_inverse=True)
        sign=np.where(a<b,1,-1); m=len(tri); ne=len(ee)
        rows=np.repeat(np.arange(m),3); self.B=coo_matrix((sign,(rows,inv)),shape=(m,ne)).tocsr()
        count=np.bincount(inv,minlength=ne); sums=np.asarray(self.B.sum(axis=0)).ravel()
        if np.any((count<1)|(count>2)) or np.any(sums[count==2]!=0): raise ValueError('invalid triangular mesh')
        # Dropping outside row is equivalent to including the exterior face as balance reservoir.
        self.dual=hstack((self.B,-self.B),format='csr'); self.edges=ee
        u,v=ee.T; self.length=np.linalg.norm(xy[v]-xy[u],axis=1)
        self.graph=coo_matrix((np.ones(2*ne),(np.r_[u,v],np.r_[v,u])),shape=(self.n,self.n)).tocsr()

    def unwrap(self, phase, reference=0, model=None, costs=None):
        phase=np.asarray(phase,dtype=float); reference=int(reference)
        if phase.shape!=(self.n,) or not np.isfinite(phase).all() or not 0<=reference<self.n: raise ValueError('invalid phase/reference')
        model=np.zeros(self.n) if model is None else np.asarray(model,dtype=float)
        if model.shape!=(self.n,) or not np.isfinite(model).all(): raise ValueError('invalid model')
        z=wrap(phase-model); u,v=self.edges.T; d=wrap(z[v]-z[u]); circ=self.B@d; res=np.rint(circ/TAU).astype(np.int64)
        if np.max(np.abs(circ-TAU*res),initial=0)>1e-7: raise RuntimeError('invalid triangle residue')
        ne=len(u); c=np.ones(ne) if costs is None else np.asarray(costs,dtype=float)
        if c.shape!=(ne,) or not np.isfinite(c).all() or np.any(c<=0): raise ValueError('invalid edge costs')
        k=np.zeros(ne,dtype=np.int64)
        if np.any(res):
            lp=linprog(np.r_[c,c],A_eq=self.dual,b_eq=-res,bounds=(0,None),method='highs')
            if not lp.success: raise RuntimeError('dual flow failed: '+lp.message)
            kr=lp.x[:ne]-lp.x[ne:]; k=np.rint(kr).astype(np.int64)
            if np.max(abs(kr-k),initial=0)>1e-5 or np.any(self.B@k!=-res): raise RuntimeError('dual flow not integral/feasible')
        grad=d+TAU*k
        graph=coo_matrix((np.r_[grad,-grad],(np.r_[u,v],np.r_[v,u])),shape=(self.n,self.n)).tocsr()
        order,pred=breadth_first_order(self.graph,reference,directed=False,return_predecessors=True)
        if len(order)!=self.n: raise RuntimeError('disconnected mesh')
        out=np.zeros(self.n); out[reference]=z[reference]
        for b in order[1:]: out[b]=out[pred[b]]+graph[pred[b],b]
        err=float(np.max(abs(out[v]-out[u]-grad),initial=0))
        out+=model
        # Return phase relative to reference; check modulo congruence and every mesh edge.
        out-=out[reference]
        congr=float(np.max(abs(wrap(out-(phase-phase[reference]))),initial=0))
        if err>1e-6 or congr>1e-6: raise RuntimeError(f'integration inconsistency {err} {congr}')
        return out,dict(residue_triangles=int(np.count_nonzero(res)),flow_edges=int(np.count_nonzero(k)),flow_cost=float(c@abs(k)),edge_closure_max_rad=err,congruence_max_rad=congr)
'''
PILOT = r'''#!/usr/bin/env python3
"""Controlled official Aletsch S13 pilot, not an independent full IPTA solution.
Archive final map coordinates and final-valid subset are used for a controlled
module test. Two support types solved separately; reference changes explicitly
applied in comparisons.
Archive APS/height are used only in the labelled oracle experiment/evaluation.
"""
import argparse, datetime as dt, json, time
from pathlib import Path
import numpy as np
from pystamps.io.gamma.point_observations import PointObservations
from pystamps.phase.point_mcf import PointMCF,wrap

ROOT=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc')
BASE=Path.home()/'software/pystamps-v2-validation/aletsch_fast_audit_20261216-101713-518631'
N=183308

def read(p,dt,shape):
    if p.stat().st_size!=int(np.prod(shape))*np.dtype(dt).itemsize: raise ValueError(f'wrong size {p}')
    return np.memmap(p,mode='r',dtype=dt,shape=shape)
def stat(a):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]
    return dict(n=len(a),median=float(np.median(a)),rmse=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.quantile(abs(a),.95))) if len(a) else dict(n=0)
def emit(k,v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--audit',type=Path,default=BASE);ap.add_argument('--points-per-type',type=int,default=1500);ap.add_argument('--records',type=int,nargs='+',default=list(range(1,67)));a=ap.parse_args()
    import h5py
    from pystamps.prep.gamma_geometry import build_radar_geometry,calculate_candidate_geometry,read_baseline_model,calculate_bperp_column
    from pystamps.io.gamma.geodetic_geometry import height_phase_coefficient
    if a.points_per_type<100:raise ValueError('points-per-type must be >=100')
    rr=a.root/'results';ff=rr/'Aletsch_final_result';rs=a.root/'input_files_rslc/rslc'
    with h5py.File(a.audit/'official_reference.h5','r') as h:
        if h.attrs['schema']!='aletsch.official_reference.v1':raise ValueError('unexpected reference schema')
        ids=h['point_id'][:];pt=h['radar_xy'][:];typ=h['support_type'][:];pairs=h['ifg_pairs'][:];dates=h['dates'][:].astype('U8');h0=h['initial_height_m'][:]
    if not np.array_equal(ids,np.arange(N)) or not np.array_equal(pt,read(rr/'pt','>i4',(N,2))) or not np.array_equal(pt,read(ff/'pt','>i4',(N,2))) or tuple(pt[40920])!=(3127,761):raise ValueError('point identity differs')
    if not np.array_equal(typ,read(rr/'pmask_multilook','u1',(N,))) or not np.array_equal(1-typ,read(rr/'pmask_single','u1',(N,))):raise ValueError('type identity differs')
    z=read(rr/'pdiff','>c8',(66,N)); final=read(ff/'pmask_070A','u1',(N,))==1; dh=read(rr/'pdh4.total','>f4',(N,)); disp=read(ff/'pdisp_ts2','>f4',(25,N)); aps=read(ff/'patm','>f4',(66,N)); am=read(ff/'patm_mod','>f4',(66,N))
    ll=np.array(read(ff/'plat_lon','>f8',(N,2)),dtype=float); # documented EQA lat,lon; verify ordering
    if not np.allclose(ll[40920],[46.3916920,8.0666666],atol=.02):
        if np.allclose(ll[40920],[8.0666666,46.3916920],atol=.02): ll=ll[:,::-1]
        else: raise ValueError(f'unexpected coordinate convention at reference {ll[40920]}')
    good=np.isfinite(ll).all(axis=1)&(ll[:,0]>45)&(ll[:,0]<48)&(ll[:,1]>6)&(ll[:,1]<10)
    lat0,lon0=ll[40920]; xy=(ll[:,::-1]-[lon0,lat0])*[111320*np.cos(np.deg2rad(lat0)),111132]
    refpar=rs/'20190809.rslc.par';rad=build_radar_geometry(refpar,multilook_width=8100,multilook_length=1500,range_looks=1,azimuth_looks=1);wave=float(rad.wavelength)
    A=np.zeros((66,25));A[np.arange(66),pairs[:,0]]=-1;A[np.arange(66),pairs[:,1]]=1
    rec=np.asarray(a.records,dtype=int)-1
    if len(np.unique(rec))!=len(rec) or np.any(rec<0) or np.any(rec>=66):raise ValueError('invalid records')
    out=a.audit.parent/('aletsch_s13_mcf_'+dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'));out.mkdir(exist_ok=False)
    emit('S13_INPUT',dict(total=N,unique_radar=int(len(np.unique(pt,axis=0))),records=(rec+1).tolist(),archive_map_geometry=True,archive_final_subset=True,production=False))
    summary={}
    for support in (0,1):
        # Controlled comparison: same final-valid subset for both models, because
        # archived APS/height corrections are not validated outside this mask.
        valid=good&final&(typ==support)
        for k in rec: valid &= np.isfinite(z[k])&(abs(z[k])>0)
        pool=np.flatnonzero(valid)
        if len(pool)<100:raise ValueError(f'insufficient valid archive points for type {support}')
        order=pool[np.argsort(np.linalg.norm(xy[pool],axis=1),kind='stable')];sel=order[:a.points_per_type]
        # Preserve source IDs; exact map-coordinate duplicates cannot be triangulated, report and exclude in this pilot only.
        _,ii=np.unique(xy[sel],axis=0,return_index=True); chosen=sel[np.sort(ii)]; ref=0
        stack=PointObservations(ids[chosen],pt[chosen],typ[chosen],np.array(z[:,chosen],dtype=np.complex64),pairs,dates,h0[chosen]); raw=stack.type_reference_phase(ref)
        g=calculate_candidate_geometry(pt[chosen,1],pt[chosen,0],rad); hc=np.empty((66,len(chosen)))
        for k in rec:
            b=calculate_bperp_column(g,rad,read_baseline_model(a.audit/'baselines'/f'{k+1:03d}.base'));hc[k]=height_phase_coefficient(b,g.slant_range,g.incidence_angle,wave,sign=-1)
        # Build a separate mesh per type: unknown mixed-support constant phase cannot be assumed zero.
        mesh=PointMCF(xy[chosen]); keep=final[chosen]; start=time.monotonic()
        emit('S13_MESH',dict(support=support,selected=len(sel),triangulated=len(chosen),duplicate_map_excluded=len(sel)-len(chosen),official_final=int(keep.sum()),reference_id=int(chosen[ref]),radius_m=float(np.max(np.linalg.norm(xy[chosen],axis=1))),edges=len(mesh.edges)))
        # In oracle experiment, remove saved APS + residual height model before MCF.
        # Never use final deformation as input. Saved patm_mod may differ from patm_mod.corr.
        model=hc[rec]*dh[chosen]+np.array(aps[np.ix_(rec,chosen)],dtype=float)+np.array(am[np.ix_(rec,chosen)],dtype=float); model-=model[:,ref,None]
        raw_u=[];oracle_u=[];raw_diag=[];oracle_diag=[]
        for j,k in enumerate(rec):
            u,d=mesh.unwrap(raw[k],ref); v,e=mesh.unwrap(raw[k],ref,model=model[j]); raw_u.append(u);oracle_u.append(v);raw_diag.append(d);oracle_diag.append(e)
            if j%10==0 or j+1==len(rec):emit('S13_RECORD',dict(support=support,record=int(k+1),raw=d,oracle=e))
        raw_u=np.asarray(raw_u);oracle_u=np.asarray(oracle_u);rank=int(np.linalg.matrix_rank(A[rec,1:]));result=dict(rank=rank,raw_flow_edges=sum(d['flow_edges'] for d in raw_diag),oracle_flow_edges=sum(d['flow_edges'] for d in oracle_diag),seconds=time.monotonic()-start)
        # Evaluate both with the SAME saved corrections; this is oracle-aided diagnostics, not independent retrieval.
        if rank==24:
            D=A[rec,1:];inv=np.linalg.pinv(D); refdisp=np.array(disp[:,chosen],dtype=float);refdisp-=refdisp[0];refdisp-=refdisp[:,ref,None]; dates_d=np.array([dt.datetime.strptime(d,'%Y%m%d').date() for d in dates],dtype='datetime64[D]');t=(dates_d-dates_d[0]).astype(float)/365.2425;t-=t.mean()
            for name,un in [('raw_mcf',raw_u),('oracle_model_mcf',oracle_u)]:
                corrected=un-model; ts=np.vstack((np.zeros(len(chosen)),inv@corrected)); mm=-wave/(4*np.pi)*1000*ts; res=corrected-D@ts[1:]; vel=t@mm/(t@t); vg=t@(refdisp*1000)/(t@t)
                result[name]=dict(temporal_rms_rad=stat(np.sqrt(np.mean(res*res,axis=0))),final_common=int(keep.sum()) if keep[ref] else 0,los_difference_mm=stat((mm-refdisp*1000)[:,keep]) if keep[ref] else dict(n=0),velocity_difference_mm_yr=stat((vel-vg)[keep]) if keep[ref] else dict(n=0))
        else: result['time_inversion']='skipped: rank < 24'
        np.savez_compressed(out/f'type_{support}.npz',point_id=chosen,reference_id=chosen[ref],records=rec+1,raw_unwrapped_rad=raw_u,oracle_unwrapped_rad=oracle_u)
        summary[str(support)]=result;emit('S13_RESULT',dict(support=support,**result))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));emit('COMPLETE',dict(work=str(out),note='point MCF pilot, final map geometry and archive final subset/geometry and APS used as labelled diagnostics; no full independent IPTA flow'))
if __name__=='__main__':main()
'''
TEST = r'''import numpy as np
from pystamps.io.gamma.point_observations import PointObservations
from pystamps.phase.point_mcf import PointMCF,wrap

def test_point_identity():
    x=PointObservations(np.array([9,10]),np.array([[2,3],[2,3]]),np.array([0,1]),np.array([[1+1j,1-1j]]),np.array([[0,1]]),np.array(['20190101','20190107']),np.array([10.,11.]))
    assert len(x.select([0,1]).point_id)==2
    try:x.type_reference_phase(0)
    except ValueError:pass
    else:raise AssertionError('mixed reference accepted')
    np.testing.assert_allclose(x.select([1]).type_reference_phase(0),0)

def test_mcf():
    rng=np.random.default_rng(42); xy=rng.uniform(0,1,(200,2));m=PointMCF(xy); true=3*xy[:,0]+2*xy[:,1]; p=wrap(true);u,d=m.unwrap(p,7)
    np.testing.assert_allclose(u,true-true[7],atol=1e-8)
    model=20*xy[:,0]-11*xy[:,1];u,d=m.unwrap(wrap(model+true),7,model=model);np.testing.assert_allclose(u,model+true-model[7]-true[7],atol=1e-8)
    noisy=rng.uniform(-np.pi,np.pi,len(xy));u,d=m.unwrap(noisy,7);assert d['residue_triangles']>0 and d['flow_edges']>0;np.testing.assert_allclose(wrap(u-(noisy-noisy[7])),0,atol=1e-8)
if __name__=='__main__':test_point_identity();test_mcf();print('[PASS S13 POINT/MCF SELFTEST]')
'''
FILES={'pystamps/io/gamma/point_observations.py':POINTS,'pystamps/phase/point_mcf.py':MCF,'tools/audit_aletsch_s13_mcf.py':PILOT,'tests/test_v2_s13_point_mcf.py':TEST}

def write(root):
    for name,s in FILES.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8');compile(s,str(p),'exec')

def selftest():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);write(root);env=dict(os.environ,PYTHONPATH=str(root));subprocess.run([sys.executable,str(root/'tests/test_v2_s13_point_mcf.py')],env=env,cwd=root,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--selftest',action='store_true');p.add_argument('--install',action='store_true');a=p.parse_args();selftest()
    if not a.install:return
    root=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],text=True).strip());branch=subprocess.check_output(['git','branch','--show-current'],cwd=root,text=True).strip();head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    if branch!='refactor/v2-architecture' or not head.startswith('35cc9b0'):raise RuntimeError(f'expected S12 branch at 35cc9b0; found {branch} {head}')
    for name,s in FILES.items():
        f=root/name
        if f.exists() and f.read_text(encoding='utf-8')!=s:raise RuntimeError(f'refusing to overwrite {f}')
    write(root)
    subprocess.run([sys.executable,'-m','pytest','-q','tests/test_v2_s13_point_mcf.py'],cwd=root,check=True)
    print('[S13 INSTALLED] four additive files; existing workflow/defaults unchanged; no commit/push',flush=True)
if __name__=='__main__':main()
