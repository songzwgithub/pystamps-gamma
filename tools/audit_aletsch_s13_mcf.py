#!/usr/bin/env python3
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
