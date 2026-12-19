"""S47: fixed-identity autonomous PS long-wave ablation and PS/DS propagation.
No external InSAR executable, interface or reference product in estimation.
A reference product, if supplied, is read only after all branch outputs close.
No automatic branch selection or promotion.
"""
import argparse
import json
import time
from pathlib import Path
import h5py
import numpy as np
from pystamps.phase import native_ps_network as n
from pystamps.phase.native_mixed_arcs import densify_ds
from pystamps.workflows.native_ps_network import load


def emit(tag, **kw):
    print('['+tag+']',json.dumps(kw,allow_nan=False),flush=True)


def zero_gauge(y, ref):
    y=np.array(y,dtype=float,copy=True)
    y-=y[0].copy()
    y-=y[:,ref,None].copy()
    return y


def project_field(field,t,w,ref):
    """Remove only temporal linear slope from an epoch APS field."""
    field=zero_gauge(field,ref)
    protected=field-t[:,None]*(w@field)[None,:]
    np.testing.assert_allclose(w@protected,0,atol=1e-8)
    return protected


def branches(local,series,t,w,corr,slope_ok,field,field_ok,ref):
    """S17 B and two PS-only field variants; never change seed membership."""
    local=zero_gauge(local,ref);series=zero_gauge(series,ref)
    corr=np.where(slope_ok,corr,0.)
    n.req(np.isfinite(corr).all() and abs(corr[ref])<1e-8,'slope gauge')
    B=local-t[:,None]*corr[None,:]
    F=B.copy();P=local.copy()
    if np.any(field_ok):
        n.req(field_ok[ref] and np.isfinite(field[:,field_ok]).all(),'field reference/support')
        f=zero_gauge(field[:,field_ok],int(np.count_nonzero(field_ok[:ref])))
        F[:,field_ok]=series[:,field_ok]-f
        protected=project_field(f,t,w,int(np.count_nonzero(field_ok[:ref])))
        P[:,field_ok]=series[:,field_ok]-protected
    np.testing.assert_allclose(w@P,w@local,atol=1e-7,rtol=1e-9)
    ret=dict(local=local,slope=B,ps_field_protected=P,ps_field_full=F)
    for y in ret.values():
        n.req(np.isfinite(y).all(),'nonfinite branch')
        np.testing.assert_allclose(y[0],0,atol=1e-8)
        np.testing.assert_allclose(y[:,ref],0,atol=1e-8)
    return ret


def load_ds(obs,geo,dates,pairs,wave):
    with h5py.File(obs,'r') as q:
        n.req(q.attrs.get('schema')=='pystamps.point_observations.v1' and q.attrs.get('phase_orientation')=='master*conj(slave)','DS schema')
        np.testing.assert_array_equal(q['dates'][:],dates);np.testing.assert_array_equal(q['ifg_pairs'][:],pairs)
        n.req(np.all(q['support_type'][:]==1),'DS support')
        d={k:q[k][:] for k in ('point_id','radar_xy','raw_complex','initial_height_m')}
    with np.load(geo,allow_pickle=False) as g:
        np.testing.assert_array_equal(g['point_id'],d['point_id']);n.req(g['valid'].all() and np.isclose(float(g['wavelength_m']),wave,atol=1e-12,rtol=0),'DS geometry/wavelength')
        d.update(xy=g['xy_m'],hc=g['height_coefficient_rad_per_m'])
    n.req(d['raw_complex'].shape==d['hc'].shape==(len(pairs),len(d['point_id'])) and np.isfinite(d['raw_complex']).all() and np.all(abs(d['raw_complex'])>0) and np.isfinite(d['hc']).all(),'invalid DS observations')
    n.req(len(np.unique(d['point_id']))==len(d['point_id']) and len(np.unique(n.key(d['radar_xy'])))==len(d['point_id']),'duplicate DS IDs')
    return d


def propagate(data,ds,seed,q,dh,y,ep,he,t,f,pairs):
    """Same frozen masks, geometry, and anchor algorithm in all branches."""
    ids=data['point_id'];xy=data['xy'];adi=data['amplitude_dispersion'];h0=data['initial_height_m'];p=seed[q]
    a=n.densify(xy,ids,adi,ep,he,t,f,h0,seed,y,dh,q)
    b=densify_ds(ds['xy'],ds['raw_complex'].T,ds['hc'].T,ds['initial_height_m'],xy[p],ids[p],adi[p],data['raw_complex'][:,p].T,data['hc'][:,p].T,h0[p],h0[p]+dh[q],y[:,q].T,t,f,pairs)
    return a,b


def compare_branches(outputs,refpath,dates,w,refpt):
    """Strict all-branch intersection per support/tier. Same PS reference.
    No median correction, no independent truth claim, no selection.
    """
    with h5py.File(refpath,'r') as q:
        np.testing.assert_array_equal(q['dates'][:].astype('U8'),dates.astype('U8'));pt=q['radar_xy'][:];ty=q['support_type'][:];ok=q['quality'][:];old=q['los_mm'][:].T
    r=np.flatnonzero((ty==0)&ok&np.all(pt==refpt,axis=1));n.req(len(r)==1,'historical PS reference absent; cannot compare without datum fit')
    ref=old[r[0]];result={}
    for label,typ,tier in [('ps_primary',0,1),('ps_candidate',0,2),('ds_candidate',1,2)]:
        j=np.flatnonzero((ty==typ)&ok);common=n.key(pt[j]);maps={}
        for name,path in outputs.items():
            with h5py.File(path,'r') as h:
                i=np.flatnonzero((h['support_type'][:]==typ)&(h['quality_tier'][:]==tier));keys=n.key(h['radar_xy'][:][i]);maps[name]=(keys,h['los_mm'][:].T[i]);common=np.intersect1d(common,keys)
        rec=dict(common=len(common),methods={})
        order=np.argsort(n.key(pt[j]));truth=old[j[order[np.searchsorted(n.key(pt[j])[order],common)]]]-ref
        for name,(keys,y) in maps.items():
            order=np.argsort(keys);delta=y[order[np.searchsorted(keys[order],common)]]-truth
            rec['methods'][name]=dict(rate_mm_yr=n.stats(delta@w),los_mm=n.stats(delta))
        result[label]=rec
    return result


def write(path,data,ds,seed,q,dh,y,a,b,dates,w,ref,variant):
    p=seed[q];i=a['target'][a['accepted']];j=np.flatnonzero(b['accepted']);Y=np.concatenate((y[:,q].T,a['los_mm'][a['accepted']],b['los_mm'][j]));ids=np.r_[data['point_id'][p],data['point_id'][i],ds['point_id'][j]];n.req(len(np.unique(ids))==len(ids),'identity collision');tier=np.r_[np.ones(len(p),'u1'),np.full(len(i)+len(j),2,'u1')];ty=np.r_[np.zeros(len(p)+len(i),'u1'),np.ones(len(j),'u1')]
    n.req(np.isfinite(Y).all(),'invalid output LOS');rr=np.flatnonzero(ids==data['point_id'][seed[ref]]);n.req(len(rr)==1,'reference identity');np.testing.assert_allclose(Y[rr],0,atol=1e-7)
    with h5py.File(path,'x') as h:
        h.attrs.update(schema='pystamps.native_longwave.pilot.v1',variant=variant,status='diagnostic_only_no_promotion',datum='original S45 PS reference; no fitted DS offset')
        for k,v in dict(point_id=ids,radar_xy=np.concatenate((data['radar_xy'][p],data['radar_xy'][i],ds['radar_xy'][j])),dates=dates,reference_ids=data['point_id'][seed[[ref]]],support_type=ty,quality_tier=tier,quality=tier==1,quality_candidate=tier==2,los_mm=Y.T,velocity_mm_yr=Y@w,height_m=np.r_[data['initial_height_m'][p]+dh[q],a['height_m'][a['accepted']],b['height_m'][j]]).items():h[k]=v
    return dict(primary=len(p),ps_candidate=len(i),ds_candidate=len(j))


def main():
    from pystamps.phase import point_inversion as k
    from pystamps.phase import point_aps as aps
    from pystamps.phase.native_backend import arcs
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','geometry','ps-solution','ds-observations','ds-geometry','mixed-solution','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compare',type=Path);p.add_argument('--pixel-m',type=float,required=True);a=p.parse_args();start=time.perf_counter();n.req(not a.out.exists() and a.pixel_m>0,'new output and positive pixel scale required')
    d=load(a.observations,a.geometry);ids=d['point_id'];dates=d['dates'];pairs=d['ifg_pairs'];t,w=n.time_axis(dates);wave=d['wave'];f=-wave*1000/(4*np.pi);ds=load_ds(a.ds_observations,a.ds_geometry,dates,pairs,wave);n.req(not np.intersect1d(ids,ds['point_id']).size,'PS/DS ID overlap')
    ep,he,_=n.epoch(d['raw_complex'],d['hc'],pairs,len(t));seed,ref,held,_=n.seed_selection(d['xy'],ids,d['amplitude_dispersion'],d['raw_complex'],pairs,cap=1400)
    with h5py.File(a.ps_solution,'r') as h:
        n.req(h.attrs['schema']=='pystamps.native_ps_network.pilot.v1','PS solution schema');np.testing.assert_array_equal(h['point_id'][:],ids);np.testing.assert_array_equal(h['dates'][:],dates);np.testing.assert_array_equal(h['radar_xy'][:],d['radar_xy']);np.testing.assert_array_equal(np.flatnonzero(h['in_seed'][:]),np.sort(seed));n.req(int(h['reference_ids'][0])==int(ids[seed[ref]]),'seed reference changed');oldq=h['quality'][:];oldlos=h['los_mm'][:];oldheight=h['height_m'][:];oldtier=h['quality_tier'][:]
    dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates.astype('U8')]);A,D,I,P,tt,xx,v=k.design(pairs,dt);raw=np.angle(d['raw_complex'][:,seed].astype('c16')*d['raw_complex'][:,seed[ref],None].conj());raw[:,ref]=0
    _,r=k.solve(raw,d['xy'][seed],d['initial_height_m'][seed],d['hc'][:,seed],A,D,I,P,tt,xx,v,wave,ref,2);q=k.quality(r);dh=r['height'];local=r['los'];np.testing.assert_array_equal(q,oldq[seed]);np.testing.assert_allclose(local[:,q],oldlos[:,seed[q]],atol=1e-6,rtol=1e-9);np.testing.assert_allclose(d['initial_height_m'][seed[q]]+dh[q],oldheight[seed[q]],atol=1e-6,rtol=1e-9)
    series=zero_gauge(local+k.ifg_mm(r['aps'],I,wave),ref);np.testing.assert_allclose(w@series,w@local,atol=1e-7,rtol=1e-9);emit('S47_REPLAY',seed=len(seed),primary=int(q.sum()),max_los_difference_mm=float(np.max(abs(local[:,q]-oldlos[:,seed[q]]))),reference_id=int(ids[seed[ref]]))
    xy=d['xy'][seed];height=d['initial_height_m'][seed]+dh;corr,slope_ok,stable,*_=k.predict_slope(xy,r['velocity'],q,ref,np.array([20,50,75])*a.pixel_m,wave);stable &= q;field=np.full_like(series,np.nan);fo=np.zeros(len(seed),bool)
    if stable.sum()>=20:
        ii=np.flatnonzero(stable);trend_src,trend=aps.robust_height_field(height[ii],series[:,ii],height);res,count=aps.spatial_average(xy[ii],series[:,ii]-trend_src,xy,75*a.pixel_m,4,ids[seed[ii]],ids[seed]);field=trend+res;fo=(count>=4)&np.isfinite(field).all(0)
        if not fo[ref]:fo[:]=False
    fields=branches(local,series,t,w,corr,slope_ok,field,fo,ref);emit('S47_FIELDS',stable=int(stable.sum()),slope_supported=int(slope_ok.sum()),epoch_field_supported=int(fo.sum()),slope_primary=n.stats(corr[q]),branch_rate_change={z:n.stats(w@(y[:,q]-local[:,q])) for z,y in fields.items()})
    # S38 exact covariance support guard; do not lower historical minimum to force GLS.
    sel=stable&(r['rms']<=.4);rep=arcs.reps(xy,sel,r['rms'],50.) if sel.sum()>=3 else np.empty(0,int);fold=np.floor(xy/1000).astype('i8').sum(1)%2;upper=[int(np.count_nonzero(fold[rep]!=j)//2) for j in (0,1)];emit('S47_S38_SUPPORT',anchor_blocks=len(rep),max_disjoint_arcs_by_fold=upper,required_per_fold=max(40,2*len(pairs)),possible_by_fold=[z>=max(40,2*len(pairs)) for z in upper],note='Necessary upper bound only; S38 GLS not executed in this ablation')
    # Full mixed baseline replay before generating alternatives.
    basea,baseb=propagate(d,ds,seed,q,dh,fields['local'],ep,he,t,f,pairs);i=basea['target'][basea['accepted']];np.testing.assert_array_equal(np.sort(i),np.flatnonzero(oldtier==2));np.testing.assert_allclose(basea['los_mm'][basea['accepted']],oldlos[:,i].T,atol=1e-6,rtol=1e-9)
    with h5py.File(a.mixed_solution,'r') as h:
        np.testing.assert_array_equal(h['dates'][:],dates);n.req(int(h['reference_ids'][0])==int(ids[seed[ref]]),'mixed reference changed');m=h['support_type'][:]==1;j=np.flatnonzero(baseb['accepted']);ii,jj=n.match(ds['point_id'][j],h['point_id'][:][m]);n.req(len(ii)==len(j)==int(m.sum()),'mixed baseline masks changed');np.testing.assert_allclose(baseb['los_mm'][j[ii]],h['los_mm'][:].T[m][jj],atol=1e-6,rtol=1e-9)
    a.out.mkdir(parents=True);outputs={};counts={}
    for name,y in fields.items():
        aa,bb=(basea,baseb) if name=='local' else propagate(d,ds,seed,q,dh,y,ep,he,t,f,pairs);path=a.out/(name+'.h5');counts[name]=write(path,d,ds,seed,q,dh,y,aa,bb,dates,w,ref,name);outputs[name]=path;emit('S47_BRANCH',variant=name,**counts[name])
    np.savez(a.out/'fields.npz',point_id=ids[seed],radar_xy=d['radar_xy'][seed],quality=q,stable=stable,slope_mm_yr=corr,slope_supported=slope_ok,epoch_field_mm=field,epoch_field_supported=fo,**fields)
    reports=compare_branches(outputs,a.compare,dates,w,d['radar_xy'][seed[ref]]) if a.compare else {};emit('S47_COMPARE',**reports)
    report=dict(status='ablation_only_no_promotion',counts=counts,comparison=reports,seconds=time.perf_counter()-start,output=str(a.out));(a.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False));emit('S47_DONE',**report)

if __name__=='__main__':main()
