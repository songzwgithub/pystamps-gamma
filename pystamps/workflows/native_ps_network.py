"""Build a PS seed network and densify from native point observations.
The optional historical comparison is opened only after the new output closes.
"""
import argparse,json,time,resource
from pathlib import Path
import h5py
import numpy as np
from pystamps.phase import native_ps_network as n


def emit(tag,**d):print('['+tag+']',json.dumps(d,allow_nan=False),flush=True)


def load(obs,geom):
    with h5py.File(obs,'r') as q:
        n.req(q.attrs.get('schema')=='pystamps.point_observations.v1' and q.attrs.get('phase_orientation')=='master*conj(slave)','unexpected native observations');n.req(np.all(q['support_type'][:]==0),'PS-only observations required')
        data={k:q[k][:] for k in ('point_id','radar_xy','dates','ifg_pairs','raw_complex','initial_height_m','amplitude_dispersion')}
    with np.load(geom,allow_pickle=False) as g:
        np.testing.assert_array_equal(data['point_id'],g['point_id']);n.req(g['valid'].all(),'invalid geometry');data.update(xy=g['xy_m'],hc=g['height_coefficient_rad_per_m'],wave=float(g['wavelength_m']))
    n.req(len(np.unique(data['point_id']))==len(data['point_id']) and len(np.unique(n.key(data['radar_xy'])))==len(data['point_id']),'duplicate points');n.req(np.isfinite(data['initial_height_m']).all() and data['wave']>0,'invalid height/wavelength');return data


def compare(path,dates,pt,ids,adi,los,tier,ref):
    """Re-reference both products to an exactly matched primary point if needed.
    No median correction or fitted offsets. Comparison never affects products."""
    with h5py.File(path,'r') as q:
        np.testing.assert_array_equal(q['dates'][:].astype('U8'),dates.astype('U8'));j=np.flatnonzero((q['support_type'][:]==0)&q['quality'][:]);i,jj=n.match(n.key(pt),n.key(q['radar_xy'][:][j]));j=j[jj];old=q['los_mm'][:][:,j].T
    primary=np.flatnonzero(tier[i]==1);out={'common_primary':len(primary),'common_candidate':int(np.count_nonzero(tier[i]==2))}
    if len(primary)==0:return out
    r=np.flatnonzero(i==ref);a=int(r[0]) if len(r) else int(primary[np.lexsort((ids[i[primary]],adi[i[primary]]))[0]]);_,w=n.time_axis(dates);d=los[i]-los[i[a]]-old+old[a];out.update(reference_point_id=int(ids[i[a]]),reference_radar_xy=pt[i[a]].tolist(),same_as_internal_reference=bool(i[a]==ref))
    for k,name in ((1,'primary'),(2,'candidate')):
        v=d[tier[i]==k];out[name]={'rate_mm_yr':n.stats(v@w),'los_mm':n.stats(v)}
    return out


def run(a):
    from pystamps.phase import point_inversion as k
    start=time.perf_counter();n.req(not a.out.exists(),'use new output directory');n.req(a.cap<=2000,'bounded pilot cap <= 2000');data=load(a.observations,a.geometry);ids=data['point_id'];pt=data['radar_xy'];dates=data['dates'];pairs=data['ifg_pairs'];z=data['raw_complex'];h0=data['initial_height_m'];adi=data['amplitude_dispersion'];xy=data['xy'];hc=data['hc'];wave=data['wave'];t,w=n.time_axis(dates);f=-wave*1000/(4*np.pi);ep,he,closure=n.epoch(z,hc,pairs,len(t));seed,ref,held,score=n.seed_selection(xy,ids,adi,z,pairs,adi_max=a.adi_max,arc_min=a.arc_min,cap=a.cap);refidx=int(seed[ref]);n.req(not held[seed].any(),'reserved block in seed');emit('S45_SEED',candidates=len(ids),seed=len(seed),reserved=int(held.sum()),reference_id=int(ids[refidx]),reference_xy=pt[refidx].tolist(),seed_adi=n.stats(adi[seed]),seed_arc_score=n.stats(score[seed]),native_closure_rad=closure,adi_max=a.adi_max,arc_min=a.arc_min)
    date64=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates.astype('U8')]);A,D,I,P,tt,xx,v=k.design(pairs,date64);raw=np.angle(z[:,seed].astype('c16')*z[:,refidx,None].conj());raw[:,ref]=0.;s0=time.perf_counter();_,r=k.solve(raw,xy[seed],h0[seed],hc[:,seed],A,D,I,P,tt,xx,v,wave,ref,2);q=k.quality(r);los=r['los'];dh=r['height'];np.testing.assert_allclose(los[0],0,atol=1e-6);np.testing.assert_allclose(los[:,ref],0,atol=1e-6);emit('S45_SOLVE',accepted=int(q.sum()),seed=len(seed),reference_passed=bool(q[ref]),rate=n.stats(los[:,q].T@w),closure_rad=n.stats(r['rms']),seconds=time.perf_counter()-s0)
    a.out.mkdir(parents=True);status='independent_seed_candidate';summary=dict(seed=len(seed),seed_accepted=int(q.sum()),reference_id=int(ids[refidx]));tier=np.zeros(len(ids),'u1');final_los=np.full((len(ids),len(t)),np.nan);height=np.full(len(ids),np.nan);in_seed=np.isin(np.arange(len(ids)),seed);seed_pass=q[ref] and q.sum()>=20
    if seed_pass:
        primary=seed[q];tier[primary]=1;final_los[primary]=los[:,q].T;height[primary]=h0[primary]+dh[q]
        d0=time.perf_counter()
        try: d=n.densify(xy,ids,adi,ep,he,t,f,h0,seed,los,dh,q)
        except ValueError as e: emit('S45_DENSIFY_SKIPPED',reason=str(e));status='seed_only_insufficient_controls'
        else:
            ti=d['target'];ok=d['accepted'];tier[ti[ok]]=2;final_los[ti[ok]]=d['los_mm'][ok];height[ti[ok]]=d['height_m'][ok];both=d['panel_pass'].all(0);report=dict(targets=len(ti),panel_anchors=d['panel_counts'].tolist(),panel_supported=d['supported'].sum(1).tolist(),panel_pass=d['panel_pass'].sum(1).tolist(),both_pass=int(both.sum()),candidate_accepted=int(ok.sum()),reserved_candidates=int((ok&held[ti]).sum()),never_in_seed=int((ok&~in_seed[ti]).sum()),panel_los_rms_mm=n.stats(d['panel_los_rms_mm'][both]),panel_rate_diff_mm_yr=n.stats(d['panel_rate_diff_mm_yr'][both]),panel_height_diff_m=n.stats(d['panel_height_diff_m'][both]),seconds=time.perf_counter()-d0);emit('S45_DENSIFY',**report);summary.update(densify=report)
            with h5py.File(a.out/'candidate_diagnostics.h5','x') as out:
                out.attrs.update(schema='pystamps.native_ps_network.diagnostics.v1',note='two disjoint anchor panels from a shared seed solution; candidate only')
                out['point_id']=ids[ti]
                for name,val in d.items():out[name]=val
    else:status='seed_quality_gate_failed';emit('S45_DENSIFY_SKIPPED',reason='seed reference or minimum accepted control count failed')
    vel=final_los@w
    with h5py.File(a.out/'point_deformation.h5','x') as out:
        out.attrs.update(schema='pystamps.native_ps_network.pilot.v1',status=status,datum='internal PS reference; linear trend protected',quality_tier_codes='0 rejected/unavailable; 1 seed quality; 2 densification candidate only',coordinates='native input local metric; final geographic coordinates not generated')
        for name,val in dict(point_id=ids,radar_xy=pt,dates=dates,reference_ids=ids[[refidx]],support_type=np.zeros(len(ids),'u1'),quality=tier==1,quality_candidate=tier==2,quality_tier=tier,los_mm=final_los.T,velocity_mm_yr=vel,height_m=height,initial_height_m=h0,xy_initial_m=xy,amplitude_dispersion=adi,seed_arc_score=score,in_seed=in_seed,reserved_block=held).items():out[name]=val
    if a.compare and seed_pass:emit('S45_COMPARE',**compare(a.compare,dates,pt,ids,adi,final_los,tier,refidx))
    summary.update(status=status,primary=int((tier==1).sum()),candidate=int((tier==2).sum()),seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,output=str(a.out));(a.out/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False));emit('S45_DONE',**summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--observations',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--compare',type=Path);p.add_argument('--cap',type=int,default=1400);p.add_argument('--adi-max',type=float,default=.32);p.add_argument('--arc-min',type=float,default=.55);a=p.parse_args();run(a)
if __name__=='__main__':main()
