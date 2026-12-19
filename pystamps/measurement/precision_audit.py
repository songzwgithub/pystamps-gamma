#!/usr/bin/env python3
"""Read-only PS parity and fixed-cohort relative LOS diagnostics for R3 geometry correction."""
from pathlib import Path
import argparse,json
import h5py
import numpy as np


def require(c,s):
    if not c:raise ValueError(s)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)),rms=float(np.sqrt(np.mean(a*a))),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a)))) if a.size else dict(n=0)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def ids(rad):return [tuple(map(int,p)) for p in rad]
def lookup(rad):
    k=ids(rad);require(len(set(k))==len(k),'duplicate PS coordinates');return {p:i for i,p in enumerate(k)}
def dates_of(d):return np.asarray(d).astype('U8')
def rate_w(d):
    t=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in d]);x=(t-t[0]).astype(float)/365.2425;x-=x.mean();return x/(x@x)
def wrap(x):return np.angle(np.exp(1j*x))
def phase(z):return np.angle(z.astype('c16'))
def groups(a,b):
    d={}
    for i,k in enumerate(zip(a,b)):d.setdefault(k,[]).append(i)
    return [np.asarray(v,int) for v in d.values() if len(v)>1]
def pair_diff(y,gg):
    r=[]
    for g in gg:
        i,j=np.triu_indices(len(g),1);r.append(y[g[j]]-y[g[i]])
    return np.concatenate(r) if r else np.empty((0,y.shape[-1]))
def temporal_zero(y):return y-y[:,:1]
def cols(ds,ix):
    order=np.argsort(ix);return ds[:,ix[order]][:,np.argsort(order)]


def raw_archive(path):
    with h5py.File(path,'r') as h:
        require(h.attrs['schema']=='pystamps.measurement.v1' and h.attrs['status']=='complete_observation_migration','archive not complete');d=dates_of(h['axis/dates'][:]);p=h['axis/pairs'][:];f=float(h.attrs['los_factor_mm_per_rad']);cat=h['catalog'];sel=cat['canonical_index'][:];sel=sel[cat['kind'][:][sel]==0];src=cat['source_id'][:][sel];ix=cat['source_index'][:][sel];rad=cat['radar_xy'][:][sel];z=np.empty((len(sel),len(p)),complex);H=np.empty(z.shape,float);height=np.empty(len(sel));paths={tuple(k):v.decode() for k,v in zip(cat['source_group_ids'][:],cat['source_group_paths'][:])}
        for k in np.unique(src):
            m=src==k;g=h[paths[(k,0)]];j=ix[m];require(np.array_equal(g['radar_xy'][:][j],rad[m]),'archive identity mismatch');z[m]=g['direct_complex'][:][j];H[m]=g['height_edge_rad_per_m'][:][j];height[m]=g['initial_height_m'][:][j]
    return dict(rad=rad,z=z,H=H,h=height,d=d,p=p,f=f,lookup=lookup(rad))


def raw_legacy(path,geom,current):
    with h5py.File(path,'r') as h:
        require(h.attrs['phase_orientation']=='master*conj(slave)' and str(h.attrs['geometry_epoch'])=='20190809','legacy geometry/convention mismatch');d=dates_of(h['dates'][:]);require(np.array_equal(d,current['d']),'legacy dates mismatch');p=h['ifg_pairs'][:];rad=h['radar_xy'][:];k=h['support_type'][:]==0;allid=h['point_id'][:];j=np.array([i for i in np.flatnonzero(k) if tuple(rad[i]) in current['lookup']],int);z=cols(h['raw_complex'],j).T;hh=h['initial_height_m'][:][j];rad=rad[j]
    with np.load(geom,allow_pickle=False) as g:
        require(np.array_equal(g['point_id'],allid),'legacy geometry identity mismatch');H=g['height_coefficient_rad_per_m'][:,j].T;f=-float(g['wavelength_m'])*1000/(4*np.pi)
    return dict(rad=rad,z=z,H=H,h=hh,d=d,p=p,f=f,lookup=lookup(rad))


def raw_compare(a,b,label):
    require(np.array_equal(a['d'],b['d']) and abs(a['f']-b['f'])<1e-8,'raw axis mismatch');keys=sorted(set(a['lookup'])&set(b['lookup']));i=np.array([a['lookup'][k] for k in keys],int);j=np.array([b['lookup'][k] for k in keys],int);pa={tuple(v):i for i,v in enumerate(a['p'])};pb={tuple(v):i for i,v in enumerate(b['p'])};pe=sorted(set(pa)&set(pb));ia=np.array([pa[k] for k in pe],int);ib=np.array([pb[k] for k in pe],int);require(len(pe)>=len(a['d'])-1 and len(i)>0,'no common raw observations');z=a['z'][np.ix_(i,ia)];zz=b['z'][np.ix_(j,ib)];H=a['H'][np.ix_(i,ia)];J=b['H'][np.ix_(j,ib)];dh=a['h'][i]-b['h'][j];r=phase(z*zz.conj());pred=-(H+J)*.5*dh[:,None];res=wrap(r-pred);opp=phase(z*zz);v=np.isfinite(res).all(1)&(abs(z)>0).all(1)&(abs(zz)>0).all(1);per=np.sqrt(np.mean(res[v]**2,1));report=dict(label=label,common_ps=int(v.sum()),common_edges=len(pe),initial_height_difference_m=stat(dh[v]),height_jacobian_difference_rad_m=stat((H-J)[v]),raw_phase_difference_rad=stat(r[v]),after_height_coordinate_explanation_rad=stat(res[v]),opposite_phase_diagnostic_rad=stat(opp[v]),fraction_height_explained_rms_le_002=float(np.mean(per<=.02)) if len(per) else None,note='a minus b; height phase derivative is negative of residual-height model coefficient; no estimated offset or phase correction applied');emit('PRECISION_RAW',**report);return report


def historical(path,d):
    with h5py.File(path,'r') as h:
        require(np.array_equal(dates_of(h['dates'][:]),d),'historical dates mismatch');rad=h['radar_xy'][:];kind=h['support_type'][:];ok=h['quality'][:].astype(bool)&(kind==0);y=h['los_mm'][:].T;require(y.shape==(len(rad),len(d)),'historical LOS axis');ok&=np.isfinite(y).all(1);rad=rad[ok];y=temporal_zero(y[ok]);return dict(rad=rad,lookup=lookup(rad),y=y)

def solution(path,d,name):
    with h5py.File(path,'r') as h:
        require(h.attrs['schema']=='pystamps.measurement.r2.v1' and h.attrs['status']=='complete_candidate_adjustment','solution incomplete');require(np.array_equal(dates_of(h['axis/dates'][:]),d),'solution dates mismatch');rad=h['catalog/rad'][:];k=h['catalog/kind'][:];g=h[name];y=g['total_los_mm'][:,0];c=g['conditional_height_corrected_los_mm'][:,0];valid=(k==0)&g['candidate'][:].astype(bool)&np.isfinite(y).all(1);rad=rad[valid];return dict(rad=rad,lookup=lookup(rad),y=temporal_zero(y[valid]),conditional=temporal_zero(c[valid]),comp=g['component'][:][valid])


def compare_fixed(a,b,h,d,name,label,save=None):
    keys=sorted(set(a['lookup'])&set(b['lookup'])&set(h['lookup']));i=np.array([a['lookup'][k] for k in keys],int);j=np.array([b['lookup'][k] for k in keys],int);k=np.array([h['lookup'][q] for q in keys],int);gg=groups(a['comp'][i],b['comp'][j]);w=rate_w(d);x=a['y'][i];y=b['y'][j];z=h['y'][k];xp=pair_diff(x,gg);yp=pair_diff(y,gg);zp=pair_diff(z,gg);n=sum(len(g) for g in gg)
    def err(p,q):
        r=p-q;return dict(los_mm=stat(r),rate_mm_yr=stat(r@w))
    rep=dict(representation=name,reference=label,matched_ps=len(keys),used_ps=n,groups=len(gg),same_pairs=len(xp),before_vs_reference=err(xp,zp),after_vs_reference=err(yp,zp),after_vs_before=err(yp,xp),note='all unordered PS pairs in identical intersection of before/after physical components; no fitted reference, correlated pairs; historical reference is not geodetic truth');emit('PRECISION_FIXED',**rep)
    if save is not None:
        np.savez_compressed(save,radar_xy=np.array(keys,int).reshape(-1,2),dates=d,before_los_mm=x,after_los_mm=y,reference_los_mm=z,before_components=a['comp'][i],after_components=b['comp'][j])
    return rep


def compare_single(a,h,d,label,name):
    keys=sorted(set(a['lookup'])&set(h['lookup']));i=np.array([a['lookup'][k] for k in keys],int);j=np.array([h['lookup'][k] for k in keys],int);gg=groups(a['comp'][i],a['comp'][i]);w=rate_w(d);e=a['y'][i]-h['y'][j];single=[];center=[];rows=[]
    for g in gg:
        # Same lexicographic physical point, no estimation of a reference offset.
        o=g[np.lexsort((a['rad'][i[g],0],a['rad'][i[g],1]))[0]];r=e[g]-e[o];single.append(r[g!=o]);center.append(e[g]-e[g].mean(0));rows.append(dict(component=int(a['comp'][i[o]]),points=len(g),reference_xy=a['rad'][i[o]].tolist(),reference_rate_difference_from_component_mean_mm_yr=float((e[o]-e[g].mean(0))@w)))
    p=pair_diff(e,gg);s=np.concatenate(single) if single else np.empty((0,len(d)));m=np.concatenate(center) if center else np.empty((0,len(d)));r=dict(reference=label,representation=name,common_ps=len(keys),used_ps=sum(len(g) for g in gg),groups=len(gg),lexicographic_reference_los_mm=stat(s),lexicographic_reference_rate_mm_yr=stat(s@w),within_component_centered_los_mm=stat(m),within_component_centered_rate_mm_yr=stat(m@w),all_pairs_los_mm=stat(p),all_pairs_rate_mm_yr=stat(p@w),reference_leverage=rows,note='centering is diagnostic only; not a new datum or an applied correction');emit('PRECISION_REFERENCE',**r);return r


def branch_change(a,b,raw_a,raw_b,d,name):
    keys=sorted(set(a['lookup'])&set(b['lookup'])&set(raw_a['lookup'])&set(raw_b['lookup']));i=np.array([a['lookup'][k] for k in keys],int);j=np.array([b['lookup'][k] for k in keys],int);u=np.array([raw_a['lookup'][k] for k in keys],int);v=np.array([raw_b['lookup'][k] for k in keys],int);require(np.array_equal(raw_a['p'],raw_b['p']),'branch edge axes differ');p=raw_a['p'];D=np.eye(len(d))[p[:,1]]-np.eye(len(d))[p[:,0]];dh=raw_b['h'][v]-raw_a['h'][u];expected=-(raw_a['H'][u]+raw_b['H'][v])*.5*dh[:,None];observed=phase(raw_b['z'][v]*raw_a['z'][u].conj());delta=expected+wrap(observed-expected);ep=np.column_stack((np.zeros(len(delta)),delta@np.linalg.pinv(D[:,1:]).T));ok=(np.max(abs(wrap(observed-expected)),axis=1)<.05)&(np.max(abs(delta-ep@D.T),axis=1)<.01);gg=groups(a['comp'][i[ok]],b['comp'][j[ok]]);f=raw_a['f'];delta_y=(b['y'][j]-a['y'][i])/f;dif=pair_diff((delta_y-ep)[ok],gg);k=np.rint(dif/(2*np.pi));res=dif-2*np.pi*k;accepted=np.max(abs(res),axis=1)<.02 if len(res) else np.zeros(0,bool);r=dict(representation=name,matched_ps=len(keys),geometry_model_certified_ps=int(ok.sum()),comparison_pairs=len(dif),phase_congruent_pairs=int(accepted.sum()),pairs_with_integer_branch_difference=int(np.any(k[accepted]!=0,axis=1).sum()),integer_difference_epoch_fraction=float(np.mean(k[accepted]!=0)) if accepted.any() else None,residual_rad=stat(res),note='before/after branch difference relative to modeled deterministic geometry only; cannot establish which branch is correct');emit('PRECISION_BRANCH_CHANGE',**r);return r


def selftest():
    d=np.array(['20200101','20200113','20200125']);p=np.array([[0,1],[0,2],[1,2]]);D=np.eye(3)[p[:,1]]-np.eye(3)[p[:,0]];rad=np.array([[1,1],[2,2],[3,3]]);H=np.tile(D@np.array([0,.1,.2]),(3,1));h=np.array([1.,2.,3.]);dh=np.array([1.,0.,-2.]);z=np.exp(1j*np.array([[.2,.4,.2],[.4,.8,.4],[.6,1.2,.6]]));f=-4.4;a=dict(rad=rad,z=z,H=H,h=h,d=d,p=p,f=f,lookup=lookup(rad));b=dict(a,z=z*np.exp(-1j*H*dh[:,None]),h=h+dh);r=raw_compare(b,a,'synthetic');assert r['after_height_coordinate_explanation_rad']['rms']<1e-12;ep=np.column_stack((np.zeros(3),(-H*dh[:,None])@np.linalg.pinv(D[:,1:]).T));ya=np.array([[0.,1.,2.],[0,2,4],[0,3,6]]);yb=ya+f*ep;yb[2,2]+=f*2*np.pi;sa=dict(rad=rad,lookup=lookup(rad),comp=np.zeros(3,int),y=ya);sb=dict(sa,y=yb);r=branch_change(sa,sb,a,b,d,'synthetic');assert r['phase_congruent_pairs']==3 and r['pairs_with_integer_branch_difference']==2;np.testing.assert_allclose(pair_diff(ya+np.arange(3)[None,:],groups(sa['comp'],sa['comp'])),pair_diff(ya,groups(sa['comp'],sa['comp'])));emit('PRECISION_SELFTEST',passed=True,checks=['geometry phase sign','known cycle change','pairwise gauge invariance'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();selftest();a.out.mkdir(parents=True,exist_ok=False);before=raw_archive(a.before/'prepare/observations.h5');after=raw_archive(a.after/'prepare/observations.h5');d=before['d'];raw=[raw_compare(after,before,'corrected_minus_original_R3')];s48=a.base/'aletsch_s48_native_scene_v1';s34=a.base/'aletsch_s34_native_release_v1/point_deformation.h5';legacy=s48/'ps_observations/observations.h5';geo=legacy.parent/'geometry.npz';reports=[];fixed=[];changes=[];refs={}
    if legacy.is_file() and geo.is_file():
        h=raw_legacy(legacy,geo,before);raw.extend([raw_compare(before,h,'original_R3_minus_S48'),raw_compare(after,h,'corrected_R3_minus_S48')])
    else:emit('PRECISION_MISSING',paths=[str(legacy),str(geo)],reason='optional S48 raw parity unavailable')
    for label,path in [('S34',s34),('S48_PS_primary',s48/'point_deformation.h5')]:
        if path.is_file():refs[label]=historical(path,d)
        else:emit('PRECISION_MISSING',paths=[str(path)])
    for name in ('direct','linked'):
        x=solution(a.before/'solve/solutions.h5',d,name);y=solution(a.after/'solve/solutions.h5',d,name);changes.append(branch_change(x,y,before,after,d,name))
        for label,h in refs.items():
            reports.extend([compare_single(x,h,d,label,'before_'+name),compare_single(y,h,d,label,'after_'+name)]);fixed.append(compare_fixed(x,y,h,d,name,label,a.out/f'{name}_{label}_common.npz'))
    result=dict(status='deterministic_geometry_fix_candidate_audit',raw=raw,reference=reports,fixed=fixed,branch_changes=changes,publication_allowed=False);(a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));emit('PRECISION_DONE',output=str(a.out),fixed_comparisons=len(fixed),publication_allowed=False)
if __name__=='__main__':main()
