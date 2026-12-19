"""Component-aware candidate export and independent validation gates.
No automatic DEM/APS/orbit separation or release promotion from internal scores.
"""
from pathlib import Path
import csv,json,os
import h5py
import numpy as np
from .store import put,stats,emit,read_axis
from .model import require


def time_axis(dates):
    ds=np.asarray(dates).astype('U8');dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in ds]);t=(dt-dt[0]).astype(float)/365.2425;w=t-t.mean();return t,w/(w@w)


def common_pairs(rad,kind,component,valid,other_rad,other_kind,other_valid):
    # Exact same radar identity and support type; not nearest-neighbor matching.
    lookup={tuple(map(int,[*p,k])):i for i,(p,k) in enumerate(zip(other_rad,other_kind)) if other_valid[i]};require(len(lookup)==int(np.sum(other_valid)),'duplicate comparison identity');rows=[]
    for i in np.flatnonzero(valid):
        j=lookup.get(tuple(map(int,[*rad[i],kind[i]])))
        if j is not None:rows.append((i,j))
    if not rows:return []
    a,b=np.array(rows).T;groups=[]
    for c in np.unique(component[a]):
        m=component[a]==c;ia=a[m];ib=b[m]
        if len(ia)<2:continue
        # First radar key is a deterministic shared reference, never fitted.
        j=np.lexsort((rad[ia,0],rad[ia,1]))[0];others=np.arange(len(ia))!=j;groups.append((ia[others],ib[others],int(ia[j]),int(ib[j])))
    return groups


def compare_internal(path,dates,rad,kind,component,valid,y):
    with h5py.File(path,'r') as q:
        names=('dates','radar_xy','support_type','quality','los_mm')
        require(all(k in q for k in names),'unsupported historical comparison schema');d=q['dates'][:].astype('U8');require(np.array_equal(d,dates),'historical date axis mismatch');p=q['radar_xy'][:];ty=q['support_type'][:];ok=q['quality'][:].astype(bool);old=q['los_mm'][:].T
    require(old.shape==(len(p),len(d)) and ty.shape==ok.shape==(len(p),),'historical axes');ok&=np.isfinite(old).all(1)&(ty==0);groups=common_pairs(rad,kind,component,valid&(kind==0),p,ty,ok);_,w=time_axis(dates);err=[];rate=[]
    for a,b,i,j in groups:
        r=(y[a]-y[i])-(old[b]-old[j]);r-=r[:,:1].copy();err.append(r);rate.append(r@w)
    return dict(status='internal_algorithm_comparison_only',groups=len(groups),points=sum(len(x) for x in err),los_mm=stats(np.concatenate(err) if err else []),rate_mm_yr=stats(np.concatenate(rate) if rate else []),note='PS only, exact radar identity; historical output may have different APS/DEM corrections; no accuracy claim')


def truth_pairs(path,dates,rad,kind,component,valid,y):
    # Input must be independent LOS observations of the stated physical point,
    # exact radar identity, same acquisition dates, same LOS convention and units.
    # No interpolation, offset fitting, rate fitting or nearest-PS substitution.
    by={};date_index={s:i for i,s in enumerate(dates)}
    with open(path,newline='') as f:
        reader=csv.DictReader(f);require(set(['radar_x','radar_y','date','los_mm']).issubset(reader.fieldnames or []),'truth CSV fields missing')
        for r in reader:
            d=r['date'].replace('-','');
            if d not in date_index:continue
            p=(int(r['radar_x']),int(r['radar_y']));i=date_index[d];a=by.setdefault(p,np.full(len(dates),np.nan));require(not np.isfinite(a[i]),'duplicate truth observation');a[i]=float(r['los_mm']);require(np.isfinite(a[i]),'nonfinite truth')
    if not by:return dict(status='no_matched_independent_observations',pairs=0)
    p=np.asarray(list(by));a=np.stack(list(by.values()));groups=common_pairs(rad,kind,component,valid&(kind==0),p,np.zeros(len(p),int),np.isfinite(a).sum(1)>=10);errors=[];rates=[];incs=[];pairs=0;sites=set();group_count=0;dt,_=time_axis(dates)
    for aa,bb,i,j in groups:
        group_used=False
        for u,v in zip(aa,bb):
            ok=np.isfinite(a[v])&np.isfinite(a[j]);ix=np.flatnonzero(ok)
            if len(ix)<10 or dt[ix[-1]]-dt[ix[0]]<.5:continue
            pred=y[u,ix]-y[i,ix];truth=a[v,ix]-a[j,ix];r=pred-truth;r-=r[0];errors.append(r);incs.append(np.diff(r));t=dt[ix]-dt[ix].mean();rates.append(t@r/(t@t));pairs+=1;sites.update((int(v),int(j)));group_used=True
        group_count+=int(group_used)
    return dict(status='matched_relative_LOS_validation' if pairs else 'no_common_physical_component_truth',pairs=pairs,groups=group_count,truth_points=len(sites),los_mm=stats(np.concatenate(errors) if errors else []),increment_mm=stats(np.concatenate(incs) if incs else []),rate_mm_yr=stats(rates),note='shared reference pairs are correlated; ground observations must be independently surveyed and support matched')


def external_correction(path,dates,rad,kind,component,ref,valid,total):
    # Precomputed error LOS is an additive observation error, not displacement.
    # Require exact axis and identity, no adjustable scale or estimated datum.
    with np.load(path,allow_pickle=False) as z:
        require(np.array_equal(z['dates'].astype('U8'),dates) and np.array_equal(z['radar_xy'],rad) and np.array_equal(z['kind'],kind),'correction identity mismatch');e=np.asarray(z['los_error_mm'],float)
    require(e.shape==(len(rad),len(dates)),'correction shape');out=np.full_like(total,np.nan)
    for i in np.flatnonzero(valid):
        r=ref[i];require(r>=0 and component[r]==component[i],'invalid reference');
        if np.isfinite(e[[i,r]]).all():
            a=e[i]-e[r];a-=a[0];out[i]=total[i]-a[None,:]
    return out


def audit(solution,out,*,compare=None,truth=None,correction=None):
    solution=Path(solution);out=Path(out);require(not out.exists() and not (solution.parent/'INCOMPLETE').exists(),'new output or incomplete solver');out.mkdir(parents=True);(out/'INCOMPLETE').touch();reports=[]
    with h5py.File(solution,'r') as h,h5py.File(out/'candidate_products.h5','x') as dest:
        require(h.attrs.get('schema')=='pystamps.measurement.r2.v1' and h.attrs.get('status')=='complete_candidate_adjustment','R2 schema/status');dates=h['axis/dates'][:].astype('U8');_,w=time_axis(dates);rad=h['catalog/rad'][:];xy=h['catalog/xy'][:];kind=h['catalog/kind'][:];edge=h['catalog/e'][:];N=len(rad);dest.attrs.update(schema='pystamps.measurement.r3.v1',status='candidate_only',source=str(solution),publication_allowed=False,notes='LOS includes unresolved atmospheric, residual DEM, orbital and scattering terms; no global datum across components');put(dest,'dates',dates);put(dest,'radar_xy',rad);put(dest,'xy_m',xy);put(dest,'kind',kind)
        for name in ('direct','linked'):
            if name not in h:continue
            g=h[name];valid=g['candidate'][:].astype(bool);comp=g['component'][:];ref=g['reference_index'][:];total=g['total_los_mm'][:];cond=g['conditional_height_corrected_los_mm'][:];std=g['proxy_los_std_mm'][:];require(total.shape==cond.shape==std.shape==(N,2,len(dates)),'solution axes');require(np.isfinite(total[valid]).all() and np.all(ref[valid]>=0) and np.array_equal(comp[valid],comp[ref[valid]]),'candidate datum mismatch');m=valid&(np.arange(N)!=ref);require(np.allclose(total[valid,:,0],0,atol=1e-6) and np.allclose(total[ref[valid]],0,atol=1e-6),'temporal/spatial datum mismatch')
            ids=g['local_arc_index'][:];keep=g['sync_keep'][:].astype(bool);k=g['local_integer_offsets'][:];pot=g['node_integer_potential'][:];e=edge[ids[keep]];require(np.array_equal(pot[e[:,1]]-pot[e[:,0]],k[keep]),'integer synchronization parity failed');hyp=g['local_tested_hypotheses'][:];gap=g['local_objective_gap'][:];cm=m&np.isfinite(cond).all((1,2));d=total-cond;span=[]
            for i in np.unique(comp[valid]):
                j=np.flatnonzero(valid&(comp==i));span.append(np.linalg.norm(np.ptp(xy[j],axis=0)))
            rep=dict(representation=name,candidate_points=int(m.sum()),component_count=len(span),component_bbox_diagonal_m=stats(span),exact_integer_arcs=int(keep.sum()),arcs_with_two_distinct_hypotheses=int(np.sum((hyp>=2).all(1))),arcs_with_finite_gap=int(np.sum(np.isfinite(gap).all(1))),conditional_height_available=int(cm.sum()),conditional_height_effect_mm=stats(d[cm]),conditional_height_rate_effect_mm_yr=stats(d[cm]@w),split_raw_mm=stats((total[m,0]-total[m,1])),split_conditional_mm=stats((cond[cm,0]-cond[cm,1])),covariance_status='uncalibrated_proxy',publication='blocked_unvalidated_integers_covariance_datum_and_error_separation')
            o=dest.create_group(name);o.attrs.update(status='candidate_only',correction_policy='no automatic DEM, APS, orbit or phase-bias correction');
            for key,v in dict(component=comp,reference_index=ref,candidate=valid,total_los_mm=total,conditional_height_los_mm=cond,proxy_los_std_mm=std,total_rate_mm_yr=total@w,conditional_height_rate_mm_yr=cond@w).items():put(o,key,v)
            if compare:
                try:rep['historical_comparison']=compare_internal(compare,dates,rad,kind,comp,valid,total[:,0])
                except (KeyError,ValueError,OSError) as exc:rep['historical_comparison']=dict(status='unavailable',reason=str(exc))
            if truth:
                rep['independent_total']=truth_pairs(truth,dates,rad,kind,comp,valid,total[:,0]);rep['independent_conditional_height']=truth_pairs(truth,dates,rad,kind,comp,valid&np.isfinite(cond).all((1,2)),cond[:,0])
            else:rep['independent_validation']=dict(status='not_supplied')
            if correction:
                corrected=external_correction(correction,dates,rad,kind,comp,ref,valid,total);put(o,'external_prior_corrected_los_mm',corrected);rep['external_prior_points']=int(np.isfinite(corrected[m]).all((1,2)).sum());
                if truth:rep['independent_external_prior']=truth_pairs(truth,dates,rad,kind,comp,valid&np.isfinite(corrected).all((1,2)),corrected[:,0])
            with open(out/f'{name}_candidate_points.csv','w',newline='') as f:
                wr=csv.writer(f);wr.writerow(['radar_x','radar_y','x_m','y_m','kind','component','reference_radar_x','reference_radar_y','reference_node','total_relative_los_rate_mm_yr','status']);rate=total[:,0]@w
                for i in np.flatnonzero(valid):wr.writerow([*rad[i],*xy[i],int(kind[i]),int(comp[i]),*rad[ref[i]],int(i==ref[i]),float(rate[i]),'candidate_not_validated'])
            reports.append(rep);emit('R3_ACCEPTANCE',**rep)
    result=dict(status='integrated_candidate_only',publication_allowed=False,reports=reports,blocking=['independent geodetic accuracy not yet established for production','integer fix probability and covariance not calibrated','DEM/APS/orbit/scattering separation not validated','components remain independently referenced']);(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();return result
