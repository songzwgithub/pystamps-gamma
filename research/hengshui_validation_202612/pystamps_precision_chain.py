#!/usr/bin/env python3
"""Read-only fixed-cohort S48 -> S22D -> S33 -> S34 attribution.
No RSLC, no estimator changes, no fit to historical products. Includes optional
GAMMA algorithm comparator and exact per-node integer disagreement localization.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import h5py

BASE=Path('/home/s/software/pystamps-v2-validation')
REPLAY='pystamps_backend_precision_20261218_122859'
S22='aletsch_s22d_native_replay_v1'
S33='aletsch_s33_native_backend_v1/aletsch_s20_candidate_v1/point_deformation.h5'
S34='aletsch_s34_native_release_v1/point_deformation.h5'
OFF='aletsch_fast_audit_20261216-101713-518631/official_reference.h5'
DEMO=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc')

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),rms=float(np.sqrt(np.mean(a*a))),median=float(np.median(a)),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a)))) if a.size else dict(n=0)
def key(p):return tuple(map(int,p))
def lookup(rad):
    keys=list(map(key,rad));req(len(set(keys))==len(keys),'duplicate PS coordinates');return {p:i for i,p in enumerate(keys)}
def dates(d):return np.asarray(d).astype('U8')
def zero(y):return y-y[:,:1]
def wrap(a):return np.angle(np.exp(1j*a))
def design(d,p):
    p=np.asarray(p);req(p.ndim==2 and p.shape[1]==2 and np.all(p>=0) and np.all(p<len(d)) and np.all(p[:,0]<p[:,1]) and len(np.unique(p,axis=0))==len(p),'invalid time edges')
    D=np.eye(len(d))[p[:,1]]-np.eye(len(d))[p[:,0]];req(np.linalg.matrix_rank(D[:,1:])==len(d)-1,'time network disconnected');return D,np.linalg.pinv(D[:,1:])
def rate(d):
    t=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates(d)]);x=(t-t[0]).astype(float)/365.2425;x-=x.mean();return x/(x@x)
def project(u,I,f):return np.column_stack((np.zeros(len(u)),f*(u@I.T)))
def metric(y,w):return dict(los_mm=stat(y),rate_mm_yr=stat(y@w))
def pd(y,p):return y[p[:,1]]-y[p[:,0]]
def columns(ds,i):
    # h5py fancy indexing must be increasing; restore original order.
    i=np.asarray(i,int);u,j=np.unique(i,return_inverse=True);return ds[:,u][:,j].T

def load_product(path,d,rad,dset):
    with h5py.File(path,'r') as h:
        req(np.array_equal(dates(h['dates'][:]),d),'product date mismatch '+str(path));pt=h['radar_xy'][:];m=np.flatnonzero((h['support_type'][:]==0)&h['quality'][:].astype(bool));lk=lookup(pt[m]);out=np.full((len(rad),len(d)),np.nan);sel=np.array([i for i,p in enumerate(rad) if key(p) in lk],int)
        ds=h[dset];req(ds.shape==(len(d),len(pt)),'unexpected product LOS axis '+str(path))
        if len(sel):out[sel]=zero(columns(ds,m[[lk[key(rad[i])] for i in sel]]))
        return out

def load_old(base,d,rad,f):
    root=base/S22;gp=base/'aletsch_s17_geometry_v1/geometry.npz';ob=root/'observations_native.h5';ab=root/'solve/type_0_ab.npz';fin=root/'solve/type_0_final.npz'
    with h5py.File(ob,'r') as h,np.load(ab,allow_pickle=False) as a,np.load(fin,allow_pickle=False) as b,np.load(gp,allow_pickle=False) as g:
        req(h.attrs['phase_orientation']=='master*conj(slave)' and np.array_equal(dates(h['dates'][:]),d),'old dates or phase orientation mismatch');ids=h['point_id'][:];pt=h['radar_xy'][:];p=h['ifg_pairs'][:];D,I=design(d,p);q=a['q'].astype(bool);ix=a['idx'];ref=int(a['ref']);req(len(ix)==len(q) and 0<=ref<len(ix) and q[ref] and np.all(h['support_type'][:][ix]==0),'old solve invalid PS selection');np.testing.assert_array_equal(g['point_id'],ids);req(abs(-float(g['wavelength_m'])*1000/(4*np.pi)-f)<1e-8,'wavelength differs');np.testing.assert_array_equal(b['point_id'],ids[ix]);np.testing.assert_array_equal(b['radar_xy'],pt[ix]);np.testing.assert_array_equal(b['quality'],q);np.testing.assert_array_equal(dates(b['dates']),d)
        lk=lookup(pt[ix]);sel=np.array([i for i,r in enumerate(rad) if key(r) in lk and q[lk[key(r)]]],int);req(len(sel)>1,'no old primary cohort');j=np.array([lk[key(rad[i])] for i in sel]);k=ix[j];jc=np.r_[j,ref];kc=ix[jc];H=g['height_coefficient_rad_per_m'][:,kc].T;u=a['unwrapped'][:,jc].T;dh=a['height'][jc];ap=a['aps'][:,jc].T;h0=h['initial_height_m'][:][kc];np.testing.assert_allclose(a['h'][jc],h0+dh,atol=1e-6,rtol=0)
        total=project(u,I,f);height=project(H*dh[:,None],I,f);aps=project(ap,I,f);series=zero(a['series'][:,jc].T);np.testing.assert_allclose((total-height)-(total-height)[-1],series-series[-1],atol=1e-6,rtol=0)
        # B is local APS + spatial slope correction; C replaces B with shared epoch field where supported.
        B=zero(b['B_los_mm'][:,j].T);C=zero(b['C_los_mm'][:,j].T);np.testing.assert_allclose(B,zero(a['B'][:,j].T),atol=1e-6,rtol=0)
        field=dict(total=total[:-1],height=height[:-1],local_aps=aps[:-1],series=series[:-1],local=series[:-1]-aps[:-1],B=B,C=C)
        result=dict(sel=sel,p=p,D=D,I=I,rad=rad[sel],z=columns(h['raw_complex'],k),u=u[:-1],H=H[:-1],h0=h0[:-1],height_correction=dh[:-1],xy=a['xy'][j],slope_support=b['slope_support'][j].astype(bool),shared_support=b['shared_support'][j].astype(bool),**field)
        for name,x in field.items():req(x.shape==(len(sel),len(d)) and np.isfinite(x).all(),'invalid old stage '+name)
        emit('CHAIN_OLD',matched_ps=len(sel),old_edges=len(p),old_primary=int(q.sum()),old_reference_id=int(ids[ix[ref]]),slope_support=int(result['slope_support'].sum()),shared_support=int(result['shared_support'].sum()),series_identity_max_mm=float(np.max(abs((total-height)-(total-height)[-1]-(series-series[-1])))))
        return result

def official(base,root,d,rad):
    # Verify exact binary point identity and date order against previously verified HDF5 index.
    # Optional: no GAMMA executable needed; algorithm comparator, not geodetic truth.
    index=base/OFF;rr=root/'results';ff=rr/'Aletsch_final_result';paths=[index,rr/'pt',rr/'pmask_multilook',ff/'pt',ff/'pmask_070A',ff/'pdisp_ts2'];out=np.full((len(rad),len(d)),np.nan)
    if not all(p.is_file() for p in paths):
        emit('CHAIN_GAMMA_SKIPPED',missing=[str(p) for p in paths if not p.is_file()]);return out
    with h5py.File(index,'r') as h:
        req(np.array_equal(dates(h['dates'][:]),d),'GAMMA dates mismatch');pt=h['radar_xy'][:];ty=h['support_type'][:];n=len(pt)
    def raw(path,shape,typ):
        req(path.stat().st_size==int(np.prod(shape))*np.dtype(typ).itemsize,'GAMMA file size mismatch '+str(path));return np.memmap(path,mode='r',dtype=typ,shape=shape)
    np.testing.assert_array_equal(raw(rr/'pt',(n,2),'>i4'),pt);np.testing.assert_array_equal(raw(ff/'pt',(n,2),'>i4'),pt);np.testing.assert_array_equal(raw(rr/'pmask_multilook',(n,),'u1'),ty);valid=(ty==0)&(raw(ff/'pmask_070A',(n,),'u1')==1);m=np.flatnonzero(valid);lk=lookup(pt[m]);j=np.array([i for i,p in enumerate(rad) if key(p) in lk],int)
    if len(j):out[j]=zero(np.asarray(raw(ff/'pdisp_ts2',(len(d),n),'>f4')[:,m[[lk[key(rad[i])] for i in j]]].T,float)*1000)
    emit('CHAIN_GAMMA',matched_ps=len(j),source=str(ff/'pdisp_ts2'),note='GAMMA IPTA independent implementation comparator; not ground truth')
    return out

def contribution(terms,target,w):
    s=sum(terms.values());req(np.max(abs(s-target),initial=0)<2e-6,'additive stage identity failed')
    def share(parts,y):
        den=float(np.sum(y*y));return {k:float(np.sum(v*y)/den) for k,v in parts.items()} if den>0 else None
    return dict(terms={k:metric(v,w) for k,v in terms.items()},total=metric(target,w),signed_los_shares=share(terms,target),signed_rate_shares=share({k:v@w for k,v in terms.items()},target@w),identity_max_mm=float(np.max(abs(s-target),initial=0)))

def integer_groups(rad,pairs,delta,edge_dates,tol=.02):
    """Partition each connected pair-cohort by exact integer offset vector.
    The largest equivalence class is a diagnostic gauge, not a truth estimate."""
    n=len(rad);par=np.arange(n)
    def find(a):
        while par[a]!=a:par[a]=par[par[a]];a=par[a]
        return a
    for a,b in pairs:par[find(b)]=find(a)
    comp={}
    for i in np.unique(pairs):comp.setdefault(find(i),[]).append(int(i))
    rows=[];report=[]
    for g in comp.values():
        g=np.asarray(g,int);rel=delta[g]-delta[g[0]];k=np.rint(rel/(2*np.pi)).astype('i8');res=rel-2*np.pi*k;ok=np.max(abs(res),axis=1)<=tol;classes={}
        for j in np.flatnonzero(ok):classes.setdefault(tuple(k[j]),[]).append(int(j))
        if not classes:continue
        ordered=sorted(classes.items(),key=lambda z:(-len(z[1]),z[0]));mode=np.array(ordered[0][0]);major=set(ordered[0][1]);report.append(dict(points=len(g),phase_congruent=int(ok.sum()),classes=[len(v) for _,v in ordered],minority_nodes=int(ok.sum()-len(major))))
        for j in range(len(g)):
            if ok[j] and j in major:continue
            v=k[j]-mode;changed=np.flatnonzero(v);rows.append(dict(radar_x=int(rad[g[j],0]),radar_y=int(rad[g[j],1]),phase_congruent=bool(ok[j]),max_remainder_rad=float(np.max(abs(res[j]))),nonzero_edges=int(len(changed)) if ok[j] else None,edge_changes=';'.join(f'{edge_dates[e]}:{v[e]:+d}' for e in changed) if ok[j] else ''))
    return report,rows

def selftest():
    d=np.array(['20200101','20200113','20200125']);p=np.array([[0,1],[0,2],[1,2]]);D,I=design(d,p);w=rate(d);f=-4.4;y=np.array([[0.,2.,3.],[0,4,8],[0,1,5],[0,2,7]]);np.testing.assert_allclose(project(y@D.T/f,I,f),y,atol=1e-12);pairs=np.array([[0,1],[0,2],[1,2],[2,3]]);delta=np.zeros((4,3));delta[3]=[2*np.pi,2*np.pi,0];g,r=integer_groups(np.arange(8).reshape(4,2),pairs,delta,['a','b','c']);req(g[0]['classes']==[3,1] and len(r)==1 and r[0]['nonzero_edges']==2,'integer class detection');g2,r2=integer_groups(np.arange(8).reshape(4,2),pairs,delta+np.array([.3,-.4,.8]),['a','b','c']);req(g==g2 and r2[0]['nonzero_edges']==2,'gauge invariance');t=pd(y,pairs);m=contribution({'a':.3*t,'b':.7*t},t,w);req(m['identity_max_mm']<1e-12,'stage accounting');emit('CHAIN_SELFTEST',passed=True,checks=['time network projection','integer equivalence class and gauge','exact additive stage identity'])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=BASE);ap.add_argument('--demo-root',type=Path,default=DEMO);ap.add_argument('--out',type=Path);ap.add_argument('--selftest',action='store_true');a=ap.parse_args();selftest()
    if a.selftest:return
    b=a.base;out=a.out or b/('pystamps_precision_chain_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();start=time.monotonic()
    with np.load(b/REPLAY/'both_fixed_pairs.npz',allow_pickle=False) as q,np.load(b/REPLAY/'s48_stage_replay.npz',allow_pickle=False) as s:
        d=dates(q['dates']);rad=q['radar_xy'];pairs=q['pair_indices'];w=rate(d);f=float(s['f']);req(np.array_equal(dates(s['d']),d),'S48 dates mismatch');lk=lookup(s['rad']);i=np.array([lk[key(r)] for r in rad]);S={k:zero(q[k]) for k in ('s34_los_mm','s48_iterated_total_mm','s48_height_mm','s48_aps_mm','s48_corrected_mm','direct_total_los_mm','linked_total_los_mm')};n=len(rad);req(np.all(pairs>=0) and np.all(pairs<n),'pair indices');np.testing.assert_allclose(S['s48_iterated_total_mm']-S['s48_height_mm']-S['s48_aps_mm'],S['s48_corrected_mm'],atol=1e-7,rtol=0)
        new={k:s[k][i] for k in ('unwrapped_iter','height_coefficient','initial_height_m','raw_complex')};pn=s['p'];Dn,_=design(d,pn)
    old=load_old(b,d,rad,f);sel=old['sel'];s33=load_product(b/S33,d,rad,'local/los_mm');s34=load_product(b/S34,d,rad,'los_mm');ok=np.zeros(n,bool);ok[sel]=True;ok &= np.isfinite(s33).all(1)&np.isfinite(s34).all(1);np.testing.assert_allclose(s34[ok],S['s34_los_mm'][ok],atol=1e-7,rtol=0);p0=pairs[ok[pairs].all(1)];req(len(p0)>0,'no common historical point pairs');emit('CHAIN_COHORT',original_points=n,original_pairs=len(pairs),matched_points=int(ok.sum()),used_points=int(len(np.unique(p0))),fixed_pairs=len(p0),policy='only original fixed pairs with every stage available; no refit or new pair')
    # Expand old stages to original row order, leave missing values explicitly NaN.
    O={}
    for name in ('total','height','local_aps','series','local','B','C'):
        O[name]=np.full((n,len(d)),np.nan);O[name][sel]=old[name]
    y48=S['s48_corrected_mm'];t48=S['s48_iterated_total_mm'];h48=S['s48_height_mm'];a48=S['s48_aps_mm'];P=lambda y:pd(y,p0)
    terms={'total_inversion_S48_minus_S22D':P(t48-O['total']),'differential_height_removed':P(O['height']-h48),'differential_local_APS_removed':P(O['local_aps']-a48),'S22D_B_spatial_slope_removal':P(O['local']-O['B']),'S22D_C_shared_field_replacement':P(O['B']-O['C']),'S33_arc_GLS_after_C':P(O['C']-s33),'S34_export_after_S33':P(s33-s34)}
    rep=contribution(terms,P(y48-s34),w);emit('CHAIN_ATTRIBUTION',**rep,note='signed contributions include cross terms; B slope and C replacement are different estimators, not necessarily physical atmospheric signals')
    stages={'R3_total':S['linked_total_los_mm'],'S48_total':t48,'S48_corrected':y48,'S22D_total':O['total'],'S22D_after_height':O['series'],'S22D_local_APS':O['local'],'S22D_B':O['B'],'S22D_C':O['C'],'S33_local':s33,'S34':s34}
    # Report shape of historical slope term: compare against its own linear projection.
    t=np.array([np.datetime64(x[:4]+'-'+x[4:6]+'-'+x[6:]) for x in d]);t=(t-t[0]).astype(float)/365.2425;bs=terms['S22D_B_spatial_slope_removal'];emit('CHAIN_SLOPE',slope_rate=stat(bs@w),nonlinear_remainder_mm=stat(bs-(bs@w)[:,None]*t),shared_replacement=metric(terms['S22D_C_shared_field_replacement'],w))
    # Genuine edge-level comparison, normalize the deterministic DEM difference and use common IFG axes.
    oldmap={tuple(x):j for j,x in enumerate(old['p'])};newmap={tuple(x):j for j,x in enumerate(pn)};common=sorted(set(oldmap)&set(newmap));ia=np.array([newmap[x] for x in common]);ib=np.array([oldmap[x] for x in common]);cp=np.array(common,int);Dc,Ic=design(d,cp);j=np.flatnonzero(ok);oldix={int(x):k for k,x in enumerate(sel)};o=np.array([oldix[int(x)] for x in j]);Hn=new['height_coefficient'][np.ix_(j,ia)];Ho=old['H'][np.ix_(o,ib)];dh=new['initial_height_m'][j]-old['h0'][o];pred=-.5*(Hn+Ho)*dh[:,None];rawdiff=np.angle(new['raw_complex'][np.ix_(j,ia)]*old['z'][np.ix_(o,ib)].conj());delta=pred+wrap(rawdiff-pred);u48=new['unwrapped_iter'][np.ix_(j,ia)];u22=old['u'][np.ix_(o,ib)];# expand only common stage nodes
    rawfull=np.full((n,len(ia)),np.nan);rawfull[j]=delta-pred;U48=np.full_like(rawfull,np.nan);U22=np.full_like(rawfull,np.nan);U48[j]=u48;U22[j]=u22;geom=np.full_like(rawfull,np.nan);geom[j]=delta;pr=P(rawfull);ed=P(U48-U22-geom);ki=np.rint(ed/(2*np.pi));re=ed-ki*2*np.pi;cert=(np.max(abs(pr),axis=1)<=.05)&(np.max(abs(re),axis=1)<=.02);emit('CHAIN_COMMON_EDGES',edges=len(common),old_edges=len(old['p']),new_edges=len(pn),height_difference_m=stat(dh),phase_after_geometry_rad=stat(pr),branch_remainder_rad=stat(re),geometry_and_phase_certified_pairs=int(cert.sum()),certified_different_integer_pairs=int(np.any(ki[cert]!=0,axis=1).sum()),common_network_total_difference=metric(project(P(U48-U22),Ic,f),w),common_network_geometry_effect=metric(project(P(geom),Ic,f),w),note='same old/new raw edge geometry checked; no integer truth label')
    # R3/S48 disagreement from stored genuine total phase and S48 unwrapped edges, on the full original pair cohort.
    e=S['linked_total_los_mm']@Dn.T/f-new['unwrapped_iter'];edge_names=[str(d[x])+'_'+str(d[y]) for x,y in pn];cls,rows=integer_groups(rad,pairs,e,edge_names);emit('CHAIN_INTEGER_NODES',groups=cls,minority_or_noncongruent_rows=len(rows),note='largest equivalent integer class is only a comparison gauge; not automatically fixed')
    with (out/'integer_disagreement_nodes.csv').open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=['radar_x','radar_y','phase_congruent','max_remainder_rad','nonzero_edges','edge_changes']);wr.writeheader();wr.writerows(rows)
    # Optional official comparison, always same physical point pairs across every stage.
    gamma=official(b,a.demo_root,d,rad);m=ok&np.isfinite(gamma).all(1);pg=pairs[m[pairs].all(1)];gamma_report={}
    if len(pg):
        gamma_report={name:metric(pd(y-gamma,pg),w) for name,y in stages.items()};emit('CHAIN_GAMMA_STAGES',points=int(len(np.unique(pg))),pairs=len(pg),stages=gamma_report,note='no stage selected using comparator; all results on same PS pair cohort')
    np.savez_compressed(out/'fixed_chain.npz',dates=d,radar_xy=rad,pairs=p0,gamma_pairs=pg,**stages,**{'term_'+k:v for k,v in terms.items()});summary=dict(status='historical_chain_attribution_only',cohort_points=int(ok.sum()),pairs=len(p0),attribution=rep,gamma_stages=gamma_report,integer_groups=cls,seconds=time.monotonic()-start,raster_read_calls=0,production_solver_changed=False,publication_allowed=False);(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('CHAIN_DONE',output=str(out),seconds=summary['seconds'],status=summary['status'],raster_read_calls=0)

if __name__=='__main__':main()
