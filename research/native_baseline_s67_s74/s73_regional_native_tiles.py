#!/usr/bin/env python3
"""S73: resumable targeted native PS/SHP/EMI observation preparation.
One bounded continuous window read per acquisition and tile. No deformation
reference or GNSS used, no spatial integer estimation or production promotion.
Requires earlier local S69/S72 scripts and installed native PS/DS/orbit modules.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ.setdefault(k,'2')
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
from s69_native_ds_densification import parse,direct,split_support,stat,req,emit,WAVE,BASE,RSLC
from s72_bridge_gap_audit import Graph,temporal_bottleneck
PLAN='hengshui_s72_gap_audit_20261218_091920'
SCOUT='hengshui_s71_bridge_scout_20261218_085918'
OUT='hengshui_s73_regional_tiles_v1'

def load(p,*keys):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in (keys or z.files)}

def atomic_npz(p,**d):
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**d);os.replace(tmp,p)

def atomic_json(p,d):
    tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));os.replace(tmp,p)

def split_stats(a,b,tr):
    """Opposite-look wrapped comparison only; strong edges in both sets."""
    ok=np.isfinite(a)&np.isfinite(b)&(abs(a)>=.35)&(abs(b)>=.35)&(~tr)[None,:]
    r=np.where(ok,np.angle(a*b.conj()),0.);n=ok.sum(1)
    rms=np.sqrt(np.divide(np.sum(r*r,axis=1),n,out=np.full(len(n),np.nan),where=n>0));return rms,n

def screen(ca,cb,ea,eb,va,vb,sa,sb,ha,hb,pairs,tr,T):
    """Keep nested quality tiers; no physical ambiguity certification."""
    E=len(pairs);N=len(ca);req(ca.shape==cb.shape==ea.shape==eb.shape==(N,E),'edge shape mismatch')
    finite=np.isfinite(ca).all(1)&np.isfinite(cb).all(1)&(abs(ca)>0).all(1)&(abs(cb)>0).all(1)
    base=finite&(np.median(abs(ca),axis=1)>=.35)&(np.median(abs(cb),axis=1)>=.35)&(ha*50<=.3)&(hb*50<=.3)
    ta=temporal_bottleneck(pairs[tr],abs(ca[:,tr]).T,T);tb=temporal_bottleneck(pairs[tr],abs(cb[:,tr]).T,T)
    na=(abs(ca[:,tr])>=.35).sum(1);nb=(abs(cb[:,tr])>=.35).sum(1)
    temporal=(ta>=.35)&(tb>=.35)&(na>=T-1+20)&(nb>=T-1+20)
    s,n=split_stats(ca,cb,tr);a,an=split_stats(ea,cb,tr);b,bn=split_stats(eb,ca,tr)
    # EMI uses all acquisitions, so these are cross-support checks, NOT
    # independent temporal prediction. Use the actual observed coherence to
    # decide eligible edges in EMI comparisons (EMI phasors have unit modulus).
    # ea and eb are masked before this call on low coherence in own support.
    em=va&vb&(sa>=.55)&(sb>=.55)&(an>=20)&(bn>=20)&(a<=.45)&(b<=.45)
    cross=base&(n>=20)&(s<=.45)&em
    return dict(direct_eligible=base,temporal_eligible=base&temporal,cross_support_eligible=cross,strict_eligible=cross&temporal,temporal_bottleneck_a=ta,temporal_bottleneck_b=tb,strong_train_a=na,strong_train_b=nb,split_holdout_rms=s,split_holdout_n=n,emi_a_vs_b_rms=a,emi_b_vs_a_rms=b,emi_a_vs_b_n=an,emi_b_vs_a_n=bn)

def cell_reps(x,rank,cell=50.):
    """One deterministic highest-ranked scout per metric cell. For graph only."""
    if not len(x):return np.empty(0,int)
    k=np.floor(x/cell).astype(np.int64);order=np.lexsort((np.arange(len(x)),-rank,k[:,1],k[:,0]));q=k[order];return order[np.r_[True,np.any(q[1:]!=q[:-1],axis=1)]]

def tile_centers(x,y,w,h):
    # Globally aligned center lattice, 29 x 15 pixel halo. 8 range x 4 azimuth stride.
    xx=np.arange(((x+14+7)//8)*8,x+w-14,8)-x;yy=np.arange(((y+7+3)//4)*4,y+h-7,4)-y
    Y,X=np.meshgrid(yy,xx,indexing='ij');return np.column_stack((Y.ravel(),X.ravel())).astype(int)

def process_tile(win,readers,pars,orbs,scene,dem,dates,pairs,tr,wave,device,batch,geo,utm,fast,o,RasterWindow,amplitude_dispersion,amplitude_power,support,BatchEMI):
    x,y,w,h=win;T=len(dates);A=np.eye(T)[pairs[:,1]]-np.eye(T)[pairs[:,0]];t0=time.monotonic()
    rw=RasterWindow(*win);z=np.stack([r.read(rw) for r in readers]).astype('c8',copy=False);read_s=time.monotonic()-t0
    adi,amp,gain,complete=amplitude_dispersion(z);ps=(np.isfinite(adi)&(adi<=.32)&complete).ravel();pidx=np.flatnonzero(ps)
    pts=tile_centers(x,y,w,h);idx,mask=support(amplitude_power(z),pts,T,half=(7,14),alpha=.001);ma,mb=split_support(idx,mask,w,ps);center=pts[:,0]*w+pts[:,1];good=(ma.sum(1)>=40)&(mb.sum(1)>=40)&~ps[center];ncent=len(pts);idx=idx[good];ma=ma[good];mb=mb[good];center=center[good]
    yy,xx=np.indices((h,w));pt=np.column_stack((xx.ravel()+x,yy.ravel()+y));he=np.asarray(dem[y:y+h,x:x+w],float).ravel();req(np.isfinite(he).all() and np.all((he>-500)&(he<3000)),'invalid DEM tile');J=np.empty((T,len(pt)),float);metric=np.empty((len(pt),2));diag=[];flat=z.reshape(T,-1);ts=time.monotonic();near=o.scalar(pars[0],'near_range_slc');dr=o.scalar(pars[0],'range_pixel_spacing');err=0.
    for i in range(0,len(pt),4096):
        j=min(i+4096,len(pt));p=pt[i:j].astype(float);hh=he[i:j];r,xyz,_=fast.sim_points(p,hh,pars,orbs,0,scene,'poly8',diagnostics=diag);rp,_,_=fast.sim_points(p,hh+1,pars,orbs,0,scene,'poly8',diagnostics=diag);rm,_,_=fast.sim_points(p,hh-1,pars,orbs,0,scene,'poly8',diagnostics=diag);err=max(err,float(np.max(abs(r[0]-near-dr*p[:,0]))));flat[:,i:j]*=np.exp(1j*4*np.pi/wave*(r[1:]-r[:1])).astype('c8');J[:,i:j]=(4*np.pi/wave)*((rp[1:]-rm[1:])-(rp[1:2]-rm[1:2]))/2;lon,lat,_=geo.transform(*xyz.T);metric[i:j]=np.column_stack(utm.transform(lon,lat))
    req(err<.003 and np.isfinite(metric).all(),'native geometry failure');geom_s=time.monotonic()-ts
    pz=flat[:,pidx].T.astype('c8');pz/=abs(pz);u,v=pairs.T
    data=dict(window=np.array(win),dates=dates,pairs=pairs,train_mask=tr,wavelength_m=wave,ps_radar_xy=pt[pidx],ps_utm=metric[pidx],ps_adi=adi.ravel()[pidx],ps_initial_height=he[pidx],ps_phase=pz,ps_edge=pz[:,u]*pz[:,v].conj(),ps_height_coefficient=J[:,pidx].T@A.T,ds_radar_xy=pt[center],ds_utm=metric[center],ds_look_indices=idx,ds_look_mask_a=ma,ds_look_mask_b=mb,ds_looks_a=ma.sum(1),ds_looks_b=mb.sum(1))
    ts=time.monotonic();N=len(center)
    if N:
        ca,ja,ha,spa=direct(z,idx,ma,pairs,J,he,batch);cb,jb,hb,spb=direct(z,idx,mb,pairs,J,he,batch)
        pa,la,va,ga,sa=BatchEMI(reference=0,regularization=.1,min_looks=40,device=device).run(z,idx,ma,batch=batch);pb,lb,vb,gb,sb=BatchEMI(reference=0,regularization=.1,min_looks=40,device=device).run(z,idx,mb,batch=batch)
        ea=pa[:,u]*pa[:,v].conj();eb=pb[:,u]*pb[:,v].conj();sc=screen(ca,cb,np.where(abs(ca)>=.35,ea,np.nan+1j*np.nan),np.where(abs(cb)>=.35,eb,np.nan+1j*np.nan),va,vb,sa,sb,spa,spb,pairs,tr,T)
        data.update(ds_direct_a=ca,ds_direct_b=cb,ds_emi_phase_a=pa,ds_emi_phase_b=pb,ds_emi_valid_a=va,ds_emi_valid_b=vb,ds_emi_score_a=sa,ds_emi_score_b=sb,ds_emi_gap_a=ga,ds_emi_gap_b=gb,ds_initial_height_a=ha,ds_initial_height_b=hb,ds_height_coefficient_a=ja@A.T,ds_height_coefficient_b=jb@A.T,ds_geometry_bound_a=spa*50,ds_geometry_bound_b=spb*50,**sc)
    else:
        for k in ('direct_eligible','temporal_eligible','cross_support_eligible','strict_eligible'):data[k]=np.zeros(0,bool)
        for k in ('ds_direct_a','ds_direct_b'):data[k]=np.empty((0,len(pairs)),'c8')
        for k in ('ds_emi_phase_a','ds_emi_phase_b'):data[k]=np.empty((0,T),'c8')
        for k in ('ds_height_coefficient_a','ds_height_coefficient_b'):data[k]=np.empty((0,len(pairs)),float)
        for k in ('ds_emi_valid_a','ds_emi_valid_b'):data[k]=np.empty(0,bool)
        for k in ('split_holdout_rms','ds_emi_score_a','ds_emi_score_b','ds_emi_gap_a','ds_emi_gap_b','ds_initial_height_a','ds_initial_height_b','ds_geometry_bound_a','ds_geometry_bound_b','temporal_bottleneck_a','temporal_bottleneck_b','emi_a_vs_b_rms','emi_b_vs_a_rms'):data[k]=np.empty(0,float)
        for k in ('strong_train_a','strong_train_b','split_holdout_n','emi_a_vs_b_n','emi_b_vs_a_n'):data[k]=np.empty(0,int)
    rep=dict(ps=len(pidx),ds_centers=ncent,split_support=N,direct=int(data['direct_eligible'].sum()),temporal=int(data['temporal_eligible'].sum()),cross_support=int(data['cross_support_eligible'].sum()),strict=int(data['strict_eligible'].sum()),split_holdout_rad=stat(data['split_holdout_rms']),read_seconds=read_s,geometry_seconds=geom_s,ds_seconds=time.monotonic()-ts,geometry_fallbacks=sum(int(q['fallback']) for q in diag),range_error_m=err)
    return data,rep

def graph_report(paths,plan,scout,out):
    # Graph-only spatial thinning, retain fixed endpoints and original scout
    # nodes unchanged. Each tier chooses its own highest-quality cell reps.
    g=load(plan/'gap_diagnostics.npz','graph_radar_xy','graph_utm','graph_site','original_eligible','temporal_eligible');site=g['graph_site'];a=site>0;na=int(a.sum());req(np.all(a[:na]) and not a[na:].any(),'unexpected endpoint order');old=np.r_[np.ones(na,bool),g['original_eligible']];req(len(old)==len(site),'scout layout');p=load(scout/'corridor_plan.npz','endpoint_anchor_radar_xy','endpoint_anchor_utm','endpoint_anchor_site');np.testing.assert_array_equal(g['graph_radar_xy'][a],p['endpoint_anchor_radar_xy']);np.testing.assert_allclose(g['graph_utm'][a],p['endpoint_anchor_utm'],atol=1e-6)
    arrays=[]
    for i,path in enumerate(paths):
        z=load(path,'ps_radar_xy','ps_utm','ps_adi','ds_radar_xy','ds_utm','direct_eligible','temporal_eligible','cross_support_eligible','strict_eligible','split_holdout_rms','ds_emi_score_a','ds_emi_score_b');np0=len(z['ps_utm']);nd=len(z['ds_utm']);rank=np.r_[1.5-z['ps_adi'],np.nan_to_num(np.minimum(z['ds_emi_score_a'],z['ds_emi_score_b']),nan=-1.)];arrays.append(dict(x=np.vstack((z['ps_utm'],z['ds_utm'])),radar=np.vstack((z['ps_radar_xy'],z['ds_radar_xy'])),rank=rank,kind=np.r_[np.zeros(np0,int),np.ones(nd,int)],tile=np.full(np0+nd,i+1,int),index=np.r_[np.arange(np0),np.arange(nd)],**{k:np.r_[np.ones(np0,bool),z[k]] for k in ('direct_eligible','temporal_eligible','cross_support_eligible','strict_eligible')}))
    if not arrays:return {}
    for path in out.glob('route_*_200m.csv'):path.unlink()
    q={k:np.concatenate([x[k] for x in arrays],axis=0) for k in arrays[0]};reports={}
    for name,mask,withold in [('dense_ps',q['kind']==0,False),('dense_direct',q['direct_eligible'],False),('dense_cross_support',q['cross_support_eligible'],False),('dense_strict',q['strict_eligible'],False),('direct_plus_scout',q['direct_eligible'],True),('cross_support_plus_scout',q['cross_support_eligible'],True),('strict_plus_scout',q['strict_eligible'],True)]:
        k=np.flatnonzero(mask);k=k[cell_reps(q['x'][k],q['rank'][k])];use=old if withold else a;x=np.vstack((g['graph_utm'][use],q['x'][k]));rad=np.vstack((g['graph_radar_xy'][use],q['radar'][k]));ss=np.r_[site[use],np.zeros(len(k),int)];gg=Graph(x,ss,600.);allm=np.ones(len(x),bool);row={};nn=int(use.sum());tile=np.r_[np.zeros(nn,int),q['tile'][k]];ix=np.r_[np.flatnonzero(use),q['index'][k]];kind=np.r_[np.full(nn,-1,int),q['kind'][k]]
        for r in (100.,200.,350.,600.):
            route,nr=gg.route(allm,r);row[str(int(r))]=dict(connected=bool(len(route)),reachable=nr,nodes=len(x),route_nodes=len(route))
            if r==200 and len(route):
                with (out/('route_'+name+'_200m.csv')).open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['order','radar_x','radar_y','utm_e','utm_n','site','tile','kind','index']);w.writerows([j,*rad[i],*x[i],ss[i],tile[i],kind[i],ix[i]] for j,i in enumerate(route))
        emit('S73_GRAPH',mode=name,dense_nodes=len(k),old_scout_included=withold,radii=row);reports[name]=row
    return reports

def selftest():
    T=25;p=np.array([(i,j) for i in range(T) for j in range(i+1,min(i+4,T))]);tr=p[:,1]-p[:,0]!=2;ph=np.exp(1j*np.arange(T)*.2);c=(ph[p[:,0]]*ph[p[:,1]].conj())[None,:]*.8;a=np.r_[c,c];b=a.copy();b[1,~tr]*=np.exp(1j*.9);e=a/abs(a);f=b/abs(b);q=screen(a,b,e,f,np.ones(2,bool),np.ones(2,bool),np.ones(2),np.ones(2),np.zeros(2),np.zeros(2),p,tr,T);req(q['strict_eligible'].tolist()==[True,False],'split-screen failure');req(q['temporal_eligible'].all(),'connected training support');bb=b.copy();bb[:,(p[:,0]==0)|(p[:,1]==0)]=.1;z=screen(a,bb,e,f,np.ones(2,bool),np.ones(2,bool),np.ones(2),np.ones(2),np.zeros(2),np.zeros(2),p,tr,T);req(not z['temporal_eligible'].any(),'disconnected temporal graph accepted');x=np.array([[0,0],[1,1],[52,0]]);np.testing.assert_array_equal(cell_reps(x,np.array([0.,1.,0.])),[1,2]);pts=tile_centers(17480,8552,320,128);req(np.all(pts>=np.array([7,14])) and np.all(pts+np.array([7,14])<np.array([128,320])),'invalid halo');req(np.all((pts[:,0]+8552)%4==0) and np.all((pts[:,1]+17480)%8==0),'global lattice');emit('S73_SELFTEST',passed=True,checks=['split-look phase disagreement','temporal support','isolated epoch rejection','metric representative selection','global lattice and halo'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--plan',type=Path);p.add_argument('--scout',type=Path);p.add_argument('--out',type=Path);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--dem',type=Path);p.add_argument('--device',choices=['cpu','gpu'],default='cpu');p.add_argument('--batch',type=int,default=32);p.add_argument('--limit-tiles',type=int);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    from pyproj import Transformer
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ps import amplitude_dispersion
    from pystamps.scatterers.native_ds import amplitude_power,support,BatchEMI
    plan=a.plan or a.base/PLAN;scout=a.scout or a.base/SCOUT;out=a.out or a.base/OUT;dp=a.dem or a.base/'20210111_fullres.hgt';req(not (plan/'INCOMPLETE').exists() and not (scout/'INCOMPLETE').exists(),'unfinished source');req(8<=a.batch<=128,'batch out of range');rows=list(csv.DictReader((plan/'priority_tiles.csv').open()));wins=[tuple(int(r[k]) for k in ('x','y','width','height')) for r in rows];req(len(wins)==42 and len(set(wins))==42 and all(w==320 and h==128 for x,y,w,h in wins),'unexpected S72 tile plan');q=load(scout/'corridor_plan.npz','dates','pairs','reference');d=q['dates'].astype('U8');pairs=q['pairs'].astype(int);ref=str(q['reference'].item());tr=pairs[:,1]-pairs[:,0]!=2;req(len(d)==84 and len(pairs)==246 and tr.sum()==164 and ref=='20210111','unexpected observation contract');g=load(plan/'gap_diagnostics.npz','dates','pairs');np.testing.assert_array_equal(g['dates'],d);np.testing.assert_array_equal(g['pairs'],pairs)
    pars=[parse(a.rslc_dir/(s+'.rslc.par')) for s in [ref,*d.tolist()]];p0=pars[0];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));wave=o.C/o.scalar(p0,'radar_frequency');req(abs(wave-WAVE)<1e-8 and dp.stat().st_size==4*int(np.prod(shape)),'geometry contract');req(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 and q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'incompatible acquisition geometry');readers=[GammaRasterReader.open(a.rslc_dir/(s+'.rslc'),parameter_file=a.rslc_dir/(s+'.rslc.par')) for s in d];req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC shape');dem=np.memmap(dp,mode='r',dtype='>f4',shape=shape);orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);geo=Transformer.from_crs(4978,4979,always_xy=True);utm=Transformer.from_crs(4326,32650,always_xy=True)
    import inspect
    files=[Path(inspect.getfile(m)) for m in (o,fast,GammaRasterReader,amplitude_dispersion,amplitude_power,BatchEMI)]+[dp,plan/'priority_tiles.csv',plan/'gap_diagnostics.npz',scout/'corridor_plan.npz',Path(__file__),Path(__import__('s69_native_ds_densification').__file__),Path(__import__('s72_bridge_gap_audit').__file__)]+[a.rslc_dir/(s+ext) for s in [ref,*d.tolist()] for ext in ('.rslc','.rslc.par')];manifest=dict(version=1,device=a.device,batch=a.batch,dates=d.tolist(),windows=[list(x) for x in wins],files={str(f.resolve()):[f.stat().st_size,f.stat().st_mtime_ns] for f in files});manifest_path=out/'manifest.json'
    if out.exists():req(manifest_path.is_file() and json.loads(manifest_path.read_text())==manifest,'resume manifest mismatch; choose new --out')
    else:out.mkdir(parents=True);atomic_json(manifest_path,manifest)
    (out/'INCOMPLETE').touch();start=time.monotonic();nrun=0;limit=len(wins) if a.limit_tiles is None else a.limit_tiles;req(1<=limit<=len(wins),'invalid limit');paths=[];reports=[];emit('S73_INPUT',tiles=len(wins),limit_tiles=limit,dates=len(d),planned_pixels=sum(w*h for x,y,w,h in wins),device=a.device,output=str(out))
    for i,win in enumerate(wins[:limit],1):
        f=out/f'tile_{i:03}.npz';j=f.with_suffix('.json');paths.append(f)
        if f.is_file() and j.is_file():
            z=load(f,'window','dates','pairs');np.testing.assert_array_equal(z['window'],win);np.testing.assert_array_equal(z['dates'],d);np.testing.assert_array_equal(z['pairs'],pairs);rep=json.loads(j.read_text());emit('S73_REUSE',tile=i,**rep)
        else:
            data,rep=process_tile(win,readers,pars,orbs,scene,dem,d,pairs,tr,wave,a.device,a.batch,geo,utm,fast,o,RasterWindow,amplitude_dispersion,amplitude_power,support,BatchEMI);atomic_npz(f,**data);atomic_json(j,rep);nrun+=1;emit('S73_TILE',tile=i,window=list(win),**rep);del data
        reports.append(rep)
    graphs=graph_report(paths,plan,scout,out);total={k:sum(r[k] for r in reports) for k in ('ps','ds_centers','split_support','direct','temporal','cross_support','strict')};full=limit==len(wins);status='complete_observation_candidates' if full else 'partial_observation_candidates';summary=dict(status=status,tiles_completed=limit,tiles_total=len(wins),new_tile_reads=nrun,read_calls=nrun*len(d),seconds=time.monotonic()-start,counts_before_overlap_dedup=total,graphs=graphs,limitations=['geometry paths only; no integer or deformation validation','50m graph reps and overlapping tile/support samples not independent','split-look and EMI screens use shared acquisitions; no GNSS','dense tile DS supports may span several deformation regimes']);atomic_json(out/'summary.json',summary)
    if full:(out/'INCOMPLETE').unlink()
    emit('S73_DONE',output=str(out),**summary)
if __name__=='__main__':main()
