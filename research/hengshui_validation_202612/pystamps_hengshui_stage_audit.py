#!/usr/bin/env python3
"""Hengshui expanded, stage-visualized R3 baseline. No solver changes or GNSS tuning.
Reuse verified S73 tiles; add continuous station neighbourhoods, retain independent datums.
All outputs candidate only. One command, resumable tiles and completed stages.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(k,'1')
import argparse,csv,hashlib,inspect,json,sys,time,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree
BASE=Path('/home/s/software/pystamps-v2-validation');REPO=Path('/home/s/software/pystamps-gamma-v2');RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc');GACOS=Path('/mnt/g/hengshui-gamma/sbas/dolphin/mintpy/GACOS')
SITES=np.array([[115.549,37.997],[115.735,37.494]])
NAMES=['HS01','HS02']; OLD_WINDOWS=[(17326,8871,320,128),(18826,4723,320,128)]
def require(c,m):
    if not c:raise RuntimeError(m)
def emit(k,**v):print('['+k+'] '+json.dumps(v,allow_nan=False),flush=True)
def atomic_json(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));os.replace(t,p)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def fingerprint(p):return [p.stat().st_size,p.stat().st_mtime_ns]
def dt(d):return np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in np.asarray(d).astype('U8')])
def rate(d,y):
    t=(dt(d)-dt(d)[0]).astype(float)/365.2425;w=t-t.mean();return np.asarray(y)@(w/(w@w))
def stats(y):
    a=np.asarray(y,float);a=a[np.isfinite(a)];return dict(n=int(a.size),rms=float(np.sqrt(np.mean(a*a))),median=float(np.median(a)),p95_abs=float(np.quantile(abs(a),.95))) if a.size else dict(n=0)
def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig);emit('STAGE_FIGURE',file=str(path))
def station_mark(ax,sites):
    for name,p in zip(NAMES,sites):
        ax.plot(*p,'k*',ms=9);ax.annotate(name,p,xytext=(4,4),textcoords='offset points',fontsize=8)
def spatial(ax,xy,vals,title,sites=None,cmap='viridis',limits=None,unit=''):
    xy=np.asarray(xy);vals=np.asarray(vals);m=np.isfinite(vals)&np.isfinite(xy).all(1)
    if m.any():
        kw={} if limits is None else dict(vmin=limits[0],vmax=limits[1]);s=ax.scatter(xy[m,0]/1000,xy[m,1]/1000,c=vals[m],s=3,cmap=cmap,linewidths=0,**kw);ax.figure.colorbar(s,ax=ax,shrink=.8,label=unit)
    else:ax.text(.5,.5,'No valid observations',ha='center',transform=ax.transAxes)
    if sites is not None:station_mark(ax,sites/1000)
    ax.set(title=title,xlabel='UTM easting (km)',ylabel='UTM northing (km)');ax.set_aspect('equal',adjustable='datalim')
def mapfig(out,name,xy,fields,sites):
    fig,aa=plt.subplots(1,len(fields),figsize=(5*len(fields),7),squeeze=False)
    for ax,(v,title,cmap,limits,unit) in zip(aa[0],fields):spatial(ax,xy,v,title,sites,cmap,limits,unit)
    save(fig,out/name)
def geometry_plan(a,out):
    from pystamps.measurement.native_project import windows,RadarDEM
    from pystamps.measurement.native_frontend import parse
    from pystamps.measurement.model import Axis
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.core import RasterWindow
    from pyproj import Transformer
    from pystamps.scatterers.native_ps import amplitude_dispersion
    from pystamps.scatterers.native_ds import amplitude_power,support,BatchEMI
    old=a.base/'hengshui_s73_regional_tiles_v1';m=json.loads((old/'manifest.json').read_text());s=json.loads((old/'summary.json').read_text());require(s['tiles_completed']==42 and not (old/'INCOMPLETE').exists(),'S73 cache incomplete')
    paths=[old/f'tile_{i:03}.npz' for i in range(1,43)];require(all(p.is_file() for p in paths),'missing S73 tiles')
    d=np.asarray(m['dates'],dtype='U8');p=np.array([(i,j) for i in range(len(d)) for j in range(i+1,min(i+4,len(d)))]);tr=p[:,1]-p[:,0]!=2;ref='20210111';demfile=a.base/'20210111_fullres.hgt';rslc=a.rslc_dir
    require(len(d)==84 and d[0]=='20180103' and d[-1]=='20201230' and len(p)==246,'unexpected historical acquisition axis')
    rawfiles=[demfile]+[rslc/(s+ext) for s in sorted(set([ref,*d.tolist()])) for ext in ('.rslc','.rslc.par')]
    for f in rawfiles:require(m['files'].get(str(f.resolve()))==fingerprint(f),'S73 source fingerprint mismatch: '+str(f))
    pars=[parse(rslc/(s+'.rslc.par')) for s in [ref,*d.tolist()]];p0=pars[0];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));wave=o.C/o.scalar(p0,'radar_frequency');ax=Axis(d,p,tr,wave);dem=RadarDEM(demfile,shape,[1,1]);orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.)
    readers=[GammaRasterReader.open(rslc/(s+'.rslc'),parameter_file=rslc/(s+'.rslc.par')) for s in d];require(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC shape/dtype mismatch')
    require(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 and q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'incompatible acquisition geometry')
    geo=Transformer.from_crs(4978,4979,always_xy=True);utm=Transformer.from_crs(4326,32650,always_xy=True);sites=np.column_stack(utm.transform(*SITES.T));oldwins=[tuple(w) for w in m['windows']];regions=[]
    for x,y,w,h in OLD_WINDOWS:
        ww,hh=a.width,a.height;xx=max(0,min(shape[1]-ww,x+w//2-ww//2));yy=max(0,min(shape[0]-hh,y+h//2-hh//2));regions.append((xx,yy,ww,hh))
    wins=sorted(set(w for reg in regions for w in windows(reg))-set(oldwins));require(len(wins)<=a.max_new_tiles,'expanded tile budget exceeded')
    for w in wins:RasterWindow(*w).validate(shape)
    from pystamps.measurement import native_project,native_frontend,solver,integer_graph,joint,precision_backend,physical_validation
    modules=[native_project,native_frontend,solver,integer_graph,joint,precision_backend,physical_validation,o,fast,GammaRasterReader,amplitude_dispersion,amplitude_power,BatchEMI];hashes={str(Path(inspect.getfile(m)).resolve()):hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest() for m in modules};manifest=dict(dates=d.tolist(),regions=[list(w) for w in regions],old_windows=[list(w) for w in oldwins],new_windows=[list(w) for w in wins],inputs={str(f.resolve()):fingerprint(f) for f in rawfiles+paths},modules=hashes,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device=a.device,batch=a.batch,cell_m=a.cell_m,radius_m=a.radius_m,max_arcs=a.max_arcs)
    mp=out/'manifest.json'
    if mp.exists():require(json.loads(mp.read_text())==manifest,'resume manifest differs; use new output')
    else:atomic_json(mp,manifest)
    # Plan images, in original radar coordinates, and actual temporal baseline network.
    fig,aa=plt.subplots(1,2,figsize=(13,5));u=aa[0]
    for x,y,w,h in oldwins:u.add_patch(Rectangle((x,y),w,h,fill=False,ec='0.5',lw=.6))
    for name,(x,y,w,h) in zip(NAMES,regions):u.add_patch(Rectangle((x,y),w,h,fill=False,ec='tab:blue',lw=2));u.text(x,y,name)
    u.autoscale();u.invert_yaxis();u.set(title='S73 cached tiles (gray) + expanded regions (blue)',xlabel='Range pixel',ylabel='Azimuth line');D=dt(d);days=(D-D[0]).astype(int)
    for i,j in p:aa[1].plot([D[i],D[j]],[0,days[j]-days[i]],color='tab:blue' if tr[np.where((p==[i,j]).all(1))[0][0]] else '0.65',alpha=.3,lw=.6)
    aa[1].set(title='Temporal network (lag 2 holdout in gray)',ylabel='Temporal baseline (days)');save(fig,out/'figures'/'01_input_and_extent.png')
    # One actual first-epoch amplitude image for each station region, not simulated.
    image_path=out/'figures'/'01b_first_epoch_amplitude.png'
    if not image_path.exists():
        fig,aa=plt.subplots(1,2,figsize=(12,5))
        for a0,name,reg in zip(aa,NAMES,regions):
            im=readers[0].read(RasterWindow(*reg));amp=20*np.log10(np.maximum(abs(im),1e-8));good=np.isfinite(amp);require(good.any(),'no finite amplitude pixels');lo,hi=np.percentile(amp[good],[2,98]);x,y,w,h=reg;s0=a0.imshow(amp,cmap='gray',vmin=lo,vmax=max(hi,lo+1e-6),extent=(x,x+w,y+h,y),aspect='auto');fig.colorbar(s0,ax=a0,label='Amplitude (dB, uncalibrated)');a0.set(title=name+' '+d[0],xlabel='Range pixel',ylabel='Azimuth line')
        save(fig,image_path)
        emit('STAGE_PREVIEW_READS',sar_reads=2)
    emit('STAGE_PLAN',dates=len(d),old_tiles=len(paths),new_tiles=len(wins),regions=[list(w) for w in regions],new_pixels=sum(w*h for x,y,w,h in wins),new_read_calls=len(wins)*len(d),disk_free_gib=round(shutil.disk_usage(out).free/2**30,2),policy='reuse verified observations; no forced spatial ties')
    return ax,paths,wins,sites,(readers,pars,orbs,scene,dem,d,p,tr,wave,a.device,a.batch,geo,utm,fast,o,RasterWindow,amplitude_dispersion,amplitude_power,support,BatchEMI),manifest

def observations(a,out):
    from pystamps.measurement.native_frontend import process_tile
    from pystamps.measurement.native_project import assemble
    ax,paths,wins,sites,args,manifest=geometry_plan(a,out);td=out/'tiles';td.mkdir(exist_ok=True)
    for i,win in enumerate(wins,1):
        f=td/f'tile_{i:03}.npz';j=f.with_suffix('.json')
        if f.exists() and j.exists():
            with np.load(f,allow_pickle=False) as z:np.testing.assert_array_equal(z['window'],win);np.testing.assert_array_equal(z['dates'],ax.dates)
            rep=json.loads(j.read_text());emit('STAGE_TILE_REUSE',tile=i,**rep)
        else:
            data,rep=process_tile(win,*args);tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);os.replace(tmp,f);atomic_json(j,rep);emit('STAGE_TILE',tile=i,total=len(wins),**rep);del data
        paths.append(f)
    archive=out/'observations.h5'
    if archive.exists():
        with h5py.File(archive,'r') as h:require(h.attrs['status']=='complete_observation_migration','incomplete archive')
    else:
        # Remove ONLY this script's unfinished atomic archive, never a completed product.
        tmp=archive.with_suffix('.incomplete');tmp.unlink(missing_ok=True)
        assemble(archive,ax,(load(p) for p in paths),'EPSG:32650',cell=a.cell_m,radius=a.radius_m,max_arcs=a.max_arcs,provenance=manifest)
    return archive,paths,sites

def frontend_figures(paths,archive,out,sites):
    ps=[];ds=[];tile=[];lag_stats={};example=None
    for f in paths:
        z=load(f);h=z['ps_height_coefficient'];ps.append(np.column_stack((z['ps_utm'],z['ps_adi'],z['ps_initial_height'],np.sqrt(np.mean(h*h,axis=1)))))
        n=len(z['ds_utm']);c=z['ds_direct_a'];b=z['ds_direct_b'];pairs=z['pairs'];e=z['ds_emi_phase_a'];u,v=pairs.T
        strong=(abs(c)>=.35)&(abs(b)>=.35)&np.isfinite(c)&np.isfinite(b);pred=e[:,u]*e[:,v].conj();r=np.angle(pred*b.conj());ok=strong&np.isfinite(r)&z['ds_emi_valid_a'][:,None];err=np.sqrt(np.divide(np.sum(np.where(ok,r*r,0),1),ok.sum(1),out=np.full(n,np.nan),where=ok.sum(1)>0))
        if example is None and np.any(z['ds_emi_valid_a'] & z['ds_emi_valid_b']):
            ix=np.flatnonzero(z['ds_emi_valid_a']&z['ds_emi_valid_b']);score=z['ds_emi_score_a'][ix];j=ix[np.argsort(score,kind='stable')[len(ix)//2]];example=(c[j],pred[j],r[j],pairs.copy(),len(z['dates']),z['ds_radar_xy'][j].tolist())
        # Aggregate observed DS coherence and wrapped cross-support discrepancy by actual temporal baseline.
        days=(dt(z['dates'])[v]-dt(z['dates'])[u]).astype(int)
        for day in np.unique(days):
            k=days==day;rr0=r[:,k];mm=ok[:,k];w0=np.minimum(abs(c[:,k]),abs(b[:,k]));finite=np.isfinite(w0);acc=lag_stats.setdefault(int(day),np.zeros(6));acc+=np.array([np.sum(w0[finite]),finite.sum(),np.sum(rr0[mm]**2),mm.sum(),np.sum(np.sin(rr0[mm])),np.sum(np.cos(rr0[mm]))])
        # Raw DS closure: only strong triangles; no closure claim from linked phase.
        lookup={tuple(x):i for i,x in enumerate(pairs)};tri=np.array([(i,lookup[(j,k)],lookup[(l,k)]) for i,(l,j) in enumerate(pairs) for k in range(j+1,min(len(z['dates']),j+4)) if (j,k) in lookup and (l,k) in lookup]);a1,a2,a3=c[:,tri[:,0]],c[:,tri[:,1]],c[:,tri[:,2]];rr=np.angle(a1*a2*a3.conj());m=np.minimum.reduce([abs(a1),abs(a2),abs(a3)])>=.35;cl=np.sqrt(np.divide(np.sum(np.where(m,rr*rr,0),1),m.sum(1),out=np.full(n,np.nan),where=m.sum(1)>0))
        ds.append(np.column_stack((z['ds_utm'],z['ds_looks_a']+z['ds_looks_b'],np.median(np.minimum(abs(c),abs(b)),1),np.minimum(z['ds_emi_score_a'],z['ds_emi_score_b']),err,cl,np.minimum(z['temporal_bottleneck_a'],z['temporal_bottleneck_b']),z['strict_eligible'],z['ds_emi_valid_a']&z['ds_emi_valid_b'])))
        rj=f.with_suffix('.json');rep=json.loads(rj.read_text());tile.append([rep['read_seconds'],rep['geometry_seconds'],rep['ds_seconds']])
    P=np.concatenate(ps);D=np.concatenate(ds);require(len(P)>0 and len(D)>0,'no PS or DS observations')
    mapfig(out,'02_geometry.png',P[:,:2],[(P[:,3],'Initial PS height','terrain',None,'m'),(P[:,4],'Height sensitivity RMS','viridis',None,'rad/m')],sites)
    mapfig(out,'03_ps_selection.png',P[:,:2],[(P[:,2],'PS candidate ADI','viridis',(0,.32),'ADI')],sites)
    mapfig(out,'04_shp_covariance.png',D[:,:2],[(D[:,2],'SHP looks (not effective independent looks)','viridis',None,'pixels'),(D[:,3],'Median direct coherence','viridis',(0,1),'coherence')],sites)
    mapfig(out,'05_phase_link.png',D[:,:2],[(D[:,4],'Minimum split EMI score','viridis',(0,1),'score'),(D[:,5],'EMI A vs direct B (strong edges)','magma',(0,1),'rad'),(D[:,6],'Raw DS triangle closure RMS','magma',(0,1),'rad')],sites)
    if example is not None:
        c0,ep0,r0,p0,T0,rad0=example;M=[]
        for val,anti in [(abs(c0),False),(np.angle(c0),True),(np.angle(ep0),True),(r0,True)]:
            z0=np.full((T0,T0),np.nan);i,j=p0.T;z0[i,j]=val;z0[j,i]=-val if anti else val;M.append(z0)
        fig,aa=plt.subplots(1,4,figsize=(15,4));
        for ax,z0,title in zip(aa,M,['Direct coherence (observed edges)','Direct wrapped phase','EMI wrapped phase on observed edges','EMI A vs direct B residual']):
            im=ax.imshow(z0,cmap='twilight' if 'coherence' not in title else 'viridis',vmin=0 if 'coherence' in title else -np.pi,vmax=1 if 'coherence' in title else np.pi);ax.set(title=title,xlabel='Epoch',ylabel='Epoch');fig.colorbar(im,ax=ax,shrink=.75)
        fig.suptitle('Representative valid DS: radar XY '+str(rad0)+'; white = unobserved, not zero');save(fig,out/'05b_ds_observation_matrix.png')
    mapfig(out,'06_temporal_quality.png',D[:,:2],[(D[:,7],'Training graph bottleneck','viridis',(0,1),'coherence'),(D[:,8],'Strict diagnostic screen','viridis',(0,1),'pass')],sites)
    # Temporal-baseline diagnostics; neither closure nor cross-support residual proves bias.
    fig,aa=plt.subplots(1,3,figsize=(14,4));aa[0].hist(D[:,6][np.isfinite(D[:,6])],bins=50);aa[0].set(xlabel='Raw triangle closure RMS (rad)',ylabel='Occurrence count');days=np.array(sorted(lag_stats));v=np.array([lag_stats[k] for k in days]);aa[1].plot(days,np.divide(v[:,0],v[:,1],out=np.full(len(v),np.nan),where=v[:,1]>0),'o-');aa[1].set(xlabel='Temporal baseline (days)',ylabel='Mean direct coherence');aa[2].plot(days,np.sqrt(np.divide(v[:,2],v[:,3],out=np.full(len(v),np.nan),where=v[:,3]>0)),'o-');aa[2].set(xlabel='Temporal baseline (days)',ylabel='EMI A vs direct B RMS (rad)');save(fig,out/'07_ds_bias_diagnostic.png')
    with h5py.File(archive,'r') as h:
        cat=h['catalog'];occ=h['legacy_arcs/catalog_occurrence_index'][:];xy=cat['xy_m'][:][occ];kind=cat['kind'][:][occ];e=h['legacy_arcs/edges'][:];dist=np.linalg.norm(xy[e[:,0]]-xy[e[:,1]],axis=1);fig,aa=plt.subplots(1,2,figsize=(11,6));aa[0].add_collection(LineCollection(xy[e]/1000,colors='0.55',linewidths=.12,alpha=.4));aa[0].scatter(xy[:,0]/1000,xy[:,1]/1000,c=kind,s=2);station_mark(aa[0],sites/1000);aa[0].autoscale();aa[0].set(title='Candidate physical arcs (not accepted)',xlabel='Easting (km)',ylabel='Northing (km)');aa[0].set_aspect('equal',adjustable='datalim');aa[1].hist(dist,bins=50);aa[1].set(xlabel='Arc distance (m)',ylabel='Arcs');save(fig,out/'08_candidate_graph.png')
    t=np.array(tile);fig,aa=plt.subplots(1,2,figsize=(11,4));aa[0].bar(['Read','Geometry','DS'],t.sum(0));aa[0].set(ylabel='Sum of recorded tile seconds (incl. historical)');aa[1].bar(['PS','DS','Valid split EMI','Strict'],[len(P),len(D),np.sum(D[:,9]),np.sum(D[:,8])]);aa[1].set(ylabel='Occurrences before deduplication');aa[1].tick_params(axis='x',rotation=20);save(fig,out/'09_runtime_and_inventory.png')
    emit('STAGE_FRONTEND',ps_occurrences=len(P),ds_occurrences=len(D),strict_occurrences=int(D[:,8].sum()),graph_nodes=len(xy),graph_arcs=len(e))

def backend_figures(solution,out,sites):
    with h5py.File(solution,'r') as h:
        d=h['axis/dates'][:];xy=h['catalog/xy'][:];e=h['catalog/e'][:];kind=h['catalog/kind'][:]
        for branch in ('direct','linked'):
            g=h[branch];ok=g['candidate'][:].astype(bool);comp=g['component'][:];ids=g['local_arc_index'][:];ke=g['sync_keep'][:].astype(bool);cf=g['sync_conflict'][:].astype(bool);br=g['sync_bridge'][:].astype(bool);ref=g['reference_index'][:];Y=g['total_los_mm'][:,0];Z=g['conditional_height_corrected_los_mm'][:,0];std=g['proxy_los_std_mm'][:];hold=g['opposite_holdout_rad'][:];counts=np.bincount(comp[ok]) if ok.any() else np.array([]);top=np.argsort(counts)[::-1][:4];fig,aa=plt.subplots(1,2,figsize=(12,7));a=aa[0]
            for m,col,label in [(ke,'tab:blue','kept'),(cf,'tab:red','conflict'),(br,'0.5','bridge')]:
                if m.any():a.add_collection(LineCollection(xy[e[ids[m]]]/1000,colors=col,linewidths=.25,alpha=.55,label=label))
            a.autoscale();station_mark(a,sites/1000);a.set(title=branch+' integer graph',xlabel='Easting (km)',ylabel='Northing (km)');a.legend(loc='best');a.set_aspect('equal',adjustable='datalim');aa[1].bar(['Local','Kept','Conflict','Bridge'],[len(ids),ke.sum(),cf.sum(),br.sum()]);aa[1].set(ylabel='Arcs');save(fig,out/f'10_integer_{branch}.png')
            mapfig(out,f'11_components_{branch}.png',xy[ok],[(comp[ok]%20,'Independent component IDs (cyclic colors)','tab20',None,'ID mod 20'),(np.sqrt(np.mean((Y[ok]-g['total_los_mm'][:][ok,1])**2,1)),'Split LOS RMS','magma',(0,3),'mm'),(np.median(std[ok],axis=(1,2)),'Conditional proxy std (uncalibrated)','viridis',None,'mm')],sites)
            # Component plots intentionally separate; no false regional datum.
            if len(top):
                fig,aa=plt.subplots(len(top),3,figsize=(13,4*len(top)),squeeze=False)
                for row,c in zip(aa,top):
                    m=ok&(comp==c);ii=np.flatnonzero(m);spatial(row[0],xy[m],rate(d,Y[m]),f'Component {c}: total LOS rate',None,'RdBu_r',(-30,30),'mm/yr');spatial(row[1],xy[m],rate(d,Z[m]-Y[m]),'Conditional DEM rate change',None,'RdBu_r',(-5,5),'mm/yr');q=ii[np.argsort(np.linalg.norm(xy[ii]-xy[ii].mean(0),axis=1))[:min(5,len(ii))]]
                    for i in q:row[2].plot(dt(d),Y[i],lw=.8,label=str(i));row[2].set(title='Total LOS time series (local reference)',ylabel='mm');row[2].legend(fontsize=6)
                save(fig,out/f'12_deformation_{branch}.png')
            else:
                fig,ax=plt.subplots();ax.text(.5,.5,'No accepted component',ha='center');save(fig,out/f'12_deformation_{branch}.png')
            fig,aa=plt.subplots(1,2,figsize=(11,4));v=hold[ok];aa[0].hist(v[np.isfinite(v)],bins=60);aa[0].set(xlabel='Opposite-support wrapped residual (rad)',ylabel='Observations');hyp=g['local_tested_hypotheses'][:].ravel();aa[1].hist(hyp,bins=np.arange(0,max(2,int(hyp.max(initial=0)))+2)-.5);aa[1].set(xlabel='Distinct hypotheses (reported by kernel)',ylabel='Arc-support records');save(fig,out/f'13_reliability_{branch}.png')
            emit('STAGE_SOLUTION',branch=branch,candidates=int(ok.sum()),components=int(len(np.unique(comp[ok]))),largest_component=int(counts.max(initial=0)))

def correction_figures(solution,out,sites,a):
    from pystamps.measurement import precision_backend as pb,physical_validation as pv
    aps=out/'aps';phys=out/'physical'
    if not (aps/'summary.json').is_file():
        require(not aps.exists(),'unfinished APS output; inspect '+str(aps));pb.run(solution,aps,a.base,Path('.'),compare=False)
    require((aps/'precision_candidates.h5').is_file() and not (aps/'INCOMPLETE').exists(),'APS output incomplete')
    if not (phys/'summary.json').is_file():
        require(not phys.exists(),'unfinished physical output; inspect '+str(phys));phys.mkdir(exist_ok=False);pv.run(SimpleNamespace(solution=solution,base=a.base,rslc_dir=a.rslc_dir,dem=a.base/'20210111_fullres.hgt',gacos_dir=a.gacos_dir,truth=None),phys)
    with h5py.File(aps/'precision_candidates.h5','r') as h:
        x=h['xy_m'][:];m=h['candidate'][:].astype(bool);r=h['protected_aps_mm'][:];test=h['mcf_tests'][:];flag=h['mcf_disagreements'][:];mapfig(out,'14_aps_and_mcf.png',x[m],[(np.sqrt(np.mean(r[m]**2,axis=1)),'Protected APS candidate RMS','magma',None,'mm'),(test[m],'MCF test count','viridis',None,'count'),(flag[m],'MCF disagreement count','magma',None,'count')],sites)
    with h5py.File(phys/'physical_candidates.h5','r') as h:
        m=h['candidate'][:].astype(bool);x=h['xy_m'][:];r=h['los_error_mm'][:];mapfig(out,'15_physical_correction.png',x[m],[(np.sqrt(np.mean(r[m]**2,axis=1)),'GACOS relative correction RMS','magma',None,'mm'),(rate(h['dates'][:],r[m]),'GACOS relative rate correction','RdBu_r',(-5,5),'mm/yr')],sites)
    return aps/'precision_candidates.h5',phys/'physical_candidates.h5'

def fixed_sites(xy,kind,valid,comp,sites,radius):
    ds=np.linalg.norm(xy[:,None,:]-sites[None,:,:],axis=2);m=[valid&(kind==0)&(ds[:,j]<=radius) for j in (0,1)];shared=set(comp[m[0]])&set(comp[m[1]]);support=[dict(site=name,ps=int(v.sum()),nearest_ps_m=float(ds[valid&(kind==0),j].min()) if np.any(valid&(kind==0)) else None,components=sorted(map(int,set(comp[v])))) for j,(name,v) in enumerate(zip(NAMES,m))]
    if not shared:return None,support
    # Geometry-only cohort: common component maximizing minimum station support, deterministic ties.
    c=min(shared,key=lambda k:(-min(np.sum(v&(comp==k)) for v in m),int(k)));ids=[]
    for j in (0,1):
        ii=np.flatnonzero(m[j]&(comp==c));ids.append(ii[np.argsort(ds[ii,j],kind='stable')[:5]])
    return (int(c),ids),support

def gnss_validation(solution,apsfile,physfile,out,a,sites):
    # Truth is read ONLY after all candidate estimation and spatial cohort selection.
    with h5py.File(solution,'r') as h,h5py.File(apsfile,'r') as ap,h5py.File(physfile,'r') as ph:
        d=h['axis/dates'][:].astype('U8');xy=h['catalog/xy'][:];rad=h['catalog/rad'][:];kind=h['catalog/kind'][:];g=h['linked'];ok=g['candidate'][:].astype(bool);comp=g['component'][:];Y=g['total_los_mm'][:,0];Z=g['conditional_height_corrected_los_mm'][:,0];selected,support=fixed_sites(xy,kind,ok,comp,sites,a.station_radius_m);pm=ph['candidate'][:].astype(bool);pdates=ph['dates'][:].astype('U8');ams=ap['aps_supported'][:].astype(bool);A=ap['protected_los_mm'][:];P=ph['physical_los_mm'][:];PD=ph['physical_plus_conditional_height_los_mm'][:]
    emit('STAGE_GNSS_SUPPORT',sites=support,shared_component=None if selected is None else selected[0],radius_m=a.station_radius_m)
    fig,aa=plt.subplots(1,2,figsize=(11,5));
    for j,ax in enumerate(aa):
        rr=np.linalg.norm(xy-sites[j],axis=1);m=rr<=2500;ax.scatter((xy[m,0]-sites[j,0])/1000,(xy[m,1]-sites[j,1])/1000,s=2,c='0.75',label='Graph candidates');s=m&ok&(kind==0);ax.scatter((xy[s,0]-sites[j,0])/1000,(xy[s,1]-sites[j,1])/1000,c=comp[s]%20,s=6,cmap='tab20',label='Accepted PS (component colors)');ax.plot(0,0,'k*',ms=12,label='Approx GNSS');ax.add_patch(plt.Circle((0,0),a.station_radius_m/1000,fill=False,color='k'));ax.set(xlabel='East offset (km)',ylabel='North offset (km)',title=NAMES[j]+' support');ax.set_aspect('equal');ax.legend(fontsize=7)
    save(fig,out/'16_gnss_support.png')
    truth=a.gnss_csv or a.base/'hengshui_s61_ultimate_aps_v1/station_differential.csv';require(truth.is_file(),'missing verified GNSS differential CSV')
    with truth.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f));require(rows and {'date','gnss_mm'}<=set(rows[0]),'GNSS cache schema mismatch');gd=np.array([r['date'].replace('-','') for r in rows]);gy=np.array([float(r['gnss_mm']) for r in rows]);require(len(np.unique(gd))==len(gd),'duplicate GNSS dates')
    fig,aa=plt.subplots(2,1,figsize=(11,7),sharex=True);report=dict(support=support,truth=str(truth),status='blocked_no_common_component',metrics={},publication_allowed=False,policy='HS01-HS02; approximate station coordinates; nearest PS proxy, not surveyed antenna identity; GNSS never used for fit')
    if selected is None:
        m=np.isfinite(gy);aa[0].plot(dt(gd[m]),gy[m]-gy[m][0],label='GNSS HS01-HS02');aa[0].legend();aa[1].text(.5,.5,'InSAR comparison blocked: no common physical component',ha='center',transform=aa[1].transAxes)
    else:
        c,ii=selected;report.update(status='exploratory_station_neighborhood_differential',component=c,radar_xy=[rad[i].tolist() for i in ii]);idx=np.concatenate(ii);methods={'total':(d,Y),'conditional DEM':(d,Z)}
        if ams[idx].all():methods['protected APS candidate']=(d,A[:,0] if A.ndim==3 else A)
        if pm[idx].all():methods['GACOS candidate']=(pdates,P[:,0]);methods['GACOS + DEM candidate']=(pdates,PD[:,0])
        common=sorted(set(gd[np.isfinite(gy)]).intersection(*(set(dd) for dd,y in methods.values())));require(len(common)>=10,'insufficient GNSS time overlap');gdmap={x:i for i,x in enumerate(gd)};g0=gy[[gdmap[x] for x in common]];g0-=g0[0];aa[0].plot(dt(common),g0,'k-',lw=2,label='GNSS HS01-HS02');series={'date':common,'gnss_mm':g0.tolist()}
        for name,(dd,y) in methods.items():
            k={x:i for i,x in enumerate(dd)};j=[k[x] for x in common];v=np.median(y[ii[0]][:,j],axis=0)-np.median(y[ii[1]][:,j],axis=0);v-=v[0];err=v-g0;report['metrics'][name]=dict(los_mm=stats(err),increments_mm=stats(np.diff(err)),rate_bias_mm_yr=float(rate(common,err)));aa[0].plot(dt(common),v,label=name);aa[1].plot(dt(common),err,label=name);series[name]=v.tolist()
        atomic_json(out/'gnss_series.json',series);aa[0].legend(fontsize=8);aa[1].legend(fontsize=8)
    aa[0].set(ylabel='Relative LOS (mm)',title='Independent GNSS differential / fixed temporal reference');aa[1].set(ylabel='InSAR - GNSS (mm)',xlabel='Date');save(fig,out/'17_gnss_validation.png');atomic_json(out/'gnss_summary.json',report);emit('STAGE_GNSS',**report)

def selftest():
    x=np.array([[0,0],[10,0],[1000,0],[1010,0]],float);k=np.zeros(4,int);ok=np.ones(4,bool);s=np.array([[0,0],[1000,0]]);p,r=fixed_sites(x,k,ok,np.array([1,1,2,2]),s,30);assert p is None;p,r=fixed_sites(x,k,ok,np.ones(4,int),s,30);assert p[0]==1 and np.array_equal(p[1][0],[0,1]) and np.array_equal(p[1][1],[2,3]);np.testing.assert_allclose(rate(['20200101','20210101','20220101'],np.array([0,366,731])*2/365.2425),2,atol=1e-12);emit('STAGE_SELFTEST',passed=True,checks=['no cross-component validation','geometry-only station support','actual-date velocity'])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--gacos-dir',type=Path,default=GACOS);p.add_argument('--gnss-csv',type=Path);p.add_argument('--out',type=Path);p.add_argument('--width',type=int,default=960);p.add_argument('--height',type=int,default=352);p.add_argument('--max-new-tiles',type=int,default=40);p.add_argument('--max-arcs',type=int,default=650000);p.add_argument('--cell-m',type=float,default=50);p.add_argument('--radius-m',type=float,default=200);p.add_argument('--station-radius-m',type=float,default=100);p.add_argument('--device',choices=['cpu','gpu'],default='cpu');p.add_argument('--batch',type=int,default=32);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    require(a.width>=320 and a.height>=128 and a.station_radius_m>0,'invalid geometry budget')
    sys.path.insert(0,str(a.repo));from pystamps.measurement import solver
    a.base=a.base.resolve();out=(a.out or a.base/'hengshui_regional_visual_v1').resolve();out.mkdir(parents=True,exist_ok=True);(out/'INCOMPLETE').touch();fig=out/'figures';fig.mkdir(exist_ok=True);start=time.monotonic();arc,paths,sites=observations(a,out);frontend_figures(paths,arc,fig,sites);solution=out/'solve/solutions.h5'
    if not solution.exists():
        require(not solution.parent.exists(),'unfinished solve directory; inspect '+str(solution.parent));solver.run(arc,solution.parent,representations=('direct','linked'))
    else:
        with h5py.File(solution,'r') as h:require(h.attrs['status']=='complete_candidate_adjustment','incomplete solve; preserve and inspect before restarting')
    backend_figures(solution,fig,sites);ap,ph=correction_figures(solution,out,sites,a);gnss_validation(solution,ap,ph,fig,a,sites);(out/'INCOMPLETE').unlink();emit('STAGE_DONE',output=str(out),figures=len(list(fig.glob('*.png'))),seconds=time.monotonic()-start,production_solver_changed=False,publication_allowed=False)
if __name__=='__main__':main()
