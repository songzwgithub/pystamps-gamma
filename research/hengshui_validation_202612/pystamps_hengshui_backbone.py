#!/usr/bin/env python3
"""Continuous observation coverage and measured multiscale PS backbone, linked branch only. Candidate experiment, no production solver or GNSS fitting changes."""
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
        for branch in ('linked',):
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

# New processing: continuous coverage, real multiscale measured PS arcs.
def cover(p,w):
    x,y,a,b=map(int,w)
    return (p[:,0]>=x+14)&(p[:,0]<x+a-14)&(p[:,1]>=y+7)&(p[:,1]<y+b-7)

def coverage_plan(old,stations,half=240):
    """Guarantee geometric coverage of the global DS-center lattice, not valid scatterers."""
    s=np.asarray(stations,int);s=s[np.argsort(s[:,1])];lo,hi=s[:,1];require(hi>lo and half>=32,'invalid band')
    yy=np.arange((lo+3)//4*4,hi+1,4);xx=np.arange((s[:,0].min()-half)//8*8,s[:,0].max()+half+8,8)
    Y,X=np.meshgrid(yy,xx,indexing='ij');mid=np.interp(yy,s[:,1],s[:,0]);m=abs(X-mid[:,None])<=half;p=np.column_stack((X[m],Y[m]));covered=np.zeros(len(p),bool)
    for w in old:covered|=cover(p,w)
    before=covered.copy();new=[]
    for j in range(int(yy[0]),int(yy[-1])+1,112):
        rows=(p[:,1]>=j)&(p[:,1]<j+112);ids=np.flatnonzero(rows&~covered)
        while len(ids):
            v=(int(p[ids,0].min())-14,j-7,320,128);c=cover(p,v);require(c[ids].any(),'coverage planner stalled');new.append(v);covered|=c;ids=np.flatnonzero(rows&~covered)
    require(covered.all() and len(set(new))==len(new),'uncovered planned grid');return p,before,new

def backbone_edges(xy,kind,rank,edges,cell=200.,radius=800.):
    """One existing PS per metric cell; measured directional arcs, not component ties."""
    xy=np.asarray(xy,float);kind=np.asarray(kind);rank=np.asarray(rank);edges=np.asarray(edges,int)
    ids=np.flatnonzero((kind==0)&np.isfinite(rank));require(len(ids)>=3,'insufficient PS')
    _,g=np.unique(np.floor(xy[ids]/cell).astype('i8'),axis=0,return_inverse=True);g=g.reshape(-1)
    o=np.lexsort((ids,-rank[ids],g));anchor=ids[o[np.r_[True,np.diff(g[o])!=0]]];tree=cKDTree(xy[anchor]);extra=[]
    for i,js in enumerate(tree.query_ball_point(xy[anchor],radius)):
        q=np.asarray(js,int);v=xy[anchor[q]]-xy[anchor[i]];dist=np.linalg.norm(v,axis=1);sector=np.floor((np.arctan2(v[:,1],v[:,0])+np.pi)/(np.pi/2)).astype(int)%4
        for lo,hi in ((200.,400.),(400.,radius)):
            for k in range(4):
                b=np.flatnonzero((dist>lo)&(dist<=hi)&(sector==k))
                if len(b):
                    # quality first within comparable lengths, deterministic nearest tie-break
                    score=dist[b]/hi+2*(2-rank[anchor[q[b]]]);j=b[np.lexsort((anchor[q[b]],score))[0]];extra.append(tuple(sorted((int(anchor[i]),int(anchor[q[j]])))))
    old={tuple(v) for v in edges.tolist()};add=np.asarray(sorted(set(extra)-old),dtype=int).reshape(-1,2)
    if len(add):require(np.all(kind[add]==0) and np.all(np.linalg.norm(xy[add[:,0]]-xy[add[:,1]],axis=1)<=radius+1e-8),'invalid backbone arc')
    return anchor,add

def coverage_plot(fig,p,before,new,old,regions):
    f,aa=plt.subplots(1,2,figsize=(12,7))
    for ax in aa:
        for x,y,w,h in old:ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor='0.7',linewidth=.45))
        for x,y,w,h in regions:ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor='k',linewidth=1.2))
        ax.scatter(p[before,0],p[before,1],s=.3,c='tab:blue',label='Previously covered lattice');ax.set(xlabel='Range pixel',ylabel='Azimuth line');ax.invert_yaxis()
    aa[0].scatter(p[~before,0],p[~before,1],s=.5,c='tab:red',label='Previously uncovered');aa[0].set_title('Original coverage of proposed continuous band');aa[0].legend(fontsize=7)
    for x,y,w,h in new:aa[1].add_patch(Rectangle((x,y),w,h,fill=False,edgecolor='tab:orange',linewidth=.7))
    aa[1].scatter(p[~before,0],p[~before,1],s=.3,c='tab:orange',label='New planned lattice');aa[1].set_title('New observation coverage (geometric plan)');aa[1].legend(fontsize=7);save(f,fig/'01_continuous_coverage.png')

def overlap_audit(paths,fig):
    # Compare PS selection on identical pixels in overlapping tiles. Nonselected ADI is unavailable.
    tiles=[]
    for f in paths:
        with np.load(f,allow_pickle=False) as z:tiles.append((z['window'].astype(int),z['ps_radar_xy'].astype('i8'),z['ps_adi'].astype(float)))
    rows=[]
    for i,(w,p,a) in enumerate(tiles):
        for j in range(i):
            q,r,b=tiles[j];lo=np.maximum(w[:2],q[:2]);hi=np.minimum(w[:2]+w[2:],q[:2]+q[2:]);
            if np.any(hi<=lo):continue
            u=np.flatnonzero(np.all((p>=lo)&(p<hi),axis=1));v=np.flatnonzero(np.all((r>=lo)&(r<hi),axis=1));
            if len(u)+len(v)<10:continue
            key=lambda x:x[:,0]*1000000+x[:,1]
            _,ii,jj=np.intersect1d(key(p[u]),key(r[v]),return_indices=True);n=len(ii);union=len(u)+len(v)-n;d=a[u[ii]]-b[v[jj]]
            rows.append(dict(tile_a=i+1,tile_b=j+1,overlap_pixels=int(np.prod(hi-lo)),ps_a=len(u),ps_b=len(v),common=n,jaccard=n/union,adi_difference=stats(d)))
    atomic_json(fig/'ps_overlap.json',rows);f,aa=plt.subplots(1,2,figsize=(11,4));aa[0].hist([r['jaccard'] for r in rows],bins=np.linspace(0,1,21));aa[0].set(xlabel='PS selection Jaccard in shared radar pixels',ylabel='Tile pairs');x=[r['adi_difference']['rms'] for r in rows if r['common']];aa[1].hist(x,bins=30);aa[1].set(xlabel='ADI difference RMS on common selected PS',ylabel='Tile pairs');save(f,fig/'03b_overlap_invariance.png');emit('BACKBONE_OVERLAP',overlaps=len(rows),median_jaccard=float(np.median([r['jaccard'] for r in rows])) if rows else None,adi_difference_rms=stats(x),note='no nonselected ADI available; overlap is not independent validation')

def atomic_npz(f,z):
    tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,**z);os.replace(tmp,f)

def open_inputs(a,manifest):
    from pystamps.measurement.native_project import RadarDEM
    from pystamps.measurement.native_frontend import parse
    from pystamps.measurement.model import Axis
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.core import RasterWindow
    from pyproj import Transformer
    from pystamps.scatterers.native_ps import amplitude_dispersion
    from pystamps.scatterers.native_ds import amplitude_power,support,BatchEMI
    d=np.asarray(manifest['dates'],'U8');p=np.array([(i,j) for i in range(len(d)) for j in range(i+1,min(i+4,len(d)))]);tr=p[:,1]-p[:,0]!=2;ref='20210111';require(len(d)==84 and d[0]=='20180103' and d[-1]=='20201230' and len(p)==246,'unexpected baseline dates')
    rslc=a.rslc_dir;pars=[parse(rslc/(s+'.rslc.par')) for s in [ref,*d.tolist()]];p0=pars[0];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));wave=o.C/o.scalar(p0,'radar_frequency');ax=Axis(d,p,tr,wave);dem=RadarDEM(a.base/'20210111_fullres.hgt',shape,[1,1]);orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);readers=[GammaRasterReader.open(rslc/(s+'.rslc'),parameter_file=rslc/(s+'.rslc.par')) for s in d];require(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC shape/dtype mismatch')
    require(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 and q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'incompatible acquisition geometry')
    geo=Transformer.from_crs(4978,4979,always_xy=True);utm=Transformer.from_crs(4326,32650,always_xy=True);sites=np.column_stack(utm.transform(*SITES.T));return ax,shape,sites,(readers,pars,orbs,scene,dem,d,p,tr,wave,a.device,a.batch,geo,utm,fast,o,RasterWindow,amplitude_dispersion,amplitude_power,support,BatchEMI)

def verify_baseline(a,old):
    m=json.loads((old/'manifest.json').read_text());require(not (old/'WORKFLOW_INCOMPLETE').exists() and not (old/'INCOMPLETE').exists(),'baseline workflow incomplete')
    for p,v in m['inputs'].items():require(Path(p).is_file() and fingerprint(Path(p))==v,'baseline source changed: '+p)
    for p,v in m['modules'].items():require(Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==v,'baseline module changed: '+p)
    prev=old/'solve/solutions.h5';archive=old/'observations.h5'
    with h5py.File(archive,'r') as h,h5py.File(prev,'r') as s:
        require(h.attrs['status']=='complete_observation_migration' and json.loads(h.attrs['provenance'])==m and s.attrs['status']=='complete_candidate_adjustment' and Path(s.attrs['source']).resolve()==archive.resolve(),'baseline identity mismatch');require(len(s['catalog/rad'])==40170 and len(s['catalog/e'])==263047,'baseline graph differs');np.testing.assert_array_equal(s['axis/dates'][:].astype('U8'),m['dates'])
    paths=[a.base/'hengshui_s73_regional_tiles_v1'/f'tile_{i:03}.npz' for i in range(1,len(m['old_windows'])+1)]+[old/'tiles'/f'tile_{i:03}.npz' for i in range(1,len(m['new_windows'])+1)]
    wins=[tuple(w) for w in m['old_windows']+m['new_windows']];require(len(paths)==len(wins)==66,'expected 66 baseline tiles')
    for f,w in zip(paths,wins):
        require(f.is_file() and f.with_suffix('.json').is_file(),'missing baseline tile '+str(f))
        with np.load(f,allow_pickle=False) as z:np.testing.assert_array_equal(z['window'],w);np.testing.assert_array_equal(z['dates'].astype('U8'),m['dates'])
    return m,paths,wins,prev

def graph_report(archive,fig,sites):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    with h5py.File(archive,'r') as h:
        g=h['legacy_arcs'];e=g['edges'][:];extra=g['backbone_arc'][:].astype(bool);occ=g['catalog_occurrence_index'][:];xy=h['catalog/xy_m'][:][occ];kind=g['kind'][:];anchor=g['backbone_nodes'][:];site=g['site'][:]
    def conn(q):
        n=len(xy);G=coo_matrix((np.ones(len(q)),(q[:,0],q[:,1])),shape=(n,n)).tocsr();ncomp,c=connected_components(G,directed=False);return dict(components=int(ncomp),largest=int(np.bincount(c).max()),station_shared=sorted(map(int,set(c[site==1])&set(c[site==2]))))
    dist=np.linalg.norm(xy[e[:,0]]-xy[e[:,1]],axis=1);f,aa=plt.subplots(1,2,figsize=(12,7));aa[0].add_collection(LineCollection(xy[e[~extra]]/1000,colors='0.7',linewidths=.12,alpha=.35));aa[0].add_collection(LineCollection(xy[e[extra]]/1000,colors='tab:orange',linewidths=.5,alpha=.8));aa[0].scatter(xy[anchor,0]/1000,xy[anchor,1]/1000,s=2,c='tab:blue');station_mark(aa[0],sites/1000);aa[0].autoscale();aa[0].set_aspect('equal',adjustable='datalim');aa[0].set(title='Candidate measured short + long PS arcs',xlabel='Easting (km)',ylabel='Northing (km)');aa[1].hist(dist[~extra],bins=np.arange(0,825,25),label='short');aa[1].hist(dist[extra],bins=np.arange(0,825,25),label='new PS long');aa[1].legend();aa[1].set(xlabel='Arc distance (m)',ylabel='Count');save(f,fig/'08b_multiscale_candidates.png');emit('BACKBONE_GRAPH',nodes=len(xy),short_arcs=int((~extra).sum()),long_arcs=int(extra.sum()),anchors=len(anchor),short_geometry=conn(e[~extra]),multiscale_geometry=conn(e),note='geometric candidate graph only')

def add_backbone(tmp,sites,a):
    with h5py.File(tmp,'r+') as h:
        g=h['legacy_arcs'];occ=g['catalog_occurrence_index'][:];xy=h['catalog/xy_m'][:][occ];kind=g['kind'][:];e=g['edges'][:];rank=np.full(len(xy),-1.)
        # Read ADI only for existing PS graph nodes using their exact source occurrences.
        cat=h['catalog'];src=cat['source_id'][:][occ];idx=cat['source_index'][:][occ];gids=cat['source_group_ids'][:];names=cat['source_group_paths'][:];lut={tuple(k):v.decode() if isinstance(v,bytes) else str(v) for k,v in zip(gids,names)}
        for k in np.unique(src[kind==0]):
            i=np.flatnonzero((src==k)&(kind==0));p=h[lut[(int(k),0)]];rank[i]=2-p['quality/adi'][:][idx[i]]
        anchor,add=backbone_edges(xy,kind,rank,e,a.anchor_cell_m,a.long_radius_m);require(len(e)+len(add)<=a.max_arcs,'augmented arc budget exceeded; change budget only after resource review');require(len(xy)<=a.max_nodes,'node memory budget exceeded')
        all_e=np.vstack((e,add));del g['edges'];g.create_dataset('edges',data=all_e);del g['accepted'];g.create_dataset('accepted',data=np.zeros(len(all_e),bool));g.create_dataset('backbone_arc',data=np.r_[np.zeros(len(e),bool),np.ones(len(add),bool)]);g.create_dataset('backbone_nodes',data=anchor);dd=np.linalg.norm(xy[:,None,:]-sites[None,:,:],axis=2);near=dd.argmin(1);labels=np.where((kind==0)&(dd.min(1)<=a.station_radius_m),near+1,0);del g['site'];g.create_dataset('site',data=labels);g.attrs['origin']='real observed PS multiscale candidate arcs; no virtual edges';h.attrs['backbone_complete']=True

def compare_fixed(prev,solution,fig):
    def read(path):
        with h5py.File(path,'r') as h:
            q=h['linked'];ok=q['candidate'][:].astype(bool);rad=h['catalog/rad'][:][ok];kind=h['catalog/kind'][:][ok];xy=h['catalog/xy'][:][ok];return np.column_stack((rad,kind)),xy,q['component'][:][ok],q['total_los_mm'][:][ok,0],h['axis/dates'][:]
    a,x,c,y,d=read(prev);b,X,C,Y,D=read(solution);np.testing.assert_array_equal(d,D);key=lambda p:np.ascontiguousarray(p,dtype='i8').view('V24').reshape(-1);_,i,j=np.intersect1d(key(a),key(b),return_indices=True);g=np.column_stack((c[i],C[j]));_,inv=np.unique(g,axis=0,return_inverse=True);inv=inv.reshape(-1);diff=Y[j]-y[i];dv=rate(d,diff);cen=np.full(len(i),np.nan);sp=sr=0.;npairs=0;groups=0
    for k in np.unique(inv):
        u=np.flatnonzero(inv==k);n=len(u)
        if n<2:continue
        z=diff[u]-diff[u].mean(0);v=dv[u]-dv[u].mean();cen[u]=v;sp+=n*np.sum(z*z);sr+=n*np.sum(v*v);npairs+=n*(n-1)//2;groups+=1
    rep=dict(common_nodes=len(i),groups=groups,pairs=int(npairs),los_pair_rms_mm=float(np.sqrt(sp/(npairs*len(d)))) if npairs else None,rate_pair_rms_mm_yr=float(np.sqrt(sr/npairs)) if npairs else None,note='within intersection of old/new physical components, no cross-component offsets; not truth');atomic_json(fig/'backbone_fixed_comparison.json',rep);mapfig(fig,'12b_fixed_cohort_rate_difference.png',X[j],[(cen,'New-old local centered rate difference','RdBu_r',(-5,5),'mm/yr')],None);emit('BACKBONE_FIXED',**rep)

def accepted_backbone(archive,sol,fig,sites):
    with h5py.File(archive,'r') as h,h5py.File(sol,'r') as s:
        b=h['legacy_arcs/backbone_arc'][:].astype(bool);g=s['linked'];ids=g['local_arc_index'][:];keep=g['sync_keep'][:].astype(bool);conf=g['sync_conflict'][:].astype(bool);ok=g['candidate'][:].astype(bool);e=s['catalog/e'][:];xy=s['catalog/xy'][:];comp=g['component'][:];kind=s['catalog/kind'][:];longids=ids[b[ids]&keep];m=ok[e[longids]].all(1)&(comp[e[longids,0]]==comp[e[longids,1]]) if len(longids) else np.empty(0,bool)
        selected,support=fixed_sites(xy,kind,ok,comp,sites,100);f,aa=plt.subplots(1,2,figsize=(12,7));aa[0].scatter(xy[ok,0]/1000,xy[ok,1]/1000,c=comp[ok]%20,s=2,cmap='tab20');aa[0].add_collection(LineCollection(xy[e[longids[m]]]/1000,colors='tab:orange',linewidths=.8,alpha=.7));station_mark(aa[0],sites/1000);aa[0].set_aspect('equal',adjustable='datalim');aa[0].set(title='Qualified components and retained long PS arcs',xlabel='Easting (km)',ylabel='Northing (km)');aa[1].bar(['Proposed','Local pass','Sync kept','Final endpoints'],[b.sum(),b[ids].sum(),len(longids),m.sum()]);aa[1].tick_params(axis='x',rotation=20);aa[1].set(ylabel='Long PS arcs');save(f,fig/'10b_backbone_outcome.png');emit('BACKBONE_OUTCOME',proposed=int(b.sum()),local=int(b[ids].sum()),conflict=int((b[ids]&conf).sum()),sync_kept=len(longids),final_endpoints=int(m.sum()),station_support=support,shared_component=None if selected is None else selected[0])

def backbone_selftest():
    selftest();p,b,w=coverage_plan([(100,100,320,128)],np.array([[200,120],[500,480]]),160);assert len(w)>0 and not b.all();c=b.copy()
    for v in w:c|=cover(p,v)
    assert c.all();x,y=np.meshgrid(np.arange(8)*200.,np.arange(8)*200.);xy=np.column_stack((x.ravel(),y.ravel()));k=np.zeros(len(xy),int);k[-4:]=1;r=np.ones(len(xy))*1.8;e=np.array([[0,1],[1,2]]);a,add=backbone_edges(xy,k,r,e);assert len(add)>0 and not set(map(tuple,add))&set(map(tuple,e)) and np.all(k[add]==0) and np.all(np.linalg.norm(xy[add[:,0]]-xy[add[:,1]],axis=1)>200);emit('BACKBONE_SELFTEST',passed=True,checks=['continuous global lattice coverage','measured PS-only long arcs','no duplicated or out-of-radius arcs','GNSS common component gate'])

def main():
    import zipfile
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--gacos-dir',type=Path,default=GACOS);p.add_argument('--gnss-csv',type=Path);p.add_argument('--out',type=Path);p.add_argument('--half-width',type=int,default=240);p.add_argument('--max-new-tiles',type=int,default=90);p.add_argument('--max-nodes',type=int,default=100000);p.add_argument('--max-arcs',type=int,default=650000);p.add_argument('--anchor-cell-m',type=float,default=200);p.add_argument('--long-radius-m',type=float,default=800);p.add_argument('--station-radius-m',type=float,default=100);p.add_argument('--device',choices=['cpu','gpu'],default='cpu');p.add_argument('--batch',type=int,default=32);p.add_argument('--selftest',action='store_true');p.add_argument('--plan-only',action='store_true');a=p.parse_args();backbone_selftest()
    if a.selftest:return
    require(400<a.long_radius_m<=1000 and a.anchor_cell_m>=100 and a.station_radius_m==100,'invalid parameters; fixed 100 m station cohort');a.base=a.base.resolve();sys.path.insert(0,str(a.repo));old=a.base/'hengshui_regional_visual_v1';out=(a.out or a.base/'hengshui_continuous_backbone_v1').resolve();require(out!=old,'refuse overwrite baseline');out.mkdir(parents=True,exist_ok=True);fig=out/'figures';fig.mkdir(exist_ok=True);mark=out/'WORKFLOW_INCOMPLETE';mark.touch();start=time.monotonic()
    m,paths,wins,prev=verify_baseline(a,old);ax,shape,sites,args=open_inputs(a,m);regions=m['regions'];st=np.array([[x+w//2,y+h//2] for x,y,w,h in regions]);points,was,new=coverage_plan(wins,st,a.half_width);require(len(new)<=a.max_new_tiles,'tile budget exceeded');from pystamps.core import RasterWindow
    for w in new:RasterWindow(*w).validate(shape)
    manifest=dict(baseline=str(old),baseline_manifest_sha256=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest(),baseline_tile_fingerprints={str(f):fingerprint(f) for f in paths},new_windows=new,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device=a.device,batch=a.batch,anchor_cell_m=a.anchor_cell_m,long_radius_m=a.long_radius_m,half_width=a.half_width,station_radius_m=a.station_radius_m,max_arcs=a.max_arcs,max_nodes=a.max_nodes)
    manifest=json.loads(json.dumps(manifest));mp=out/'manifest.json'
    if mp.exists():require(json.loads(mp.read_text())==manifest,'resume parameters changed; use new output')
    else:atomic_json(mp,manifest)
    coverage_plot(fig,points,was,new,wins,regions);emit('BACKBONE_PLAN',prior_tiles=len(paths),new_tiles=len(new),target_lattice=len(points),prior_covered=int(was.sum()),planned_coverage=1.,new_pixel_occurrences=len(new)*320*128,new_read_calls=len(new)*len(ax.dates),disk_free_gib=round(shutil.disk_usage(out).free/2**30,2),policy='continuous geometric coverage only; actual scatterer/arc qualification follows')
    if a.plan_only:return
    from pystamps.measurement.native_frontend import process_tile
    from pystamps.measurement.native_project import assemble
    from pystamps.measurement import solver
    td=out/'tiles';td.mkdir(exist_ok=True)
    for i,w in enumerate(new,1):
        f=td/f'tile_{i:03}.npz';j=f.with_suffix('.json')
        if f.exists() and j.exists():
            with np.load(f,allow_pickle=False) as z:np.testing.assert_array_equal(z['window'],w);np.testing.assert_array_equal(z['dates'].astype('U8'),m['dates'])
            rep=json.loads(j.read_text());emit('BACKBONE_TILE_REUSE',tile=i,**rep)
        else:
            z,rep=process_tile(w,*args);atomic_npz(f,z);atomic_json(j,rep);emit('BACKBONE_TILE',tile=i,total=len(new),**rep);del z
        paths.append(f)
    archive=out/'observations.h5'
    if not archive.exists():
        tmp=out/'observations_build.h5'
        for f in (tmp,tmp.with_suffix('.incomplete')):
            if f.exists():os.rename(f,f.with_name(f.name+'.preserved_'+str(time.time_ns())))
        assemble(tmp,ax,(load(f) for f in paths),'EPSG:32650',cell=50,radius=200,max_arcs=a.max_arcs,provenance=manifest);add_backbone(tmp,sites,a);os.replace(tmp,archive)
    with h5py.File(archive,'r') as h:require(h.attrs['status']=='complete_observation_migration' and bool(h.attrs['backbone_complete']) and json.loads(h.attrs['provenance'])==manifest,'archive provenance mismatch')
    frontend_figures(paths,archive,fig,sites);overlap_audit(paths,fig);graph_report(archive,fig,sites)
    sol=out/'solve/solutions.h5';complete=False
    if sol.is_file() and not (sol.parent/'INCOMPLETE').exists() and (sol.parent/'summary.json').is_file():
        with h5py.File(sol,'r') as h:complete=h.attrs['status']=='complete_candidate_adjustment' and Path(h.attrs['source']).resolve()==archive.resolve() and 'linked' in h
    if not complete:
        if sol.parent.exists():os.rename(sol.parent,out/('solve_preserved_'+str(time.time_ns())))
        solver.run(archive,sol.parent,representations=('linked',))
    backend_figures(sol,fig,sites);accepted_backbone(archive,sol,fig,sites);compare_fixed(prev,sol,fig)
    # Preserve unfinished candidate outputs rather than reusing them.
    for name,file in [('aps','precision_candidates.h5'),('physical','physical_candidates.h5')]:
        d=out/name
        if d.exists():
            valid=(d/file).is_file() and (d/'summary.json').is_file() and not (d/'INCOMPLETE').exists()
            if valid:
                with h5py.File(d/file,'r') as h:valid=Path(h.attrs['source']).resolve()==sol.resolve()
            if not valid:os.rename(d,out/(name+'_preserved_'+str(time.time_ns())))
    ap,ph=correction_figures(sol,out,sites,a);gnss_validation(sol,ap,ph,fig,a,sites)
    zipout=out/'hengshui_backbone_figures.zip';tmp=zipout.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(fig.glob('*')):
            if f.is_file():z.write(f,str(f.relative_to(out)))
        for f in [mp,out/'solve/summary.json',out/'aps/summary.json',out/'physical/summary.json']:z.write(f,str(f.relative_to(out)))
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'zip CRC')
    os.replace(tmp,zipout);mark.unlink();emit('BACKBONE_DONE',output=str(out),figures=len(list(fig.glob('*.png'))),archive=str(zipout),seconds=time.monotonic()-start,production_solver_changed=False,publication_allowed=False)
if __name__=='__main__':main()
