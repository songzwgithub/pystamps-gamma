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
def correction_figures(solution,out,sites,a):
    from pystamps.measurement import precision_backend as pb,physical_validation as pv
    aps=out/'aps';phys=out/'physical'
    if not (aps/'summary.json').is_file():
        require(not aps.exists(),'unfinished APS output; inspect '+str(aps));pb.run(solution,aps,a.base,Path('.'),compare=False)
    require((aps/'precision_candidates.h5').is_file() and not (aps/'INCOMPLETE').exists(),'APS output incomplete')
    if not (phys/'summary.json').is_file():
        require(not phys.exists(),'unfinished physical output; inspect '+str(phys));phys.mkdir(exist_ok=False);pv.run(SimpleNamespace(solution=solution,base=a.base,rslc_dir=a.rslc_dir,dem=a.base/'20210111_fullres.hgt',gacos_dir=a.gacos_dir,truth=None),phys)
    with h5py.File(aps/'precision_candidates.h5','r') as h:
        x=h['xy_m'][:];m=h['candidate'][:].astype(bool);r=h['protected_aps_mm'][:];test=h['mcf_tests'][:];flag=h['mcf_disagreements'][:];mapfig(out/'figures','14_aps_and_mcf.png',x[m],[(np.sqrt(np.mean(r[m]**2,axis=1)),'Protected APS candidate RMS','magma',None,'mm'),(test[m],'MCF test count','viridis',None,'count'),(flag[m],'MCF disagreement count','magma',None,'count')],sites)
    with h5py.File(phys/'physical_candidates.h5','r') as h:
        m=h['candidate'][:].astype(bool);x=h['xy_m'][:];r=h['los_error_mm'][:];mapfig(out/'figures','15_physical_correction.png',x[m],[(np.sqrt(np.mean(r[m]**2,axis=1)),'GACOS relative correction RMS','magma',None,'mm'),(rate(h['dates'][:],r[m]),'GACOS relative rate correction','RdBu_r',(-5,5),'mm/yr')],sites)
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

ORIGINAL_SHA='822555e2ea4e6dbe09f46e10b721b2bd6b2ccc25c508e40f47e3fed81b8eb70e'
FRONT_FIGURES=['01_input_and_extent.png','01b_first_epoch_amplitude.png','02_geometry.png','03_ps_selection.png','04_shp_covariance.png','05_phase_link.png','05b_ds_observation_matrix.png','06_temporal_quality.png','07_ds_bias_diagnostic.png','08_candidate_graph.png','09_runtime_and_inventory.png']+[f'{n}_{s}.png' for s in ('direct','linked') for n in ('10_integer','11_components','12_deformation','13_reliability')]
FINAL_FIGURES=['14_aps_and_mcf.png','15_physical_correction.png','16_gnss_support.png','17_gnss_validation.png']

def validate_completed(out, *, verify_files=True):
    """Check both completed atomic HDF5 products before moving legacy marker."""
    archive=out/'observations.h5';solution=out/'solve/solutions.h5'
    manifest=json.loads((out/'manifest.json').read_text());summary=json.loads((out/'solve/summary.json').read_text());require(manifest['script']==ORIGINAL_SHA,'not the original stage-audit manifest');require(summary['status']=='R2_candidate_adjustment_complete' and not (out/'solve/INCOMPLETE').exists(),'solve incomplete')
    if verify_files:
        for p,v in manifest['inputs'].items():require(Path(p).is_file() and fingerprint(Path(p))==v,'source fingerprint changed: '+p)
        for p,v in manifest['modules'].items():require(Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==v,'source module changed: '+p)
    with h5py.File(archive,'r') as h,h5py.File(solution,'r') as z:
        require(h.attrs.get('schema')=='pystamps.measurement.v1' and h.attrs.get('status')=='complete_observation_migration','archive not complete');require(json.loads(h.attrs['provenance'])==manifest,'archive/manifest mismatch')
        require(z.attrs.get('schema')=='pystamps.measurement.r2.v1' and z.attrs.get('status')=='complete_candidate_adjustment','solve status mismatch');require(Path(z.attrs['source']).resolve()==archive.resolve(),'solve/source path mismatch')
        for k in ('dates','pairs','train_mask'):np.testing.assert_array_equal(h['axis/'+k][:],z['axis/'+k][:])
        d=z['axis/dates'][:].astype('U8');np.testing.assert_array_equal(d,manifest['dates']);require(len(d)==84 and d[0]=='20180103' and d[-1]=='20201230' and len(z['axis/pairs'])==246,'unexpected date network')
        occ=z['catalog/occ'][:];e=z['catalog/e'][:];rad=z['catalog/rad'][:];xy=z['catalog/xy'][:];kind=z['catalog/kind'][:];n=len(rad);require(np.all((occ>=0)&(occ<len(h['catalog/radar_xy']))) and np.all((e>=0)&(e<n)),'source indices out of bounds')
        np.testing.assert_array_equal(occ,h['legacy_arcs/catalog_occurrence_index'][:]);np.testing.assert_array_equal(e,h['legacy_arcs/edges'][:]);np.testing.assert_array_equal(rad,h['catalog/radar_xy'][:][occ]);np.testing.assert_array_equal(kind,h['catalog/kind'][:][occ]);np.testing.assert_allclose(xy,h['catalog/xy_m'][:][occ],rtol=0,atol=1e-8)
        require(len(np.unique(np.column_stack((rad,kind)),axis=0))==n,'duplicate identities')
        reports={r['representation']:r for r in summary['reports']};res={}
        for b in ('direct','linked'):
            g=z[b];m=g['candidate'][:].astype(bool);c=g['component'][:];r=g['reference_index'][:];y=g['total_los_mm'][:];require(y.shape==(n,2,len(d)) and m.shape==(n,) and np.isfinite(y[m]).all(),'invalid solution dimensions or values');rr=r[m];require(np.all((rr>=0)&(rr<n)) and m[rr].all() and np.array_equal(c[m],c[rr]) and np.allclose(y[rr],0,atol=1e-6),'invalid reference')
            rep=reports[b];require(int(m.sum())==rep['candidate_nodes']+rep['reference_nodes'],'summary/solution count mismatch');res[b]=dict(nodes=int(m.sum()),components=int(len(np.unique(c[m]))),nonreference=rep['candidate_nodes'])
    require(all((out/'figures'/k).is_file() and (out/'figures'/k).stat().st_size>100 for k in FRONT_FIGURES),'missing completed stage figures')
    emit('RESUME_VERIFIED',archive=str(archive),solution=str(solution),nodes=n,arcs=len(e),dates=len(d),branches=res,figures=len(FRONT_FIGURES));return solution

def marker_transition(out):
    old=out/'INCOMPLETE';new=out/'WORKFLOW_INCOMPLETE'
    # No bypass of a genuinely incomplete observation archive. Caller must
    # first verify the complete archive, solver, source identity and figures.
    if old.exists():
        require(old.is_file() and not new.exists(),'conflicting workflow markers');os.replace(old,new)
    else:new.touch(exist_ok=True)
    emit('RESUME_MARKER',observation_archive='verified_complete',workflow_pending=str(new));return new

def verify_candidate(path,solution,schema):
    with h5py.File(path,'r') as h,h5py.File(solution,'r') as s:
        require(h.attrs.get('schema')==schema and Path(h.attrs['source']).resolve()==solution.resolve(),'candidate provenance mismatch: '+str(path));np.testing.assert_array_equal(h['radar_xy'][:],s['catalog/rad'][:]);np.testing.assert_array_equal(h['kind'][:],s['catalog/kind'][:]);np.testing.assert_array_equal(h['component'][:],s['linked/component'][:]);np.testing.assert_array_equal(h['reference_index'][:],s['linked/reference_index'][:]);require(not bool(h.attrs.get('publication_allowed',True)),'unexpected publication flag')

def resume_corrections(solution,out,sites,a):
    from pystamps.measurement import precision_backend as pb,physical_validation as pv
    aps=out/'aps';phys=out/'physical'
    for folder,schema,name in [(aps,'pystamps.measurement.precision_candidate.v1','precision_candidates.h5'),(phys,'pystamps.measurement.physical_candidate.v1','physical_candidates.h5')]:
        if folder.exists():
            complete=(folder/'summary.json').is_file() and (folder/name).is_file() and not (folder/'INCOMPLETE').exists()
            if complete:
                verify_candidate(folder/name,solution,schema);json.loads((folder/'summary.json').read_text());emit('RESUME_REUSE',stage=folder.name)
            else:
                # Preserve an interrupted correction attempt, never delete data.
                backup=out/(folder.name+'_interrupted_'+time.strftime('%Y%m%d_%H%M%S'));require(not backup.exists(),'backup path exists');os.rename(folder,backup);emit('RESUME_PRESERVED',path=str(backup))
    ap,ph=correction_figures(solution,out,sites,a)
    verify_candidate(ap,solution,'pystamps.measurement.precision_candidate.v1');verify_candidate(ph,solution,'pystamps.measurement.physical_candidate.v1');return ap,ph

def package(out):
    import zipfile
    fig=out/'figures';names=FRONT_FIGURES+FINAL_FIGURES
    require(all((fig/k).is_file() and (fig/k).stat().st_size>100 for k in names),'figure set incomplete')
    target=out/'hengshui_stage_figures.zip';tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k in names:z.write(fig/k,'figures/'+k)
        for f in [out/'manifest.json',out/'solve/summary.json',out/'aps/summary.json',out/'physical/summary.json',fig/'gnss_summary.json',fig/'gnss_series.json']:
            if f.is_file():z.write(f,str(f.relative_to(out)))
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'zip CRC error')
    os.replace(tmp,target);return target

def main():
    p=argparse.ArgumentParser(description='Resume completed Hengshui regional stage audit; no SAR reread or R2 solve.');p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--gacos-dir',type=Path,default=GACOS);p.add_argument('--gnss-csv',type=Path);p.add_argument('--out',type=Path);p.add_argument('--station-radius-m',type=float,default=100);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'INCOMPLETE').touch();m=marker_transition(p);assert m.exists() and not (p/'INCOMPLETE').exists();assert marker_transition(p)==m
        emit('RESUME_SELFTEST',passed=True,checks=['workflow marker migration and repeat safety','existing station and rate tests']);return
    require(a.station_radius_m>0,'invalid station radius');a.base=a.base.resolve();out=(a.out or a.base/'hengshui_regional_visual_v1').resolve();require(out.is_dir(),'existing regional output required');sys.path.insert(0,str(a.repo));start=time.monotonic()
    solution=validate_completed(out);mark=marker_transition(out)
    from pyproj import Transformer
    sites=np.column_stack(Transformer.from_crs(4326,32650,always_xy=True).transform(*SITES.T));fig=out/'figures'
    ap,ph=resume_corrections(solution,out,sites,a);gnss_validation(solution,ap,ph,fig,a,sites);target=package(out);mark.unlink();emit('STAGE_DONE',output=str(out),figures=len(FRONT_FIGURES)+len(FINAL_FIGURES),figure_archive=str(target),seconds=time.monotonic()-start,sar_raster_reads=0,r2_recomputed=False,production_solver_changed=False,publication_allowed=False)
if __name__=='__main__':main()
