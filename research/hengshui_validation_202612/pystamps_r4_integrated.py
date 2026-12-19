#!/usr/bin/env python3
"""R4 candidate chain: exact linked integer propagation + full-support DS production estimate.
Reuses the 129-window Hengshui archive and graph; no rectangle expansion or GNSS fitting.
Uses a separate solver module, retains R2 unchanged and preserves all old products.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,base64,zlib,hashlib,json,time,sys,zipfile,csv,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
BASE=Path('/home/s/software/pystamps-v2-validation');REPO=Path('/home/s/software/pystamps-gamma-v2');RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc')
SITES=np.array([[115.549,37.997],[115.735,37.494]]);NAMES=['HS01','HS02']
SOLVER_BASE_HASH='6edd94ab66456e410638057a10f9b97e79a655f04a0c43eb8861f77b5b4ed3db'
CORE_HASH='2fea2e0699e4cb7e0a33c783b3ef48b398299004a97e8eb1d9c9621854dc6aea'
PAYLOADS={'solver_r4.py': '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', 'full_support_r4.py': 'eNqNVt9v4zYMfs9foXVAY6dyGjtp0cXRcDcM9zTcPVzvoTCMQLXlRK0t+SQ5v/76UZKTuNgGrEVrWqQ+kh8pyjc3N1+6uo5017ZSGfTnd8S04Q01UqVItzU3qNdpJEV9RAVThldHZLYMcWHYhin0qqgottPRt860HRgaaWiN/vr2HQVcFHVXMo3a7VHzApZFxzWYM2SYanSIkWA7wKCvWtadYahklVQQAJdiOrq5uRnxxoUmuqY9IqqRaEejEVghxWow27F1BSkErMXghGq23tGal9hHj1FBRclLahiGDRW8S8ATTICqogXkiZHV6nA5QvADHn9ohmifKGdlT4NPEnJDNa8Mqoa0nSPxAUwd0FeJCiW1ji4OkQEIXTGlUyQk+nz/B9IG9gHhlhguStYy+GfJoVpDvp6EPiz3ZC0R7ZRqqhQ9Qs5h2u6GK0MGXqWsw/RlqPacVLWkJkzl+1B15cnvU0OlZQ6qHabFhy3nzMJU4GfC2qne0pa5QCEBIBC9+CVCAoET/Bwi8IJqJgLPOSHPbsVXYjVzW8uhD28Hr+bYsmD842kcpqVxFk6fgWRtoGnZ4yLQ2XKR342j8Z3OFsvHs/i4zEMEfYU00IzKPEwNCUoTlSab5Rd0z8v9/PFhmiySh3RPTGSmDaMiCNP9Pdl/2rsAZecCcG0HeT2HGN4EFRAZp5uhan5V7bfHi0bg2K53QOlT6CB5qZ0W+khIcWJKBvI9THsWbbYWUGVgl/9OZuFtL69E6DntTYrMr+eEFE74oFVXrReGHriuuOCGBS9e5XZco4O/rN051S08e6Dc5uVEknjTypUXVvoD5ZqBeMx7X+fUULVhhlDPbRymJ2geZzGBZw89LaR4C6zuNDllS7yMz0sXXEsm8WB3NkWxqVlwmoDIDm0QxW8TrwyhMqw2lAR2B2B9hbbFyzyi4cSHdIGEmWQL0dBDAA/9Uxn7dHE6iMkkwfTANUnC0AsQfnM474Ex5u16ZRBjMEwVdOg/TD7trwi2cTyNYFXAJGzEGoZD8Q5FbzRuDthCAFJDhqWy6fhCxbYlGr0icxCawwqsWj6xvnyCYRSz6MEaAc4Kor9k/OZK2+QptHX2lhNvP3FMXVYj4p62CK7iYDe7lvfSQ+f8LsXoSwGV8Dh9B4RQ0eZcTiDSZsNpDY29SiBMh/wr+mwnNlNuIO652QIEdLOEq0cNxnMr4RghDheDBDWCUulOsQbGkh+dGylLYk8fmaVr8OTmZSf4z44FBVbMdEqsYRnmMiPPqmMw5WQnjOuDV7jA7AtcZLvMIuW44QI6fGO2hPt1l3UY3kEZaQ2NRazdbeBBMjDIV4k7/5lT52TuSO1f/HxwkfpY7HjBYI1tT/RXnWZ1BXPQBP2hKgcDcJzM4qdZPIvH2IvJVZxfxQWIcN4rEi2mCwfSDkCyGXa/OQYpwQv85KRojqMHHP3mXq4GoMZxMs1z30Unci1ze1+FqaNOwW1GTdD2xy3HyaXb1cCzx53jeW5vFwU90R6D8+UE+3Tw4G8k5+rgmFmTj3f/Cct3rO0/hQtc4RIupHZqCeNiM/XtuYZTUtRSs+CAWwwfODWBExEnlxEY+B4Zzr1TBsc3n5AoTv+34x7NljvOfyGz8/zlGsocHGBx6AFub/l+zhnG6jwnX2it2X/6a3f/7m/gYb784KLvqmx8PUwb2m2YC4wd4Dx+/JjxHzpjjMZbWldRcSxqsG1e+abj5oh2zEirbLjWwO7giCr2xgr7yTLOR38DFuFnAg=='}

def require(c,m):
    if not c:raise RuntimeError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(p):return [p.stat().st_size,p.stat().st_mtime_ns]
def atomic_json(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));os.replace(t,p)
def atomic_npz(p,**d):
    t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**d);os.replace(t,p)
def stats(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)];return dict(n=int(a.size),rms=float(np.sqrt(np.mean(a*a))),median=float(np.median(a)),p95_abs=float(np.quantile(abs(a),.95))) if a.size else dict(n=0)
def dt(d):return np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in np.asarray(d).astype('U8')])
def rate(d,y):
    t=(dt(d)-dt(d)[0]).astype(float)/365.2425;w=t-t.mean();return np.asarray(y)@(w/(w@w))
def install(a):
    root=a.repo/'pystamps/measurement';require(sha(root/'solver.py')==SOLVER_BASE_HASH,'installed R2 differs from verified source; no patch made');require(sha(root/'optimal_phase_link.py')==CORE_HASH,'verified observation core missing or changed');
    for name,p in PAYLOADS.items():
        data=zlib.decompress(base64.b64decode(p));dst=root/name
        if dst.exists():require(dst.read_bytes()==data,'existing candidate module differs: '+str(dst))
        else:
            tmp=dst.with_suffix('.tmp');tmp.write_bytes(data);os.replace(tmp,dst)
        emit('R4_INSTALL',module=str(dst),sha256=sha(dst))
    sys.path.insert(0,str(a.repo));from pystamps.measurement import solver_r4 as solver,full_support_r4 as full,optimal_phase_link as core
    return solver,full,core

def kernel_selftest(solver,full):
    from types import SimpleNamespace
    # True adjacent integers imply a long edge outside the principal interval.
    p=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]);D=np.eye(4)[p[:,1]]-np.eye(4)[p[:,0]];adj=np.flatnonzero(p[:,1]-p[:,0]==1);ep=np.array([0.,2.9,5.8,8.7]);phi=np.zeros((2,2,len(p)));phi[1,0]=np.angle(np.exp(1j*(D@ep)));H=np.zeros_like(phi);g=np.ones_like(phi);kind=np.zeros(2,int)
    def fit(w,*args):return SimpleNamespace(status=0,parameters=(0.,0.),unwrapped=np.full(len(adj),2.9),model_score=1.,objective_gap=20.,tested_hypotheses=2)
    r,status=solver.arc_fit(phi,H,g,kind,0,1,0,D,np.zeros(len(D)),adj,'linked',None,fit,None,(None,np.eye(3)),None,np.ones((2,2)),lambda scale:None)
    require(status==0,'linked propagation failed');np.testing.assert_allclose(r['ep'],ep,atol=1e-12);np.testing.assert_allclose(phi[1,0]+2*np.pi*r['k'],D@ep,atol=1e-12)
    return ['independent-basis exact redundant-edge propagation',*full.selftest()]

def open_inputs(a,manifest):
    from pystamps.measurement.native_project import RadarDEM
    from pystamps.measurement.native_frontend import parse
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.core import RasterWindow
    from pyproj import Transformer
    d=np.asarray(manifest['dates'],'U8');require(len(d)==84 and d[0]=='20180103' and d[-1]=='20201230','unexpected baseline dates');ref='20210111';rslc=a.rslc_dir
    pars=[parse(rslc/(s+'.rslc.par')) for s in [ref,*d.tolist()]];p0=pars[0];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));wave=o.C/o.scalar(p0,'radar_frequency');dem=RadarDEM(a.base/'20210111_fullres.hgt',shape,[1,1]);orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);readers=[GammaRasterReader.open(rslc/(s+'.rslc'),parameter_file=rslc/(s+'.rslc.par')) for s in d];require(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC shape/dtype mismatch')
    require(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 and q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'incompatible acquisition geometry')
    utm=Transformer.from_crs(4326,32650,always_xy=True);sites=np.column_stack(utm.transform(*SITES.T));return d,wave,sites,(readers,pars,orbs,scene,dem,fast,o,RasterWindow)

def read_base(a):
    old=a.base/'hengshui_regional_visual_v1';back=a.base/'hengshui_continuous_backbone_v1';m=json.loads((old/'manifest.json').read_text());bm=json.loads((back/'manifest.json').read_text());require(not (back/'WORKFLOW_INCOMPLETE').exists() and not (back/'INCOMPLETE').exists(),'backbone workflow incomplete');require(sha(old/'manifest.json')==bm['baseline_manifest_sha256'],'baseline manifest changed')
    for k,v in m['inputs'].items():p=Path(k);require(p.is_file() and fp(p)==v,'source identity changed: '+k)
    for k,v in m['modules'].items():p=Path(k);require(p.is_file() and sha(p)==v,'baseline module changed: '+k)
    # No sources outside the verified R3 inventory are allowed.
    paths=[a.rslc_dir/(s+ext) for s in sorted(set(['20210111',*m['dates']])) for ext in ('.rslc','.rslc.par')];paths.append(a.base/'20210111_fullres.hgt')
    require(all(str(p.resolve()) in m['inputs'] for p in paths),'requested RSLC or DEM differs from verified input manifest')
    archive=back/'observations.h5';prev=back/'solve/solutions.h5'
    with h5py.File(archive,'r') as h,h5py.File(prev,'r') as s:
        require(h.attrs['status']=='complete_observation_migration' and bool(h.attrs['backbone_complete']) and json.loads(h.attrs['provenance'])==bm,'backbone archive provenance mismatch');require(s.attrs['status']=='complete_candidate_adjustment' and Path(s.attrs['source']).resolve()==archive.resolve(),'baseline solution source mismatch');require(len(s['catalog/rad'])==68979 and len(s['catalog/e'])==457264 and len(h['blocks'])==129,'unexpected graph baseline');np.testing.assert_array_equal(s['axis/dates'][:].astype('U8'),m['dates'])
    return m,archive,prev

def fit_one(core,z,ia,ib,ca,cb,pairs,shrink,max_iter):
    # Reconstruct the same normalized complex covariance from actual SLC looks.
    A,na=core.covariance(z[:,ia]);B,nb=core.covariance(z[:,ib]);u,v=pairs.T
    e=max(float(np.max(abs(A[u,v]-ca))),float(np.max(abs(B[u,v]-cb))))
    require(np.allclose(A[u,v],ca,rtol=2e-5,atol=2e-6) and np.allclose(B[u,v],cb,rtol=2e-5,atol=2e-6),f'raw edge parity failed: {e:.5g} rad/complex magnitude')
    C,L=core.covariance(z[:,np.r_[ia,ib]]);require(L==na+nb,'pooled support identity failed')
    fit=core.fit(C,shrink,max_iter=max_iter)
    p=fit['p'].conj();p*=p[0].conj();emi=fit['emi'].conj();emi*=emi[0].conj();rank=fit['information_rank'];grad=fit['gradient'];cond=fit['information_condition'];lo=fit['information_min'];gain=fit['emi_objective']-fit['objective']
    # This is numerical qualification only; full rank does not imply high precision.
    ok=bool(rank==len(p)-1 and np.isfinite(cond) and lo>0 and grad<=1e-3 and gain>=-1e-8)
    return p,emi,np.array([L,rank,lo,cond,grad,gain,e,fit['shrink']],float),ok

def tile_full(core,args,w,idx,ma,mb,ca,cb,pairs,wave,shrink,max_iter,workers):
    readers,pars,orbs,scene,dem,fast,o,RasterWindow=args;x,y,nx,ny=map(int,w);T=len(readers);t0=time.monotonic()
    require(idx.shape==ma.shape==mb.shape and not np.any(ma&mb) and np.all(idx>=0) and np.all(idx<nx*ny),'invalid support indices');require(np.all(ma.sum(1)>=40)&np.all(mb.sum(1)>=40),'cached support too small')
    looks=np.unique(idx[ma|mb]);mapping=np.full(nx*ny,-1,int);mapping[looks]=np.arange(len(looks));ai=[mapping[row[m]] for row,m in zip(idx,ma)];bi=[mapping[row[m]] for row,m in zip(idx,mb)];require(all(len(np.unique(np.r_[a,b]))==len(a)+len(b) for a,b in zip(ai,bi)),'duplicated full-support look');rw=RasterWindow(*map(int,w));z=np.stack([r.read(rw).ravel()[looks] for r in readers]).astype('c8',copy=False);rs=time.monotonic()-t0
    pt=np.column_stack((x+looks%nx,y+looks//nx)).astype(float);he=np.asarray(dem[y:y+ny,x:x+nx],float).ravel()[looks];require(np.isfinite(he).all(),'DEM invalid');near=o.scalar(pars[0],'near_range_slc');dr=o.scalar(pars[0],'range_pixel_spacing');err=0.;t0=time.monotonic()
    for j in range(0,len(looks),4096):
        k=min(j+4096,len(looks));R,_,_=fast.sim_points(pt[j:k],he[j:k],pars,orbs,0,scene,'poly8',diagnostics=[]);err=max(err,float(np.max(abs(R[0]-near-dr*pt[j:k,0]))));z[:,j:k]*=np.exp(1j*4*np.pi/wave*(R[1:]-R[:1])).astype('c8')
    require(err<.003,'range geometry failure');gs=time.monotonic()-t0;t0=time.monotonic()
    def task(i):return fit_one(core,z,ai[i],bi[i],ca[i],cb[i],pairs,shrink,max_iter)
    with ThreadPoolExecutor(max_workers=workers) as pool:r=list(pool.map(task,range(len(idx))))
    p=np.stack([v[0] for v in r]);emi=np.stack([v[1] for v in r]);diag=np.stack([v[2] for v in r]);valid=np.array([v[3] for v in r],bool)
    return p,emi,diag,valid,dict(read_seconds=rs,geometry_seconds=gs,fit_seconds=time.monotonic()-t0,range_max_error_m=err,reads=T,unique_looks=len(looks),points=len(idx),numerically_qualified=int(valid.sum()),max_edge_replay_error=float(diag[:,6].max()))

def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig);emit('R4_FIGURE',file=str(path))
def marks(ax,sites):
    for name,p in zip(NAMES,sites/1000):ax.plot(*p,'k*',ms=10);ax.annotate(name,p,xytext=(4,4),textcoords='offset points')
def spatial(ax,xy,vals,title,sites,cmap='viridis',lim=None):
    m=np.isfinite(vals);kw={} if lim is None else dict(vmin=lim[0],vmax=lim[1]);
    if m.any():im=ax.scatter(*xy[m].T/1000,c=vals[m],s=4,linewidths=0,cmap=cmap,**kw);ax.figure.colorbar(im,ax=ax,shrink=.8)
    else:ax.text(.5,.5,'No qualified observations',ha='center',transform=ax.transAxes)
    marks(ax,sites);ax.set(title=title,xlabel='Easting (km)',ylabel='Northing (km)');ax.set_aspect('equal',adjustable='datalim')

def fixed_sites(xy,kind,ok,comp,sites):
    dist=np.linalg.norm(xy[:,None,:]-sites[None,:,:],axis=2);ms=[ok&(kind==0)&(dist[:,j]<=100) for j in (0,1)];shared=set(comp[ms[0]])&set(comp[ms[1]]);support=[dict(site=name,ps=int(v.sum()),components=sorted(map(int,set(comp[v]))),nearest_ps_m=float(dist[ok&(kind==0),j].min()) if np.any(ok&(kind==0)) else None) for j,(name,v) in enumerate(zip(NAMES,ms))]
    if not shared:return None,support
    c=min(shared,key=lambda k:(-min(np.sum(v&(comp==k)) for v in ms),int(k)));ids=[]
    for j in (0,1):
        ii=np.flatnonzero(ms[j]&(comp==c));ids.append(ii[np.argsort(dist[ii,j],kind='stable')[:5]])
    return (int(c),ids),support

def gnss(a,fig,sites,xy,kind,ok,comp,Y,d,baselineY):
    sel,support=fixed_sites(xy,kind,ok,comp,sites);rep=dict(status='blocked_no_common_component',support=support,metrics={},policy='same component, geometry-only 100 m PS selection; approximate antenna coordinates; no GNSS fit')
    f,aa=plt.subplots(1,2,figsize=(11,5));
    for j,ax in enumerate(aa):
        dist=np.linalg.norm(xy-sites[j],axis=1);m=dist<=2500;s=m&ok&(kind==0);ax.scatter(*((xy[m]-sites[j])/1000).T,c='0.8',s=2);ax.scatter(*((xy[s]-sites[j])/1000).T,c=comp[s]%20,cmap='tab20',s=8);ax.plot(0,0,'k*',ms=10);ax.add_patch(plt.Circle((0,0),.1,fill=False,color='k'));ax.set(title=NAMES[j],xlabel='East offset (km)',ylabel='North offset (km)');ax.set_aspect('equal')
    save(f,fig/'06_gnss_support.png');truth=a.base/'hengshui_s61_ultimate_aps_v1/station_differential.csv';require(truth.is_file(),'missing independent GNSS CSV')
    with truth.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    require(rows and {'date','gnss_mm'}<=set(rows[0]),'GNSS cache schema mismatch');gd=np.array([r['date'].replace('-','') for r in rows]);gy=np.array([float(r['gnss_mm']) for r in rows]);require(len(np.unique(gd))==len(gd),'duplicate GNSS dates')
    f,aa=plt.subplots(2,1,figsize=(11,7),sharex=True)
    if sel is None:
        m=np.isfinite(gy);aa[0].plot(dt(gd[m]),gy[m]-gy[m][0],label='GNSS HS01-HS02');aa[1].text(.5,.5,'No common qualified component: no InSAR comparison',ha='center',transform=aa[1].transAxes)
    else:
        c,ii=sel;common,di,gi=np.intersect1d(d,gd[np.isfinite(gy)],return_indices=True);require(len(common)>=10,'insufficient GNSS overlap');gy=gy[np.isfinite(gy)][gi];gy=gy-gy[0];aa[0].plot(dt(common),gy,'k-',label='GNSS HS01-HS02');rep.update(status='exploratory_station_neighborhood_differential',component=c,point_indices=[v.tolist() for v in ii])
        for name,Z in [('R4 split A',baselineY),('R4 full-support',Y)]:
            v=np.median(Z[ii[0]][:,di],axis=0)-np.median(Z[ii[1]][:,di],axis=0);v-=v[0];res=v-gy;aa[0].plot(dt(common),v,label=name);aa[1].plot(dt(common),res,label=name);rep['metrics'][name]=dict(los_mm=stats(res),increments_mm=stats(np.diff(res)),rate_bias_mm_yr=float(rate(common,res)))
        aa[1].legend()
    aa[0].legend();aa[0].set(ylabel='Relative LOS (mm)',title='Independent GNSS, no fitted correction');aa[1].set(ylabel='InSAR - GNSS (mm)',xlabel='Date');save(f,fig/'07_gnss_validation.png');return rep

def run(a,solver,full,core):
    start=time.monotonic();m,archive,prev=read_base(a);d,wave,sites,args=open_inputs(a,m);out=(a.out or a.base/'hengshui_r4_integrated_v1').resolve();require(out not in [archive.parent,prev.parent] and out!=a.base.resolve(),'refuse baseline overwrite');out.mkdir(parents=True,exist_ok=True);fig=out/'figures';fig.mkdir(exist_ok=True);cache=out/'full_support_tiles';cache.mkdir(exist_ok=True);mark=out/'WORKFLOW_INCOMPLETE';mark.touch()
    signature=dict(archive=str(archive),archive_identity=fp(archive),old_solution_identity=fp(prev),script=sha(__file__),source_manifest_sha256=sha(a.base/'hengshui_regional_visual_v1/manifest.json'),shrinkage=.35,max_iter=a.max_iter,solver_hash=sha(a.repo/'pystamps/measurement/solver_r4.py'),core_hash=CORE_HASH,scope='same 129 windows; full support on qualified DS only')
    mp=out/'manifest.json'
    if mp.exists():require(json.loads(mp.read_text())==signature,'R4 resume fingerprint changed; use a new --out')
    else:atomic_json(mp,signature)
    sol=out/'solve/solutions.h5';complete=False
    if sol.is_file() and not (sol.parent/'INCOMPLETE').exists():
        with h5py.File(sol,'r') as h:complete=h.attrs.get('status')=='complete_candidate_adjustment' and Path(h.attrs['source']).resolve()==archive.resolve() and 'linked' in h
    if not complete:
        if sol.parent.exists():os.rename(sol.parent,out/('solve_preserved_'+str(time.time_ns())))
        solver.run(archive,sol.parent,representations=('linked',))
    with h5py.File(sol,'r') as h,h5py.File(prev,'r') as old,h5py.File(archive,'r') as obs:
        g=h['linked'];ok=g['candidate'][:].astype(bool);comp=g['component'][:];ref=g['reference_index'][:];Y=g['total_los_mm'][:];xy=h['catalog/xy'][:];kind=h['catalog/kind'][:];rad=h['catalog/rad'][:];e=h['catalog/e'][:];occ=h['catalog/occ'][:];factor=float(h.attrs['los_factor_mm_per_rad']);pairs=h['axis/pairs'][:];tr=h['axis/train_mask'][:].astype(bool);np.testing.assert_array_equal(h['axis/dates'][:].astype('U8'),d);require(abs(factor+1000*wave/(4*np.pi))<1e-10,'wavelength mismatch');np.testing.assert_array_equal(rad,old['catalog/rad'][:]);np.testing.assert_array_equal(e,old['catalog/e'][:]);np.testing.assert_array_equal(occ,obs['legacy_arcs/catalog_occurrence_index'][:]);np.testing.assert_array_equal(rad,obs['catalog/radar_xy'][:][occ]);np.testing.assert_array_equal(kind,obs['catalog/kind'][:][occ]);src=obs['catalog/source_id'][:][occ];ix=obs['catalog/source_index'][:][occ];reason=g['local_reason'][:];oldreason=old['linked/local_reason'][:];oldok=old['linked/candidate'][:].astype(bool);oldcomp=old['linked/component'][:];ids=g['local_arc_index'][:];keep=g['sync_keep'][:].astype(bool)
        rep=dict(old_local=int((oldreason==0).sum()),new_local=int((reason==0).sum()),old_closure_reject=int((oldreason==9).sum()),new_closure_reject=int((reason==9).sum()),recovered_from_old_closure=int(((oldreason==9)&(reason==0)).sum()),old_nodes=int(oldok.sum()),new_nodes=int(ok.sum()),old_components=len(set(oldcomp[oldok])),new_components=len(set(comp[ok])),sync_kept=int(keep.sum()),note='fixed graph, only linked redundant-edge integer propagation changed; no truth claim');emit('R4_NETWORK',**rep)
        n=len(ok);T=len(d);ep=np.full((n,T),np.nan+1j*np.nan,'c16');em=ep.copy();diag=np.full((n,8),np.nan);pv=np.zeros(n,bool);reads=0;reused=0;processed=0
        for k in sorted(set(src[ok])):
            block=obs[f'blocks/tile_{k:04d}'];ps=np.flatnonzero(ok&(src==k)&(kind==0));ds=np.flatnonzero(ok&(src==k)&(kind==1));p=block['ps'];q=block['ds'];
            if len(ps):
                j=ix[ps];np.testing.assert_array_equal(p['radar_xy'][:][j],rad[ps]);ep[ps]=p['epoch_phasor'][:][j];em[ps]=ep[ps];pv[ps]=p['epoch_valid'][:][j].astype(bool)
            if not len(ds):continue
            j=ix[ds];np.testing.assert_array_equal(q['a/radar_xy'][:][j],rad[ds]);np.testing.assert_array_equal(q['b/radar_xy'][:][j],rad[ds]);w=block['window'][:];f=cache/f'tile_{k:04d}.npz'
            if f.exists():
                with np.load(f,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['graph_ids'],ds);np.testing.assert_array_equal(z['radar_xy'],rad[ds]);np.testing.assert_array_equal(z['dates'],d);ep[ds]=z['phase'];em[ds]=z['emi'];diag[ds]=z['diagnostics'];pv[ds]=z['valid'];require(np.isfinite(ep[ds]).all(),'incomplete cached phase')
                reused+=1;emit('R4_FULL_REUSE',tile=int(k),points=len(ds),qualified=int(pv[ds].sum()))
            else:
                z,emi,D,V,rr=tile_full(core,args,w,q['look_indices'][:][j],q['look_mask_a'][:][j].astype(bool),q['look_mask_b'][:][j].astype(bool),q['a/direct_complex'][:][j],q['b/direct_complex'][:][j],pairs,wave,.35,a.max_iter,a.workers)
                atomic_npz(f,graph_ids=ds,radar_xy=rad[ds],dates=d,phase=z,emi=emi,diagnostics=D,valid=V);ep[ds]=z;em[ds]=emi;diag[ds]=D;pv[ds]=V;reads+=rr['reads'];processed+=1;emit('R4_FULL_TILE',tile=int(k),**rr)
    F,why,D=full.relative_full(ep,pv,Y,ok,ref,comp,factor,d);E,ew,ed=full.relative_full(em,pv,Y,ok,ref,comp,factor,d);good=why==0;fixed=good&(ew==0)&(kind==1)&(np.arange(n)!=ref);dsok=ok&(kind==1);delta=F[fixed]-E[fixed];
    frep=dict(qualified_split_nodes=int(ok.sum()),full_nodes=int(good.sum()),split_ds_nodes=int(dsok.sum()),full_ds_nodes=int((good&dsok).sum()),full_ps_nodes=int((good&(kind==0)).sum()),full_components=len(set(comp[good])),numeric_ds_qualified=int((pv&dsok).sum()),reason_counts={str(int(k)):int(v) for k,v in zip(*np.unique(why[ok],return_counts=True))},full_vs_split_a_mm=stats(F[good]-Y[good,0]),full_vs_split_rate_mm_yr=stats(rate(d,F[good]-Y[good,0])),full_mle_vs_full_emi_mm=stats(delta),full_mle_vs_full_emi_rate_mm_yr=stats(rate(d,delta)),information_min=stats(diag[dsok,2]),information_condition=stats(diag[dsok,3]),gradient=stats(diag[dsok,4]),objective_gain=stats(diag[dsok,5]),reads_this_run=reads,new_tiles=processed,reused_tiles=reused,scope='full-support total LOS conditioned on qualified A/B integers; no unconditional deformation or absolute precision')
    emit('R4_FULL_RESULT',**frep)
    # Store immutable candidate output separate from R2 and from APS correction products.
    result=out/'full_support_candidates.h5';tmp=result.with_suffix('.tmp.h5')
    if tmp.exists():tmp.unlink()
    with h5py.File(tmp,'x') as h:
        h.attrs.update(schema='pystamps.measurement.r4.full_support.v1',source=str(sol),status='complete_candidate',los_factor_mm_per_rad=factor,covariance_status='conditional_Fisher_diagnostic_per_independent_look_not_calibrated',publication_allowed=False,diagnostic_columns='looks,information_rank,min_eigenvalue,condition,gradient,objective_gain,raw_complex_replay_error,shrinkage',reason_codes='0 qualified,1 split or full-reference unavailable,2 split-branch ambiguity or disagreement,3 isolated reference')
        for name,v in dict(dates=d.astype('S8'),radar_xy=rad,xy_m=xy,kind=kind,component=comp,reference_index=ref,split_candidate=ok,full_candidate=good,full_emi_candidate=ew==0,full_native_canonical_phasor=ep,full_emi_phasor=em,full_diagnostics=diag,branch_diagnostics=D,reason=why,total_los_mm=F,full_emi_total_los_mm=E,split_total_los_mm=Y).items():h.create_dataset(name,data=v,compression='lzf')
    os.replace(tmp,result)
    # Reuse unchanged front-end figures with explicit provenance; no fabricated corrected products.
    unchanged=fig/'unchanged_R3';unchanged.mkdir(exist_ok=True)
    for name in ('01_continuous_coverage.png','02_geometry.png','03_ps_selection.png','03b_overlap_invariance.png','04_shp_covariance.png','05_phase_link.png','05b_ds_observation_matrix.png','06_temporal_quality.png','07_ds_bias_diagnostic.png','08_candidate_graph.png','08b_multiscale_candidates.png','09_runtime_and_inventory.png'):
        p=archive.parent/'figures'/name
        if p.is_file():shutil.copy2(p,unchanged/name)
    rec=(oldreason==9)&(reason==0);f,ax=plt.subplots(figsize=(8,8));ax.scatter(*xy.T/1000,s=.5,c='0.8');
    if np.any(rec):ax.add_collection(LineCollection(xy[e[rec]]/1000,colors='tab:orange',linewidths=.6,alpha=.8))
    marks(ax,sites);ax.set(title=f'Former closure rejects now locally accepted: {int(rec.sum())}',xlabel='Easting (km)',ylabel='Northing (km)');ax.set_aspect('equal',adjustable='datalim');save(f,fig/'08_recovered_arcs.png')
    f,aa=plt.subplots(1,2,figsize=(12,6));spatial(aa[0],xy[ok],comp[ok]%20,'R4 split components (cyclic colors)',sites,'tab20');spatial(aa[1],xy[good],comp[good]%20,'Full-support qualified components',sites,'tab20');save(f,fig/'01_network_components.png')
    f,aa=plt.subplots(1,2,figsize=(11,4));keys=sorted(set(reason)|set(oldreason));x=np.arange(len(keys));aa[0].bar(x-.2,[np.sum(oldreason==k) for k in keys],.4,label='R2');aa[0].bar(x+.2,[np.sum(reason==k) for k in keys],.4,label='R4');aa[0].set(xticks=x,xticklabels=keys,xlabel='Local arc reason code',ylabel='Arcs');aa[0].legend();aa[1].bar(['R2','R4 split','R4 full'],[oldok.sum(),ok.sum(),good.sum()]);aa[1].set(ylabel='Qualified nodes including references');save(f,fig/'02_integer_and_coverage.png')
    f,aa=plt.subplots(1,3,figsize=(15,6));spatial(aa[0],xy[dsok],diag[dsok,0],'Full SHP looks (not independent)',sites);spatial(aa[1],xy[dsok],np.log10(np.maximum(diag[dsok,3],1)),'log10 conditional Fisher condition',sites);spatial(aa[2],xy[dsok],diag[dsok,5],'MLE objective gain over full EMI',sites);save(f,fig/'03_full_support_information.png')
    f,aa=plt.subplots(1,2,figsize=(12,6));spatial(aa[0],xy[good],np.sqrt(np.mean((F[good]-Y[good,0])**2,axis=1)),'Full minus split A LOS RMS (mm)',sites,'magma');spatial(aa[1],xy[good],rate(d,F[good]-Y[good,0]),'Full minus split A rate (mm/yr)',sites,'RdBu_r',(-2,2));save(f,fig/'04_fixed_support_difference.png')
    f,aa=plt.subplots(1,2,figsize=(12,6));candidates=sorted(set(comp[good]),key=lambda k:-int(np.sum(good&(comp==k))))[:2]
    for j,ax in enumerate(aa):
        if j>=len(candidates):ax.text(.5,.5,'No further qualified component',ha='center',transform=ax.transAxes);continue
        k=candidates[j];i=good&(comp==k);spatial(ax,xy[i],rate(d,F[i]),f'Component {k}: relative total LOS rate (mm/yr)',sites,'RdBu_r',(-30,30))
    save(f,fig/'05_component_rates.png');gr=gnss(a,fig,sites,xy,kind,good,comp,F,d,Y[:,0]);emit('R4_GNSS',**gr)
    summary=dict(network=rep,full_support=frep,gnss=gr,seconds=time.monotonic()-start,production_solver_changed=False,publication_allowed=False);atomic_json(out/'summary.json',summary);zpath=out/'hengshui_r4_figures.zip';tmp=zpath.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in [*sorted(fig.rglob('*.png')),out/'summary.json',out/'manifest.json']:z.write(p,str(p.relative_to(out)))
    os.replace(tmp,zpath);mark.unlink();emit('R4_DONE',output=str(out),archive=str(zpath),**summary)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--out',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--max-iter',type=int,default=200);p.add_argument('--selftest',action='store_true');a=p.parse_args();require(1<=a.workers<=16 and 50<=a.max_iter<=400,'invalid fit controls')
    solver,full,core=install(a);emit('R4_SELFTEST',checks=kernel_selftest(solver,full));
    if not a.selftest:run(a,solver,full,core)
if __name__=='__main__':main()
