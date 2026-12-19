#!/usr/bin/env python3
"""Install the conditional likelihood phase-linking kernel and compare on existing Hengshui tiles.
No rectangular expansion, no change to the current production solver, no GNSS fitting.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,sys,time,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KERNEL='"""Conditional Gaussian phase linking with full support and explicit covariance model.\nNative SLC convention: C[i,j] = z[i] conj(z[j]); p has the native epoch sign.\nNo claim of global ML optimum or independence of spatial looks.\n"""\nimport numpy as np\nfrom scipy.linalg import eigh, cho_factor, cho_solve\nfrom scipy.optimize import minimize\n\n\ndef covariance(z):\n    z=np.asarray(z,dtype=np.complex128)\n    if z.ndim!=2: raise ValueError(\'expected (epoch, look)\')\n    valid=np.all(np.isfinite(z)&(np.abs(z)>0),axis=0);z=z[:,valid]\n    if z.shape[1]<2: raise ValueError(\'too few finite complete looks\')\n    s=z@z.conj().T;d=np.sqrt(s.diagonal().real)\n    if np.any(d<=0): raise ValueError(\'zero epoch power\')\n    C=s/d[:,None]/d[None,:]\n    C=(C+C.conj().T)*.5;np.fill_diagonal(C,1)\n    return C,z.shape[1]\n\n\ndef gauge(p):\n    p=np.asarray(p); p=np.exp(1j*np.angle(p));return p*p[0].conj()\n\n\ndef phase_model(C,shrink=.1,floor=1e-3):\n    C=np.asarray(C,np.complex128);n=len(C)\n    if C.shape!=(n,n) or not np.isfinite(C).all() or not np.allclose(C,C.conj().T,atol=1e-8) or not np.allclose(np.diag(C),1):raise ValueError(\'invalid coherence\')\n    if not 0<=shrink<1:raise ValueError(\'invalid shrinkage\')\n    G=np.abs(C);lam=float(eigh(G,eigvals_only=True,subset_by_index=[0,0])[0]);rho=max(shrink,(floor-lam)/(1-lam) if lam<floor else 0.)\n    G=(1-rho)*G+rho*np.eye(n);fac=cho_factor(G);Gi=cho_solve(fac,np.eye(n));M=Gi*C;M=(M+M.conj().T)*.5\n    return G,Gi,M,rho\n\n\ndef objective(p,M):return float(np.real(np.vdot(p,M@p)))\n\n\ndef refine(p,M,max_iter=200,tol=1e-7):\n    p=gauge(p);hist=[objective(p,M)];B=np.eye(len(p))*np.max(np.sum(abs(M),axis=1))-M\n    for _ in range(max_iter):\n        x=B@p;new=gauge(np.where(abs(x)>1e-15,x,p));v=objective(new,M)\n        if v>hist[-1]+1e-9*max(1,abs(hist[-1])):raise RuntimeError(\'nonmonotone likelihood\')\n        hist.append(v);p=new\n        grad=np.max(abs(2*np.imag(p.conj()*(M@p))))\n        if grad<=tol:break\n    # Solve the phase-only nonlinear objective with an analytic gradient.\n    # The gauge is fixed at epoch zero; no free modulus or global phase.\n    def fun(theta):\n        q=np.exp(1j*np.r_[0.,theta]);mq=M@q\n        return float(np.real(np.vdot(q,mq))),2*np.imag(q.conj()*mq)[1:]\n    result=minimize(fun,np.angle(p[1:]),jac=True,method=\'L-BFGS-B\',options={\'maxiter\':max_iter,\'gtol\':tol,\'ftol\':1e-13,\'maxls\':40})\n    q=np.exp(1j*np.r_[0.,result.x]);v=objective(q,M)\n    if np.isfinite(v) and v<=hist[-1]:p=q;hist.append(v)\n    grad=np.max(abs(2*np.imag(p.conj()*(M@p))))\n    return p,np.array(hist),float(grad)\n\n\ndef fit(C,shrink=.1,initial=None,max_iter=200):\n    G,Gi,M,rho=phase_model(C,shrink);n=len(C)\n    emi=gauge(eigh(M,subset_by_index=[0,0])[1][:,0]);evd=gauge(eigh(C,subset_by_index=[n-1,n-1])[1][:,0]);starts=[emi,evd]\n    if initial is not None and np.isfinite(initial).all() and np.all(abs(initial)>0):starts.append(gauge(initial))\n    # EMI is the relaxed initial solution, not itself a unit-modulus optimum.\n    candidates=[refine(p,M,max_iter=max_iter) for p in starts];j=int(np.argmin([r[1][-1] for r in candidates]));p,hist,grad=candidates[j]\n    F=2*(Gi*G-np.eye(n));F=(F+F.T)*.5 # information per independent proper Gaussian look, conditional on known G\n    eig=eigh(F[1:,1:],eigvals_only=True);lo=float(eig[0]);hi=float(eig[-1]);rank=int(np.sum(eig>max(hi,1)*1e-10))\n    return dict(p=p,emi=emi,G=G,shrink=rho,objective=objective(p,M),emi_objective=objective(emi,M),initial_objective=hist[0],iterations=len(hist)-1,gradient=grad,information_rank=rank,information_min=lo,information_condition=hi/lo if lo>1e-12 else np.nan)\n\n\ndef score(p,C):\n    """Fixed validation score: coherence-weighted chordal error across all off-diagonal entries."""\n    u,v=np.triu_indices(len(p),1);w=abs(C[u,v]);r=np.angle(C[u,v]*np.conj(p[u]*p[v].conj()));return float(np.sum(w*(2-2*np.cos(r)))/max(w.sum(),1e-20))\n\n\ndef selftest():\n    rng=np.random.default_rng(128);n=18;t=np.arange(n);p=gauge(np.exp(1j*(.3*t+.2*np.sin(t))));G=.85**abs(t[:,None]-t[None,:]);C=G*p[:,None]*p[None,:].conj();r=fit(C,.1,max_iter=300)\n    np.testing.assert_allclose(r[\'p\'],p,atol=1e-6);assert r[\'information_rank\']==n-1\n    z=np.linalg.cholesky(C)@(rng.normal(size=(n,40))+1j*rng.normal(size=(n,40)))/np.sqrt(2);c,L=covariance(z);r=fit(c,.05);assert r[\'objective\']<=r[\'emi_objective\']+1e-8 and L==40 and abs(r[\'p\'][0]-1)<1e-12\n    q=gauge(np.exp(1j*rng.normal(size=n)));rr=fit(c*q[:,None]*q[None,:].conj(),.05);np.testing.assert_allclose(rr[\'objective\'],r[\'objective\'],atol=1e-7)\n    c0=np.eye(n,dtype=complex);r0=fit(c0);assert r0[\'information_rank\']==0\n    return [\'known phase and sign\',\'monotonic unit-modulus likelihood\',\'gauge invariant objective\',\'rank-deficient information flagged\']\n'
BASE=Path('/home/s/software/pystamps-v2-validation');REPO=Path('/home/s/software/pystamps-gamma-v2');RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc')
SITES=np.array([[115.549,37.997],[115.735,37.494]])

def require(c,m):
    if not c:raise RuntimeError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)];return dict(n=int(v.size),mean=float(v.mean()),median=float(np.median(v)),rms=float(np.sqrt(np.mean(v*v)))) if v.size else dict(n=0)
def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig);emit('OBSCORE_FIGURE',file=str(path))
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
    geo=Transformer.from_crs(4978,4979,always_xy=True);utm=Transformer.from_crs(4326,32650,always_xy=True);sites=np.column_stack(utm.transform(*SITES.T));return ax,shape,sites,(readers,pars,orbs,scene,dem,d,p,tr,wave,'cpu',a.batch,geo,utm,fast,o,RasterWindow,amplitude_dispersion,amplitude_power,support,BatchEMI)

def select_windows(wins,n=8):
    # Deterministic space-filling selection; separation is in radar coordinates.
    w=np.asarray(wins,int);cent=w[:,:2]+w[:,2:]/2;dist=np.linalg.norm((cent[:,None]-cent[None,:])/np.array([320,128]),axis=-1)
    selected=[int(np.argmin(cent[:,1]))]
    while len(selected)<n:
        d=dist[:,selected].min(1);d[selected]=-1; k=int(np.argmax(d));require(d[k]>=2.,'insufficient separated pilot windows');selected.append(k)
    selected=sorted(selected,key=lambda k:cent[k,1]);return [(k,'development' if i%2==0 else 'test') for i,k in enumerate(selected)]

def install(a):
    dst=a.repo/'pystamps/measurement/optimal_phase_link.py';require(dst.parent.is_dir(),'R1-R3 package absent');payload=KERNEL.encode()
    if dst.exists():require(dst.read_bytes()==payload,'different module already exists; preserve it')
    else:
        tmp=dst.with_suffix('.tmp');tmp.write_bytes(payload);os.replace(tmp,dst)
    sys.path.insert(0,str(a.repo));from pystamps.measurement import optimal_phase_link as core
    emit('OBSCORE_SELFTEST',checks=core.selftest());emit('OBSCORE_INSTALL',path=str(dst),sha256=hashlib.sha256(payload).hexdigest());return core

def run(a,core):
    from pystamps.measurement.native_frontend import process_tile
    old=a.base/'hengshui_regional_visual_v1';back=a.base/'hengshui_continuous_backbone_v1';m=json.loads((old/'manifest.json').read_text());bm=json.loads((back/'manifest.json').read_text());require(not (back/'WORKFLOW_INCOMPLETE').exists(),'backbone workflow incomplete')
    require(hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest()==bm['baseline_manifest_sha256'],'baseline manifest changed')
    for f,v in m['inputs'].items():p=Path(f);require(p.is_file() and [p.stat().st_size,p.stat().st_mtime_ns]==v,'source changed: '+f)
    for f,v in m['modules'].items():p=Path(f);require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==v,'baseline module changed: '+f)
    wins=bm['new_windows'];selection=select_windows(wins,a.tiles);axis,shape,sites,args=open_inputs(a,m);original=args[-1]
    out=a.out or a.base/('hengshui_observation_core_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();fig=out/'figures';fig.mkdir();records=[];example=None
    # Candidate hyperparameters frozen before the test tile results are scored.
    rhos=[.05,.15,.35];pairs=axis.pairs
    for k,fold in selection:
        cap=[]
        class Capture:
            def __init__(self,*x,**kw):self.impl=original(*x,**kw)
            def run(self,z,idx,mask,**kw):
                result=self.impl.run(z,idx,mask,**kw);cap.append((z,idx.copy(),mask.copy(),result));return result
        w=tuple(wins[k]);data,rep=process_tile(w,*args[:-1],Capture);require(len(cap)==2,'native support adapter changed');za,ia,ma,ra=cap[0];zb,ib,mb,rb=cap[1];require(za is zb and np.array_equal(ia,ib) and not np.any(ma&mb),'split support identity mismatch')
        cache=back/'tiles'/f'tile_{k+1:03}.npz'
        with np.load(cache,allow_pickle=False) as c:
            for key in ('window','dates','pairs','ps_radar_xy','ds_radar_xy','ds_look_indices','ds_look_mask_a','ds_look_mask_b'):np.testing.assert_array_equal(data[key],c[key],err_msg='cached tile identity: '+key)
            for key in ('ds_direct_a','ds_direct_b'):
                np.testing.assert_allclose(data[key],c[key],rtol=2e-5,atol=2e-6,equal_nan=True,err_msg='cached direct observation: '+key)
        n=len(ia);require(n>0,'empty support tile');inds=np.linspace(0,n-1,min(n,a.points_per_tile),dtype=int);flat=za.reshape(len(axis.dates),-1)
        for i in inds:
            C1,L1=core.covariance(flat[:,ia[i,ma[i]]]);C2,L2=core.covariance(flat[:,ia[i,mb[i]]]);Cf,Lf=core.covariance(flat[:,ia[i,ma[i]|mb[i]]]);r=dict(tile=k+1,fold=fold,rad=data['ds_radar_xy'][i],xy=data['ds_utm'][i],counts=[L1,L2,Lf],coh=float(np.median(abs(Cf[np.triu_indices(len(Cf),1)]))),scores=[],full=[],split=[],grad=[],info_rank=[],shrink=[],objective_gain=[])
            oldp=[data['ds_emi_phase_a'][i],data['ds_emi_phase_b'][i]];oldvalid=[bool(data['ds_emi_valid_a'][i]),bool(data['ds_emi_valid_b'][i])];r['old_score']=np.mean([core.score(oldp[0],C2),core.score(oldp[1],C1)]) if all(oldvalid) and all(np.isfinite(p).all() for p in oldp) else np.nan
            for rho in rhos:
                x=core.fit(C1,rho,oldp[0] if oldvalid[0] else None);y=core.fit(C2,rho,oldp[1] if oldvalid[1] else None);f=core.fit(Cf,rho)
                r['scores'].append((core.score(x['p'],C2)+core.score(y['p'],C1))/2);r['full'].append(f['p']);r['split'].append(np.sqrt(np.mean(np.angle(x['p']*y['p'].conj())**2)));r['grad'].append(f['gradient']);r['info_rank'].append(f['information_rank']);r['shrink'].append(f['shrink']);r['objective_gain'].append(f['emi_objective']-f['objective'])
            if example is None and fold=='test':example=(Cf,r)
            records.append(r)
        emit('OBSCORE_TILE',tile=k+1,fold=fold,window=list(w),points=len(inds),cache_identity='passed',ps=rep['ps']);del cap,data,za,zb,flat
    sc=np.asarray([r['scores'] for r in records]);oldscore=np.asarray([r['old_score'] for r in records]);isdev=np.asarray([r['fold']=='development' for r in records]);common=np.isfinite(oldscore)&np.isfinite(sc).all(1);require(np.any(isdev&common) and np.any(~isdev&common),'no common baseline samples in development/test');j=int(np.argmin(sc[isdev&common].mean(0)));test=(~isdev)&common
    full=np.asarray([r['full'][j] for r in records]);xy=np.asarray([r['xy'] for r in records]);split=np.asarray([r['split'][j] for r in records]);grad=np.asarray([r['grad'][j] for r in records]);rank=np.asarray([r['info_rank'][j] for r in records]);gain=np.asarray([r['objective_gain'][j] for r in records]);coh=np.asarray([r['coh'] for r in records]);shrink=np.asarray([r['shrink'][j] for r in records]);delta=sc[:,j]-oldscore
    np.savez_compressed(out/'observation_candidates.npz',dates=axis.dates,radar_xy=np.asarray([r['rad'] for r in records]),xy_m=xy,looks=np.asarray([r['counts'] for r in records]),tile=np.asarray([r['tile'] for r in records]),development=isdev,baseline_score=oldscore,candidate_scores=sc,full_phase_native=full,split_rms_rad=split,gradient=grad,information_rank=rank,shrink=shrink,objective_gain=gain)
    summary=dict(selected_shrinkage=rhos[j],candidate_shrinkage=rhos,development_common=int((isdev&common).sum()),test_common=int(test.sum()),test_baseline=stat(oldscore[test]),test_candidate=stat(sc[test,j]),test_change=stat(delta[test]),test_improved=int(np.sum(delta[test]<0)),full_information_rank=stat(rank),full_gradient=stat(grad),full_objective_gain=stat(gain),full_support_looks=stat([r['counts'][2] for r in records]),note='cross-support predictive chordal score on same held-out support; spatial correlation may remain; full-support phase estimates have no independent spatial holdout; no ground truth or promotion')
    emit('OBSCORE_RESULT',**summary)
    f,aa=plt.subplots(1,2,figsize=(11,6));
    for ax,vals,title in [(aa[0],coh,'Median full-stack coherence'),(aa[1],shrink,'Actual positive-definite shrinkage')]:
        im=ax.scatter(*xy.T/1000,c=vals,s=9);f.colorbar(im,ax=ax);ax.set(title=title,xlabel='Easting (km)',ylabel='Northing (km)');ax.set_aspect('equal')
    save(f,fig/'01_covariance.png')
    f,aa=plt.subplots(1,2,figsize=(11,4));aa[0].plot(rhos,sc[isdev&common].mean(0),'o-');aa[0].axhline(oldscore[isdev&common].mean(),ls='--');aa[0].set(xlabel='Shrinkage',ylabel='Development predictive loss');aa[1].scatter(oldscore[test],sc[test,j],s=7);lim=max(oldscore[test].max(),sc[test,j].max());aa[1].plot([0,lim],[0,lim],'k--');aa[1].set(xlabel='Baseline EMI loss',ylabel='Candidate loss',title='Fixed test tile comparison');save(f,fig/'02_predictive_loss.png')
    f,aa=plt.subplots(1,2,figsize=(11,4));aa[0].hist(gain,bins=30);aa[0].set(xlabel='Relaxed EMI minus refined objective',ylabel='Count');aa[1].scatter(coh,split,s=7);aa[1].set(xlabel='Full-stack median coherence',ylabel='A-B phase RMS (rad)');save(f,fig/'03_objective_and_split.png')
    if example is not None:
        C,r=example;p=r['full'][j];f,aa=plt.subplots(1,3,figsize=(13,4));a0=aa[0].imshow(abs(C),vmin=0,vmax=1);f.colorbar(a0,ax=aa[0]);aa[0].set_title('Full observed coherence');a1=aa[1].imshow(np.angle(C*np.conj(p[:,None]*p[None,:].conj())),cmap='twilight',vmin=-np.pi,vmax=np.pi);f.colorbar(a1,ax=aa[1]);aa[1].set_title('Residual wrapped phase');aa[2].plot(np.arange(len(p)),np.angle(p),'o-',ms=2);aa[2].set(title='Full-support wrapped phase',xlabel='Epoch',ylabel='rad');save(f,fig/'04_example_phase.png')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));zpath=out/'hengshui_observation_core_figures.zip';
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in [*sorted(fig.glob('*.png')),out/'summary.json']:z.write(p,str(p.relative_to(out)))
    (out/'INCOMPLETE').unlink();emit('OBSCORE_DONE',output=str(out),archive=str(zpath),production_solver_changed=False,publication_allowed=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--out',type=Path);p.add_argument('--tiles',type=int,default=8);p.add_argument('--points-per-tile',type=int,default=48);p.add_argument('--batch',type=int,default=32);p.add_argument('--selftest',action='store_true');a=p.parse_args();require(a.tiles>=4 and a.tiles%2==0 and a.points_per_tile>0,'invalid sample size')
    if a.selftest:
        import types;mod=types.ModuleType('core');exec(KERNEL,mod.__dict__);print(mod.selftest());w=[(0,i*320,320,128) for i in range(12)];assert len(select_windows(w,8))==8;return
    run(a,install(a))
if __name__=='__main__':main()
