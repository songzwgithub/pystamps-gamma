#!/usr/bin/env python3
"""S69 local native PS/DS densification on the fixed S68 84-epoch controls.
Direct split-look observations and complete-stack EMI, using the existing S39
and S46 package kernels. Two local datums are NOT joined. No GNSS in solve.
Output is a candidate total LOS (includes residual APS), not an absolute product.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ.setdefault(k,'2')
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
BASE=Path('/home/s/software/pystamps-v2-validation')
RSLC=Path('/mnt/g/hengshui-gamma/sbas/rslc')
CONTROL='hengshui_s68_native_control_20261217_224843'
WAVE=.055465759531382094

def req(c,m):
    if not c:raise ValueError(m)
def emit(tag,**d):print('['+tag+'] '+json.dumps(d,allow_nan=False),flush=True)
def stat(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)),p05=float(np.percentile(a,5)),p95=float(np.percentile(a,95)),rms=float(np.sqrt(np.mean(a*a)))) if a.size else dict(n=0)
def load(p):
    with np.load(p,allow_pickle=False) as q:return {k:q[k] for k in q.files}
def parse(p):return {k.strip():v.strip() for line in p.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}
def design(pairs,T):return np.eye(T)[pairs[:,1]]-np.eye(T)[pairs[:,0]]
def wrap(a):return np.angle(np.exp(1j*a))
def split_support(idx,mask,width,excluded):
    # Interleaved spatially disjoint looks, no PS control pixel in either set.
    use=mask & ~excluded[idx];parity=(idx//width+idx%width)%2
    a=use&(parity==0);b=use&(parity==1)
    req(not np.any(a&b) and not np.any((a|b)&excluded[idx]),'support leakage')
    return a,b

def direct(z,idx,mask,pairs,epoch_h,he,batch=32):
    T=z.shape[0];N=len(idx);flat=z.reshape(T,-1);C=np.full((N,len(pairs)),np.nan+1j*np.nan,'c8');H=np.full((N,T),np.nan);h=np.full(N,np.nan);spread=np.full(N,np.nan)
    for i in range(0,N,batch):
        s=slice(i,min(i+batch,N));k=idx[s];m=mask[s];v=flat[:,k].transpose(1,0,2).astype('c16');m=m&np.all(np.isfinite(v)&(abs(v)>0),axis=1);v=np.where(m[:,None,:],v,0);count=m.sum(1);den=np.maximum(count,1);g=v@v.conj().swapaxes(1,2);power=g.diagonal(axis1=1,axis2=2).real;aa,bb=pairs.T;norm=np.sqrt(power[:,aa]*power[:,bb]);cc=np.divide(g[:,aa,bb],norm,out=np.full(norm.shape,np.nan+1j*np.nan),where=norm>0);C[s]=cc
        # Mean geometric derivative of the declared support; report its spread.
        gh=epoch_h[:,k].transpose(1,0,2);mean=np.sum(np.where(m[:,None,:],gh,0),axis=2)/den[:,None];H[s]=mean;h[s]=np.sum(np.where(m,he[k],0),axis=1)/den
        # Max difference of per-edge coefficients, not simply epoch coefficients.
        # Bound edge difference by 2*maximum epoch departure; conservative.
        spread[s]=2*np.max(np.where(m[:,None,:],abs(gh-mean[:,:,None]),0),axis=(1,2))
    return C,H,h,spread

def pred(los,dh,hc,A,f):return los@A.T/f+dh[:,None]*hc

def agreement(a,b,w):
    d=a['los_mm']-b['los_mm'];r=np.sqrt(np.mean(d*d,axis=1));v=abs(d@w);h=abs(a['height_m']-b['height_m']);ok=a['accepted']&b['accepted']&(r<=3)&(v<=2)&(h<=10)
    return ok,r,v,h

def external_residual(C,ref,prediction,coh=.35):
    good=np.isfinite(C)&(abs(C)>=coh)&np.isfinite(prediction)
    phase=np.angle(C*ref.conj()[None,:]);return np.where(good,wrap(phase-prediction),np.nan)

def selftest():
    rng=np.random.default_rng(69);T=8;w=12;h=8;E=np.array([(i,j) for i in range(T) for j in range(i+1,min(i+4,T))]);A=design(E,T);idx=np.tile(np.arange(w*h),(2,1));mask=np.ones_like(idx,bool);exc=np.zeros(w*h,bool);exc[1]=True;a,b=split_support(idx,mask,w,exc);req(a.sum()+b.sum()==2*(w*h-1),'split count');p=rng.uniform(-np.pi,np.pi,T);s=np.exp(1j*p[:,None,None])*rng.uniform(.5,2,(1,h,w));gh=np.tile(np.arange(T)[:,None]*.01,(1,w*h));he=np.full(w*h,12.);c,j,hh,sp=direct(s,idx,a,E,gh,he);np.testing.assert_allclose(c,np.broadcast_to(np.exp(1j*(p[E[:,0]]-p[E[:,1]])),c.shape),atol=2e-6);np.testing.assert_allclose(sp,0,atol=1e-12);np.testing.assert_allclose(hh,12);f=-WAVE*1000/(4*np.pi);los=np.tile(np.arange(T),(2,1));dh=np.array([2.,3.]);hc=j@A.T;q=pred(los,dh,hc,A,f);ref=np.exp(1j*rng.normal(size=len(E)));z=np.exp(1j*q)*ref;np.testing.assert_allclose(external_residual(z,ref,q),0,atol=1e-10)
    t=np.arange(T)/10;ww=t-t.mean();ww/=ww@ww;u=dict(los_mm=los,height_m=dh,accepted=np.ones(2,bool));v=dict(los_mm=los.copy(),height_m=dh.copy(),accepted=np.ones(2,bool));v['los_mm'][1,3]+=WAVE*500;ok,*_=agreement(u,v,ww);req(ok.tolist()==[True,False],'whole-cycle disagreement not rejected');emit('S69_SELFTEST',passed=True,checks=['disjoint PS-free support','direct covariance and geometry mean','phase gauge prediction','whole-cycle split-look disagreement rejection'])

def run_site(site,root,out,readers,pars,orbs,scene,dem,geom,device,batch,shape):
    from pystamps.core import RasterWindow
    from pystamps.io.gamma import native_orbit_fast as fast
    from pystamps.scatterers.native_ds import amplitude_power,centers,support,BatchEMI
    from pystamps.scatterers.native_ps import amplitude_dispersion
    from pystamps.phase.native_mixed_arcs import densify_ds
    o=load(root/site/'observations.npz');r=load(root/site/'iterative.npz');dates=o['dates'].astype('U8');pairs=o['pairs'].astype(int);tr=o['train_mask'];ref=int(o['reference_index']);wave=float(o['wavelength_m']);f=-wave*1000/(4*np.pi);T=len(dates);A=design(pairs,T);dt=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates]);t=(dt-dt[0]).astype(float)/365.2425;w=t-t.mean();w/=w@w
    np.testing.assert_array_equal(dates,r['dates'].astype('U8'));np.testing.assert_array_equal(o['radar_xy'],r['radar_xy']);req(ref==int(r['reference_index']) and r['quality'][ref] and abs(wave-WAVE)<1e-8,'S68 reference contract');req(np.linalg.matrix_rank(A[tr,1:])==T-1,'disconnected training graph');refz=o['raw_complex'][:,ref];req(np.all(abs(refz)>0),'invalid PS reference')
    info=geom[site];wx,wy,nx,ny=info['window'];win=RasterWindow(wx,wy,nx,ny);win.validate(shape);tic=time.monotonic();z=np.stack([a.read(win) for a in readers]);read_s=time.monotonic()-tic
    adi,_,_,complete=amplitude_dispersion(z);power=amplitude_power(z);pts=centers((ny,nx),half=(7,14),stride=(4,8));idx,mask=support(power,pts,T,half=(7,14),alpha=.001);loc=o['radar_xy']-np.array([wx,wy]);req(np.all(loc>=0) and np.all(loc<np.array([nx,ny])),'S68 point outside window');psidx=loc[:,1]*nx+loc[:,0];excluded=(np.isfinite(adi)&(adi<=.32)).ravel();excluded[psidx]=True;ma,mb=split_support(idx,mask,nx,excluded);counta,countb=ma.sum(1),mb.sum(1);keep=(counta>=40)&(countb>=40)&~excluded[pts[:,0]*nx+pts[:,1]];emit('S69_SUPPORT',site=site,centers=len(pts),split_candidates=int(keep.sum()),looks_a=stat(counta),looks_b=stat(countb),excluded_ps_pixels=int(excluded.sum()),read_seconds=read_s,policy='GLRT alpha=.001; disjoint interleaved looks; all ADI<=.32 pixels excluded; not statistically independent')
    if not keep.any():return dict(status='no_split_support')
    pts=pts[keep];idx=idx[keep];ma=ma[keep];mb=mb[keep];yy,xx=np.indices((ny,nx));allpt=np.column_stack((xx.ravel()+wx,yy.ravel()+wy));he=np.array(dem[wy:wy+ny,wx:wx+nx],float).ravel();req(np.isfinite(he).all() and np.all((he>-500)&(he<3000)),'invalid DEM');J=np.empty((T,len(he)),float);xyz=np.empty((len(he),3));flat=z.reshape(T,-1);diag=[];tic=time.monotonic()
    for i in range(0,len(he),4096):
        j=min(i+4096,len(he));p=allpt[i:j].astype(float);h=he[i:j];rr,x,_=fast.sim_points(p,h,pars,orbs,0,scene,'poly8',diagnostics=diag);rp,_,_=fast.sim_points(p,h+1,pars,orbs,0,scene,'poly8',diagnostics=diag);rm,_,_=fast.sim_points(p,h-1,pars,orbs,0,scene,'poly8',diagnostics=diag);flat[:,i:j]*=np.exp(1j*4*np.pi/wave*(rr[1:]-rr[:1])).astype('c8');J[:,i:j]=(4*np.pi/wave)*((rp[1:]-rm[1:])-(rp[1:2]-rm[1:2]))/2;xyz[i:j]=x
    # Reconstruct the exact S68 local ECEF affine metric rather than mixing radar/map distances.
    origin=xyz[psidx].mean(0);C=xyz[psidx]-origin;coef=np.linalg.lstsq(np.c_[C,np.ones(len(C))],o['xy_m'],rcond=None)[0];xy=np.c_[xyz-origin,np.ones(len(xyz))]@coef;err=float(np.max(np.linalg.norm(xy[psidx]-o['xy_m'],axis=1)));req(err<.01,'S68 local metric mismatch');pidx=pts[:,0]*nx+pts[:,1];dsxy=xy[pidx];geometry_s=time.monotonic()-tic
    ca,ja,ha,sa=direct(z,idx,ma,pairs,J,he,batch);cb,jb,hb,sb=direct(z,idx,mb,pairs,J,he,batch);hca=ja@A.T;hcb=jb@A.T;tica=time.monotonic();phase,looks,valid,gap,score=BatchEMI(reference=0,regularization=.1,min_looks=40,device=device).run(z,idx,ma,batch=batch);emi=phase[:,pairs[:,0]]*phase[:,pairs[:,1]].conj();emi_seconds=time.monotonic()-tica
    # Same S68 PS control measurement + total epoch phase (include estimated APS).
    # Do NOT feed a deformation-only PS phase model to direct mixed arcs.
    I=np.linalg.pinv(A[tr,1:]);epaps=np.vstack((np.zeros(len(r['quality'])),I@r['aps']));total=r['los']+f*epaps;psq=r['quality']&np.isfinite(total).all(0)&np.isfinite(r['height']);req(psq.sum()>=20,'insufficient S68 controls');psids=o['radar_xy'][:,1].astype('i8')*shape[1]+o['radar_xy'][:,0];psheight=o['initial_height_m']+r['height'];psz=o['raw_complex'].T;pshc=o['height_coefficient_rad_per_m'].T
    # Geometry-centre approximation bound at 50 m residual height; also reject
    # weak/zero edges because the existing S46 solver accepts complete input only.
    common=np.isfinite(ca).all(1)&np.isfinite(cb).all(1)&np.all(abs(ca)>0,1)&np.all(abs(cb)>0,1)&(np.median(abs(ca),1)>=.35)&(np.median(abs(cb),1)>=.35)&(sa*50<=.3)&(sb*50<=.3)
    emi_ok=valid&(score>=.55)&np.isfinite(emi).all(1)&np.all(abs(emi)>0,1)
    ix=np.flatnonzero(common);emit('S69_OBSERVATIONS',site=site,eligible_direct=len(ix),eligible_common=int(np.sum(common&emi_ok)),emi_valid=int(valid.sum()),emi_score=stat(score),direct_a_coherence=stat(abs(ca)),direct_b_coherence=stat(abs(cb)),emi_vs_disjoint_direct_rad=stat(np.where(abs(cb)>=.35,np.angle(emi*cb.conj()),np.nan)),geometry_bound_50m_rad=stat(np.maximum(sa,sb)*50),geometry_seconds=geometry_s,geometry_fallbacks=sum(int(q['fallback']) for q in diag),metric_parity_m=err,emi_seconds=emi_seconds)
    folder=out/site;folder.mkdir();np.savez_compressed(folder/'ds_observations.npz',dates=dates,pairs=pairs,radar_xy=allpt[pidx],xy_m=dsxy,look_indices=idx,look_mask_a=ma,look_mask_b=mb,window=np.array([wx,wy,nx,ny]),direct_a=ca,direct_b=cb,emi_a=emi,emi_phase=phase,emi_valid=valid,emi_score=score,emi_gap=gap,height_coefficient_a=hca,height_coefficient_b=hcb,initial_height_a=ha,initial_height_b=hb,direct_eligible=common,emi_eligible=emi_ok,reference_index=ref,wavelength_m=wave)
    if not len(ix):return dict(status='no_common_quality_observations')
    # Both direct looks and EMI are solved with the SAME frozen PS controls and
    # same S46 two-panel method. No new fitted inter-site datum.
    results={};reports={};start=time.monotonic()
    for name,zs,hcs,h0 in [('direct_a',ca,hca,ha),('direct_b',cb,hcb,hb),('emi_a',emi,hca,ha)]:
        use=emi_ok[ix] if name=='emi_a' else np.ones(len(ix),bool);ii=ix[use]
        if not len(ii):
            reports[name]=dict(accepted=0,status='no_eligible_observations');results[name]=dict(accepted=np.zeros(len(ix),bool),los_mm=np.full((len(ix),T),np.nan),height_m=np.full(len(ix),np.nan));emit('S69_SOLVE',site=site,method=name,**reports[name]);continue
        q=densify_ds(dsxy[ii],zs[ii],hcs[ii],h0[ii],o['xy_m'][psq],psids[psq],o['adi'][psq],psz[psq],pshc[psq],o['initial_height_m'][psq],psheight[psq],total[:,psq].T,t,f,pairs,block=50.,radius=200.,batch=batch)
        # Enforce the physical height envelope used by the geometry bound.
        pre=np.asarray(q['accepted'],bool).copy();within=np.isfinite(q['height_m'])&(abs(q['height_m']-ha[ii])<=50)&(abs(q['height_m']-hb[ii])<=50);q['accepted']=pre&within;q['accepted_before_geometry_envelope']=pre
        # Compare with the opposite support's geometry and physical height datum.
        other,other_hc,other_h0=(ca[ii],hca[ii],ha[ii]) if name=='direct_b' else (cb[ii],hcb[ii],hb[ii]);pr=pred(q['los_mm'],q['height_m']-other_h0,other_hc,A,f);res=external_residual(other,refz,pr);reports[name]=dict(input=len(ii),accepted=int(q['accepted'].sum()),geometry_envelope_rejected=int(np.sum(pre&~within)),panel_supported=np.asarray(q['supported']).sum(1).tolist(),panel_pass=np.asarray(q['panel_pass']).sum(1).tolist(),opposite_look_wrapped_rad=stat(res[q['accepted']]),panel_los_rms_mm=stat(q['panel_los_rms_mm'][q['accepted']]));np.savez_compressed(folder/(name+'.npz'),index=ii,radar_xy=allpt[pidx[ii]],**q);emit('S69_SOLVE',site=site,method=name,**reports[name])
        aligned=dict(accepted=np.zeros(len(ix),bool),los_mm=np.full((len(ix),T),np.nan),height_m=np.full(len(ix),np.nan))
        for k in aligned:aligned[k][use]=q[k]
        results[name]=aligned
    ab,ar,av,ah=agreement(results['direct_a'],results['direct_b'],w);eb,er,ev,eh=agreement(results['emi_a'],results['direct_b'],w);ae,lr,lv,lh=agreement(results['direct_a'],results['emi_a'],w);ok=ab&eb&ae;both=results['direct_a']['accepted']&results['direct_b']['accepted'];rep=dict(status='local_ds_candidate_only',direct_input=len(ix),common_input=int(emi_ok[ix].sum()),direct_consensus=int(ab.sum()),emi_direct_consensus=int(eb.sum()),all_three_consensus=int(ok.sum()),direct_split_los_difference_mm=stat(ar[both]),direct_split_rate_difference_mm_yr=stat(av[both]),emi_direct_los_difference_mm=stat(er[results['emi_a']['accepted']&results['direct_b']['accepted']]),method_reports=reports,solve_seconds=time.monotonic()-start)
    # Separate direct consensus and triple consensus. Preserve all candidates;
    # neither tier is independent geodetic validation or a production result.
    y=np.where(ab[:,None],results['direct_a']['los_mm'],np.nan);h=np.where(ab,results['direct_a']['height_m'],np.nan)
    np.savez_compressed(folder/'consensus.npz',dates=dates,radar_xy=allpt[pidx[ix]],direct_consensus=ab,all_three_consensus=ok,los_total_mm=y,height_m=h,reference_radar_xy=o['radar_xy'][ref],support_type='DS candidate; includes APS; local datum');emit('S69_CONSENSUS',site=site,**rep);return rep

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--control',type=Path);p.add_argument('--rslc-dir',type=Path,default=RSLC);p.add_argument('--dem',type=Path);p.add_argument('--out',type=Path);p.add_argument('--device',choices=['cpu','gpu'],default='cpu');p.add_argument('--batch',type=int,default=32);p.add_argument('--selftest',action='store_true');a=p.parse_args();selftest()
    if a.selftest:return
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.io.gamma.reader import GammaRasterReader
    # Explicit module check: these are previously installed local S39/S46 modules.
    from pystamps.scatterers.native_ds import BatchEMI
    from pystamps.phase.native_mixed_arcs import densify_ds
    root=a.control or a.base/CONTROL;out=a.out or a.base/('hengshui_s69_native_ds_'+time.strftime('%Y%m%d_%H%M%S'));req(not out.exists() and not (root/'INCOMPLETE').exists(),'invalid output or incomplete S68');req(8<=a.batch<=128,'invalid batch size');dates=load(root/'HS01'/'observations.npz')['dates'].astype('U8');np.testing.assert_array_equal(dates,load(root/'HS02'/'observations.npz')['dates'].astype('U8'));req(len(dates)==84 and np.all(dates[1:]>dates[:-1]),'unexpected S68 dates');reference='20210111';pars=[parse(a.rslc_dir/(s+'.rslc.par')) for s in [reference,*dates.tolist()]];p0=pars[0];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));wave=o.C/o.scalar(p0,'radar_frequency');req(abs(wave-WAVE)<1e-8,'wavelength mismatch');readers=[GammaRasterReader.open(a.rslc_dir/(s+'.rslc'),parameter_file=a.rslc_dir/(s+'.rslc.par')) for s in dates];req(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC grid mismatch');dp=a.dem or a.base/'20210111_fullres.hgt';req(dp.stat().st_size==4*int(np.prod(shape)),'DEM grid mismatch');dem=np.memmap(dp,mode='r',dtype='>f4',shape=shape);orbs=[fast.CachedOrbit.load(q) for q in pars];scene=o.xyz(o.scalar(p0,'center_longitude'),o.scalar(p0,'center_latitude'),0.);geom={'HS01':{'window':[17326,8871,320,128]},'HS02':{'window':[18826,4723,320,128]}} # actual S68 logged windows
    out.mkdir(parents=True);(out/'INCOMPLETE').touch();start=time.monotonic();emit('S69_INPUT',control=str(root),dates=len(dates),device=a.device,batch=a.batch,policy='separate local datums; disjoint SHP looks; S46 existing mixed arcs; no GNSS or historical deformation in solve');reports={}
    for site in ('HS01','HS02'):reports[site]=run_site(site,root,out,readers,pars,orbs,scene,dem,geom,a.device,a.batch,shape)
    (out/'summary.json').write_text(json.dumps(reports,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('S69_DONE',output=str(out),status='local_candidate_no_promotion',seconds=time.monotonic()-start,reports=reports,limitations=['interleaved looks share acquisitions and may be correlated','PS panels share same S68 local datum and potential integer errors','DS geometry uses support-mean derivative','total LOS includes APS','no regional connection or independent geodetic validation'])
if __name__=='__main__':main()
