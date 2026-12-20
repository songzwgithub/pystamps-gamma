#!/usr/bin/env python3
"""Conservative reference-assisted regional densification; independent datums."""
import argparse,json,time,os,hashlib
from pathlib import Path
import numpy as np
import h5py
from scipy.spatial import cKDTree
from regional_backbone_integer import load
from pystamps.measurement import solver

def emit(tag,**kw): print('['+tag+'] '+json.dumps(kw),flush=True)
def consensus(p):
    # exact integer agreement in the same component gauge
    for i in range(len(p)):
        m=np.all(p==p[i],axis=(1,2))
        if m.sum()>=2 and m.sum()>len(p)/2:return m
    return np.zeros(len(p),bool)
def selftest():
    p=np.zeros((3,2,4),int);p[2,0,0]=1;assert consensus(p).tolist()==[True,True,False];assert not consensus(p[[0,2]]).any();emit('PASS FINALIZE SELFTEST')
def main():
    ap=argparse.ArgumentParser();
    for k in ('project','backbone','dense','physical','out'):ap.add_argument('--'+k,type=Path)
    ap.add_argument('--batch',type=int,default=1000);ap.add_argument('--radius',type=float,default=300);ap.add_argument('--selftest',action='store_true');a=ap.parse_args();selftest()
    if a.selftest:return
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=True);cache=a.out/'batches';cache.mkdir(exist_ok=True)
    paths=[a.backbone/'catalog.npz',a.dense/'linked_stage3.npz',a.physical/'regional_physical.h5',Path(__file__)]
    manifest=dict(project=str(a.project.resolve()),inputs=[(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in paths],batch=a.batch,radius=a.radius)
    mf=a.out/'manifest.json';manifest=json.loads(json.dumps(manifest))
    if mf.exists():assert json.loads(mf.read_text())==manifest,'resume inputs changed'
    else:mf.write_text(json.dumps(manifest))
    with np.load(paths[0]) as z:c={k:z[k] for k in z.files}
    with np.load(paths[1]) as z:ids=z['catalog_ids'];pot=z['potential'];train=z['train_mask'];pairs=z['pairs'];dates=z['dates']
    with h5py.File(paths[2]) as h:
        assert h.attrs['status']=='complete_component_relative';assert np.array_equal(ids,h['catalog_ids'][:]);base={k:h[k][:] for k in ('valid','component','reference_index','total_los_mm','conditional_los_mm','corrected_los_mm','height_m','screen_mm','rate_mm_yr','aps_applied')};factor=float(h.attrs['factor_mm'])
    x=np.column_stack([c['x'],c['y']]);good=base['valid'];refs=np.flatnonzero(good&(c['kind'][ids]==0)&(c['adi'][ids]<=.2));assert len(refs)>=3
    tree=cKDTree(x[ids[refs]]);todo=np.setdiff1d(np.arange(len(x)),ids[good]);todo=todo[np.argsort(c['tile'][todo],kind='stable')];adj=np.flatnonzero(np.diff(pairs[train],axis=1).ravel()==1);T=len(dates);assert len(adj)==T-1
    days=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates.astype('U8')]);t=(days-days[0]).astype(float)/365.2425;tc=t-t.mean();tw=tc/(tc@tc)
    emit('FINAL_INPUT',existing=int(good.sum()),remaining=len(todo),controls=len(refs))
    files=[];count=0
    for lo in range(0,len(todo),a.batch):
        f=cache/f'{lo:09d}.npz';files.append(f)
        if f.exists():
            with np.load(f) as z:count+=len(z['ids'])
            continue
        cand=todo[lo:lo+a.batch];d,j=tree.query(x[cand],k=min(12,len(refs)),distance_upper_bound=a.radius);links=[];chosen=[]
        for i in range(len(cand)):
            rr=refs[j[i,j[i]<len(refs)]]
            if len(rr)<2:continue
            labs=base['component'][rr];lab=labs[0];rr=rr[labs==lab][:3]
            if len(rr)<2:continue
            chosen.append(i);links.extend((int(r),i) for r in rr)
        rows=[]
        if links:
            links=np.asarray(links);rpos=np.unique(links[:,0]);ci=np.unique(links[:,1]);nodes=np.r_[ids[rpos],cand[ci]];ax,q=load(a.project,c,nodes);assert np.array_equal(ax.dates,dates) and np.array_equal(ax.pairs,pairs) and np.array_equal(ax.train,train) and abs(ax.factor_mm-factor)<1e-10
            q['e']=np.column_stack([np.searchsorted(rpos,links[:,0]),len(rpos)+np.searchsorted(ci,links[:,1])]);q['old']=np.zeros(len(links),bool)
            r=solver.estimate_arcs(ax,q,'linked',progress=False,exact_temporal_propagation=True);lk=links[r['ids']];P=pot[lk[:,0]]+r['K'];phi=r['phi'];he,geom=ax.height_epoch(q['H']);he*=factor
            for i in np.unique(lk[:,1]):
                ix=np.flatnonzero(lk[:,1]==i);m=consensus(P[ix]);ix=ix[m]
                if len(ix)<2:continue
                rr=lk[ix,0];root=base['reference_index'][rr[0]];u=np.searchsorted(rpos,rr[0]);v=len(rpos)+np.searchsorted(ci,i)
                delta=phi[v]-phi[u]+2*np.pi*r['K'][ix[0]];total=base['total_los_mm'][rr[0]]+factor*np.concatenate([np.zeros((2,1)),np.cumsum(delta[:,adj],axis=-1)],axis=-1)
                # Same conditional zero-height gauge as first-round inversion.
                H=he[v];hc=H-H.mean(-1,keepdims=True);hp=hc-(hc@tw)[:,None]*tc;den=np.sum(hp*hp,axis=1)
                if np.any(den<=1e-8) or np.any(geom[v]>=.01):continue
                height=np.sum(hp*total,axis=1)/den;Y=total-H*height[:,None];split=Y[0]-Y[1]
                if not np.isfinite(Y).all() or np.max(abs(height))>50 or np.sqrt(np.mean(split**2))>3 or abs(split@tw)>2 or np.max(abs(split))>=np.pi*abs(factor):continue
                # Raw Direct audit relative to accepted references; report, do not tune.
                audit=[]
                for ref in rr:
                    u=np.searchsorted(rpos,ref);raw=q['c'][v][:,~train];refraw=q['c'][u][:,~train];pred=(total-base['total_los_mm'][ref])@ax.D[~train].T/factor;err=np.angle(raw*refraw.conj()*np.exp(-1j*pred));ok=(abs(raw)>=.35)&(abs(refraw)>=.35)&np.isfinite(err);audit.extend(err[ok])
                if len(audit)<16:continue
                rms=float(np.sqrt(np.mean(np.square(audit))))
                # Interpolate only existing accepted screens in the same datum.
                dist=np.linalg.norm(x[ids[rr]]-x[cand[i]],axis=1);w=1/np.maximum(dist,10)**2;w/=w.sum();apply=bool(base['aps_applied'][rr].all());S=w@base['screen_mm'][rr] if apply else np.zeros(T);Yc=Y-S
                rows.append((cand[i],base['component'][rr[0]],ids[root],total,Y,Yc,height,S,Yc.mean(0)@tw,apply,len(rr),rms))
        names=['ids','component','reference_catalog_id','total_los_mm','conditional_los_mm','corrected_los_mm','height_m','screen_mm','rate_mm_yr','aps_applied','reference_count','raw_holdout_rms_rad'];shapes=[(),(),(),(2,T),(2,T),(2,T),(2,),(T,),(),(),(),()];types=['i8','i8','i8','f4','f4','f4','f4','f4','f4','?','i2','f4'];data={k:np.asarray([r[i] for r in rows],dtype=dt).reshape((len(rows),)+s) for i,(k,s,dt) in enumerate(zip(names,shapes,types))};tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);os.replace(tmp,f);count+=len(rows)
        if lo//a.batch%10==0 or lo+a.batch>=len(todo):emit('FINAL_BATCH',completed=min(lo+a.batch,len(todo)),total=len(todo),added=count)
    out=a.out/'timeseries.h5';tmp=out.with_suffix('.tmp.h5');n=int(good.sum())+count;bi=np.flatnonzero(good)
    with h5py.File(tmp,'w') as h:
        h.attrs.update(status='component_relative',factor_mm=factor,datum='independent components; no cross-component adjustment',aps='existing screens interpolated for new points');h['dates']=dates.astype('S8');h['pairs']=pairs
        ds={k:h.create_dataset(k,shape=(n,)+s,dtype=dt,chunks=True,compression='lzf') for k,s,dt in zip(names,shapes,types)} if files else {}
        b=dict(ids=ids[bi],reference_catalog_id=ids[base['reference_index'][bi]],reference_count=np.zeros(len(bi),int),raw_holdout_rms_rad=np.full(len(bi),np.nan),**{k:base[k][bi] for k in names if k in base});pos=len(bi)
        for k,v in b.items():ds[k][:pos]=v
        for f in files:
            with np.load(f) as z:
                nn=len(z['ids']);
                for k in names:ds[k][pos:pos+nn]=z[k]
                pos+=nn
        assert pos==n;allids=ds['ids'][:];h['catalog_ids']=allids;h['xy_m']=x[allids];h['kind']=c['kind'][allids].astype('i1');h['is_new']=np.arange(n)>=len(bi)
    os.replace(tmp,out)
    # Portable GIS-ready CSV, with explicit component datum.
    with h5py.File(out) as h:
        arr=np.column_stack([h['catalog_ids'][:],h['xy_m'][:],h['kind'][:],h['component'][:],h['reference_catalog_id'][:],h['rate_mm_yr'][:],h['height_m'][:].mean(1),h['aps_applied'][:],h['is_new'][:],h['raw_holdout_rms_rad'][:]])
    np.savetxt(a.out/'velocity.csv',arr,delimiter=',',header='catalog_id,easting,northing,kind,component,reference_catalog_id,rate_mm_yr,height_m,aps_applied,is_new,raw_holdout_rms_rad',comments='',fmt=['%d','%.3f','%.3f','%d','%d','%d','%.5f','%.5f','%d','%d','%.5f'])
    result=dict(existing=len(bi),added=count,final=n,seconds=time.monotonic()-start,datum='component_relative');(a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_FINAL',**result)
if __name__=='__main__':main()
