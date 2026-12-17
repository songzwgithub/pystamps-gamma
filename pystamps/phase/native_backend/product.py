"""Native HDF5 output with separate recovery quality tier."""
import os, json, tempfile
from pathlib import Path
import numpy as np
import h5py

def req(c,m):
    if not c: raise ValueError(m)

def emit(k,**v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)

def keys(x):
    x=np.asarray(x);req(x.ndim==2 and x.shape[1]==2 and np.issubdtype(x.dtype,np.integer),'bad radar coordinates')
    return np.ascontiguousarray(x,dtype='i8').view([('x','i8'),('y','i8')]).ravel()

def join(a,b):
    req(len(np.unique(a))==len(a) and len(np.unique(b))==len(b),'nonunique ID or coordinate in support')
    return np.intersect1d(a,b,return_indices=True)[1:]

def select_group(a,b,ids,q,ref,w,typ):
    """a is OLS branch, b GLS branch; original and new quality independent."""
    for g in (a,b):
        np.testing.assert_array_equal(g['point_id'][:],ids)
        np.testing.assert_array_equal(g['quality_original'][:],q)
    new=a['quality_candidate_new'][:].astype(bool)
    np.testing.assert_array_equal(new,b['quality_candidate_new'][:])
    req(not np.any(q&new) and q[ref],'quality overlap or invalid reference')
    for g in (a,b):np.testing.assert_array_equal(g['quality_candidate_expanded'][:],q|new)
    g=b if typ==0 else a;los=g['los_local_mm'][:]
    req(los.shape==(len(w),len(ids)) and np.isfinite(los).all(),'invalid LOS')
    np.testing.assert_allclose(los[0],0,atol=1e-7);np.testing.assert_allclose(los[:,ref],0,atol=1e-7)
    np.testing.assert_allclose(w@los,g['velocity_local_mm_yr'][:],atol=1e-6,rtol=1e-8)
    return los,new

def coverage(op,source,solved,q,new):
    """Partition official valid coordinates: absent source / absent solve / rejected / tiers."""
    a,b=join(keys(op),keys(source));c,d=join(keys(op),keys(solved));req(np.all(np.isin(c,a)),'solver coordinates not in source')
    count=dict(official_valid=len(op),absent_observation=len(op)-len(a),observed_not_solved=len(a)-len(c),solved_original=int(q[d].sum()),solved_new_candidate=int(new[d].sum()),solved_still_rejected=int((~q[d]&~new[d]).sum()))
    req(sum(v for k,v in count.items() if k!='official_valid')==len(op),'coverage partition mismatch')
    return count,c,d

def write_candidate(dest,dates,w,data,off,meta):
    tmp=dest.with_suffix('.tmp.h5')
    with h5py.File(tmp,'w') as h:
        h.attrs.update(schema='pystamps.point_deformation.s20_candidate.v1',status='validation_candidate',note='Not joint network; quality is original mask, candidate recovery separate',provenance=json.dumps(meta))
        h['dates']=dates;h['reference_ids']=[int(s['id'][s['ref']]) for s in data];h['multi_offset_mm']=off
        for key in ('id','pt','xy','height','q','new'):
            name={'id':'point_id','pt':'radar_xy','xy':'xy_initial_m','height':'height_m','q':'quality','new':'quality_candidate_new'}[key];h[name]=np.concatenate([s[key] for s in data],axis=0)
        h['support_type']=np.concatenate([np.full(len(s['id']),i,dtype='u1') for i,s in enumerate(data)])
        q=h['quality'][:];new=h['quality_candidate_new'][:];h['quality_candidate_expanded']=q|new;h['quality_tier']=np.where(q,1,np.where(new,2,0)).astype('u1')
        h['quality_tier'].attrs['meaning']='0 rejected; 1 original accepted; 2 recovery candidate only'
        local=np.concatenate([s['los'] for s in data],axis=1);pub=np.concatenate([data[0]['los'],data[1]['los']+off[:,None]],axis=1)
        for name,y in [('local',local),('published',pub)]:
            g=h.create_group(name);g.create_dataset('los_mm',data=y,chunks=(1,min(65536,y.shape[1])),compression='lzf');g['velocity_mm_yr']=w@y
        for i,s in enumerate(data):
            g=h.create_group(f'quality_diagnostics/{i}');g.attrs['inversion']='GLS' if i==0 else 'OLS';g.attrs['recovery_scores']='S19E GLS screening; not recomputed for OLS'
            for k,v in s.get('scores',{}).items():g[k]=v
    os.replace(tmp,dest)

def selftest():
    t=np.arange(4,dtype=float);w=(t-t.mean())/np.sum((t-t.mean())**2);ids=np.arange(3);q=np.array([True,False,False]);new=np.array([False,True,False]);a=t[:,None]*np.array([0,2,3]);b=t[:,None]*np.array([0,4,5]);d=np.array([[0,0],[1,1],[2,2]])
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'test.h5'
        with h5py.File(p,'w') as h:
            for key,los in [('a',a),('b',b)]:
                g=h.create_group(key);g['point_id']=ids;g['quality_original']=q;g['quality_candidate_new']=new;g['quality_candidate_expanded']=q|new;g['los_local_mm']=los;g['velocity_local_mm_yr']=w@los
            np.testing.assert_array_equal(select_group(h['a'],h['b'],ids,q,0,w,0)[0],b);np.testing.assert_array_equal(select_group(h['a'],h['b'],ids,q,0,w,1)[0],a)
        c,_,_=coverage(np.vstack((d,[[3,3],[4,4]])),np.vstack((d,[[3,3]])),d,q,new);req(list(c.values())==[5,1,1,1,1,1],'partition selftest')
        s=dict(id=ids,pt=d,xy=d.astype(float),height=np.zeros(3),q=q,new=new,ref=0,los=b)
        z=dict(s,id=ids+3,los=a);off=t*.2
        write_candidate(p,np.array(['20200101','20200201','20200301','20200401'],dtype='S8'),w,[s,z],off,{})
        with h5py.File(p,'r') as h:
            np.testing.assert_array_equal(h['quality_tier'][:],[1,2,0,1,2,0]);np.testing.assert_allclose(h['published/los_mm'][:,3:],a+off[:,None]);np.testing.assert_array_equal(h['quality'][:],np.tile(q,2))
    emit('PASS_SELFTEST',checks=['support-specific inversion','original quality retained','coverage partition','published datum and HDF5 tier roundtrip'])
