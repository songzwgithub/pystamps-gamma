import numpy as np
import h5py
import pytest
from types import SimpleNamespace
from pystamps.workflows.native_ps_pilot import read_stack,tile_identity
from pystamps.workflows.native_scene import merge_products,write_product,compare
from pystamps.phase.native_ps_network import time_axis


def test_shared_read(tmp_path):
    calls=[]
    class Reader:
        def read(self,w):calls.append(w);return np.ones((w.height,w.width),'c8')
    win=SimpleNamespace(x=1,y=2,width=4,height=3);dates=['20200101','20200201'];files=[tmp_path/d for d in dates];readers=[Reader(),Reader()];z=read_stack(readers,win,dates,files);shared=(tile_identity(dates,files,win),z)
    assert read_stack(readers,win,dates,files,shared) is z and len(calls)==2
    with pytest.raises(ValueError):read_stack(readers,win,dates[::-1],files,shared)


def fixture(path,schema,ids,tiers,ty,rate,ref=1):
    dates=np.array(['20200101','20200201','20200301'],'S8');t,w=time_axis(dates);ids=np.asarray(ids);tier=np.asarray(tiers,'u1');rate=np.asarray(rate,float);los=t[:,None]*rate;h=np.full(len(ids),100.);h[tier==0]=np.nan;los[:,tier==0]=np.nan
    with h5py.File(path,'w') as q:
        q.attrs['schema']=schema
        for k,b in dict(dates=dates,reference_ids=[ref],point_id=ids,radar_xy=np.c_[ids%100,ids%100],support_type=np.asarray(ty,'u1'),quality_tier=tier,quality=tier==1,quality_candidate=tier==2,los_mm=los,velocity_mm_yr=w@los,height_m=h).items():q[k]=b


def test_merge(tmp_path):
    a=tmp_path/'a.h5';b=tmp_path/'b.h5';fixture(a,'pystamps.native_ps_network.pilot.v1',[1,2,3,4],[1,1,2,0],[0]*4,[0,3,-2,0]);fixture(b,'pystamps.native_mixed.pilot.v1',[2,1,102],[1,1,2],[0,0,1],[3,0,-4]);data,counts=merge_products(a,b);assert counts==dict(ps_primary=2,ps_candidate=1,ds_candidate=1);assert data['point_id'].tolist()==[1,2,3,102] and data['quality'].tolist()==[True,True,False,False];data['lon_lat']=np.zeros((4,2));dest=write_product(tmp_path,data);assert dest.is_file();r=compare(dest,data);assert r['reference_common'] and r['ps_primary']['rate_mm_yr']['rmse']==0
    with h5py.File(b,'r+') as q:q['los_mm'][1,0]+=1
    with pytest.raises(AssertionError):merge_products(a,b)


def test_wrong_reference(tmp_path):
    a=tmp_path/'a.h5';b=tmp_path/'b.h5';fixture(a,'pystamps.native_ps_network.pilot.v1',[1,2],[1,1],[0,0],[0,1]);fixture(b,'pystamps.native_mixed.pilot.v1',[2,1],[1,1],[0,0],[0,1],ref=2)
    with pytest.raises(AssertionError):merge_products(a,b)
