#!/usr/bin/env python3
import argparse,json,re,time
from pathlib import Path
import numpy as np
import h5py
from pyproj import Transformer
from pystamps_r75 import gnss,los,metrics

def emit(tag,d): print('['+tag+']',json.dumps(d,ensure_ascii=False),flush=True)
def rate(y,t):
    w=(t-t.mean())/365.2425;return y@w/(w@w)
def main():
    p=argparse.ArgumentParser();p.add_argument('--final',type=Path);p.add_argument('--out',type=Path);p.add_argument('--base',type=Path,default=Path('/mnt/g/hengshui-gamma/sbas/dolphin'));p.add_argument('--selftest',action='store_true');a=p.parse_args()
    assert np.allclose(rate(np.arange(5)*2,np.arange(5)*365.2425),2);assert metrics(np.arange(5),np.arange(5),np.arange(5))['rmse_mm']==0
    emit('PASS VALIDATE SELFTEST',{})
    if a.selftest:return
    import rasterio
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=True)
    with h5py.File(a.final/'timeseries.h5') as h:
        assert h.attrs['status']=='component_relative';ids=h['catalog_ids'][:];xy=h['xy_m'][:];comp=h['component'][:];ref=h['reference_catalog_id'][:];new=h['is_new'][:];kind=h['kind'][:];height=h['height_m'][:].mean(1);aps=h['aps_applied'][:];Y=h['corrected_los_mm'][:].mean(1);raw=h['conditional_los_mm'][:].mean(1);dates=h['dates'][:].astype('U8')
    t=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in dates]).astype('datetime64[D]').astype(int);assert np.all(np.diff(t)>0) and len(np.unique(ids))==len(ids)
    order=np.argsort(ids);j=np.searchsorted(ids[order],ref);assert np.all(j<len(ids));ri=order[j];assert np.array_equal(ids[ri],ref) and np.array_equal(comp[ri],comp)
    tr=Transformer.from_crs(32650,4326,always_xy=True);inv=Transformer.from_crs(4326,32650,always_xy=True);lon,lat=tr.transform(*xy.T)
    emit('VALIDATE_INPUT',dict(points=len(ids),components=len(np.unique(comp)),dates=len(t)))
    rows=[];site_rows=[];D=np.full(Y.shape,np.nan,dtype='f4');files={}
    for f in (a.base/'geo_timeseries_gacos_filtered').glob('*.tif'):
        m=re.fullmatch(r'geo_(\d{8})_(\d{8})\.tif',f.name)
        if m and m[2] in dates:
            if m[2] in files:raise ValueError('duplicate date '+m[2])
            files[m[2]]=f
    assert len(files)>=20 and len({f.name.split('_')[1] for f in files.values()})==1
    # Read each raster once, vectorized indexing; no per-point disk reads.
    for k,s in enumerate(dates):
        if s not in files:continue
        with rasterio.open(files[s]) as ds:
            assert ds.crs.to_epsg()==4326
            rr,cc=rasterio.transform.rowcol(ds.transform,lon,lat);rr=np.asarray(rr);cc=np.asarray(cc);ok=(rr>=0)&(cc>=0)&(rr<ds.height)&(cc<ds.width)
            from rasterio.windows import Window
            r,c=rr[ok],cc[ok];v=ds.read(1,window=Window(int(c.min()),int(r.min()),int(c.max()-c.min()+1),int(r.max()-r.min()+1)),masked=True).astype('f4').filled(np.nan);D[ok,k]=v[r-r.min(),c-c.min()]*1000
    use=np.array([s in files for s in dates]);tt=t[use];d=D[:,use];rel=d-d[ri];good=np.isfinite(rel).all(1)&np.isfinite(Y[:,use]).all(1);rel=rel-rel[:,:1]
    for sign in (1,-1):
        for name,mask in [('all',np.ones(len(ids),bool)),('existing',~new),('new',new),('PS',kind==0),('DS',kind==1)]:
            ix=good&mask
            if not ix.any():continue
            x=sign*Y[ix][:,use];x=x-x[:,:1];r=x-rel[ix];b=rate(r,tt);z=r-r.mean(1,keepdims=True)-b[:,None]*(tt-tt.mean())/365.2425
            row=dict(sign=sign,group=name,points=int(ix.sum()),dates=len(tt),median_point_rmse_mm=float(np.median(np.sqrt(np.mean(r*r,1)))),median_detrended_rmse_mm=float(np.median(np.sqrt(np.mean(z*z,1)))),median_rate_bias_mm_yr=float(np.median(b)),rate_difference_rmse_mm_yr=float(np.sqrt(np.mean(b*b))))
            rows.append(row);emit('DOLPHIN_COMPARE',row)
    for name,lo,la,inc in [('HS01',115.549,37.997,35.54351),('HS02',115.735,37.494,35.93969)]:
        dist=np.linalg.norm(xy-np.array(inv.transform(lo,la)),axis=1);near=dist<=300;gt,enu=gnss(a.base/'insar_hengshui_gw/时间序列/衡水'/f'{name}_file0.txt');jj=np.clip(np.searchsorted(gt,t),1,len(gt)-1);ok=(t>=gt[0])&(t<=gt[-1])&(gt[jj]-gt[jj-1]<=7);g=np.interp(t[ok],gt,los(enu,inc));assert ok.sum()>=20
        for lab in np.unique(comp[near]):
            for group,mask in [('all',np.ones(len(ids),bool)),('existing',~new),('new',new)]:
                ix=near&(comp==lab)&mask
                if ix.sum()<3:continue
                for sign in (1,-1):
                    x=sign*np.median(Y[ix],0)[ok];row=dict(site=name,component=int(lab),group=group,points=int(ix.sum()),sign=sign,gnss_rate=float(rate(g,t[ok])),insar_rate=float(rate(x,t[ok])),**metrics(t[ok],x,g));site_rows.append(row)
                    if group=='all':emit('GNSS_COMPARE',row)
    for name,val in [('rate_component_relative',rate(Y,t)),('height_conditional',height),('component',comp),('new_points',new.astype(int))]:
        fig,ax=plt.subplots(figsize=(7,10));kw=dict(s=.5,c=val,rasterized=True);kw.update(dict(vmin=-100,vmax=20,cmap='RdYlBu') if name.startswith('rate') else {});im=ax.scatter(xy[:,0],xy[:,1],**kw);ax.set_aspect('equal');ax.set_title(name);fig.colorbar(im,ax=ax);fig.savefig(a.out/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
    # Component-specific external offsets are diagnostics only, not applied.
    cr=[]
    for lab in np.unique(comp):
        ix=(comp==lab)&good
        if not ix.any():continue
        root=ri[np.flatnonzero(ix)[0]];cr.append(dict(component=int(lab),points=int(ix.sum()),reference_catalog_id=int(ids[root]),dolphin_reference_rate=float(rate(d[root],tt))))
    result=dict(points=len(ids),matched=int(good.sum()),dates=len(tt),components=len(np.unique(comp)),seconds=time.monotonic()-start,datum='component_relative',dolphin=rows,gnss=site_rows,reference_diagnostics=cr)
    (a.out/'summary.json').write_text(json.dumps(result,indent=2));emit('REG_VALIDATE', {k:v for k,v in result.items() if k not in ('dolphin','gnss','reference_diagnostics')})
if __name__=='__main__':main()
