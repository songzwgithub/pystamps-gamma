import argparse,json,datetime as dt,re
from pathlib import Path
import numpy as np
from pyproj import Transformer
ROOT=Path('/home/s/software/pystamps-v2-validation')
BASE=Path('/mnt/g/hengshui-gamma/sbas')
SITES=[('HS01',115.549,37.997),('HS02',115.735,37.494)]
HEADING=-13.2910312

def emit(tag,d): print('['+tag+']',json.dumps(d,ensure_ascii=False),flush=True)
def los(enu,inc):
    a,h=np.deg2rad([inc,HEADING]); return enu@np.array([-np.sin(a)*np.cos(h),np.sin(a)*np.sin(h),np.cos(a)])
def gnss(p):
    a=np.loadtxt(p,comments='#'); t=[]
    for y in a[:,0]:
        yr=int(y); t.append((dt.datetime(yr,1,1)-dt.datetime(1970,1,1)).days+(y-yr)*(dt.datetime(yr+1,1,1)-dt.datetime(yr,1,1)).days)
    t=np.array(t); v=a[:,[4,3,5]]*1000; ok=np.isfinite(v).all(1); t,v=t[ok],v[ok]; u,inv=np.unique(t,return_inverse=True); return u,np.array([np.median(v[inv==i],axis=0) for i in range(len(u))])
def metrics(t,x,g):
    x=x-x[0]; g=g-g[0]; r=x-g; y=(t-t[0])/365.2425; b=np.polyfit(y,r,1); rms=lambda a:float(np.sqrt(np.mean(a*a)))
    return dict(n=len(t),rmse_mm=rms(r),nmad_mm=float(1.4826*np.median(abs(r-np.median(r)))),rate_bias_mm_yr=float(b[0]),detrended_rmse_mm=rms(r-np.polyval(b,y)),increment_rmse_mm=rms(np.diff(r)),corr=float(np.corrcoef(x,g)[0,1]))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--r73',type=Path,default=ROOT/'hengshui_r73_20261219_164500'); p.add_argument('--selftest-only',action='store_true'); a=p.parse_args()
    assert np.allclose(los(np.eye(3),0),[0,0,1]); assert los(np.array([1,0,0]),36)<0
    t=np.arange(10)*365.2425; assert metrics(t,-np.arange(10),np.arange(10))['corr'] < -.999; assert metrics(t,np.arange(10),np.arange(10))['rmse_mm']==0
    print('[PASS R75 SELFTEST]',flush=True)
    if a.selftest_only:return
    out=ROOT/('hengshui_r75_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S')); out.mkdir(); rows=[]; evidence=[]
    repo=Path('/home/s/software/pystamps-gamma-v2/pystamps')
    for f in repo.rglob('*.py'):
        for i,line in enumerate(f.read_text(errors='replace').splitlines(),1):
            if re.search(r'wavelength|lambda_radar|phase_to_los|phase_to_displacement',line,re.I) and re.search(r'pi|los|displacement|phase',line,re.I): evidence.append(dict(file=str(f),line=i,code=line.strip()))
    (out/'sign_source_candidates.json').write_text(json.dumps(evidence,indent=2)); emit('SIGN_SOURCE',dict(count=len(evidence),file=str(out/'sign_source_candidates.json'),status='requires_semantic_review'))
    for i,(name,lon,lat) in enumerate(SITES,1):
        inc=[35.54351,35.93969][i-1]; emit('INC_USED',dict(site=name,incidence_deg=inc,heading_deg=HEADING,source='previously_reported_station_geometry',enu_weights=los(np.eye(3),inc).tolist()))
        t,v=gnss(BASE/'dolphin/insar_hengshui_gw/时间序列/衡水'/f'{name}_file0.txt')
        with np.load(a.r73/f'site_{i}_comparison.npz') as z:
            dates=np.array([(dt.datetime.strptime(d.decode(),'%Y%m%d')-dt.datetime(1970,1,1)).days for d in z['dates']]); xy=z['xy_m']; pos=np.array(Transformer.from_crs(4326,32650,always_xy=True).transform(lon,lat)); dist=np.linalg.norm(xy-pos,axis=1); assert dist.min()<500; k=z['radar_xy_kind'][:,2]; j=np.clip(np.searchsorted(t,dates),1,len(t)-1); valid=(dates>=t[0])&(dates<=t[-1])&((t[j]-t[j-1])<=7); assert valid.sum()>=20
            tt=dates[valid]; g=np.interp(tt,t,los(v,inc)); yr=(tt-tt[0])/365.2425
            for radius in [100,200,300,500]:
                for group,mask in [('PS',k==0),('DS',k==1),('ALL',np.ones(len(k),bool))]:
                    sel=(dist<=radius)&mask
                    if sel.sum()<3:continue
                    for version in ['r66','r67','r71']:
                        x=np.median(z[version+'_los_mm'][sel],axis=0)[valid]; assert np.isfinite(x).all()
                        for sign in [1,-1]:
                            r=dict(site=name,radius_m=radius,group=group,points=int(sel.sum()),version=version,insar_sign=sign,incidence_deg=inc,gnss_rate=float(np.polyfit(yr,g,1)[0]),insar_rate=float(np.polyfit(yr,sign*x,1)[0]),**metrics(tt,sign*x,g)); rows.append(r)
                            if radius==300 and group=='ALL':emit('R75_RESULT',r)
            np.savez_compressed(out/f'{name}_series.npz',dates=tt,gnss_los_mm=g,**{ver:np.median(z[ver+'_los_mm'][dist<=300],axis=0)[valid] for ver in ['r66','r67','r71']})
    (out/'results.json').write_text(json.dumps(rows,indent=2)); emit('R75_DONE',dict(output=str(out),rows=len(rows),reference='temporal only; spatial datum unverified',sign='diagnostic only; no product modification'))
if __name__=='__main__':main()
