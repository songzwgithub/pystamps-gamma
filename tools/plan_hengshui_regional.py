import argparse,json,sys,math
from pathlib import Path
import numpy as np
from pyproj import Transformer
sys.path.insert(0,'/home/s/software/pystamps-gamma-v2')
from pystamps.measurement.native_project import windows,RadarDEM
from pystamps.measurement.native_frontend import parse
from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
from pystamps.io.gamma.reader import GammaRasterReader

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    c=json.loads(Path(a.config).read_text());n=c['native'];r=Path(n['rslc_dir']);ref=n['reference'];q=parse(r/(ref+'.rslc.par'));shape=(int(o.scalar(q,'azimuth_lines')),int(o.scalar(q,'range_samples')))
    dates=sorted(f.stem for f in r.glob('????????.rslc') if f.stem.isdigit() and c['date_start']<=f.stem<=c['date_end'])
    if len(dates)!=n['expected_dates']: raise ValueError(f'Expected 84 dates, found {len(dates)}')
    for d in dates:
        reader=GammaRasterReader.open(r/(d+'.rslc'),parameter_file=r/(d+'.rslc.par'))
        if reader.shape!=shape or reader.dtype.kind!='c': raise ValueError(f'Invalid RSLC {d}')
    dem=RadarDEM(Path(n['dem']),shape,n['dem_looks_yx']);orb=fast.CachedOrbit.load(q);trans=Transformer.from_crs(c['crs'],4326,always_xy=True)
    def radar(x,y,h):
        lon,lat=trans.transform(x,y);xyz=o.xyz(lon,lat,np.broadcast_to(h,np.shape(x)));rr,tt=fast.geo2range(orb,xyz,np.full(len(x),o.scalar(q,'center_time')),'poly8');return np.column_stack(((rr-o.scalar(q,'near_range_slc'))/o.scalar(q,'range_pixel_spacing'),(tt-o.scalar(q,'start_time'))/o.scalar(q,'azimuth_line_time')))
    x0,y0,x1,y1=c['bounds_m'];x,y=np.meshgrid(np.linspace(x0,x1,61),np.linspace(y0,y1,141));xy=np.vstack([radar(x.ravel(),y.ravel(),h) for h in c['height_envelope_m']]);lo=np.floor(xy.min(0)).astype(int)-32;hi=np.ceil(xy.max(0)).astype(int)+33
    if np.any(lo<0) or np.any(hi>np.array(shape[::-1])): raise ValueError(f'ROI exceeds scene: {lo}, {hi}, shape {shape}')
    region=[*map(int,lo),*map(int,hi-lo)];wins=windows(region,tuple(n['tile']));out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'tiles').mkdir();n.update(dates=dates,crs=c['crs']);
    for i,w in enumerate(wins):
        cfg=dict(n,window=list(w));(out/'tiles'/f'tile_{i:05d}.json').write_text(json.dumps({'native':cfg},indent=2))
    stations={};t=Transformer.from_crs(4326,c['crs'],always_xy=True)
    for k,(lon,lat) in c['stations_lonlat'].items():
        xx,yy=t.transform(lon,lat);rp=radar(np.array([xx]),np.array([yy]),15)[0];stations[k]={'utm':[xx,yy],'radar_at_15m':rp.tolist()}
    report=dict(status='planning_only',bounds_m=c['bounds_m'],shape=shape,region=region,dates=len(dates),pairs=sum(min(3,len(dates)-i-1) for i in range(len(dates))),tiles=len(wins),stations=stations,windows=wins,workers=c['workers'],roi_mask_pending=True)
    (out/'plan.json').write_text(json.dumps(report,indent=2));print('[REGIONAL_PLAN]',json.dumps({k:v for k,v in report.items() if k!='windows'}),flush=True)
if __name__=='__main__':main()
