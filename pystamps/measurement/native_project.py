"""Generic raw-GAMMA project adapter to R1/R2 observation and solver interfaces."""
from pathlib import Path
import hashlib,json,time,os
import numpy as np
import h5py
from scipy.spatial import cKDTree,Delaunay,QhullError
from .store import SCHEMA,put,write_block,emit,stats
from .model import Axis,ObservationBlock,require
from .native_frontend import parse,process_tile

class RadarDEM:
    """Explicit full resolution or multilooked raster; no guessed look factors."""
    def __init__(self,path,shape,looks):
        self.ly,self.lx=map(int,looks);require(self.ly>=1 and self.lx>=1,'invalid DEM looks')
        ny,nx=shape; sh=(ny//self.ly,nx//self.lx); require(path.stat().st_size==4*sh[0]*sh[1],f'DEM size mismatch: {path}, expected {sh} big endian float32')
        self.grid=np.memmap(path,mode='r',dtype='>f4',shape=sh);self.shape=shape
    def __getitem__(self,k):
        # Pixel centers, matching native_ps.sample_radar_dem for 1 x L range looks.
        # No extrapolation: outer half-look margins must be cropped by the caller.
        y,x=k;require(y.step is None and x.step is None and y.start>=0 and x.start>=0,'bounded DEM slices only')
        def axis(a,b,L,n):
            v=(np.arange(a,b,dtype=float)-(L-1)/2)/L
            lo=np.floor(v).astype(int);f=v-lo;hi=lo+(f!=0)
            require(len(lo)>0 and lo.min()>=0 and hi.max()<n,'tile outside DEM pixel-center interpolation support')
            return lo,hi,f
        y0,y1,fy=axis(y.start,y.stop,self.ly,self.grid.shape[0]);x0,x1,fx=axis(x.start,x.stop,self.lx,self.grid.shape[1])
        a=np.asarray(self.grid[np.ix_(y0,x0)],float);b=np.asarray(self.grid[np.ix_(y0,x1)],float);c=np.asarray(self.grid[np.ix_(y1,x0)],float);d=np.asarray(self.grid[np.ix_(y1,x1)],float)
        z=(1-fy[:,None])*((1-fx)*a+fx*b)+fy[:,None]*((1-fx)*c+fx*d)
        require(np.isfinite(z).all() and np.all((z>-1000)&(z<9000)),'invalid DEM interpolation support')
        return z


def windows(region,tile=(320,128),halo=(14,7)):
    x,y,w,h=map(int,region);wx,hy=map(int,tile);hx,hy0=halo
    require(w>=2*hx+8 and h>=2*hy0+4 and wx>=2*hx+8 and hy>=2*hy0+4 and min(x,y)>=0,'region/tile too small')
    def starts(a,n,k,overlap):
        if n<=k:return [(a,n)]
        z=list(range(a,a+n-k+1,k-overlap));z.append(a+n-k);return [(p,k) for p in sorted(set(z))]
    return [(xx,yy,ww,hh) for yy,hh in starts(y,h,hy,2*hy0) for xx,ww in starts(x,w,wx,2*hx)]

def best(groups,rank):
    order=np.lexsort((np.arange(len(groups)),-rank,groups));return order[np.r_[True,np.diff(groups[order])!=0]] if len(order) else order

def plan_graph(rad,xy,kind,rank,cell=50.,radius=200.,max_arcs=650000):
    require(cell>0 and radius>0,'positive spatial scales required');_,inv=np.unique(np.column_stack((rad,kind)),axis=0,return_inverse=True);inv=inv.reshape(-1);canonical=best(inv,rank)
    a=canonical;_,g=np.unique(np.column_stack((np.floor(xy[a]/cell).astype('i8'),kind[a])),axis=0,return_inverse=True);a=a[best(g.reshape(-1),rank[a])];x=xy[a];n=len(a);require(n>=3,'fewer than three candidate graph nodes')
    d,j=cKDTree(x).query(x,k=min(13,n));u=np.repeat(np.arange(n),j.shape[1]);v=j.ravel();m=(u!=v)&(d.ravel()<=radius);e=np.sort(np.column_stack((u[m],v[m])),axis=1)
    try:
        t=Delaunay(x).simplices;e=np.vstack((e,np.sort(np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[0,2]])),axis=1)))
    except QhullError:pass
    e=np.unique(e,axis=0);dd=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1);e=e[(dd>.001)&(dd<=radius)];require(0<len(e)<=max_arcs,f'graph arc count {len(e)} exceeds budget or no edges')
    return canonical,inv,a,e

def assemble(path,ax,tiles,crs,*,cell=50.,radius=200.,max_arcs=650000,provenance=None):
    """Write R1-compatible data. legacy_arcs is a compatibility name, not old results."""
    path=Path(path);tmp=path.with_suffix('.incomplete');require(not path.exists() and not tmp.exists(),'new archive required');inventory=[]
    with h5py.File(tmp,'x') as h:
        h.attrs.update(schema=SCHEMA,status='incomplete',wavelength_m=ax.wavelength_m,los_factor_mm_per_rad=ax.factor_mm,crs=crs,covariance_status='not_calibrated',origin='native_R3_no_historical_phase',provenance=json.dumps(provenance or {},allow_nan=False))
        a=h.create_group('axis');put(a,'dates',ax.dates);put(a,'pairs',ax.pairs);put(a,'train_mask',ax.train);put(a,'incidence',ax.D)
        for i,z in enumerate(tiles,1):
            ax.match(Axis(z['dates'],z['pairs'],z['train_mask'],float(z['wavelength_m'])));g=h.create_group(f'blocks/tile_{i:04d}');put(g,'window',z['window']);rad=z['ps_radar_xy'];xy=z['ps_utm'];rank=2-z['ps_adi'];ep=ax.from_native_epoch(z['ps_phase']);c=z['ps_edge'];b=ObservationBlock(ax,rad,xy,'PS',c,z['ps_height_coefficient'],ep,np.ones(len(rad),bool));p=g.create_group('ps');write_block(p,b,z['ps_initial_height'],lineage='native_single_look',rank=rank,source_id=i,quality={'adi':z['ps_adi']});inventory.append((i,0,rad,xy,rank,p.name))
            rad=z['ds_radar_xy'];xy=z['ds_utm'];ca=z['ds_direct_a'];cb=z['ds_direct_b'];rank=np.nan_to_num(np.median(np.minimum(abs(ca[:,ax.train]),abs(cb[:,ax.train])),axis=1),nan=-1.);dg=g.create_group('ds');dg.attrs['representation_policy']='direct/linked alternatives; A/B share acquisitions';idx=z['ds_look_indices'];ma=z['ds_look_mask_a'];mb=z['ds_look_mask_b'];require(idx.shape==ma.shape==mb.shape and len(idx)==len(rad) and not np.any(ma&mb),'DS support conflict');require(np.all(idx>=0) and np.all(idx<int(z['window'][2])*int(z['window'][3])),'support outside tile');put(dg,'look_indices',idx);put(dg,'look_mask_a',ma);put(dg,'look_mask_b',mb)
            for k,c,m in [('a',ca,ma),('b',cb,mb)]:
                ep=ax.from_native_epoch(z['ds_emi_phase_'+k]);valid=z['ds_emi_valid_'+k].astype(bool);ep[~valid]=np.nan+1j*np.nan;looks=z['ds_looks_'+k];require(np.array_equal(looks,m.sum(1)),'look count');b=ObservationBlock(ax,rad,xy,'DS',c,z['ds_height_coefficient_'+k],ep,valid);write_block(dg.create_group(k),b,z['ds_initial_height_'+k],lineage=f'tile_{i}_support_{k}_shared',rank=rank,source_id=i,quality={'looks_count':looks,'emi_score':z['ds_emi_score_'+k],'emi_gap':z['ds_emi_gap_'+k],'geometry_bound_rad_50m':z['ds_geometry_bound_'+k]})
            inventory.append((i,1,rad,xy,rank,dg.name))
        require(len(inventory)>0,'no tiles');rad=np.concatenate([x[2] for x in inventory]);xy=np.concatenate([x[3] for x in inventory]);rank=np.concatenate([x[4] for x in inventory]);src=np.concatenate([np.full(len(x[2]),x[0],int) for x in inventory]);kind=np.concatenate([np.full(len(x[2]),x[1],int) for x in inventory]);idx=np.concatenate([np.arange(len(x[2])) for x in inventory]);canonical,identity,a,e=plan_graph(rad,xy,kind,rank,cell,radius,max_arcs);cat=h.create_group('catalog');
        for k,v in dict(radar_xy=rad,xy_m=xy,source_id=src,source_index=idx,kind=kind,canonical_index=canonical,identity_group=identity,source_group_ids=np.array([[x[0],x[1]] for x in inventory]),source_group_paths=np.array([x[5] for x in inventory])).items():put(cat,k,v)
        g=h.create_group('legacy_arcs');g.attrs['origin']='new geometric candidate arcs; legacy accepted false; no virtual edges';
        for k,v in dict(catalog_occurrence_index=a,edges=e,radar_xy=rad[a],kind=kind[a],tile_source=src[a],source_index=idx[a],site=np.zeros(len(a),int),accepted=np.zeros(len(e),bool)).items():put(g,k,v)
        h.attrs['status']='complete_observation_migration'
    os.replace(tmp,path);rep=dict(source_occurrences=len(rad),unique_nodes=len(canonical),graph_nodes=len(a),graph_arcs=len(e),ps=int((kind[a]==0).sum()),ds=int((kind[a]==1).sum()),crs=crs);emit('R3_NATIVE_ARCHIVE',output=str(path),**rep);return rep

def prepare(config,out):
    from pyproj import Transformer
    from pystamps.core import RasterWindow
    from pystamps.io.gamma.reader import GammaRasterReader
    from pystamps.io.gamma import native_orbit as o,native_orbit_fast as fast
    from pystamps.scatterers.native_ps import amplitude_dispersion
    from pystamps.scatterers.native_ds import amplitude_power,support,BatchEMI
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();rslc=Path(config['rslc_dir']);dp=Path(config['dem']);ref=str(config['reference']);dates=np.asarray(config.get('dates') or sorted(p.stem for p in rslc.glob('????????.rslc') if p.stem.isdigit()),dtype='U8');require(25<=len(dates)<=300 and len(dates)==len(set(dates)),'25..300 unique dates required by current solver; no silent subsampling');require(len(dates)==config.get('expected_dates',len(dates)),'unexpected acquisition count');pairs=np.array([(i,j) for i in range(len(dates)) for j in range(i+1,min(i+4,len(dates)))]);tr=pairs[:,1]-pairs[:,0]!=2;pars=[parse(rslc/(s+'.rslc.par')) for s in [ref,*dates.tolist()]];p0=pars[0];shape=(int(o.scalar(p0,'azimuth_lines')),int(o.scalar(p0,'range_samples')));wave=o.C/o.scalar(p0,'radar_frequency');ax=Axis(dates,pairs,tr,wave);require(all(abs(o.scalar(q,'radar_frequency')-o.scalar(p0,'radar_frequency'))<1000 and q.get('azimuth_deskew','ON').upper().split()[0] not in ('OFF','NO','0') for q in pars),'incompatible geometry');readers=[GammaRasterReader.open(rslc/(s+'.rslc'),parameter_file=rslc/(s+'.rslc.par')) for s in dates];require(all(r.shape==shape and r.dtype.kind=='c' for r in readers),'RSLC shape');dem=RadarDEM(dp,shape,config['dem_looks_yx']);orbs=[fast.CachedOrbit.load(q) for q in pars];lon=o.scalar(p0,'center_longitude');lat=o.scalar(p0,'center_latitude');scene=o.xyz(lon,lat,0.);crs=config.get('crs') or f'EPSG:{(32600 if lat>=0 else 32700)+min(60,max(1,int((lon+180)//6)+1))}';geo=Transformer.from_crs(4978,4979,always_xy=True);utm=Transformer.from_crs(4326,crs,always_xy=True);wins=windows(config['window'],tuple(config.get('tile',[320,128])));require(len(wins)<=int(config.get('max_tiles',100)),'tile budget exceeded');device=config.get('device','cpu');batch=int(config.get('batch',32));require(device in ('cpu','gpu') and 8<=batch<=128,'invalid compute configuration');
    for w in wins:RasterWindow(*w).validate(shape)
    # The complete config is frozen with file identity metadata; no reuse across different sources.
    paths=[dp]+[rslc/(s+ext) for s in sorted(set([ref,*dates.tolist()])) for ext in ('.rslc.par','.rslc')];prov=dict(config=config,dates=dates.tolist(),windows=wins,inputs={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in paths},dem_mapping='bilinear explicit multilook pixel centers; no extrapolation (initial height only)');(out/'project.json').write_text(json.dumps(prov,indent=2));start=time.monotonic();reports=[]
    def stream():
        for i,w in enumerate(wins,1):
            data,rep=process_tile(w,readers,pars,orbs,scene,dem,dates,pairs,tr,wave,device,batch,geo,utm,fast,o,RasterWindow,amplitude_dispersion,amplitude_power,support,BatchEMI);reports.append(rep);emit('R3_TILE',tile=i,total=len(wins),window=list(w),**rep);yield data
    report=assemble(out/'observations.h5',ax,stream(),crs,cell=float(config.get('cell_m',50)),radius=float(config.get('radius_m',200)),max_arcs=int(config.get('max_arcs',650000)),provenance=prov);report.update(read_calls=len(wins)*len(dates),seconds=time.monotonic()-start,tiles=len(wins),status='native_observation_candidates');(out/'summary.json').write_text(json.dumps(report,indent=2));(out/'INCOMPLETE').unlink();emit('R3_PREPARE_DONE',**report);return out/'observations.h5'
