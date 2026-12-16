"""Aletsch-specific S17 geometry adapter. Uses only initial lookup and original observations; no final GAMMA products."""
import argparse
from pathlib import Path
import numpy as np
import h5py
import yaml
from scipy.spatial import cKDTree
from pystamps.prep.gamma_geometry import build_radar_geometry,calculate_candidate_geometry,read_baseline_model,calculate_bperp_column
from pystamps.io.gamma.geodetic_geometry import height_phase_coefficient
from pystamps.phase.point_inversion import require,emit,stats
def read(p,typ,shape):
    require(p.is_file() and p.stat().st_size==int(np.prod(shape))*np.dtype(typ).itemsize,f'wrong size: {p}')
    return np.memmap(p,mode='r',dtype=typ,shape=shape)
def par(p):
    return {k.strip():v.strip().split()[0] for line in p.read_text(errors='replace').splitlines() if ':' in line for k,v in [line.split(':',1)] if v.strip()}

def initial_xy(res,pt):
    """Approximate inverse of original refined 9x1 DEM lookup; never final pt_geo.
    Use nearest map samples, reject ambiguous or distant inverse matches.
    """
    m=par(res/'EQA.dem_par'); require(m.get('DEM_projection')=='EQA','expected EQA DEM')
    w,h=int(m['width']),int(m['nlines']); lon,lat=float(m['corner_lon']),float(m['corner_lat']); dx,dy=float(m['post_lon']),float(m['post_lat'])
    require(w>0 and h>0 and dx!=0 and dy!=0,'bad DEM geometry')
    lookup=read(res/'EQA.20190809.lt_fine','>c8',(h,w)); rg=lookup.real; az=lookup.imag
    q=np.column_stack(((pt[:,0]-4)/9,pt[:,1])); scale=np.array([9*1.164781/np.sin(np.deg2rad(40.7838)),13.91013]); qmet=q*scale
    low=q.min(0)-5; high=q.max(0)+5
    ok=np.isfinite(rg)&np.isfinite(az)&((rg!=0)|(az!=0))&(rg>=low[0])&(rg<=high[0])&(az>=low[1])&(az<=high[1])
    r,c=np.nonzero(ok); require(len(r)>=4,'no initial lookup samples')
    radar=np.column_stack((rg[r,c],az[r,c]))*scale
    # EQA pixels converted to a local metric approximation at DEM latitude.
    mapped=np.column_stack((c*dx*111320*np.cos(np.deg2rad(lat+h*dy/2)),r*dy*111132))
    d,j=cKDTree(radar).query(qmet,k=4,workers=4); near=mapped[j]; weights=1/np.maximum(d,.1)**2; weights/=weights.sum(1,keepdims=True)
    xy=np.sum(near*weights[:,:,None],axis=1); spread=np.max(np.linalg.norm(near-near[:,0,None,:],axis=2),axis=1)
    good=(d[:,0]<=30)&(spread<=100)&np.isfinite(xy).all(1)
    emit('INITIAL_MAP',dict(points=len(pt),valid=int(good.sum()),lookup_samples=len(r),nearest_radar_m=stats(d[:,0]),map_neighbor_spread_m=stats(spread),method='inverse original 9x1 refined lookup; approximate local EQA metric; no final coordinates'))
    return xy,good


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/mnt/e/insar/GAMMA_IPTA/IPTA_demo_S1_Aletsch_from_rslc/IPTA_demo_S1_Aletsch_from_rslc'));p.add_argument('--source',type=Path,default=Path.home()/'software/pystamps-v2-validation/aletsch_s16d_amplitude_v1');p.add_argument('--out',type=Path,default=Path.home()/'software/pystamps-v2-validation/aletsch_s17_geometry_v1');a=p.parse_args()
    root=a.root.resolve();src=a.source.resolve();out=a.out.resolve();require(out not in (root,src) and root not in out.parents and src not in out.parents,'separate output required');out.mkdir(parents=True,exist_ok=True);require(not any(out.iterdir()),'geometry output exists; use new --out')
    obs=src/'observations.h5';res=root/'results';rp=root/'input_files_rslc/rslc/20190809.rslc.par'
    with h5py.File(obs,'r') as f:
        require(f.attrs.get('geometry_epoch')=='20190809','unexpected geometry epoch');pt=f['radar_xy'][:];ids=f['point_id'][:];pairs=f['ifg_pairs'][:];types=f['support_type'][:];dates=f['dates'][:];require(len(dates)==25 and len(pairs)==66,'not Aletsch full scene')
    require(np.array_equal(ids,np.arange(len(ids))),'unexpected source ID order')
    xy,good=initial_xy(res,pt);radar=build_radar_geometry(rp,multilook_width=8100,multilook_length=1500,range_looks=1,azimuth_looks=1);wave=float(radar.wavelength);hc=np.zeros((len(pairs),len(ids)),dtype='f8');refs=[]
    for typ in (0,1):
        i=np.flatnonzero(good&(types==typ));_,keep=np.unique(xy[i],axis=0,return_index=True);i=i[np.sort(keep)];g=calculate_candidate_geometry(pt[i,1],pt[i,0],radar)
        # S16D reference identity and map coordinates are regression checks, not external truth.
        with np.load(src/f'type_{typ}_final.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(ids[i],z['point_id']);np.testing.assert_allclose(xy[i],z['xy_initial_m'],atol=1e-9,rtol=0);refs.append(int(z['reference_id']))
        hc[:,i]=np.stack([height_phase_coefficient(calculate_bperp_column(g,radar,read_baseline_model(src/'baselines'/f'{j+1:03d}.base')),g.slant_range,g.incidence_angle,wave,sign=-1) for j in range(len(pairs))]);good[(types==typ)&~np.isin(ids,ids[i])]=False
    m=par(res/'EQA.dem_par');pixel=abs(float(m['post_lon']))*111320*np.cos(np.deg2rad(float(m['corner_lat'])+float(m['post_lat'])*int(m['nlines'])/2))
    g=out/'geometry.npz';tmp=g.with_suffix('.tmp.npz');np.savez(tmp,point_id=ids,xy_m=xy,valid=good,height_coefficient_rad_per_m=hc,wavelength_m=wave);tmp.replace(g)
    cfg=dict(mode='solve',observations=str(obs),geometry=str(g),output=str(out.parent/'aletsch_s17_solve_v1'),reference_ids=refs,pixel_m=float(pixel),iterations=2,aps_policy='shared_epoch',datum=dict(method='colocated_block_median'))
    (out/'solve.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));emit('POINT_GEOMETRY_READY',dict(path=str(g),mapped=int(good.sum()),references=refs,wavelength_m=wave,pixel_m=pixel,config=str(out/'solve.yaml')))
if __name__=='__main__':main()
