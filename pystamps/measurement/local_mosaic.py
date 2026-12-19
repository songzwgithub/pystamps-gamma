"""Cached native physical observations to gauge-separated mosaic."""
import json
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
from . import local_gauge as r64, local_consolidate as r65

def load_site(a,out,site):
    import h5py
    from pystamps.measurement import solver
    obs=defaultdict(list);xy={};dates=None;factor=None;pairs=None
    for j in a.tiles[site]:
        tile=out/f'site_{site}_tile_{j}'
        assert not(tile/'INCOMPLETE').exists()
        with h5py.File(tile/'physical.h5','r') as h:
            d=h['dates'][:].astype('S8');f=float(h.attrs['los_factor_mm_per_rad']);p=h['pairs'][:]
            if dates is None:dates=d;factor=f;pairs=p
            assert np.array_equal(d,dates) and np.array_equal(p,pairs) and np.isclose(f,factor)
            rad=h['radar_xy'][:];assert np.all(rad==np.rint(rad))
            archive=tile/'native/observations.h5'
            if not archive.is_file():archive=a.archives[(site,j)]
            ax,q=solver.load_nodes(archive)
            assert np.array_equal(q['rad'],rad) and np.array_equal(ax.dates.astype('S8'),dates)
            coords=np.asarray(q['xy'],float).copy();native_kind=np.asarray(q['kind']).copy()
            assert coords.shape==rad.shape and np.isfinite(coords).all();del ax,q
            for rep in ('direct','linked'):
                g=h[rep];kind=g['kind'][:];ref=g['reference_index'][:]
                total=g['total_los_mm'][:];corr=g['M1']['conditional_height_corrected_los_mm'][:]
                assert np.array_equal(kind,native_kind)
                assert total.shape==corr.shape==(len(rad),2,len(dates))
                valid=g['candidate'][:].astype(bool)&(ref>=0)&(ref!=np.arange(len(ref)))
                valid &=np.isfinite(total).all((1,2))&np.isfinite(corr).all((1,2))
                seen=set()
                for i in np.flatnonzero(valid):
                    k=tuple(map(int,rad[i]))+(int(kind[i]),);v=(rep,j,int(ref[i]))
                    assert k not in seen;seen.add(k)
                    obs[k].append(dict(v=v,i=int(i),total=total[i].astype(float),corrected=corr[i].astype(float)))
                    if k in xy:assert np.linalg.norm(xy[k]-coords[i])<=.5,(k,xy[k],coords[i])
                    else:xy[k]=coords[i]
    return obs,dates,abs(factor)*2*np.pi,xy

def run(config,out):
    config=Path(config).resolve(); cfg=json.loads(config.read_text()); out=Path(out).resolve()
    resolve=lambda x:(config.parent/x).resolve()
    source=resolve(cfg['tiles_source']); sites=cfg['sites']
    tiles={int(k):v for k,v in cfg['tiles'].items()}
    archives={(int(s),int(t)):resolve(v) for s,ts in cfg['archives'].items() for t,v in ts.items()}
    if not sites or len(set(sites))!=len(sites):raise ValueError('Invalid sites')
    for site in sites:
        if not tiles[site] or len(set(tiles[site]))!=len(tiles[site]):raise ValueError('Invalid tiles')
        for j in tiles[site]:
            d=source/f'site_{site}_tile_{j}'
            if (d/'INCOMPLETE').exists() or not (d/'physical.h5').is_file():raise ValueError(str(d))
            if not (d/'native/observations.h5').is_file() and not archives[(site,j)].is_file():raise ValueError('Missing archive')
    out.mkdir(parents=True,exist_ok=False); (out/'INCOMPLETE').touch()
    a=SimpleNamespace(tiles=tiles,archives=archives)
    for site in sites:
        for j in tiles[site]:
            name=f'site_{site}_tile_{j}'; (out/name).symlink_to((source/name).resolve(),target_is_directory=True)
        obs,dd,cy,xy=load_site(a,out,site); w,wh=r65.time_basis(dd)
        graph,records,lab,off,prop,epoch=r64.run(obs,dd,cy)
        props={(*r['v'],r['i']):r['key'] for r in prop}
        rows,main=r65.consolidate(obs,lab,off,w,cy,props)
        r65.write_h5(out/f'site_{site}_los.h5',rows,dd,main,xy,w,wh)
        summary=r65.summarize(rows,main,w)
        (out/f'site_{site}_summary.json').write_text(json.dumps(dict(graph=graph,product=summary),indent=2,allow_nan=False))
        (out/f'site_{site}_edges.json').write_text(json.dumps([e['rec'] for e in records],indent=2,allow_nan=False))
        vs=sorted(lab)
        np.savez_compressed(out/f'site_{site}_native_gauge.npz',dates=dd,vertex_rep=np.array([v[0] for v in vs]),vertex_tile=np.array([v[1] for v in vs]),vertex_ref=np.array([v[2] for v in vs]),gauge_component=np.array([lab[v] for v in vs]),**{m+'_offset_mm':np.stack([off[v][m] for v in vs]) for m in ('total','corrected')})
        np.savez_compressed(out/f'site_{site}_integer_proposals.npz',dates=dd,cycle_mm=cy,radar_xy_kind=np.array([r['key'] for r in prop],int).reshape(-1,3),source_rep=np.array([r['v'][0] for r in prop],dtype='U6'),source_tile=np.array([r['v'][1] for r in prop],int),source_ref=np.array([r['v'][2] for r in prop],int),source_index=np.array([r['i'] for r in prop],int),additive_los_cycles=np.array([r['cycles'] for r in prop],int).reshape(-1,2,len(dd)))
        print('[LOCAL_MOSAIC]',json.dumps(dict(site=site,**summary)),flush=True)
    post=dict(source=str(out),sites=sites,archives={str(s):{str(t):str(v) for (ss,t),v in archives.items() if ss==s} for s in sites})
    (out/'postprocess.json').write_text(json.dumps(post,indent=2)); (out/'INCOMPLETE').unlink()
