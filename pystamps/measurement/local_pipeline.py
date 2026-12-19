"""Configurable post-mosaic processing; local datums remain separate."""
import json
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
from . import local_aps as aps, local_aps_quality as qc, local_aps_export as export


def run(config, out):
    config=Path(config).resolve()
    cfg=json.loads(config.read_text())
    resolve=lambda p: (config.parent / p).resolve()
    source=resolve(cfg['source'])
    if not source.is_dir() or (source/'INCOMPLETE').exists():
        raise ValueError('Missing or incomplete mosaic')
    sites=cfg['sites']
    if not sites or len(set(sites))!=len(sites) or any(type(s) is not int or s<1 for s in sites):
        raise ValueError('sites must be unique positive integers')
    archives={(int(s),int(t)):resolve(p) for s,tiles in cfg.get('archives',{}).items() for t,p in tiles.items()}
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'INCOMPLETE').touch()
    (out/'config.json').write_text(json.dumps(dict(cfg,source=str(source),archives={str(s):{str(t):str(p) for (ss,t),p in archives.items() if ss==s} for s in sites}),indent=2))
    dirs={k:out/k for k in ('baseline','weights','candidate','quality','products')}
    for p in dirs.values():p.mkdir()
    a=SimpleNamespace(source=source,archives=archives,r67=dirs['baseline'],r70=dirs['weights'])
    reports=[]
    for site in sites:
        aps.baseline_aps(a,site,a.r67)
        with h5py.File(a.r67/f'site_{site}_los.h5','r') as h:
            dates=np.array([np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:]) for s in h['dates'][:].astype('U8')]); keys=h['radar_xy_kind'][:]; xy=h['xy_m'][:]; fold=h['fold'][:]
            groups,w=qc.diagnostics(h['pre_aps_los_mm'][:],xy,keys[:,2],dates,h['lag2_before_rad'][:],h['selection_edge_mask'][:],h['control_eligible'][:])
        np.savez_compressed(a.r70/f'site_{site}_controls.npz',radar_xy_kind=keys,xy_m=xy,fold=fold,relative_weight=w,dates=dates)
        (a.r70/f'site_{site}_summary.json').write_text(json.dumps(groups,indent=2,allow_nan=False))
        aps.candidate_aps(a,site,dirs['candidate'])
        report=json.loads((dirs['candidate']/f'site_{site}_summary.json').read_text())
        with h5py.File(a.r67/f'site_{site}_los.h5','r') as h, np.load(dirs['candidate']/f'site_{site}_candidate.npz',allow_pickle=False) as z:
            if not np.array_equal(h['dates'][:],z['dates']) or not np.array_equal(h['radar_xy_kind'][:],z['radar_xy_kind']):raise ValueError('Candidate axis mismatch')
            q=qc.evaluate(xy,keys,fold,h['dates'][:],h['pre_aps_los_mm'][:],h['applied_screen_mm'][:],z['applied_screen_mm'],z['corrected_los_mm'],report)
            (dirs['quality']/f'site_{site}_summary.json').write_text(json.dumps(q,indent=2,allow_nan=False))
            if not q['numeric_ok']:raise ValueError('Numerical audit failed')
            product=export.export(h,z,dirs['products']/f'site_{site}_comparison.npz')
        reports.append(dict(site=site,status=q['status'],aps_status=report['status'],product=product))
    (out/'summary.json').write_text(json.dumps(dict(sites=reports,datum='independent_local_gauges',external_accuracy='not_evaluated'),indent=2))
    (out/'INCOMPLETE').unlink()
