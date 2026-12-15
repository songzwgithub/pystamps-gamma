import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import pytest
from pystamps.core import RasterWindow
from pystamps.io.gamma.star_phase import StarPhase, _identity, manifest_inputs, footprint_qc
from pystamps.io.gamma.source_identity import gamma_metadata_signature
from pystamps.workflows.geodetic_support import prepare_ds_support
from pystamps.workflows.geodetic_densify_cli import register_densify_commands
from pystamps.workflows.application import SUPPORT,task_args
from pystamps.runtime.resources import ResourceBudget
from test_v2_s04 import _project


def fixture(tmp_path, *,bad=False):
    p,_,rows,cols,xy,*_=_project(tmp_path); shape=p.rslc(0).shape; dates=p.network.acquisitions.dates; pairs=p.network.pairs; g=2
    raw=[]; pot=[]; stars=[]
    for j,a in enumerate(p.source.acquisitions):
        c=np.fromfile(a.rslc,dtype='>c8').reshape(shape).conj(); raw.append(c)
        x,y=np.meshgrid(np.arange(shape[1]),np.arange(shape[0])); q=(.35*(j-g)*x+.12*(j-g)*y+2*np.pi*(j-g)).astype('f4') if j!=g else np.zeros(shape,'f4'); pot.append(q)
        (c.astype('c16')*np.exp(-1j*q.astype('f8'))).astype('>c8').tofile(a.rslc)
        if j==g: stars.append(None)
        else:
            file=tmp_path/f'star_{j}'; q.astype('>f4').tofile(file); stars.append(_identity(file))
    hgt=tmp_path/'dem'; np.ones(shape,dtype='>f4').tofile(hgt); mask=tmp_path/'mask'; valid=np.ones(shape,'u1')
    if bad: valid[rows[0]*2,cols[0]*10]=0
    valid.tofile(mask)
    pair=next((int(u),int(v)) for u,v in pairs if g not in (u,v)); u,v=pair; q=(pot[v]-pot[u]).astype('f4');
    if bad: q[rows[1]*2,cols[1]*10]+=1.0
    file=tmp_path/'check'; q.astype('>f4').tofile(file)
    manifest=tmp_path/'manifest.json'; manifest.write_text(json.dumps(dict(schema='pystamps.gamma_star_phase.v1',convention='gamma_master_conj_slave',shape=list(shape),dates=dates.astype(str).tolist(),geometry_epoch=g,source_metadata_signature=gamma_metadata_signature(p),dem=_identity(hgt),mask=_identity(mask),star=stars,checks=[dict(pair=list(pair),raster=_identity(file))])))
    return p,rows,cols,xy,np.stack(raw,axis=2),manifest


def test_window_correction_and_identity(tmp_path):
    p,_,_,_,raw,m=fixture(tmp_path); model=StarPhase(m,p,p.rslc(0).shape)
    win=RasterWindow(10,4,20,6); s,valid,closure=model.correct([p.rslc(i) for i in range(len(p.network.acquisitions.dates))],win,np.ones(raw.shape[2]))
    np.testing.assert_allclose(s,raw[4:10,10:30],atol=2e-7)
    assert valid.all() and closure.max()<1e-5
    assert m in manifest_inputs(m)
    with (tmp_path/'star_0').open('ab') as f: f.write(b'0')
    with pytest.raises(ValueError): model.unchanged()


def test_support_qc_and_double_correction(tmp_path):
    p,r,c,xy,_,m=fixture(tmp_path,bad=True); kw=dict(xy_crs='EPSG:32632',range_looks=10,azimuth_looks=2,reference_epoch=2,phase_sign=-1,phase_manifest=m,support_selection='full',max_mismatch_rad=.3,backend='python',tile_size=2,budget=ResourceBudget(1,128*1024**2))
    with pytest.raises(ValueError): prepare_ds_support(p,r,c,xy,tmp_path/'bad.h5',phase_aligned=True,**kw)
    out=prepare_ds_support(p,r,c,xy,tmp_path/'support.h5',phase_aligned=False,**kw)
    with h5py.File(out) as f:
        assert f.attrs['phase_correction']=='gamma_star_1x1_window'
        np.testing.assert_array_equal(f['phase_qc_pass'][:],[False,False,True,True,True,True,True,True,False])
        np.testing.assert_array_equal(f['support_status'][:],[5,5,0,0,0,0,0,0,5])
        assert f['phase_qc_max_cycle_rad'][1]>.9


def test_config_manifest_dependencies(tmp_path):
    _,_,_,_,_,m=fixture(tmp_path); opts=dict(method='footprint_emi_full',input='target.npz',output='support.h5',xy_crs='EPSG:32632',range_looks=10,azimuth_looks=2,reference_epoch=2,phase_aligned=False,phase_sign=-1,max_ks=None,max_mismatch_rad=.3,phase_manifest=m.name,max_star_closure_rad=.3)
    raw={'ds_support':opts,'adaptive_resources':{},'paths':{}}
    args,inputs,_=task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path)
    assert inputs[1:]==manifest_inputs(m)
    parser=argparse.ArgumentParser(); register_densify_commands(parser.add_subparsers(dest='command')); a=parser.parse_args(args)
    assert not a.phase_aligned and a.phase_manifest==str(m)
    opts['phase_aligned']=True
    with pytest.raises(ValueError): task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path)


def test_generator_command_and_independent_checks(tmp_path,monkeypatch):
    from pystamps.io.gamma import star_phase as mod
    p,_,_,_,_,m=fixture(tmp_path); shape=p.rslc(0).shape; g=2; calls=[]
    monkeypatch.setattr(mod.shutil,'which',lambda name:name)
    def run(cmd,**kw):
        calls.append(cmd)
        if cmd[0]=='create_offset': Path(cmd[3]).write_text('offset')
        else: np.zeros(shape,dtype='>f4').tofile(cmd[5])
    monkeypatch.setattr(mod.subprocess,'run',run)
    manifest=mod.generate_star_phase(p,tmp_path/'dem',tmp_path/'mask',tmp_path/'model',geometry_epoch=g,threads=2)
    meta=json.loads(manifest.read_text()); n=len(p.network.acquisitions.dates)
    assert len(calls)==2*(n-1+3) and meta['star'][g] is None
    assert len(meta['checks'])==3 and all(g not in x['pair'] for x in meta['checks'])
    assert all(c[-2:]==['1','1'] for c in calls if c[0]=='phase_sim_orb')
    assert StarPhase(manifest,p,shape).geometry_epoch==g
