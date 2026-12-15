import argparse
from dataclasses import asdict
import json
from pathlib import Path
import h5py
import numpy as np
import pytest
from pystamps.network.augment_control import (graph_report, integer_state, candidate_consistent,
    augment_copy, validate_augmentation, FIT_FIELDS)
from pystamps.phase.geodetic_arc import ArcFitConfig, fit_geodetic_arc
from pystamps.estimation.stochastic import MaskWhitening
from pystamps.runtime.resources import ResourceBudget


def make_arcs(path, *, conflict=False, missing=False):
    n,t=6,12
    rng=np.random.default_rng(42)
    h=np.broadcast_to(rng.uniform(-.2,.2,t),(n,t)).copy(); v=rng.uniform(-.5,.5,t)
    heights=np.array([0.,1.,-1.,2.,-2.,3.]); velocities=np.array([0.,1.,2.,3.,4.,5.])
    unwrapped=h*heights[:,None]+v*velocities[:,None]
    node=(unwrapped+np.pi)%(2*np.pi)-np.pi
    if missing: node[0,0]=np.nan; node[1,0]=np.nan; node[2,0]=np.nan
    cfg=ArcFitConfig(10,.5,20,1,5,min_observations=8,min_coherence=.9,min_objective_gap=.01,max_seeds=16)
    Q=np.eye(t)*.04
    xy=np.array([[0,0],[0,10],[10,0],[20,0],[20,10],[30,0]],float)
    e=np.array([[0,1],[0,2],[1,2],[2,3],[3,4],[3,5],[4,5]])
    white=MaskWhitening(2*Q)
    fits=[]
    for u,w in e:
        raw=node[w]-node[u]
        f=fit_geodetic_arc((raw+np.pi)%(2*np.pi)-np.pi,h[u],h[w],v,white,cfg)
        assert f.status==0; fits.append(f)
    with h5py.File(path,'w') as f:
        f.attrs.update(schema='pystamps.geodetic_arcs.v1',reference_point_id=0,accepted_arc_count=len(e),**asdict(cfg))
        for k,a in {'point_ids':np.arange(n),'xy_m':xy,'quality':np.ones(n),'edges':e,'node_wrapped_phase_rad':node,
            'height_coefficient_rad_per_m':h,'velocity_coefficient_rad_per_mm_yr':v,'point_ifg_covariance_rad2':Q,'point_variance_scale':np.ones(n)}.items(): f[k]=a
        for k,attr in FIT_FIELDS.items(): f[k]=np.asarray([getattr(fit,attr) for fit in fits])
        if conflict:
            f['arc_unwrapped_rad'][4,2]+=2*np.pi; f['arc_integers'][4,2]+=1
    return e


def test_bridge_repair_atomic_preserves_inputs(tmp_path):
    src=tmp_path/'original.h5'; dst=tmp_path/'augmented.h5'; e=make_arcs(src)
    before=src.read_bytes()
    r=augment_copy(src,dst,max_arc_m=40,budget=ResourceBudget(2,128*1024**2))
    assert src.read_bytes()==before
    assert r['before']['reference_block']==3 and r['after']['reference_block']==6
    assert len(r['added_edges'])==1 and r['after']['bridges']==0
    with h5py.File(src) as a,h5py.File(dst) as b:
        assert set(a)==set(b); assert b.attrs['reference_point_id']==0
        assert b.attrs['accepted_arc_count']==8
        for k in a:
            np.testing.assert_array_equal(a[k][:],b[k][:len(a[k])])
        assert json.loads(b.attrs['augmentation_report'])==json.loads(json.dumps(r))
    with pytest.raises(FileExistsError): augment_copy(src,dst,max_arc_m=40,budget=ResourceBudget(1,128*1024**2))


def test_conflicting_components_and_missing_data(tmp_path):
    for name,kwargs,reason in [('conflict',{'conflict':True},'existing_component_conflict'),('missing',{'missing':True},'incomplete_observation')]:
        a=tmp_path/(name+'.h5'); b=tmp_path/(name+'_out.h5'); make_arcs(a,**kwargs)
        r=augment_copy(a,b,max_arc_m=40,budget=ResourceBudget(1,128*1024**2))
        assert r['search'][reason]>0 and not r['added_edges']
        assert r['after']['reference_block']==3


def test_limits_and_cli(tmp_path):
    from pystamps.workflows.geodetic_cli import register_geodetic_commands, OPTIONS
    assert 'augmentation_method' in OPTIONS
    p=argparse.ArgumentParser(); subs=p.add_subparsers(); register_geodetic_commands(subs)
    assert '--augmentation-method' in subs.choices['geodetic-arcs'].format_help()
    with pytest.raises(ValueError): validate_augmentation('bridge_repair',501,100)
    a=tmp_path/'a.h5'; b=tmp_path/'b.h5'; make_arcs(a)
    with pytest.raises(ValueError,match='selected control'): augment_copy(a,b,max_arc_m=40,max_points=5,budget=ResourceBudget(1,128*1024**2))
    assert not b.exists()
    with pytest.raises(MemoryError): augment_copy(a,b,max_arc_m=40,budget=ResourceBudget(1,1024))
    assert not b.exists()


def test_augmentation_in_arc_workflow(tmp_path,monkeypatch):
    from test_v2_geodetic import _synthetic_project
    from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry
    from pystamps.network.control import ControlNetwork
    from pystamps.workflows import geodetic_arcs
    p=_synthetic_project(tmp_path)
    rows=np.array([1,2,3,4,5,6]); cols=np.ones(6,dtype=int)
    xy=np.array([[0,0],[0,10],[10,0],[20,0],[20,10],[30,0]],float)
    e=np.array([[0,1],[0,2],[1,2],[2,3],[3,4],[3,5],[4,5]])
    monkeypatch.setattr(geodetic_arcs,'build_control_network',lambda *a,**kw: ControlNetwork(np.arange(6),xy,e,np.zeros(6,dtype=int),1))
    geom=GammaArcGeometry.from_project(p,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)
    for j,f in enumerate(p.source.interferograms):
        z=np.ones((10,4),dtype=np.complex64); z[rows,cols]=np.exp(1j*(geom.height_column(j)*np.arange(6)*.2+geom.velocity_rad_per_mm_yr[j]*np.arange(6)*.5)); z.astype('>c8').tofile(f.diff)
    kw=dict(config=ArcFitConfig(8,.5,20,1,5,min_observations=8,max_seeds=24,min_objective_gap=.01),cell_m=100,reference_point_id=0,max_arc_m=40,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True,epoch_sigma_rad=.05,ifg_sigma_rad=.05,xy_crs='EPSG:32650',budget=ResourceBudget(1,128*1024**2))
    a=geodetic_arcs.estimate_gamma_geodetic_arcs(p,rows,cols,xy,np.ones(6),tmp_path/'a.h5',**kw)
    b=geodetic_arcs.estimate_gamma_geodetic_arcs(p,rows,cols,xy,np.ones(6),tmp_path/'b.h5',augmentation_method='bridge_repair',**kw)
    with h5py.File(a) as old,h5py.File(b) as new:
        assert 'augmentation_report' not in old.attrs
        assert json.loads(new.attrs['augmentation_report'])['after']['reference_block']==6
        for k in old: np.testing.assert_array_equal(old[k][:],new[k][:len(old[k])])
