"""Deterministic unit and synthetic cache round-trip tests (no production files)."""
import tempfile,json
from pathlib import Path
import h5py
import numpy as np
from .model import Axis, ObservationBlock, linked_edge_covariance, whiten_psd, require
from .graph import cycle_audit
from .store import migrate,read_block,read_axis,CONTROL,TILES,ARCS,emit

def run():
    rng=np.random.default_rng(20261218);T=5;d=np.array(['20200101','20200113','20200125','20200206','20200218']);p=np.array([(i,j) for i in range(T) for j in range(i+1,min(T,i+4))]);tr=p[:,1]-p[:,0]!=2;wave=.055465759531382094;ax=Axis(d,p,tr,wave);E=len(p);D=ax.D
    phase=rng.normal(size=(2,T));native=np.exp(1j*phase);u,v=p.T;c=native[:,u]*native[:,v].conj();ep=ax.from_native_epoch(native);np.testing.assert_allclose(ax.edges_from_epoch(ep),c,atol=1e-12);np.testing.assert_allclose(ax.epoch_from_ps_edges(c),ep,atol=1e-12)
    Q=np.diag(np.arange(1,T+1)*.01);C=linked_edge_covariance(ax,Q);W,Z=whiten_psd(C);assert W.shape==(T-1,E);np.testing.assert_allclose(W@C@W.T,np.eye(T-1),atol=1e-10);np.testing.assert_allclose(Z@D,0,atol=1e-12)
    for bad in [np.diag([-1.,1]),np.zeros((2,2))]:
        try:whiten_psd(bad)
        except ValueError:pass
        else:raise AssertionError('bad covariance accepted')
    h=rng.normal(size=(2,T));he,err=ax.height_epoch(h@D.T);np.testing.assert_allclose(he,h-h[:,:1],atol=1e-12);assert err.max()<1e-12
    xy=np.array([[0,0],[1,1]]);b=ObservationBlock(ax,xy,xy,'PS',c,h@D.T,ep,np.ones(2,bool)).validate();np.testing.assert_allclose(np.exp(1j*b.representation('linked')[0]),c,atol=1e-12)
    try:b.representation('direct+linked')
    except ValueError:pass
    else:raise AssertionError('double count accepted')
    e=np.array([[0,1],[1,2],[0,2],[3,4]]);y=np.arange(5)[:,None]*np.arange(T)[None,:];arc=y[e[:,1]]-y[e[:,0]];g=cycle_audit(6,e,np.ones(4,bool),arc,np.array([4,3,2,1.]));assert len(g['component_size'])==3 and g['component_redundancy'].sum()==1;np.testing.assert_allclose(g['cycle_los_rms_mm'][2],0);arc[2,3]+=27.7;g=cycle_audit(6,e,np.ones(4,bool),arc,np.array([4,3,2,1.]));assert g['cycle_los_rms_mm'][2]>12
    # Full migration using the actual legacy cache field contracts; duplicates
    # across tiles retained as source occurrences, S74 maps to exact source.
    with tempfile.TemporaryDirectory() as td:
        base=Path(td);control=base/CONTROL;tiles=base/TILES;arcs=base/ARCS;tiles.mkdir();arcs.mkdir();common=dict(dates=d,pairs=p,train_mask=tr,wavelength_m=wave)
        from pyproj import Transformer
        trans=Transformer.from_crs(4326,32650,always_xy=True);ctrlxy=[];crad=[]
        for i,site in enumerate(('HS01','HS02')):
            q=control/site;q.mkdir(parents=True);r=np.array([[100+i*100,200+i*100]]);ll=np.array([[115.5+i*.1,38.-i*.1]]);xy=np.column_stack(trans.transform(*ll.T));ctrlxy.append(xy[0]);crad.append(r[0]);np.savez(q/'observations.npz',**common,radar_xy=r,lon_lat=ll,adi=np.array([.2]),reference_index=0,raw_complex=c[:1].T,height_coefficient_rad_per_m=(h[:1]@D.T).T,initial_height_m=np.array([10.]))
            np.savez(q/'iterative.npz',dates=d,radar_xy=r,reference_index=0,quality=np.ones(1,bool),los=np.zeros((T,1)),aps=np.zeros((tr.sum(),1)),height=np.zeros(1),velocity=np.zeros(1),unwrapped=np.zeros((tr.sum(),1)))
        psrad=np.array([[101,201]]);dsrad=np.array([[102,201],[103,201]]);psxy=np.array([ctrlxy[0]+1]);dsxy=np.array([ctrlxy[0]+2,ctrlxy[0]+3]);mask=np.array([[True,False],[True,False]]);z=dict(**common,window=np.array([100,200,10,10]),ps_radar_xy=psrad,ps_utm=psxy,ps_adi=np.array([.2]),ps_initial_height=np.array([10.]),ps_phase=native[:1],ps_edge=c[:1],ps_height_coefficient=h[:1]@D.T,ds_radar_xy=dsrad,ds_utm=dsxy,ds_look_indices=np.array([[1,2],[3,4]]),ds_look_mask_a=mask,ds_look_mask_b=~mask,ds_looks_a=np.ones(2,int),ds_looks_b=np.ones(2,int),ds_direct_a=c*.8,ds_direct_b=c*.8,ds_emi_phase_a=native,ds_emi_phase_b=native,ds_emi_valid_a=np.ones(2,bool),ds_emi_valid_b=np.ones(2,bool),ds_emi_score_a=np.ones(2),ds_emi_score_b=np.ones(2),ds_emi_gap_a=np.ones(2),ds_emi_gap_b=np.ones(2),ds_initial_height_a=np.ones(2)*10,ds_initial_height_b=np.ones(2)*10,ds_height_coefficient_a=h@D.T,ds_height_coefficient_b=h@D.T,ds_geometry_bound_a=np.zeros(2),ds_geometry_bound_b=np.zeros(2),direct_eligible=np.ones(2,bool),temporal_eligible=np.ones(2,bool),cross_support_eligible=np.ones(2,bool),strict_eligible=np.ones(2,bool),split_holdout_rms=np.zeros(2),split_holdout_n=np.full(2,(~tr).sum()))
        for i in (1,2):np.savez(tiles/f'tile_{i:03}.npz',**z)
        (tiles/'summary.json').write_text(json.dumps({'tiles_completed':2}));r=np.vstack((crad,psrad,dsrad));x=np.vstack((ctrlxy,psxy,dsxy));e=np.array([[0,2],[2,3],[0,3]]);y=np.zeros((3,2,T));np.savez(arcs/'arc_candidates.npz',dates=d,pairs=p,train_mask=tr,radar_xy=r,utm=x,kind=np.array([0,0,0,1,1]),site=np.array([1,2,0,0,0]),tile_source=np.array([-1,-2,2,2,1]),source_index=np.array([0,0,0,0,1]),edges=e,accepted=np.ones(3,bool),relative_total_los_mm=y,cross_holdout_rad=np.zeros((3,2)))
        path=base/'test.h5';res=migrate(base,path,expected_tiles=2);assert res['source_occurrences']==8 and res['unique_point_identities']==5 and res['cross_site_physical_components']==0 and res['cycle_count']==1
        with h5py.File(path) as f:
            ax.match(read_axis(f));q=read_block(f,'blocks/tile_001/ds/a');np.testing.assert_allclose(q.direct,c*.8);np.testing.assert_allclose(q.epoch,ep,atol=1e-7);np.testing.assert_array_equal(f['legacy_arcs/catalog_occurrence_index'][:],[0,1,5,6,4]);assert f.attrs['covariance_status']=='not_calibrated'
    emit('R1_SELFTEST',passed=True,checks=['native phase sign and gauge','PS edge parity','singular covariance rank and whitening','indefinite/zero covariance rejection','geometry projection','no direct/linked double counting','physical components and cycle inconsistency','legacy cache migration and exact source identity'])
