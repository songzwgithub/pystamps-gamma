import argparse
import numpy as np
import pytest
from pathlib import Path
from pystamps.scatterers.multilook_support import link_footprint
from pystamps.workflows.geodetic_densify_cli import register_densify_commands
from pystamps.workflows.application import METHODS, SUPPORT, task_args, _required_options

@pytest.mark.parametrize('method',['emi','evd'])
def test_full_matches_unfiltered_for_complete_samples(method):
    rng=np.random.default_rng(42)
    z=(np.exp(1j*np.linspace(0,2,12))[None,:]*np.exp(1j*rng.normal(0,.15,(20,12)))*rng.uniform(.5,5,(20,1))).reshape(2,10,12).astype('c8')
    kw=dict(reference=6,min_samples=8,min_support_fraction=.5,estimator=method,backend='python')
    a=link_footprint(z,max_ks=1.,**kw); b=link_footprint(z,support_selection='full',**kw)
    assert a.status==b.status==0 and a.shp_count==b.shp_count==20
    np.testing.assert_array_equal(a.phasor,b.phasor)
    assert a.model_score==b.model_score
    z[0,0,3]=0
    b=link_footprint(z,support_selection='full',**kw)
    assert b.status==1 and b.shp_count==19 and np.isnan(b.phasor).all()
    assert link_footprint(z,max_ks=1.,**kw).status==0
    with pytest.raises(ValueError): link_footprint(z,max_ks=.5,support_selection='full',**kw)
    with pytest.raises(ValueError): link_footprint(z,**kw)

@pytest.mark.parametrize('method',['footprint_emi_ks','footprint_evd_ks','footprint_emi_full','footprint_evd_full'])
def test_config_and_cli_dispatch(tmp_path,method):
    selection=method.split('_')[-1]; est=method.split('_')[1]
    opts=dict(method=method,input='target.npz',output='support.h5',xy_crs='EPSG:32632',range_looks=10,azimuth_looks=2,reference_epoch=6,phase_aligned=True,phase_sign=-1,max_ks=.5 if selection=='ks' else None,max_mismatch_rad=.3)
    raw={'ds_support':opts,'adaptive_resources':{},'paths':{}}
    assert method in METHODS[SUPPORT]
    assert ('max_ks' in _required_options(SUPPORT,opts))==(selection=='ks')
    args,*_=task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path)
    parser=argparse.ArgumentParser(); register_densify_commands(parser.add_subparsers(dest='command'))
    a=parser.parse_args(args); assert a.estimator==est and a.support_selection==selection
    assert a.max_ks==opts['max_ks']
    opts['max_ks']=None if selection=='ks' else .5
    with pytest.raises(ValueError): task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path)
