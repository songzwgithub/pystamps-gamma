from pystamps.measurement.local_aps import selftest71
from pystamps.measurement.local_aps_quality import audit_selftest
from pystamps.measurement.regional_precheck import run
import numpy as np

def test_loo():
    selftest71()

def test_audit():
    audit_selftest()

def test_regional(tmp_path):
    tiles=tmp_path/'tiles';tiles.mkdir()
    for i in range(2):
        np.savez(tiles/f'tile_{i}.npz',dates=np.array(['20200101','20200113']),pairs=np.array([[0,1]]),train_mask=np.array([True]),wavelength_m=.055,ps_radar_xy=np.array([[1,2],[3+i,4]]),ps_utm=np.array([[0.,0.],[100.+i,0.]]),ps_edge=np.ones((2,1),complex),ps_height_coefficient=np.zeros((2,1)),ds_radar_xy=np.empty((0,2),int),ds_utm=np.empty((0,2)))
    result=run(tiles,tmp_path/'out',[[1,2],[3,4]])
    assert result['accepted_ps_overlap']==1
    assert result['roots_geometrically_connected']
    assert not (tmp_path/'out'/'INCOMPLETE').exists()
