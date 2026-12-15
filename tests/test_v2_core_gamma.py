import numpy as np
import pytest
from pystamps.core import AcquisitionAxis, InterferogramNetwork, RasterReader, RasterWindow
from pystamps.io.gamma import GammaProject, GammaRasterReader
from pystamps.prep.gamma_sbas import GammaAcquisition, GammaInterferogram, GammaSbasProject
from pystamps.prep.gamma_binary import read_gamma_raster

def test_acquisition_network_order_and_validation():
    dates = AcquisitionAxis(np.array(["2020-01-13","2020-01-01","2020-01-25"]))
    network = InterferogramNetwork(dates, np.array([[1,0],[0,2],[2,1]]))
    np.testing.assert_array_equal(network.temporal_baseline_days,[12,12,-24])
    assert not network.pairs.flags.writeable
    with pytest.raises(ValueError):
        InterferogramNetwork(dates, np.array([[0,3]]))
    with pytest.raises(ValueError):
        InterferogramNetwork(dates, np.array([[1,1]]))
    with pytest.raises(ValueError):
        InterferogramNetwork(dates, np.array([[0.,1.]]))
    with pytest.raises(ValueError):
        AcquisitionAxis(np.array(["2020-01-01","2020-01-01"]))

@pytest.mark.parametrize("kind",["fcomplex","float","scomplex"])
def test_gamma_window_matches_legacy(tmp_path,kind):
    path = tmp_path / "image.bin"
    a = np.arange(30).reshape(5,6)
    if kind == "fcomplex":
        (a+1j*(a+2)).astype(">c8").tofile(path)
        expected = (a+1j*(a+2)).astype(np.complex64)
    elif kind == "scomplex":
        np.stack([a,a+2],axis=-1).astype(">i2").tofile(path)
        # Preserve the production SCOMPLEX conversion convention.
        expected = read_gamma_raster(path,width=6,length=5,dtype=kind)
    else:
        a.astype(">f4").tofile(path)
        expected = a.astype(np.float32)
    reader = GammaRasterReader.open(path,width=6,length=5,dtype=kind)
    assert isinstance(reader,RasterReader)
    assert reader.shape == (5,6)
    window = RasterWindow(2,1,3,2)
    actual = reader.read(window)
    np.testing.assert_array_equal(actual,expected[1:3,2:5])
    assert actual.dtype == reader.dtype
    with pytest.raises(ValueError):
        reader.read(RasterWindow(5,0,2,1))

def test_gamma_project_preserves_directed_pairs(tmp_path):
    a=GammaAcquisition(1,"20200113",tmp_path/"a",tmp_path/"a.par",None,None)
    b=GammaAcquisition(2,"20200101",tmp_path/"b",tmp_path/"b.par",None,None)
    f=GammaInterferogram(1,2,1,b.date,a.date,tmp_path/"diff",tmp_path/"base",None,None,None)
    source=GammaSbasProject(tmp_path,tmp_path/"RSLC_tab",tmp_path/"itab",tmp_path,tmp_path,tmp_path,(a,b),(f,),6,5,True)
    p=GammaProject.from_source(source)
    np.testing.assert_array_equal(p.network.pairs,[[1,0]])
    np.testing.assert_array_equal(p.network.temporal_baseline_days,[12])
