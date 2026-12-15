import numpy as np
import pytest
from pystamps.io.gamma import GammaRasterReader
from pystamps.runtime.resources import ResourceBudget
from pystamps.workflows.control_parameters import estimate_gamma_control_parameters
from types import SimpleNamespace

def test_control_workflow_reads_raw_gamma(tmp_path):
    # Three control pixels, four independently oriented IFG observations.
    A=np.array([[.2,-.8],[.9,.7],[2.1,-.3],[3.6,1.2]])
    truth=np.array([[0,0],[1,-1],[2,1]],float)
    candidates=np.array([[a,b] for a in range(-2,3) for b in range(-2,3)],float)
    readers=[]
    for j in range(len(A)):
        z=np.ones((2,3),dtype=np.complex64)
        z[0,:]=np.exp(1j*(truth@A[j]))
        path=tmp_path/f'{j}.diff'; z.astype('>c8').tofile(path)
        readers.append(GammaRasterReader.open(path,width=3,length=2,dtype='fcomplex'))
    np.testing.assert_allclose(readers[0].sample(np.array([0,0]),np.array([2,0])),np.exp(1j*(truth[[2,0]]@A[0])),atol=1e-6)
    project=SimpleNamespace(network=SimpleNamespace(pairs=np.zeros((len(A),2),dtype=int)),interferogram=lambda j: readers[j])
    result=estimate_gamma_control_parameters(project,np.zeros(3,dtype=int),np.arange(3),
          np.column_stack((np.arange(3)*10,np.zeros(3))),np.ones(3),A,candidates,
          cell_m=5,reference_point_id=0,min_coherence=.99,neighbors=2,
          budget=ResourceBudget(1,16384),scratch_dir=tmp_path)
    np.testing.assert_allclose(result.adjustment.nodes,truth,atol=1e-10)
    assert result.adjustment.redundancy==1
    assert result.accepted_arcs.all()
