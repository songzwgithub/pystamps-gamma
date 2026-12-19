import numpy as np
from pystamps.scatterers.native_ds import BatchEMI, amplitude_power, centers, support
from pystamps.scatterers.native_sequence import advance, sequence, State


def test_exact_phase_and_batch():
    rng=np.random.default_rng(40);p=rng.uniform(-np.pi,np.pi,15)
    a=rng.normal(size=(1,23,35))+1j*rng.normal(size=(1,23,35));z=(a*np.exp(1j*p[:,None,None])).astype('c8')
    pts=centers(z.shape[1:],(3,4),(2,3));i,m=support(amplitude_power(z),pts,len(z),(3,4));m[0]=False
    r=sequence(z,i,m,[5,5,5],batch=7,min_looks=10);b=sequence(z,i,m,[5,5,5],batch=31,min_looks=10)
    assert not r[1][0] and r[1].sum()>=len(pts)*.9
    np.testing.assert_array_equal(r[1],b[1]);np.testing.assert_allclose(r[0],b[0],atol=2e-6,equal_nan=True)
    truth=np.exp(1j*(p-p[0]));np.testing.assert_allclose(r[0][r[1]],np.broadcast_to(truth,r[0][r[1]].shape),atol=3e-6)
    ref=BatchEMI(min_looks=10).run(z,i,m);np.testing.assert_allclose(r[0][r[1]],ref[0][r[1]],atol=3e-6)
    assert r[-1].epochs==15 and np.all(r[-1].total[~r[-1].mask]==0)
    anchor=r[-1].total/15;expected=a.ravel()[i]*np.exp(1j*p[0]);np.testing.assert_allclose(anchor[r[-1].mask],expected[r[-1].mask],atol=5e-6)


def test_checkpoint_and_missing_support(tmp_path):
    rng=np.random.default_rng(41);b,t,l=4,12,80;p=rng.uniform(-np.pi,np.pi,t)
    a=rng.normal(size=(b,1,l))+1j*rng.normal(size=(b,1,l));z=(a*np.exp(1j*p[None,:,None])).astype('c8');m=np.ones((b,l),bool);m[0]=False
    first=advance(z[:,:4],m,min_looks=10);s=first[-1];np.savez(tmp_path/'state.npz',total=s.total,mask=s.mask,epochs=s.epochs)
    with np.load(tmp_path/'state.npz') as f: restored=State(f['total'],f['mask'],int(f['epochs']))
    z[1,5,0]=np.nan;z[2,5,:75]=0
    direct=advance(z[:,4:8],m,s,min_looks=10);resumed=advance(z[:,4:8],m,restored,min_looks=10)
    np.testing.assert_array_equal(direct[1],resumed[1]);np.testing.assert_allclose(direct[0],resumed[0],atol=0,equal_nan=True)
    assert not direct[1][0] and not direct[1][2] and not direct[-1].mask[1,0]
    final=advance(z[:,8:],m,direct[-1],min_looks=10)
    assert not final[1][0] and not final[1][2] and not final[-1].mask[1,0] and final[-1].epochs==12
    np.testing.assert_allclose(final[0][1],np.exp(1j*(p[8:]-p[0])),atol=3e-6)


def test_noisy_same_support():
    rng=np.random.default_rng(42);p=rng.uniform(-np.pi,np.pi,15);a=rng.normal(size=(1,31,43))+1j*rng.normal(size=(1,31,43));noise=.12*(rng.normal(size=(15,31,43))+1j*rng.normal(size=(15,31,43)));z=(a*np.exp(1j*p[:,None,None])+noise).astype('c8')
    pts=centers(z.shape[1:],(5,7),(3,4));i,m=support(amplitude_power(z),pts,len(z),(5,7));r=sequence(z,i,m,[5,5,5],min_looks=15);f=BatchEMI(min_looks=15).run(z,i,m);ok=r[1]&f[2];assert ok.mean()>.95
    assert np.sqrt(np.mean(np.angle(r[0][ok]*f[0][ok].conj())**2))<.03
