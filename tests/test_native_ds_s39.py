import numpy as np
from pystamps.scatterers.native_ds import amplitude_power,centers,support,BatchEMI
from scipy.linalg import eigh

def test_known_phase_and_reject():
    rng=np.random.default_rng(39); p=rng.uniform(-np.pi,np.pi,8); z=(np.exp(1j*p[:,None,None])*(rng.normal(size=(1,21,31))+1j*rng.normal(size=(1,21,31)))).astype('c8')
    points=centers(z.shape[1:],(3,4),(2,3));i,m=support(amplitude_power(z),points,len(z),(3,4));m[0]=False
    ph,n,ok,g,sc,C=BatchEMI(reference=2,min_looks=10).run(z,i,m,covariance=True,batch=11)
    assert not ok[0] and np.isnan(ph[0]).all() and ok.sum()>len(ok)*.8
    np.testing.assert_allclose(ph[ok],np.broadcast_to(np.exp(1j*(p-p[2])),ph[ok].shape),atol=2e-6)
    assert np.min(np.linalg.eigvalsh(C[1:]))>-2e-6

def test_scalar_oracle_and_halo():
    rng=np.random.default_rng(40);z=(rng.normal(size=(7,31,43))+1j*rng.normal(size=(7,31,43))).astype('c8');z[:,10,10]=np.nan
    p=np.array([[15,20],[18,25],[20,27]]); power=amplitude_power(z);i,m=support(power,p,7,(5,7));a=BatchEMI(reference=3,min_looks=10).run(z,i,m,covariance=True)
    for k in range(len(p)):
        s=z.reshape(7,-1)[:,i[k,m[k]]].astype('c16');s=s[:,np.all(np.isfinite(s)&(abs(s)>0),axis=0)];c=s@s.conj().T;d=c.diagonal().real;c/=np.sqrt(d[:,None]*d[None,:]);np.testing.assert_allclose(a[-1][k],c,atol=5e-7)
        R=.9*c+.1*np.eye(7);M=np.linalg.inv(abs(R))*R;e,v=eigh((M+M.conj().T)/2);ph=v[:,0]/abs(v[:,0]);ph*=ph[3].conj();assert a[2][k];np.testing.assert_allclose(a[0][k],ph,atol=2e-5)
    iz,mz=support(power[5:28,7:40],p-[5,7],7,(5,7));b=BatchEMI(reference=3,min_looks=10).run(z[:,5:28,7:40],iz,mz,covariance=True);np.testing.assert_array_equal(m,mz);np.testing.assert_allclose(a[0],b[0],atol=1e-6)

def test_jax_cpu_optional():
    import pytest
    jax=pytest.importorskip('jax');import jax.numpy as jnp
    from pystamps.scatterers.native_ds import _batch
    rng=np.random.default_rng(42);z=(rng.normal(size=(6,15,19))+1j*rng.normal(size=(6,15,19))).astype('c8');i,m=support(amplitude_power(z),np.array([[7,9],[8,10]]),6,(4,5));s=z.reshape(6,-1);a=_batch(np,s,i,m,0,.1,10)
    with jax.default_device(jax.devices('cpu')[0]):b=jax.jit(lambda s,i,m:_batch(jnp,s,i,m,0,.1,10))(s,i,m)
    np.testing.assert_array_equal(a[2],b[2]);np.testing.assert_allclose(a[0],b[0],atol=2e-5,equal_nan=True);np.testing.assert_allclose(a[-1],b[-1],atol=2e-6)
