import numpy as np
from pystamps.scatterers.native_ds import centers,support,amplitude_power
from pystamps.scatterers.native_overlap import align,advance,sequence_overlap,OverlapState


def test_exact_stream_and_batch(tmp_path):
    rng=np.random.default_rng(411);p=rng.uniform(-np.pi,np.pi,25);a=rng.normal(size=(1,21,31))+1j*rng.normal(size=(1,21,31));z=(a*np.exp(1j*p[:,None,None])).astype('c8')
    pt=centers(z.shape[1:],(3,4),(2,3));idx,m=support(amplitude_power(z),pt,len(z),(3,4));m[0]=False
    out=sequence_overlap(z,idx,m,window=10,overlap=5,batch=11,min_looks=10)
    ok=out[1];assert not ok[0];np.testing.assert_array_equal(ok,m.sum(1)>=10);assert np.array_equal(ok,out[2]);np.testing.assert_allclose(out[0][ok],np.broadcast_to(np.exp(1j*(p-p[0])),out[0][ok].shape),atol=5e-6)
    a=advance(z[:10],idx,m,overlap=5,min_looks=10);s=a[-1];np.savez(tmp_path/'s.npz',real=s.real,phase=s.phase,valid=s.valid,reliable=s.reliable,epochs=s.epochs)
    with np.load(tmp_path/'s.npz') as f:state=OverlapState(f['real'],f['phase'],f['valid'],f['reliable'],int(f['epochs']))
    ph,ok,good,r,state=advance(z[10:15],idx,m,overlap=5,previous=state,min_looks=10);np.testing.assert_allclose(ph,out[0][:,10:15],atol=3e-6,equal_nan=True);assert state.real.shape[0]==5 and state.epochs==15 and state.nbytes==out[-1].nbytes


def test_gauge_and_inconsistency():
    x=np.exp(1j*np.arange(5))[None,:]*np.ones((3,1));new=x*np.exp(1j*.7);new[1]=x[1]*np.exp(1j*np.arange(5)*2*np.pi/5)
    g,r,ok=align(x,new,[True,True,False]);assert ok.tolist()==[True,False,False];np.testing.assert_allclose(g[0],np.exp(-.7j),atol=1e-7);assert r[0]>.999 and r[1]<1e-8 and np.isnan(r[2])


def test_noisy_and_short_final_window():
    rng=np.random.default_rng(412);p=rng.uniform(-np.pi,np.pi,23);a=rng.normal(size=(1,21,31))+1j*rng.normal(size=(1,21,31));z=(a*np.exp(1j*p[:,None,None])+.12*(rng.normal(size=(23,21,31))+1j*rng.normal(size=(23,21,31)))).astype('c8');pt=centers(z.shape[1:],(3,4),(2,3));idx,m=support(amplitude_power(z),pt,len(z),(3,4));out=sequence_overlap(z,idx,m,window=10,overlap=6,min_looks=10);ok=out[2];assert ok.mean()>.95 and out[0].shape==(len(pt),23);assert np.sqrt(np.mean(np.angle(out[0][ok]*np.exp(-1j*(p-p[0])))**2))<.05
