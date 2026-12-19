import numpy as np
def export(h,z,out):
    dates=h['dates'][:]; keys=h['radar_xy_kind'][:]; xy=h['xy_m'][:]; raw=h['pre_aps_los_mm'][:]; old=h['corrected_los_mm'][:]; new=z['corrected_los_mm']; screen=z['applied_screen_mm']; n=len(keys); t=len(dates)
    assert np.array_equal(keys,z['radar_xy_kind']) and np.array_equal(dates,z['dates'])
    assert raw.shape==old.shape==new.shape==(n,2,t) and screen.shape==(n,t) and xy.shape==(n,2)
    assert np.isfinite(new).all() and np.max(abs(raw-screen[:,None,:]-new))<1e-7
    assert len(np.unique(dates))==t and np.all(dates[1:]>dates[:-1])
    np.savez_compressed(out,dates=dates,radar_xy_kind=keys,xy_m=xy,r66_los_mm=raw.mean(1),r67_los_mm=old.mean(1),r71_los_mm=new.mean(1))
    return dict(points=n,dates=t,first=str(dates[0].astype('U8')),last=str(dates[-1].astype('U8')),ps=int((keys[:,2]==0).sum()),ds=int((keys[:,2]==1).sum()),duplicate_radar_xy=n-len(np.unique(keys[:,:2],axis=0)),reference_date='requires source metadata confirmation',external_comparison='pending_verified_adapter')
