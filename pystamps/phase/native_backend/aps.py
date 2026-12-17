"""Native atmospheric estimation and metric-grid filtering."""
import os, hashlib, json, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def req(c,m):
    if not c: raise ValueError(m)

def emit(k,**v): print('['+k+']',json.dumps(v,allow_nan=False),flush=True)

def stat(a):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]
    if not a.size: return dict(n=0)
    med=float(np.median(a))
    return dict(n=int(a.size),median=med,rmse=float(np.sqrt(np.mean(a*a))),nmad=float(1.4826*np.median(abs(a-med))),p95_abs=float(np.quantile(abs(a),.95)),max_abs=float(np.max(abs(a))))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def save_json(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));os.replace(t,p)

def resolve_datum(cfg):
    # Identical defaults and overlay to frozen S17 point_workflow.main.
    d=dict(method='separate',block_m=500.,min_per_block=3,min_blocks=8,max_loo_mm=2.,max_loo_rate=2.)
    override=cfg.get('datum',{})
    req(isinstance(override,dict) and set(override)<=set(d),'unknown datum settings')
    d.update(override)
    req(d['method'] in ('separate','colocated_block_median') and d['block_m']>0 and d['min_per_block']>=2 and d['min_blocks']>=4 and d['max_loo_mm']>0 and d['max_loo_rate']>0,'invalid datum settings')
    return d

def keys(x):return np.ascontiguousarray(x,dtype='i8').view([('x','i8'),('y','i8')]).ravel()

def join(a,b):
    req(len(np.unique(a))==len(a) and len(np.unique(b))==len(b),'nonunique ID or coordinate')
    return np.intersect1d(a,b,return_indices=True)[1:]

def align(a,b):
    i,j=join(a,b);req(len(j)==len(b),'missing point IDs');r=np.empty(len(b),int);r[j]=i;return r

def axis(dates):
    d=dates.astype('U8');dt=np.array([np.datetime64(z[:4]+'-'+z[4:6]+'-'+z[6:]) for z in d]);t=(dt-dt[0]).astype(float)/365.2425;req(np.all(np.diff(t)>0),'date order');x=t-t.mean();return x/(x@x)

def read(p,shape,dt):
    req(p.is_file() and p.stat().st_size==int(np.prod(shape))*np.dtype(dt).itemsize,f'wrong size or missing {p}')
    return np.memmap(p,mode='r',dtype=dt,shape=shape)

def metrics(y,w):return dict(velocity_mm_yr=stat(w@y),los_mm=stat(y))

def parfile(p):
    return {k.strip():v.strip().split()[0] for l in p.read_text(errors='replace').splitlines() if ':' in l for k,v in [l.split(':',1)] if v.strip()}

def map_pixels(xy,p,pixel):
    # Exact inverse of metric coordinate definition in tools/prepare_aletsch_s17.py.
    m=parfile(p);req(m.get('DEM_projection')=='EQA','expected EQA DEM')
    width,height=int(m['width']),int(m['nlines']);sx=float(m['post_lon'])*111320*np.cos(np.deg2rad(float(m['corner_lat'])+float(m['post_lat'])*height/2));sy=float(m['post_lat'])*111132
    req(width>0 and height>0 and sx!=0 and sy!=0 and np.isclose(abs(sx),pixel,rtol=1e-8),'map scale differs from S17 geometry')
    grid=np.rint(xy/np.array([sx,sy])).astype('i8')
    req(np.all(grid>=0) and np.all(grid<np.array([width,height])),'native map points outside grid')
    return grid.astype('i4'),np.array([sx,sy])

def write_bin(p,x,dt):
    a=np.asarray(x);req(np.isfinite(a).all(),f'nonfinite input {p}')
    np.asarray(a,dtype=dt).tofile(p)

def read_float(p,nrec,n):
    a=np.array(read(p,(nrec,n),'>f4'),dtype=float);req(np.isfinite(a).all(),f'nonfinite GAMMA output {p}');return a

def reference(a,r):
    b=a-a[:,r,None];return b-b[0].copy()

def phase_epoch(I,y):return np.vstack((np.zeros((1,y.shape[1])),I@y))

class GridFilter:
    """Point-count weighted normalized convolution on original EQA grid.
    Duplicate map cells retain all source observations. Zero is valid data.
    No extrapolation beyond the physical kernel radius.
    """
    def __init__(self,grid,scale,threads):
        self.grid=np.asarray(grid,dtype=np.int64);self.scale=np.abs(scale);self.threads=threads
        q=self.grid-self.grid.min(0);self.q=q
        self.nx,self.ny=(q.max(0)+1).tolist();self.shape=(self.ny,self.nx)
        req(self.nx*self.ny<=12_000_000,'native map exceeds 12M cells; use tiled solver')
        self.flat=q[:,1]*self.nx+q[:,0]
    def smooth(self,values,mask,radius,triangular):
        from scipy.signal import fftconvolve
        from scipy import fft
        y=np.atleast_2d(np.asarray(values,float));mask=np.asarray(mask,bool)
        req(y.shape[1]==len(self.flat) and mask.shape==(len(self.flat),) and mask.any() and np.isfinite(y[:,mask]).all(),'invalid filter inputs')
        rr=radius*self.scale[0];rx=int(np.ceil(rr/self.scale[0]));ry=int(np.ceil(rr/self.scale[1]));xx,yy=np.meshgrid(np.arange(-rx,rx+1)*self.scale[0],np.arange(-ry,ry+1)*self.scale[1]);d=np.hypot(xx,yy)
        ker=np.maximum(0.,1-d/rr) if triangular else (d<=rr).astype(float)
        idx=self.flat[mask];size=self.nx*self.ny
        cnt=np.bincount(idx,minlength=size).reshape(self.shape).astype(float)
        with fft.set_workers(self.threads):
            den=fftconvolve(cnt,ker,mode='same').ravel()[self.flat];ok=den>1e-7
            out=np.full((len(y),len(self.flat)),np.nan)
            for i,row in enumerate(y):
                sums=np.bincount(idx,weights=row[mask],minlength=size).reshape(self.shape)
                num=fftconvolve(sums,ker,mode='same').ravel()[self.flat];out[i,ok]=num[ok]/den[ok]
        return out,ok

def coarse_inpaint(grid,values,mask,scale,factor=10):
    """Native harmonic interpolation, NOT a reproduction of GAMMA method 4.
    Average filtered controls in coarse cells, solve discrete Laplace equation
    with fixed control cells and no-flux boundary, bilinear sample at targets.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    from scipy.ndimage import map_coordinates
    grid=np.asarray(grid,np.int64);y=np.asarray(values,float);mask=np.asarray(mask,bool)
    req(mask.any() and np.isfinite(y[:,mask]).all(),'invalid inpaint controls')
    q=grid-grid.min(0);coarse=q//factor;nx,ny=(coarse.max(0)+1).tolist();n=nx*ny
    req(n<=150000,'coarse inpaint grid too large')
    cell=coarse[:,1]*nx+coarse[:,0];idx=cell[mask];count=np.bincount(idx,minlength=n);fixed=count>0
    result=np.zeros((n,len(y)),float)
    for i,row in enumerate(y):result[fixed,i]=np.bincount(idx,weights=row[mask],minlength=n)[fixed]/count[fixed]
    unk=np.flatnonzero(~fixed);inv=np.full(n,-1,int);inv[unk]=np.arange(len(unk));rhs=np.zeros((len(unk),len(y)))
    if len(unk):
        rows=[];cols=[];vals=[];degree=np.zeros(len(unk));ux=unk%nx;uy=unk//nx
        for delta,valid,weight in [(1,ux<nx-1,1.),(-1,ux>0,1.),(nx,uy<ny-1,(scale[0]/scale[1])**2),(-nx,uy>0,(scale[0]/scale[1])**2)]:
            ii=np.flatnonzero(valid);jj=unk[ii]+delta;degree[ii]+=weight;known=fixed[jj];rhs[ii[known]]+=weight*result[jj[known]]
            rows.extend(ii[~known]);cols.extend(inv[jj[~known]]);vals.extend(np.full((~known).sum(),-weight))
        rows.extend(np.arange(len(unk)));cols.extend(np.arange(len(unk)));vals.extend(degree)
        L=coo_matrix((vals,(rows,cols)),shape=(len(unk),len(unk))).tocsc();result[unk]=splu(L).solve(rhs)
    coords=np.vstack(((q[:,1]+.5)/factor-.5,(q[:,0]+.5)/factor-.5))
    out=np.stack([map_coordinates(result[:,i].reshape(ny,nx),coords,order=1,mode='nearest',prefilter=False) for i in range(len(y))]);req(np.isfinite(out).all(),'nonfinite inpaint')
    return out,dict(coarse_shape=[ny,nx],fixed_cells=int(fixed.sum()),interpolated_cells=int(len(unk)),method='native harmonic, no-flux boundary')

def masks(rate,low,flt):
    local,ok=flt.smooth(rate,low,20,True);slow=low&ok&(abs(local[0])<=10);counts=[int(low.sum()),int(slow.sum())]
    for threshold in (5.,2.5):
        if slow.sum()<20:break
        local,ok=flt.smooth(rate,slow,50,True);slow &= ok&(abs(rate-local[0])<=threshold);counts.append(int(slow.sum()))
    return slow,counts

def one(s,D,I,f,w,grid,scale,par,wd,t,threads):
    n=len(s['id']);r=s['ref'];q=s['q'];req(q[r] and q.sum()>=20,'invalid control reference')
    flt=GridFilter(grid,scale,threads);theta=s['series']/f;h=s['h'];req(np.isfinite(theta).all() and np.isfinite(h).all(),'invalid input')
    # Global linear height regression per epoch, with frozen V2 quality mask.
    center=np.mean(h[q]);X=np.column_stack((np.ones(n),h-center));req(np.linalg.matrix_rank(X[q])==2,'degenerate height model');hmod=reference((X@np.linalg.lstsq(X[q],theta[:,q].T,rcond=None)[0]).T,r)
    obs=s['unwrapped']-s['height_ifg']-D@hmod;obs-=obs[:,r,None].copy();guide=obs.copy()
    if t==1:
        z,valid=flt.smooth(obs,q,15,False);req(np.all(valid[q]),'multi guide missing quality points');guide[:,q]=z[:,q]
    guide-=guide[:,r,None].copy();gt=phase_epoch(I,guide);rms=np.sqrt(np.mean((guide-D@gt)**2,axis=0));rate=w@gt
    low=q&(rms<=.4);slow=np.zeros(n,bool);counts=[int(low.sum())];status='ok';info={};ok=np.zeros(n,bool);los=s['C'].copy();field=s['series']-los
    if low.sum()>=20:slow,counts=masks(rate,low,flt)
    if slow.sum()<20:status='fallback_insufficient_controls'
    else:
        filt,valid=flt.smooth(gt,slow,75,True);req(np.all(valid[slow]),'filter missing control points')
        smooth,info=coarse_inpaint(grid,filt,slow,scale,10)
        # Do not interpret mathematical extrapolation as observed support.
        dist,_=cKDTree(grid[slow]*abs(scale)).query(grid*abs(scale),k=1,workers=threads);ok=dist<=75*abs(scale[0])
        if not ok[r]:status='fallback_reference_unsupported';ok[:]=False
        else:
            aps=reference(hmod+smooth,r);los[:,ok]=s['series'][:,ok]-f*aps[:,ok];field=s['series']-los
    req(np.isfinite(los).all() and np.max(abs(los[0]))<1e-6 and np.max(abs(los[:,r]))<1e-6,'candidate gauge error')
    emit('NATIVE_APS_FIELD',support=t,status=status,points=n,quality=int(q.sum()),unique_map_cells=int(len(np.unique(grid,axis=0))),low_sigma=int(low.sum()),controls=int(slow.sum()),control_stages=counts,guide_cycle_rms=stat(rms[q]),supported=int(ok.sum()),supported_accepted=int((ok&q).sum()),inpaint=info,height_aps_rate_mm_yr=stat(f*(w@hmod)),delta_vs_C=metrics(los[:,q]-s['C'][:,q],w))
    return dict(los=los,ok=ok,field=field,slow=slow,guide_rms=rms,height_aps=f*hmod)

def selftest():
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'EQA.dem_par';p.write_text('DEM_projection: EQA\nwidth: 10\nnlines: 10\npost_lon: 0.0001\npost_lat: -0.0001\ncorner_lat: 46\n')
        sx=.0001*111320*np.cos(np.deg2rad(46-.0001*10/2));sy=-.0001*111132
        g=np.array([[0,0],[4,5],[9,9]]);z,sc=map_pixels(g*np.array([sx,sy]),p,sx);np.testing.assert_array_equal(z,g)
        try:map_pixels(np.array([[10000.,0]]),p,sx)
        except ValueError:pass
        else:raise AssertionError('outside grid accepted')
        a=np.array([[0.,2.],[3.,5.]]);write_bin(Path(td)/'test',a,'>f4');np.testing.assert_array_equal(read_float(Path(td)/'test',2,2),a)
        np.testing.assert_array_equal(reference(a,0),np.zeros_like(a))
        D=np.array([[-1,1,0],[0,-1,1],[-1,0,1.]]);I=np.linalg.pinv(D[:,1:]);s=np.array([[0,0],[2.,4.],[3.,8.]])
        np.testing.assert_allclose(phase_epoch(I,D@s),s,atol=1e-12)
    g=np.array([[0,0],[0,0],[1,0],[8,0],[8,8]],int);scale=np.array([1.,2.]);flt=GridFilter(g,scale,1)
    z,ok=flt.smooth(np.array([0.,2.,4.,100.,200.]),np.array([1,1,1,0,0],bool),2,False)
    np.testing.assert_allclose(z[0,:3],2.,atol=1e-10);req(not ok[3:].any(),'out of radius support')
    z,ok=flt.smooth(np.array([0.,2.,4.,100.,200.]),np.array([1,1,1,0,0],bool),2,True)
    np.testing.assert_allclose(z[0,0],1.6,atol=1e-10)
    g=np.array([[0,0],[10,0],[20,0],[20,20],[0,20],[10,10]],int);m=np.array([1,0,1,1,1,0],bool)
    z,info=coarse_inpaint(g,np.tile([[3.],[0.]],(1,len(g))),m,np.array([1.,2.]),10)
    np.testing.assert_allclose(z,np.tile([[3.],[0.]],(1,len(g))),atol=1e-10);req(info['interpolated_cells']>0,'missing interpolation test')
    emit('PASS_SELFTEST',checks=['native EQA inverse','out of bounds rejection','GAMMA big endian float','double reference gauge','temporal network reconstruction','duplicate cell count and zero phase','triangular convolution and radius support','harmonic constant preservation'])
