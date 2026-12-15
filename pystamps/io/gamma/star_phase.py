"""S12 GAMMA full-resolution star phase model and bounded-window correction.

The manifest is generated from orbit/DEM simulations, never fitted to DIFF.
All rasters are big-endian float32 radians on the co-registered 1x1 grid.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import numpy as np
from pystamps.io.gamma.source_identity import gamma_metadata_signature


def _identity(path):
    p=Path(path).resolve(); s=p.stat()
    if not p.is_file(): raise ValueError(f'not a phase model file: {p}')
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino)


def _load(path):
    path=Path(path).resolve(); m=json.loads(path.read_text())
    if m.get('schema')!='pystamps.gamma_star_phase.v1' or m.get('convention')!='gamma_master_conj_slave':
        raise ValueError('unsupported GAMMA star phase manifest')
    entries=[m['dem'],m['mask'],*(x for x in m['star'] if x is not None),*(x['raster'] for x in m['checks'])]
    for e in entries:
        if _identity(e['path'])!=e: raise ValueError(f'phase model input changed: {e["path"]}')
    return m, [path,*[Path(e['path']) for e in entries]]


def manifest_inputs(path):
    return _load(path)[1]


def manifest_signature(path):
    m,paths=_load(path)
    return hashlib.sha256(json.dumps({'manifest':_identity(paths[0]),'model':m},sort_keys=True).encode()).hexdigest()


def _raster(path,shape,dtype):
    p=Path(path); dt=np.dtype(dtype)
    if p.stat().st_size!=int(np.prod(shape))*dt.itemsize: raise ValueError(f'phase model raster size differs: {p}')
    return np.memmap(p,mode='r',dtype=dt,shape=shape)


class StarPhase:
    def __init__(self,path,project,shape):
        self.path=Path(path).resolve(); m,_=_load(self.path); self.signature=manifest_signature(self.path)
        self.geometry_epoch=int(m['geometry_epoch']); self.shape=tuple(shape)
        dates=project.network.acquisitions.dates.astype('datetime64[D]').astype(str).tolist(); t=len(dates)
        if m['source_metadata_signature']!=gamma_metadata_signature(project) or m['dates']!=dates or tuple(m['shape'])!=self.shape:
            raise ValueError('phase model source/grid/date identity differs')
        g=self.geometry_epoch
        if not 0<=g<t or len(m['star'])!=t or [i for i,x in enumerate(m['star']) if x is None]!=[g]:
            raise ValueError('invalid phase star reference')
        self.mask=_raster(m['mask']['path'],shape,'u1')
        self.dem=_raster(m['dem']['path'],shape,'>f4')
        self.star=[None if x is None else _raster(x['path'],shape,'>f4') for x in m['star']]
        pairset=set(map(tuple,project.network.pairs.tolist())); checks=[tuple(x['pair']) for x in m['checks']]
        if len(checks)<1 or len(set(checks))!=len(checks) or any(p not in pairset or g in p for p in checks):
            raise ValueError('independent non-star directed source IFGs required')
        self.checks=[(p,_raster(x['raster']['path'],shape,'>f4')) for p,x in zip(checks,m['checks'])]

    def unchanged(self):
        if manifest_signature(self.path)!=self.signature: raise RuntimeError('phase model changed during linking')

    def correct(self,readers,win,scales):
        """Returns corrected c64 tile and independent closure/mask diagnostics.

        GAMMA DIFF is master*conj(slave). For reference->epoch simulated
        phase p_j, multiply S_j by exp(+i*p_j). No interpolation.
        """
        sl=(slice(win.y,win.y+win.height),slice(win.x,win.x+win.width))
        pot=np.zeros((win.height,win.width,len(readers)),dtype='f8')
        height=np.asarray(self.dem[sl]); valid=(self.mask[sl]==1)&np.isfinite(height)
        for j,r in enumerate(self.star):
            if r is not None: pot[:,:,j]=r[sl]
        valid &= np.isfinite(pot).all(axis=2)
        closure=np.zeros(valid.shape,dtype='f8')
        for (u,v),model in self.checks:
            d=(pot[:,:,v]-pot[:,:,u]-np.asarray(model[sl],dtype='f8')+np.pi)%(2*np.pi)-np.pi
            valid &= np.isfinite(d); closure=np.maximum(closure,np.abs(d))
        pot[~valid]=0
        stack=np.empty(pot.shape,'c8')
        for j,reader in enumerate(readers):
            z=(reader.read(win).astype('c16')*np.exp(1j*pot[:,:,j])).astype('c8')
            stack[:,:,j]=z/scales[j]
        stack[~valid]=0
        return stack,valid,closure


def footprint_qc(stack,valid,closure,local_rows,local_cols,looks,pairs,raw,*,max_closure,max_mismatch,min_fraction):
    """Screen original full-look complex sums against observed DIFF before SHP.

    This is independent of the subsequently linked phase, not a homogeneity test.
    """
    rg,az=looks; h,w,t=stack.shape; n=len(local_rows)
    def cells(x):
        trailing=x.shape[2:]; x=x.reshape(h//az,az,w//rg,rg,*trailing).swapaxes(1,2)
        return x[local_rows,local_cols].reshape(n,az*rg,*trailing)
    z=cells(stack); good=cells(valid).all(1)&np.isfinite(z).all((1,2))&(np.abs(z)>0).all((1,2))
    cmax=np.max(cells(closure),axis=1); good &= np.isfinite(cmax)&(cmax<=max_closure)
    matches=np.zeros(n,int)
    for j,(u,v) in enumerate(pairs):
        zz=np.sum(z[:,:,u].astype('c16')*z[:,:,v].astype('c16').conj(),axis=1)
        d=(np.angle(zz)-raw[:,j]+np.pi)%(2*np.pi)-np.pi
        matches+=np.isfinite(d)&np.isfinite(zz)&(np.abs(zz)>0)&(np.abs(d)<=max_mismatch)
    fraction=matches/len(pairs); return good&(fraction>=min_fraction),cmax,fraction


def generate_star_phase(project,dem,mask,output,*,geometry_epoch,threads=1,check_count=3):
    """Generate and retain full-size GAMMA star/check rasters and manifest.

    DEM and explicit byte validity mask must already be on the 1x1 grid.
    This function does not perform new DEM registration or scene-wide filling.
    """
    sig=gamma_metadata_signature(project); dates=project.network.acquisitions.dates.astype('datetime64[D]'); pairs=project.network.pairs
    t=len(dates); g=int(geometry_epoch); shape=project.rslc(0).shape; dem=Path(dem).resolve(); mask=Path(mask).resolve()
    if not 0<=g<t or threads<1 or check_count<1 or any(project.rslc(i).shape!=shape for i in range(t)):
        raise ValueError('invalid star geometry or resources')
    _raster(dem,shape,'>f4'); _raster(mask,shape,'u1'); initial=[_identity(dem),_identity(mask)]
    candidates=np.flatnonzero((pairs[:,0]!=g)&(pairs[:,1]!=g))
    if len(candidates)<check_count: raise ValueError('insufficient independent non-star checks')
    span=np.abs((dates[pairs[candidates,1]]-dates[pairs[candidates,0]]).astype('timedelta64[D]').astype(int)); order=candidates[np.argsort(span,kind='stable')]
    if check_count==3: ids=order[[0,len(order)//2,-1]]
    else: ids=order[np.linspace(0,len(order)-1,check_count,dtype=int)]
    out=Path(output).resolve()
    if out.exists(): raise FileExistsError(out)
    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
    if shutil.disk_usage(out.parent).free<int(np.prod(shape))*4*(t-1+check_count)+32*1024**2: raise OSError('insufficient phase model disk space')
    for exe in ('create_offset','phase_sim_orb'):
        if not shutil.which(exe): raise RuntimeError(f'GAMMA command missing: {exe}')
    out.mkdir(); acq=project.source.acquisitions; refpar=acq[g].par
    env=os.environ.copy(); env.update(OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def simulate(i,j):
        name=f'{i:04d}_{j:04d}'; off=out/(name+'.off'); dst=out/(name+'.sim')
        for label,cmd in [('offset',['create_offset',acq[i].par,acq[j].par,off,1,1,1,0]),('phase',['phase_sim_orb',acq[i].par,acq[j].par,off,dem,dst,refpar,'-','-',1,1])]:
            print('[GAMMA STAR]',name,label,flush=True)
            with (out/(name+'.'+label+'.log')).open('x') as log: subprocess.run(list(map(str,cmd)),check=True,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=out)
        _raster(dst,shape,'>f4'); return _identity(dst)
    star=[None if i==g else simulate(g,i) for i in range(t)]
    checks=[dict(pair=pairs[j].tolist(),raster=simulate(*map(int,pairs[j]))) for j in ids]
    if gamma_metadata_signature(project)!=sig or initial!=[_identity(dem),_identity(mask)]: raise RuntimeError('source changed during simulation')
    m=dict(schema='pystamps.gamma_star_phase.v1',convention='gamma_master_conj_slave',shape=list(shape),dates=dates.astype(str).tolist(),geometry_epoch=g,source_metadata_signature=sig,dem=initial[0],mask=initial[1],star=star,checks=checks)
    tmp=out/'manifest.tmp'; tmp.write_text(json.dumps(m,indent=2)); path=out/'manifest.json'; os.link(tmp,path); tmp.unlink(); return path
