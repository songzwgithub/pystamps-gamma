"""Bounded GAMMA RSLC neighborhood SHP + EVD phase-linking workflow.

Writes a target-indexed HDF5 product, not an InSAR displacement solution.
The caller must supply phase-aligned, radiometrically comparable RSLCs on
one radar grid. This does not perform topographic/flat-earth correction.
"""
from __future__ import annotations
from pathlib import Path
import os
import tempfile
import h5py
import numpy as np
from pystamps.core import RasterWindow
from pystamps.runtime.resources import ResourceBudget
from pystamps.scatterers.homogeneity import select_homogeneous_samples, sample_covariance
from pystamps.scatterers.phase_linking import link_covariance
from pystamps.scatterers.emi import link_emi,link_emi_samples,phase_model_score


def link_gamma_targets(project, rows, cols, output, *, phase_aligned, max_ks,
                       radius=3, min_samples=8, reference=0, tile_size=128,
                       backend='auto', budget=None, amplitude_scale=None, estimator='evd', emi_regularization=0.1):
    if phase_aligned is not True:
        raise ValueError('explicit confirmation of phase-aligned RSLCs is required')
    if estimator not in ('evd','emi') or not np.isfinite(emi_regularization) or not 0<=emi_regularization<1:
        raise ValueError('invalid phase-linking estimator or EMI regularization')
    budget = budget or ResourceBudget.detect()
    rows=np.asarray(rows); cols=np.asarray(cols)
    if rows.ndim!=1 or rows.shape!=cols.shape or not len(rows) or rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu':
        raise ValueError('nonempty aligned zero-based radar indices required')
    t=len(project.network.acquisitions.dates)
    if t<2 or not 0<=reference<t or radius<1 or tile_size<1 or not 0<=max_ks<=1 or not 2<=min_samples<=(2*radius+1)**2:
        raise ValueError('invalid DS settings')
    readers=[project.rslc(i) for i in range(t)]
    height,width=readers[0].shape
    if any(r.shape!=(height,width) or np.dtype(r.dtype).kind!='c' for r in readers):
        raise ValueError('RSLCs must share complex radar geometry')
    if np.any(rows<0) or np.any(cols<0) or np.any(rows>=height) or np.any(cols>=width):
        raise ValueError('radar target outside RSLC bounds')
    scales=np.ones(t) if amplitude_scale is None else np.asarray(amplitude_scale,dtype=np.float64)
    if scales.shape!=(t,) or not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError('positive amplitude scale per acquisition required')
    # Reserve eigensolver, covariance, and neighborhood scratch before tile allocation.
    reserve=512*t*t+160*(2*radius+1)**2*t+80*len(rows)
    available=budget.work_bytes-reserve
    tile=min(tile_size,int(np.sqrt(max(0,available)//max(1,32*t)))-2*radius)
    if tile<1: raise MemoryError('increase DS budget or reduce neighborhood/target count')
    sub=ResourceBudget(budget.cpu_threads,reserve)
    # Pre-group targets by tile. Stable order preserved within each tile.
    tiles=np.column_stack((rows//tile,cols//tile))
    order=np.lexsort((np.arange(len(rows)),tiles[:,1],tiles[:,0]))
    keys=tiles[order]; starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,len(order)]
    output=Path(output).expanduser().resolve()
    if output.exists(): raise FileExistsError(output)
    if not output.parent.is_dir(): raise FileNotFoundError(output.parent)
    fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); os.close(fd)
    tmp=Path(name)
    try:
        with h5py.File(tmp,'w') as f:
            f.attrs.update(schema='pystamps.ds_linked_phase.v1',phase_convention='S_epoch * conj(S_reference)',
                reference_epoch=reference,phase_aligned=True,shp_max_ks=max_ks,radius=radius,min_samples=min_samples,
                estimator=f'coherence {estimator.upper()}; KS effect-size selection',tile_size=tile,
                emi_regularization=emi_regularization if estimator=='emi' else 0.,
                gap_definition='smallest EMI eigenvalue gap' if estimator=='emi' else 'largest coherence eigenvalue gap',
                status_codes='0: accepted; 1: non-PD magnitude matrix; 2: degenerate phase estimate; 3: insufficient SHP')
            f.create_dataset('dates',data=project.network.acquisitions.dates.astype('S10'))
            f.create_dataset('radar_rows',data=rows); f.create_dataset('radar_cols',data=cols)
            f.create_dataset('amplitude_scale',data=scales)
            ph=f.create_dataset('phasor',shape=(len(rows),t),dtype='complex64',chunks=(min(len(rows),256),t),fillvalue=np.complex64(np.nan+1j*np.nan))
            count=f.create_dataset('shp_count',shape=(len(rows),),dtype='int32')
            frac=f.create_dataset('dominant_fraction',shape=(len(rows),),dtype='float64',fillvalue=np.nan)
            gap=f.create_dataset('eigen_gap',shape=(len(rows),),dtype='float64',fillvalue=np.nan)
            model_score=f.create_dataset('phase_model_score',shape=(len(rows),),dtype='float64',fillvalue=np.nan)
            status=f.create_dataset('link_status',shape=(len(rows),),dtype='u1',fillvalue=3)
            for a,b in zip(starts[:-1],starts[1:]):
                ids=order[a:b]; ty,tx=keys[a]
                y0=max(0,int(ty)*tile-radius); x0=max(0,int(tx)*tile-radius)
                y1=min(height,(int(ty)+1)*tile+radius); x1=min(width,(int(tx)+1)*tile+radius)
                win=RasterWindow(x0,y0,x1-x0,y1-y0)
                stack=np.empty((y1-y0,x1-x0,t),dtype=np.complex64)
                for j,reader in enumerate(readers):
                    stack[:,:,j]=reader.read(win)/scales[j]
                # HDF5 fancy indices must be sorted; write once per tile.
                ids=np.sort(ids); z_out=np.full((len(ids),t),np.nan+1j*np.nan,dtype=np.complex64)
                c_out=np.zeros(len(ids),dtype=np.int32); f_out=np.full(len(ids),np.nan); g_out=f_out.copy(); score_out=f_out.copy(); status_out=np.full(len(ids),3,dtype=np.uint8)
                for q,k in enumerate(ids):
                    rr=int(rows[k])-y0; cc=int(cols[k])-x0
                    ra=max(0,rr-radius); rb=min(stack.shape[0],rr+radius+1)
                    ca=max(0,cc-radius); cb=min(stack.shape[1],cc+radius+1)
                    z=stack[ra:rb,ca:cb,:].reshape(-1,t)
                    center=(rr-ra)*(cb-ca)+cc-ca
                    selected=select_homogeneous_samples(z,center,max_ks=max_ks,min_samples=min_samples,backend=backend,threads=1)
                    c_out[q]=selected.sum()
                    if c_out[q]==0: continue
                    if estimator=='emi':
                        result=link_emi_samples(z[selected],reference=reference,regularization=emi_regularization,budget=sub)
                        z_out[q]=result.phasor; f_out[q]=result.dominant_fraction; g_out[q]=result.eigen_gap
                        score_out[q]=result.model_score; status_out[q]=result.status
                    else:
                        cov=sample_covariance(z[selected],budget=sub)
                        result=link_covariance(cov[None,:,:],reference=reference,budget=sub)
                        z_out[q]=result.phasor[0]; f_out[q]=result.dominant_fraction[0]; g_out[q]=result.eigen_gap[0]
                        diag=cov.diagonal().real
                        score_out[q]=phase_model_score(cov/np.sqrt(diag[:,None]*diag[None,:]),z_out[q])
                        status_out[q]=0 if np.isfinite(z_out[q]).all() else 2
                ph[ids]=z_out; count[ids]=c_out; frac[ids]=f_out; gap[ids]=g_out
                model_score[ids]=score_out; status[ids]=status_out
        # No overwrite if another process published a file while computing.
        os.link(tmp,output)
    finally:
        tmp.unlink(missing_ok=True)
    return output
