#!/usr/bin/env python3
"""S04: common GAMMA observation support and DS-assisted geodetic densification.

Applies a guarded migration from cb18d3a. The existing StaMPS production
kernels are unchanged. Tests must pass before any requested commit and push.
"""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import time

BASE='cb18d3a'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S04_PSDS.md'
VERSION='pystamps/_version.py'

FILES = {'docs/V2_S04_PSDS.md': '# S04: common observation support and DS-assisted geodetic densification\n'
                        '\n'
                        'Base `cb18d3a`. The existing StaMPS-SBAS production path, `geodetic-psi` and\n'
                        'experimental `hybrid-psds` retain their numerical behavior and interfaces.\n'
                        'The new `geodetic-psds` profile has five named tasks:\n'
                        '\n'
                        '```\n'
                        'arcs.estimate -> network.adjust -> corrections.aps\n'
                        '                                + ds.support (independent input)\n'
                        '                                 -> points.densify\n'
                        '```\n'
                        '\n'
                        '## Observation support\n'
                        '\n'
                        '`ds.support` takes a target NPZ with `rows`, `cols` (zero-based **multilook**\n'
                        'DIFF coordinates), projected `xy_m`, ISO `dates`, directed `ifg_pairs`, and\n'
                        'optional acquisition `amplitude_scale`. Its configuration explicitly supplies\n'
                        '`range_looks`, `azimuth_looks`, `phase_sign`, `reference_epoch`, and `xy_crs`.\n'
                        'The RSLCs must have been radiometrically calibrated and deterministically\n'
                        'phase-aligned to the DIFF domain. Coregistration alone is not sufficient.\n'
                        'Use the actual corrected RSLC source paths; this implementation does not\n'
                        'calculate orbit/flat-earth/DEM corrections for RSLCs. It checks full complete\n'
                        'multilook footprints using `MultilookGrid`, not a nearest center-pixel phase.\n'
                        '\n'
                        'Each cell uses its complete footprint as the sample pool. KS amplitude\n'
                        'similarity selects SHP against a deterministic central sample, subject to\n'
                        'minimum count and support fraction. EVD or regularized EMI estimates a\n'
                        'referenced complex phasor. Directed linked IFG phase is\n'
                        '`phase_sign * angle(S_slave * conj(S_master))`. Every linked IFG is checked\n'
                        'against the actual GAMMA DIFF phase by circular mismatch. Invalid, unmatched\n'
                        'or rejected observations cannot initialize integer proposals. An identity of\n'
                        'source file paths, sizes, mtimes and inodes is saved and rechecked; this is\n'
                        'not a bytewise checksum of large SAR files.\n'
                        '\n'
                        'This deliberately does not pretend that the DS covariance-derived phase is\n'
                        'identical to a multilooked DIFF observation. The final stochastic model is\n'
                        'for raw DIFF, so linked phase is used as an integer-search aid and quality\n'
                        'filter, not substituted as a new independent measurement. Support-limited\n'
                        'SHP does not extend beyond the cell. DS-only equivalent-single-mother phase\n'
                        'inversion with calibrated linked-phase covariance is a future algorithm.\n'
                        '\n'
                        '## Densification and datum\n'
                        '\n'
                        '`points.densify` consumes current S02, S03 and support products, not a second\n'
                        'independent target NPZ. All date, directed IFG, radar grid, reference and\n'
                        'coordinate metadata must agree. Raw source PS phases are verified modulo\n'
                        '2pi, and APS+corrected phase is compared against S02 wherever available.\n'
                        '\n'
                        'For target t and anchor a, with height coefficients b and anchor absolute\n'
                        'residual height h_a, the identity\n'
                        '\n'
                        '```\n'
                        'b_t*h_t - b_a*h_a = b_t*(h_t-h_a) + (b_t-b_a)*h_a\n'
                        '```\n'
                        '\n'
                        'allows the same physical periodogram/GLS search without averaging endpoint\n'
                        'geometry. Linked IFG observations generate integer hypotheses for the actual\n'
                        'raw target-reference DIFF. At least `min_anchors` accepted local arc fits must\n'
                        'agree on the integer at an IFG; any conflicting integer rejects that IFG.\n'
                        'Target parameters are refit from raw integer-lifted DIFF with exact endpoint\n'
                        "geometry and S02's assumed relative covariance `2Q`. The conditional covariance\n"
                        'assumes the integers and reference height are correct. It is not a calibrated\n'
                        'linked-phase or post-APS covariance. Multiple anchors share observations;\n'
                        'consensus is not an independent statistical integer certification.\n'
                        '\n'
                        'Temporal GLS requires a connected reference component, minimum redundancy\n'
                        'and a configured IFG residual RMS. The estimated residual height is removed\n'
                        "before temporal inversion. APS predictions at new DS targets reuse S03's\n"
                        'model and control-point residuals. DS targets never participate in their own\n'
                        "or another DS target's APS estimate. The same referenced temporal deformation\n"
                        'model is fit on available APS-corrected LOS observations.\n'
                        '\n'
                        'The joint HDF5 output retains original PS control outputs and DS target rows,\n'
                        'source identities/types, status codes, conditional physical parameters and\n'
                        'covariance, integer/temporal diagnostics, phase and APS fields, conditional\n'
                        'APS variance, and modeled LOS/velocity. Rejected DS rows have no accepted\n'
                        'LOS series; diagnostics are retained. The result is a research deformation\n'
                        'product with remaining orbit and model/ambiguity errors. No vertical motion\n'
                        'assumption, GIS export, formal total uncertainty or production certification\n'
                        'is introduced. No full DePSI MHT or independent geodetic validation is claimed.\n'
                        '\n'
                        '## Configuration and execution\n'
                        '\n'
                        'Generate a fresh template with `pystamps -g <file>`. Set `application.workflow`\n'
                        'to `geodetic-psds`, configure the S01-S03 sections as before and supply the\n'
                        '`ds_support` and `geodetic_densification` sections. `--plan` reports missing\n'
                        'options. Run the entire profile or use `--dostep ds.support` and\n'
                        '`--dostep points.densify`. The managed executor now verifies all ancestors\n'
                        'of requested tasks, not merely their immediate inputs, before reuse.\n'
                        'Its existing global source-code signature invalidates receipts from older\n'
                        'software revisions. Use a new work_dir or run the entire affected range\n'
                        'with `--rerun` (archives existing products). Keep old files as regression\n'
                        'inputs. Threshold defaults are illustrative engineering controls, not\n'
                        'calibrated quality or significance limits.\n'
                        '\n'
                        'The support stage groups targets into tiles and reads complex windows.\n'
                        'Densification uses per-block geometry, bounded nearest-anchor searches,\n'
                        'disk-backed control histories and cached temporal GLS. The per-target\n'
                        'search and local kriging are still Python/SciPy orchestration; end-to-end\n'
                        'million-point performance and equivalence to DePSI are unmeasured.\n',
 'pystamps/io/gamma/source_identity.py': '"""Metadata identity of a GAMMA source project (not a full content '
                                         'checksum)."""\n'
                                         'import hashlib\n'
                                         'import json\n'
                                         'from pathlib import Path\n'
                                         '\n'
                                         '\n'
                                         'def gamma_metadata_signature(project):\n'
                                         '    src=project.source; paths=[src.rslc_tab,src.itab]\n'
                                         '    for a in src.acquisitions: '
                                         'paths.extend((a.rslc,a.par,a.mli,a.mli_par))\n'
                                         '    for i in src.interferograms: '
                                         'paths.extend((i.diff,i.base,i.diff_par,i.off,i.coherence))\n'
                                         '    data=[]\n'
                                         '    for path in sorted({str(Path(x).resolve()) for x in paths if x is '
                                         'not None}):\n'
                                         '        p=Path(path); s=p.stat()\n'
                                         "        if not p.is_file(): raise ValueError(f'not a source file: "
                                         "{p}')\n"
                                         '        data.append((path,s.st_size,s.st_mtime_ns,s.st_ino))\n'
                                         '    return '
                                         "hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()\n",
 'pystamps/scatterers/multilook_support.py': '"""DS phase linking on the complete spatial footprint of a GAMMA '
                                             'DIFF pixel.\n'
                                             '\n'
                                             'Linking is a model of the selected complex looks, not the observed '
                                             'DIFF.\n'
                                             'Comparison against the real DIFF is mandatory before using a linked '
                                             'phase\n'
                                             'as an integer-initialization aid. No SLC phase interpolation is '
                                             'performed.\n'
                                             '"""\n'
                                             'from dataclasses import dataclass\n'
                                             'import numpy as np\n'
                                             'from pystamps.scatterers.homogeneity import '
                                             'select_homogeneous_samples, sample_covariance\n'
                                             'from pystamps.scatterers.phase_linking import link_covariance\n'
                                             'from pystamps.scatterers.emi import link_emi, phase_model_score\n'
                                             '\n'
                                             '\n'
                                             '@dataclass(frozen=True, slots=True)\n'
                                             'class SupportLink:\n'
                                             '    phasor: np.ndarray\n'
                                             '    shp_count: int\n'
                                             '    model_score: float\n'
                                             '    dominant_fraction: float\n'
                                             '    status: int\n'
                                             '\n'
                                             '\n'
                                             'def link_footprint(slc, *, reference, max_ks, min_samples, '
                                             'min_support_fraction,\n'
                                             "                   estimator='emi', regularization=0.1, "
                                             "backend='auto', budget=None):\n"
                                             '    z=np.asarray(slc)\n'
                                             '    if z.ndim!=3 or not np.iscomplexobj(z) or z.shape[2]<2 or not '
                                             '0<=reference<z.shape[2]:\n'
                                             "        raise ValueError('complex footprint (azimuth, range, epoch) "
                                             "required')\n"
                                             '    if not 0<min_support_fraction<=1 or not 0<=max_ks<=1 or '
                                             "min_samples<2 or estimator not in ('emi','evd'):\n"
                                             "        raise ValueError('invalid support settings')\n"
                                             '    h,w,t=z.shape; samples=z.reshape(-1,t)\n'
                                             '    # Deterministic central sample; even-look cells use the '
                                             'upper/left central pixel.\n'
                                             '    # This is only the SHP amplitude reference, NOT a phase '
                                             'observation for the cell.\n'
                                             '    center=((h-1)//2)*w+(w-1)//2\n'
                                             '    nan=np.full(t,np.nan+1j*np.nan,dtype=np.complex64)\n'
                                             '    if min_samples>h*w: return SupportLink(nan,0,np.nan,np.nan,1)\n'
                                             '    '
                                             'keep=select_homogeneous_samples(samples,center,max_ks=max_ks,min_samples=2,backend=backend,threads=1)\n'
                                             '    count=int(keep.sum())\n'
                                             '    if count<min_samples or count/(h*w)<min_support_fraction:\n'
                                             '        return SupportLink(nan,count,np.nan,np.nan,1)\n'
                                             '    C=sample_covariance(samples[keep],budget=budget)\n'
                                             "    if estimator=='emi':\n"
                                             '        '
                                             'r=link_emi(C,reference=reference,regularization=regularization)\n'
                                             '        return '
                                             'SupportLink(r.phasor,count,r.model_score,r.dominant_fraction,0 if '
                                             'r.status==0 else 2)\n'
                                             '    r=link_covariance(C[None],reference=reference,budget=budget)\n'
                                             '    z=r.phasor[0]; d=C.diagonal().real\n'
                                             '    score=phase_model_score(C/np.sqrt(d[:,None]*d[None,:]),z)\n'
                                             '    return '
                                             'SupportLink(z,count,score,float(r.dominant_fraction[0]),0 if '
                                             'np.isfinite(z).all() else 2)\n'
                                             '\n'
                                             '\n'
                                             'def directed_linked_ifgs(phasor,pairs,*,sign):\n'
                                             '    z=np.asarray(phasor); p=np.asarray(pairs)\n'
                                             '    if z.ndim<1 or p.ndim!=2 or p.shape[1]!=2 or p.dtype.kind not '
                                             "in 'iu' or np.any(p<0) or np.any(p>=z.shape[-1]) or "
                                             'np.any(p[:,0]==p[:,1]) or sign not in (-1,1):\n'
                                             "        raise ValueError('invalid directed IFG mapping or phase "
                                             "sign')\n"
                                             '    return sign*np.angle(z[...,p[:,1]]*z[...,p[:,0]].conj())\n'
                                             '\n'
                                             '\n'
                                             'def support_agreement(raw,linked,*,max_mismatch_rad):\n'
                                             '    raw=np.asarray(raw,dtype=float); '
                                             'linked=np.asarray(linked,dtype=float)\n'
                                             '    if raw.shape!=linked.shape or not 0<max_mismatch_rad<np.pi:\n'
                                             "        raise ValueError('invalid support mismatch threshold')\n"
                                             '    delta=(raw-linked+np.pi)%(2*np.pi)-np.pi\n'
                                             '    match=np.isfinite(delta)&(np.abs(delta)<=max_mismatch_rad)\n'
                                             '    return match,delta\n',
 'pystamps/workflows/geodetic_support.py': '"""S04: bounded footprint DS linking and actual GAMMA DIFF '
                                           'compatibility test."""\n'
                                           'from pathlib import Path\n'
                                           'import os\n'
                                           'import tempfile\n'
                                           'import h5py\n'
                                           'import numpy as np\n'
                                           'from pystamps.core import RasterWindow\n'
                                           'from pystamps.io.gamma.geodetic_geometry import MultilookGrid\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.io.gamma.source_identity import '
                                           'gamma_metadata_signature\n'
                                           'from pystamps.scatterers.multilook_support import '
                                           'link_footprint,directed_linked_ifgs,support_agreement\n'
                                           '\n'
                                           '\n'
                                           'def '
                                           'prepare_ds_support(project,rows,cols,xy_m,output,*,xy_crs,range_looks,azimuth_looks,\n'
                                           '        '
                                           'reference_epoch,phase_aligned,phase_sign,max_ks,max_mismatch_rad,min_match_fraction=0.75,\n'
                                           '        '
                                           "min_samples=8,min_support_fraction=0.5,min_model_score=0.7,estimator='emi',\n"
                                           '        '
                                           "emi_regularization=0.1,backend='auto',tile_size=32,amplitude_scale=None,budget=None):\n"
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    rows=np.asarray(rows); cols=np.asarray(cols); '
                                           'xy=np.asarray(xy_m,dtype=float)\n'
                                           '    n=len(rows); dates=project.network.acquisitions.dates; '
                                           'pairs=project.network.pairs; t=len(dates); m=len(pairs)\n'
                                           '    if phase_aligned is not True or phase_sign not in (-1,1) or not '
                                           'isinstance(xy_crs,str) or not xy_crs.strip():\n'
                                           "        raise ValueError('explicit corrected RSLC, phase orientation "
                                           "and metric CRS required')\n"
                                           '    if rows.shape!=(n,) or cols.shape!=(n,) or xy.shape!=(n,2) or not '
                                           'n or not np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=n:\n'
                                           "        raise ValueError('unique finite target coordinates "
                                           "required')\n"
                                           '    if not 0<=reference_epoch<t or not 0<min_match_fraction<=1 or not '
                                           '0<max_mismatch_rad<np.pi or not -1<=min_model_score<=1 or '
                                           'tile_size<1:\n'
                                           "        raise ValueError('invalid support reference or thresholds')\n"
                                           "    if estimator not in ('emi','evd') or backend not in "
                                           "('auto','python','native') or not 0<=emi_regularization<1 or not "
                                           '0<=max_ks<=1 or not 0<min_support_fraction<=1 or min_samples<2 or '
                                           'min_samples>range_looks*azimuth_looks:\n'
                                           "        raise ValueError('invalid footprint estimator or SHP "
                                           "settings')\n"
                                           '    source_signature=gamma_metadata_signature(project)\n'
                                           '    readers=[project.rslc(i) for i in range(t)]; '
                                           'diffs=[project.interferogram(i) for i in range(m)]\n'
                                           '    '
                                           'grid=MultilookGrid(readers[0].shape,diffs[0].shape,range_looks,azimuth_looks)\n'
                                           "    if any(r.shape!=grid.slc_shape or np.dtype(r.dtype).kind!='c' for "
                                           'r in readers) or any(r.shape!=grid.ifg_shape or '
                                           "np.dtype(r.dtype).kind!='c' for r in diffs):\n"
                                           "        raise ValueError('incompatible source raster dimensions or "
                                           "dtype')\n"
                                           '    grid.centers(rows,cols)\n'
                                           '    if len(np.unique(np.column_stack((rows,cols)),axis=0))!=n: raise '
                                           "ValueError('duplicate multilook targets')\n"
                                           '    scales=np.ones(t) if amplitude_scale is None else '
                                           'np.asarray(amplitude_scale,dtype=float)\n'
                                           '    if scales.shape!=(t,) or not np.isfinite(scales).all() or '
                                           "np.any(scales<=0): raise ValueError('invalid acquisition amplitude "
                                           "scales')\n"
                                           '    # Include source tile, per-cell work arrays and both output '
                                           'histories.\n'
                                           '    footprint=range_looks*azimuth_looks\n'
                                           '    kernel_bytes=768*t*t+256*footprint*t+1024**2\n'
                                           '    remaining=budget.work_bytes-kernel_bytes-192*n\n'
                                           '    per_cell=32*footprint*t+128*(m+t)+256\n'
                                           '    tile=min(tile_size,int(np.sqrt(max(0,remaining)//per_cell)))\n'
                                           "    if tile<1: raise MemoryError('footprint DS working budget too "
                                           "small')\n"
                                           '    sub=ResourceBudget(budget.cpu_threads,kernel_bytes)\n'
                                           '    keys=np.column_stack((rows//tile,cols//tile)); '
                                           'order=np.lexsort((np.arange(n),keys[:,1],keys[:,0])); '
                                           'keys=keys[order]\n'
                                           '    '
                                           'starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,n]\n'
                                           '    out=Path(output).resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                           '    '
                                           "fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                           'os.close(fd); tmp=Path(name)\n'
                                           '    try:\n'
                                           "        with h5py.File(tmp,'w') as f:\n"
                                           '            '
                                           "f.attrs.update(schema='pystamps.geodetic_support.v1',status='linked_phase_and_diff_screening_only',\n"
                                           '                '
                                           'xy_crs=xy_crs,reference_epoch=reference_epoch,phase_sign=phase_sign,phase_aligned=True,source_metadata_signature=source_signature,\n'
                                           '                '
                                           'rslc_shape=grid.slc_shape,ifg_shape=grid.ifg_shape,range_looks=range_looks,azimuth_looks=azimuth_looks,\n'
                                           '                '
                                           'estimator=estimator,emi_regularization=emi_regularization,shp_max_ks=max_ks,min_samples=min_samples,\n'
                                           '                '
                                           'min_support_fraction=min_support_fraction,min_model_score=min_model_score,max_mismatch_rad=max_mismatch_rad,\n'
                                           '                '
                                           "min_match_fraction=min_match_fraction,source_phase_orientation='sign "
                                           "* angle(S_slave conj(S_master))',\n"
                                           "                support_definition='complete multilook RSLC cell; "
                                           "central pixel is SHP amplitude reference only; no interpolation',\n"
                                           "                status_codes='0: accepted; 1: insufficient SHP; 2: "
                                           'degenerate linking; 3: low link model score; 4: DIFF mismatch or '
                                           "insufficient matched observations')\n"
                                           '            for k,v in '
                                           "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'radar_rows':rows,'radar_cols':cols,'xy_m':xy,'amplitude_scale':scales}.items(): "
                                           'f.create_dataset(k,data=v)\n'
                                           '            def ds(k,shape,dtype,fill): return '
                                           'f.create_dataset(k,shape=shape,dtype=dtype,chunks=(min(n,128),*shape[1:]),fillvalue=fill)\n'
                                           '            '
                                           "ph=ds('linked_phasor',(n,t),'c8',np.complex64(np.nan+1j*np.nan)); "
                                           "raw=ds('diff_wrapped_rad',(n,m),'f8',np.nan)\n"
                                           "            linked=ds('linked_ifg_rad',(n,m),'f8',np.nan); "
                                           "matched=ds('matched_ifg',(n,m),'bool',False)\n"
                                           "            mismatch=ds('diff_link_mismatch_rad',(n,m),'f8',np.nan)\n"
                                           "            sc=ds('shp_count',(n,),'i4',0); "
                                           "model=ds('phase_model_score',(n,),'f8',np.nan)\n"
                                           "            frac=ds('dominant_fraction',(n,),'f8',np.nan); "
                                           "st=ds('support_status',(n,),'u1',255)\n"
                                           "            counts=ds('matched_ifg_count',(n,),'i4',0)\n"
                                           '            accepted=0\n'
                                           '            for a,b in zip(starts[:-1],starts[1:]):\n'
                                           '                ids=np.sort(order[a:b]); ty,tx=keys[a]; '
                                           'r0=int(ty)*tile; c0=int(tx)*tile\n'
                                           '                r1=min(grid.ifg_shape[0],r0+tile); '
                                           'c1=min(grid.ifg_shape[1],c0+tile)\n'
                                           '                '
                                           'win=RasterWindow(c0*range_looks,r0*azimuth_looks,(c1-c0)*range_looks,(r1-r0)*azimuth_looks)\n'
                                           '                '
                                           'stack=np.empty((win.height,win.width,t),dtype=np.complex64)\n'
                                           '                for j,reader in enumerate(readers): '
                                           'stack[:,:,j]=reader.read(win)/scales[j]\n'
                                           '                y=np.full((len(ids),m),np.nan); '
                                           'z=np.full((len(ids),t),np.nan+1j*np.nan,dtype=np.complex64)\n'
                                           "                cs=np.zeros(len(ids),'i4'); "
                                           'ms=np.full(len(ids),np.nan); fs=ms.copy(); '
                                           "codes=np.full(len(ids),255,'u1')\n"
                                           '                for j,reader in enumerate(diffs):\n'
                                           '                    sample=reader.sample(rows[ids],cols[ids]); '
                                           'good=np.isfinite(sample)&(np.abs(sample)>0)\n'
                                           '                    y[good,j]=np.angle(sample[good])\n'
                                           '                for k,i in enumerate(ids):\n'
                                           '                    rr=(int(rows[i])-r0)*azimuth_looks; '
                                           'cc=(int(cols[i])-c0)*range_looks\n'
                                           '                    '
                                           'result=link_footprint(stack[rr:rr+azimuth_looks,cc:cc+range_looks],reference=reference_epoch,\n'
                                           '                        '
                                           'max_ks=max_ks,min_samples=min_samples,min_support_fraction=min_support_fraction,estimator=estimator,\n'
                                           '                        '
                                           'regularization=emi_regularization,backend=backend,budget=sub)\n'
                                           '                    z[k]=result.phasor; cs[k]=result.shp_count; '
                                           'ms[k]=result.model_score; fs[k]=result.dominant_fraction; '
                                           'codes[k]=result.status\n'
                                           '                li=directed_linked_ifgs(z,pairs,sign=phase_sign); '
                                           'good,delta=support_agreement(y,li,max_mismatch_rad=max_mismatch_rad)\n'
                                           '                num=good.sum(axis=1); '
                                           'codes[(codes==0)&(~np.isfinite(ms)|(ms<min_model_score))]=3\n'
                                           '                codes[(codes==0)&(num/m<min_match_fraction)]=4; '
                                           'good[codes!=0]=False\n'
                                           '                ph[ids]=z; raw[ids]=y; linked[ids]=li; '
                                           'matched[ids]=good; mismatch[ids]=delta\n'
                                           '                sc[ids]=cs; model[ids]=ms; frac[ids]=fs; '
                                           'st[ids]=codes; counts[ids]=num\n'
                                           '                accepted+=int(np.sum(codes==0))\n'
                                           "                if a==0 or b==n: print(f'[DS_SUPPORT] {b}/{n} cells, "
                                           "{accepted} accepted',flush=True)\n"
                                           "            f.attrs['accepted_count']=accepted\n"
                                           '        if gamma_metadata_signature(project)!=source_signature: raise '
                                           "RuntimeError('GAMMA source metadata changed during support linking')\n"
                                           '        os.link(tmp,out)\n'
                                           '    finally: tmp.unlink(missing_ok=True)\n'
                                           '    return out\n',
 'pystamps/phase/geodetic_densify.py': '"""DS-assisted fixed-integer densification from redundant PS controls.\n'
                                       '\n'
                                       'The linked phase is used only for model-based integer proposals; the '
                                       'final\n'
                                       'relative phase is an exact integer lift of the measured GAMMA DIFF. The\n'
                                       'conditional target GLS therefore uses the original DIFF covariance, not '
                                       'a\n'
                                       'fictitious independent linked-phase covariance. Common wrong integer '
                                       'shifts\n'
                                       'cannot be identified solely by agreement of multiple anchors.\n'
                                       '"""\n'
                                       'from dataclasses import dataclass\n'
                                       'import numpy as np\n'
                                       'from pystamps.phase.geodetic_arc import fit_geodetic_arc\n'
                                       'from pystamps.estimation.stochastic import whiten\n'
                                       '\n'
                                       'CYCLE=2*np.pi\n'
                                       '\n'
                                       '\n'
                                       'def wrap(x): return (np.asarray(x)+np.pi)%CYCLE-np.pi\n'
                                       '\n'
                                       '\n'
                                       '@dataclass(frozen=True,slots=True)\n'
                                       'class DensificationFit:\n'
                                       '    relative_ifg: np.ndarray\n'
                                       '    height_corrected_ifg: np.ndarray\n'
                                       '    parameters: np.ndarray\n'
                                       '    covariance: np.ndarray\n'
                                       '    status: int\n'
                                       '    anchor_count: int\n'
                                       '    consensus_count: int\n'
                                       '    conflict_count: int\n'
                                       '    residual_rms_rad: float\n'
                                       '\n'
                                       '\n'
                                       'def integer_consensus(proposals,raw_relative,*,min_anchors):\n'
                                       '    """Strict agreement among all available accepted anchors per IFG."""\n'
                                       '    p=np.asarray(proposals,dtype=float); '
                                       'raw=np.asarray(raw_relative,dtype=float)\n'
                                       '    if p.ndim!=2 or p.shape[1:]!=raw.shape or min_anchors<2: raise '
                                       "ValueError('invalid integer proposals')\n"
                                       '    good=np.isfinite(p); count=good.sum(axis=0)\n'
                                       '    lo=np.min(np.where(good,p,np.inf),axis=0); '
                                       'hi=np.max(np.where(good,p,-np.inf),axis=0)\n'
                                       '    conflict=(count>=2)&(lo!=hi)\n'
                                       '    accepted=(count>=min_anchors)&~conflict&np.isfinite(raw)\n'
                                       '    out=np.full_like(raw,np.nan); '
                                       'out[accepted]=raw[accepted]+CYCLE*lo[accepted]\n'
                                       '    return out,accepted,conflict\n'
                                       '\n'
                                       '\n'
                                       'def '
                                       'fit_target(raw,linked,matched,reference_raw,target_height_coeff,reference_height_coeff,\n'
                                       '               '
                                       'anchor_relative,anchor_height_coeff,anchor_abs_heights,velocity_coeff,whitening,config,*,\n'
                                       '               '
                                       'reference_height_m,min_anchors=2,min_consensus_fraction=0.75,max_mismatch_rad=0.5,\n'
                                       '               max_fit_rms_rad=2.,work_bytes=64*1024**2):\n'
                                       '    raw=np.asarray(raw,dtype=float); '
                                       'linked=np.asarray(linked,dtype=float); '
                                       'match=np.asarray(matched,dtype=bool)\n'
                                       '    ref=np.asarray(reference_raw,dtype=float); '
                                       'h=np.asarray(target_height_coeff,dtype=float); '
                                       'hr=np.asarray(reference_height_coeff,dtype=float)\n'
                                       '    ar=np.asarray(anchor_relative,dtype=float); '
                                       'ah=np.asarray(anchor_height_coeff,dtype=float); '
                                       'ha=np.asarray(anchor_abs_heights,dtype=float); '
                                       'v=np.asarray(velocity_coeff,dtype=float)\n'
                                       '    t=len(raw)\n'
                                       '    if any(x.shape!=(t,) for x in (linked,match,ref,h,hr,v)) or '
                                       'ar.ndim!=2 or ar.shape[1]!=t or ah.shape!=ar.shape or '
                                       "ha.shape!=(len(ar),): raise ValueError('misaligned densification "
                                       "observations')\n"
                                       '    if min_anchors<2 or not 0<min_consensus_fraction<=1 or not '
                                       '0<max_mismatch_rad<np.pi or not np.isfinite(max_fit_rms_rad) or '
                                       "max_fit_rms_rad<=0: raise ValueError('invalid densification controls')\n"
                                       '    if not all(np.isfinite(x).all() for x in (h,hr,ah,ha,v)) or not '
                                       "np.isfinite(reference_height_m): raise ValueError('nonfinite geometry or "
                                       "anchor heights')\n"
                                       '    if np.any(np.abs(ha)>config.max_abs_node_height_m) or '
                                       'abs(reference_height_m)>config.max_abs_node_height_m: raise '
                                       "ValueError('anchor/reference height exceeds configured physical bound')\n"
                                       '    mask=match & '
                                       'np.isfinite(raw)&np.isfinite(linked)&np.isfinite(ref)&(np.abs(wrap(raw-linked))<=max_mismatch_rad+1e-8)\n'
                                       '    raw_rel=wrap(raw-ref); raw_rel[~mask]=np.nan\n'
                                       '    proposals=[]\n'
                                       '    nan=np.full(t,np.nan)\n'
                                       '    def failure(code,na=0,nc=0,nf=0): return '
                                       'DensificationFit(nan.copy(),nan.copy(),np.full(2,np.nan),np.full((2,2),np.nan),code,na,nc,nf,np.nan)\n'
                                       '    if mask.sum()<config.min_observations: return failure(2)\n'
                                       '    for i in range(len(ar)):\n'
                                       '        good=mask&np.isfinite(ar[i])\n'
                                       '        if good.sum()<config.min_observations: continue\n'
                                       '        # Exact identity b_t*h_t - b_a*h_a = '
                                       'b_t*(h_t-h_a)+(b_t-b_a)*h_a.\n'
                                       '        offset=(h-ah[i])*ha[i]\n'
                                       '        phase=wrap(linked-ref-ar[i]-offset); phase[~good]=np.nan\n'
                                       '        # Linked observation covariance is only a search metric here, not '
                                       'a\n'
                                       '        # calibrated covariance for the DS phase. Use raw DIFF for final '
                                       'GLS.\n'
                                       '        '
                                       'f=fit_geodetic_arc(phase,h,h,v,whitening,config,work_bytes=work_bytes)\n'
                                       '        if f.status!=0: continue\n'
                                       '        pred=ar[i]+f.unwrapped+offset\n'
                                       '        k=np.rint((pred-raw_rel)/CYCLE)\n'
                                       '        err=pred-(raw_rel+CYCLE*k)\n'
                                       '        '
                                       'valid=good&np.isfinite(k)&(np.abs(err)<=max_mismatch_rad+1e-6)&(np.abs(k)<2**31)\n'
                                       '        if valid.sum()<config.min_observations: continue\n'
                                       '        k[~valid]=np.nan; proposals.append(k)\n'
                                       '    na=len(proposals)\n'
                                       '    if na<min_anchors: return failure(1,na)\n'
                                       '    '
                                       'relative,good,conflict=integer_consensus(proposals,raw_rel,min_anchors=min_anchors)\n'
                                       '    nc=int(good.sum()); nf=int(conflict.sum())\n'
                                       '    if nc<config.min_observations or '
                                       'nc/mask.sum()<min_consensus_fraction: return failure(2,na,nc,nf)\n'
                                       '    A=np.column_stack((h[good],v[good])); '
                                       'y=relative[good]-(h[good]-hr[good])*reference_height_m\n'
                                       '    L,_=whitening.factor(good); Aw=whiten(L,A); yw=whiten(L,y)\n'
                                       '    scale=np.linalg.norm(Aw,axis=0)\n'
                                       '    if np.any(scale<=np.finfo(float).tiny): return failure(3,na,nc,nf)\n'
                                       '    U,s,Vt=np.linalg.svd(Aw/scale,full_matrices=False)\n'
                                       '    if s[-1]<=0 or s[0]/s[-1]>config.max_condition: return '
                                       'failure(3,na,nc,nf)\n'
                                       '    P=(Vt.T/s)@U.T/scale[:,None]; par=P@yw; cov=P@P.T\n'
                                       '    rms=float(np.sqrt(np.mean((y-A@par)**2)))\n'
                                       '    if abs(par[0]+reference_height_m)>config.max_abs_node_height_m or '
                                       'rms>max_fit_rms_rad:\n'
                                       '        return failure(4,na,nc,nf)\n'
                                       '    '
                                       'corrected=relative-(h*(par[0]+reference_height_m)-hr*reference_height_m)\n'
                                       '    return DensificationFit(relative,corrected,par,cov,0,na,nc,nf,rms)\n',
 'pystamps/workflows/geodetic_densify.py': '"""S04: common-datum PS/DS-assisted densification, physical refit and '
                                           'APS."""\n'
                                           'from dataclasses import fields,replace\n'
                                           'import os\n'
                                           'from pathlib import Path\n'
                                           'import shutil\n'
                                           'import tempfile\n'
                                           'import h5py\n'
                                           'import numpy as np\n'
                                           'from scipy.spatial import cKDTree\n'
                                           'from pystamps.phase.geodetic_densify import fit_target,wrap\n'
                                           'from pystamps.estimation.stochastic import MaskWhitening\n'
                                           'from pystamps.estimation.correlated_network import TemporalProjector\n'
                                           'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, '
                                           'deformation_design, '
                                           'temporal_atmosphere_residual,differential_prediction\n'
                                           'from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.io.gamma.source_identity import '
                                           'gamma_metadata_signature\n'
                                           '\n'
                                           '\n'
                                           'def '
                                           'predict_new_targets(anchor_xy,residual,eligible,target_xy,observed,ref_xy,cfg,*,workers=1,block=512):\n'
                                           '    """Predict target-reference APS using S03\'s same conditional '
                                           'model, only PS anchors."""\n'
                                           '    ids=np.flatnonzero(eligible&np.isfinite(residual)); '
                                           'n=len(target_xy)\n'
                                           "    pred=np.full(n,np.nan); var=pred.copy(); count=np.zeros(n,'i4')\n"
                                           '    if len(ids)<cfg.min_neighbors: return pred,var,count\n'
                                           '    tree=cKDTree(anchor_xy[ids]); k=min(len(ids),cfg.neighbors)\n'
                                           '    '
                                           'd,j=tree.query(ref_xy,k=k,distance_upper_bound=cfg.max_distance_m,workers=workers)\n'
                                           '    ir=ids[np.asarray(j)[np.isfinite(d)]]\n'
                                           '    if len(ir)<cfg.min_neighbors: return pred,var,count\n'
                                           '    ix=np.flatnonzero(observed)\n'
                                           '    for a in range(0,len(ix),block):\n'
                                           '        ii=ix[a:a+block]; '
                                           'd,j=tree.query(target_xy[ii],k=k,distance_upper_bound=cfg.max_distance_m,workers=workers)\n'
                                           '        for p,dd,jj in zip(ii,d,j):\n'
                                           '            it=ids[jj[np.isfinite(dd)]]\n'
                                           '            if len(it)<cfg.min_neighbors: continue\n'
                                           '            '
                                           'pred[p],var[p]=differential_prediction(anchor_xy,residual,target_xy[p],ref_xy,it,ir,cfg)\n'
                                           '            count[p]=min(len(it),len(ir))\n'
                                           '    return pred,var,count\n'
                                           '\n'
                                           '\n'
                                           'def checked_temporal_solution(projector, y, *, min_redundancy, '
                                           'max_rms_rad):\n'
                                           '    phase,residual,dof=projector.solve(y)\n'
                                           '    good=np.isfinite(residual)\n'
                                           '    rms=float(np.sqrt(np.mean(residual[good]**2))) if good.any() else '
                                           'np.nan\n'
                                           '    accepted=dof>=min_redundancy and np.isfinite(rms) and '
                                           'rms<=max_rms_rad\n'
                                           '    return phase,residual,dof,rms,accepted\n'
                                           '\n'
                                           '\n'
                                           'def '
                                           'densify_geodetic(project,network_path,aps_path,support_path,output,*,config,\n'
                                           '                      '
                                           'max_anchor_distance_m,neighbors=6,min_anchors=2,min_consensus_fraction=0.75,\n'
                                           '                      '
                                           "min_temporal_redundancy=1,max_temporal_rms_rad=.6,max_fit_rms_rad=2.,anchor_policy='unflagged',\n"
                                           '                      budget=None,scratch_dir=None):\n'
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    if not np.isfinite(max_anchor_distance_m) or '
                                           'max_anchor_distance_m<=0 or not 2<=min_anchors<=neighbors<=64 or not '
                                           '0<min_consensus_fraction<=1 or min_temporal_redundancy<1 or not '
                                           'np.isfinite(max_temporal_rms_rad) or max_temporal_rms_rad<=0 or not '
                                           'np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0 or anchor_policy '
                                           "not in ('unflagged','all_estimable'):\n"
                                           "        raise ValueError('invalid densification controls')\n"
                                           '    out=Path(output).resolve(); src=Path(network_path).resolve(); '
                                           'ap=Path(aps_path).resolve(); sp=Path(support_path).resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                           '    dates=project.network.acquisitions.dates; '
                                           'pairs=project.network.pairs; ne=len(dates); t=len(pairs)\n'
                                           "    with h5py.File(src,'r') as c,h5py.File(ap,'r') as "
                                           "a,h5py.File(sp,'r') as d:\n"
                                           "        if c.attrs.get('schema')!='pystamps.geodetic_network.v1' or "
                                           "a.attrs.get('schema')!='pystamps.geodetic_aps.v1' or "
                                           "d.attrs.get('schema')!='pystamps.geodetic_support.v1': raise "
                                           "ValueError('S02, S03 and S04 support schemas required')\n"
                                           "        if Path(a.attrs['source_network']).resolve()!=src: raise "
                                           "ValueError('APS must derive from supplied network')\n"
                                           '        for f in (c,a,d):\n'
                                           '            if not '
                                           "np.array_equal(f['dates'][:].astype('datetime64[D]'),dates): raise "
                                           "ValueError('acquisition axis mismatch')\n"
                                           '        for f in (c,d):\n'
                                           "            if not np.array_equal(f['ifg_pairs'][:],pairs): raise "
                                           "ValueError('directed IFG axis mismatch')\n"
                                           "        for key in ('reference_epoch','xy_crs'):\n"
                                           '            if c.attrs[key]!=a.attrs[key] or '
                                           "c.attrs[key]!=d.attrs[key]: raise ValueError(f'{key} mismatch')\n"
                                           '        for key in '
                                           "('reference_point_id','reference_height_m','wavelength_m','los_phase_sign'):\n"
                                           '            if c.attrs[key]!=a.attrs[key]: raise '
                                           "ValueError(f'network/APS {key} mismatch')\n"
                                           '        for key in '
                                           "('range_looks','azimuth_looks','rslc_shape','ifg_shape'):\n"
                                           '            if not np.array_equal(c.attrs[key],d.attrs[key]): raise '
                                           "ValueError(f'{key} mismatch')\n"
                                           '        source_signature=gamma_metadata_signature(project)\n'
                                           "        if not bool(d.attrs.get('phase_aligned',False)) or "
                                           "d.attrs.get('source_metadata_signature')!=source_signature: raise "
                                           "ValueError('aligned support from the unchanged GAMMA source "
                                           "required')\n"
                                           "        nr=c['point_ids'].shape[0]; n=d['radar_rows'].shape[0]; "
                                           "ref_epoch=int(c.attrs['reference_epoch']); "
                                           "rh=float(c.attrs['reference_height_m'])\n"
                                           '        if nr<min_anchors+1 or n<1 or not 0<=ref_epoch<ne or not '
                                           'np.isfinite(rh) or abs(rh)>config.max_abs_node_height_m: raise '
                                           "ValueError('invalid point or reference axis/height bound')\n"
                                           '        reserve=512*n+1024*nr+256*t*t+256*t*ne+128*ne*ne\n'
                                           '        nh,nv=config.grid_sizes(); '
                                           'fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                           '        free=budget.work_bytes-reserve-fit_bytes-32*1024**2\n'
                                           '        if free<max(1024**2,256*(t+ne)): raise '
                                           "MemoryError('densification working budget too small')\n"
                                           "        rows=d['radar_rows'][:]; cols=d['radar_cols'][:]; "
                                           "xy=d['xy_m'][:]\n"
                                           "        pr=c['radar_rows'][:]; pc=c['radar_cols'][:]; "
                                           "pxy=c['xy_m'][:]; ids=c['point_ids'][:]; "
                                           "flag=c['node_model_flag'][:]; ppar=c['node_parameters'][:]\n"
                                           '        if xy.shape!=(n,2) or pxy.shape!=(nr,2) or not '
                                           'np.isfinite(xy).all() or not np.isfinite(pxy).all(): raise '
                                           "ValueError('invalid coordinates')\n"
                                           '        for key in '
                                           "('point_ids','radar_rows','radar_cols','xy_m','node_model_flag','node_parameters','node_parameter_covariance'):\n"
                                           '            if not '
                                           'np.array_equal(c[key][:],a[key][:],equal_nan=True): raise '
                                           "ValueError(f'network/APS {key} differs')\n"
                                           '        for key in '
                                           "('diff_wrapped_rad','linked_ifg_rad','matched_ifg'):\n"
                                           "            if d[key].shape!=(n,t): raise ValueError('support IFG "
                                           "dimension differs')\n"
                                           "        if c['relative_ifg_phase_rad'].shape!=(nr,t) or "
                                           "c['height_coefficient_rad_per_m'].shape!=(nr,t) or "
                                           "c['acquisition_phase_rad'].shape!=(nr,ne): raise ValueError('control "
                                           "phase axis mismatch')\n"
                                           "        ref=np.flatnonzero(ids==c.attrs['reference_point_id']);\n"
                                           "        if len(ref)!=1: raise ValueError('missing spatial "
                                           "reference')\n"
                                           "        ref=int(ref[0]); width=int(c.attrs['ifg_shape'][1]); "
                                           "height=int(c.attrs['ifg_shape'][0])\n"
                                           '        for rr,cc in ((rows,cols),(pr,pc)):\n'
                                           "            if rr.dtype.kind not in 'iu' or cc.dtype.kind not in 'iu' "
                                           'or np.any(rr<0) or np.any(cc<0) or np.any(rr>=height) or '
                                           "np.any(cc>=width): raise ValueError('invalid multilook coordinates')\n"
                                           "        if len(np.unique(rows.astype('i8')*width+cols))!=n or "
                                           "len(np.unique(pr.astype('i8')*width+pc))!=nr: raise "
                                           "ValueError('duplicate within source')\n"
                                           '        '
                                           "duplicate=np.isin(rows.astype('i8')*width+cols,pr.astype('i8')*width+pc)\n"
                                           '        # Construct baseline geometry once; recalculate target pixel '
                                           'coefficients in blocks.\n'
                                           '        '
                                           "geometry=GammaArcGeometry.from_project(project,rows[:1],cols[:1],geometry_epoch=int(c.attrs['geometry_epoch']),\n"
                                           '            '
                                           "range_looks=int(c.attrs['range_looks']),azimuth_looks=int(c.attrs['azimuth_looks']),\n"
                                           '            '
                                           "topo_sign=int(c.attrs['topo_phase_sign']),los_sign=int(c.attrs['los_phase_sign']),phase_geometry_confirmed=True)\n"
                                           '        if not '
                                           "np.isclose(geometry.radar.wavelength,c.attrs['wavelength_m'],rtol=1e-10,atol=0) "
                                           'or not '
                                           "np.allclose(geometry.velocity_rad_per_mm_yr,c['velocity_coefficient_rad_per_mm_yr'][:],rtol=1e-10,atol=1e-12): "
                                           "raise ValueError('physical geometry/velocity coefficients differ')\n"
                                           "        Q=2*c['point_ifg_covariance_rad2'][:]; "
                                           'vcoef=geometry.velocity_rad_per_mm_yr; '
                                           "href=c['height_coefficient_rad_per_m'][ref];\n"
                                           '        white=MaskWhitening(Q,max_bytes=max(8*t*t+256,32*1024**2)); '
                                           'temporal=TemporalProjector(pairs,Q,n_epochs=ne,reference=ref_epoch)\n'
                                           "        eligible=(flag==0) if anchor_policy=='unflagged' else "
                                           'np.isin(flag,[0,1])\n'
                                           '        eligible &= '
                                           'np.isfinite(ppar).all(axis=1)&(np.abs(ppar[:,0]+rh)<=config.max_abs_node_height_m); '
                                           'eligible[ref]=False\n'
                                           '        anchor_ids=np.flatnonzero(eligible)\n'
                                           "        if len(anchor_ids)<min_anchors: raise ValueError('too few "
                                           "eligible nonreference PS anchors')\n"
                                           '        tree=cKDTree(pxy[anchor_ids]); '
                                           'k=min(neighbors,len(anchor_ids)); '
                                           'block=max(1,min(256,free//max(1,256*(t+ne)+128*k)))\n'
                                           '        apscfg=APSConfig(**{f.name:a.attrs[f.name] for f in '
                                           'fields(APSConfig)})\n'
                                           '        '
                                           'A,names=deformation_design(dates,ref_epoch,apscfg.deformation_model)\n'
                                           '        if not '
                                           "np.array_equal(a['model_names'][:],np.asarray(names,dtype='S40')) or "
                                           "not np.allclose(a['model_design'][:],A): raise ValueError('APS model "
                                           "design differs')\n"
                                           "        apseligible=a['aps_anchor_eligible'][:].astype(bool); "
                                           'apseligible[ref]=False\n'
                                           '        # Validate source raw anchor phase modulo 2pi against S02. '
                                           'Sample once per IFG.\n'
                                           '        reference_raw=np.full(t,np.nan)\n'
                                           '        order=np.lexsort((pc,pr));\n'
                                           '        for j in range(t):\n'
                                           '            z=project.interferogram(j).sample(pr[order],pc[order]); '
                                           'zz=np.empty(nr,dtype=np.complex64); zz[order]=z\n'
                                           '            if np.isfinite(zz[ref]) and abs(zz[ref])>0: '
                                           'reference_raw[j]=np.angle(zz[ref])\n'
                                           "            y=c['relative_ifg_phase_rad'][:,j]; good=np.isfinite(y)\n"
                                           '            if good.any():\n'
                                           '                if not np.isfinite(reference_raw[j]) or '
                                           'np.any(~np.isfinite(zz[good])|(np.abs(zz[good])==0)) or '
                                           'np.max(np.abs(wrap(y[good]-np.angle(zz[good])+reference_raw[j])))>1e-5:\n'
                                           "                    raise ValueError(f'S02 anchor phase inconsistent "
                                           "with GAMMA DIFF {j}')\n"
                                           '        with '
                                           "tempfile.TemporaryDirectory(prefix='pystamps-densify-',dir=scratch_dir) "
                                           'as td:\n'
                                           '            if shutil.disk_usage(td).free<8*nr*(2*t+ne)+1024**2: '
                                           "raise OSError('insufficient densification scratch')\n"
                                           '            '
                                           "rel=np.memmap(Path(td)/'relative',mode='w+',dtype='f8',shape=(nr,t)); "
                                           "hc=np.memmap(Path(td)/'height',mode='w+',dtype='f8',shape=(nr,t)); "
                                           "res=np.memmap(Path(td)/'aps_residual',mode='w+',dtype='f8',shape=(ne,nr)); "
                                           'res[:]=np.nan\n'
                                           '            for b0 in range(0,nr,block):\n'
                                           '                b1=min(nr,b0+block); '
                                           "rel[b0:b1]=c['relative_ifg_phase_rad'][b0:b1]; "
                                           "hc[b0:b1]=c['height_coefficient_rad_per_m'][b0:b1]\n"
                                           "                y=c['acquisition_phase_rad'][b0:b1]\n"
                                           '                '
                                           "reconstructed=a['aps_corrected_phase_rad'][b0:b1]+a['aps_rad'][b0:b1]\n"
                                           '                present=np.isfinite(reconstructed)\n'
                                           '                if np.any(~np.isfinite(y[present])) or not '
                                           'np.allclose(y[present],reconstructed[present],rtol=1e-10,atol=1e-8): '
                                           "raise ValueError('APS corrected phase does not correspond to current "
                                           "S02 input')\n"
                                           '                for i in range(b0,b1):\n'
                                           '                    if apseligible[i]: '
                                           'res[:,i]=temporal_atmosphere_residual(y[i-b0],dates,ref_epoch,A,apscfg)\n'
                                           '            rel.flush(); hc.flush(); res.flush()\n'
                                           '            '
                                           "fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                           'os.close(fd); tmp=Path(name)\n'
                                           '            try:\n'
                                           "                with h5py.File(tmp,'w') as f:\n"
                                           '                    for key in '
                                           "('reference_point_id','reference_epoch','reference_height_m','wavelength_m','los_phase_sign','xy_crs','range_looks','azimuth_looks','ifg_shape','rslc_shape'): "
                                           'f.attrs[key]=c.attrs[key]\n'
                                           '                    '
                                           "f.attrs.update(schema='pystamps.geodetic_psds.v1',status='research_height_and_aps_corrected',source_network=str(src),source_aps=str(ap),source_support=str(sp),source_metadata_signature=source_signature,\n"
                                           "                        phase_method='DS linked phase for integer "
                                           'proposals; consensus raw GAMMA DIFF lift; exact fixed-integer target '
                                           "GLS',\n"
                                           "                        covariance_interpretation='conditional target "
                                           'parameter covariance from assumed 2Q; not total corrected '
                                           "displacement uncertainty',\n"
                                           "                        los_interpretation='residual height and "
                                           'modeled APS removed; residual orbit and integer/model errors remain; '
                                           "positive toward radar',\n"
                                           "                        status_codes='0: accepted; 1: duplicate "
                                           'control; 2: support rejected; 3: insufficient anchors; 4: integer '
                                           'consensus failure; 5: rank/condition failure; 6: physical model '
                                           'failure; 7: temporal redundancy or residual failure; 8: insufficient '
                                           "APS/model support; 9: control model unavailable',\n"
                                           '                        '
                                           'anchor_policy=anchor_policy,max_anchor_distance_m=max_anchor_distance_m,neighbors=neighbors,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,min_temporal_redundancy=min_temporal_redundancy,max_temporal_rms_rad=max_temporal_rms_rad,max_fit_rms_rad=max_fit_rms_rad)\n'
                                           '                    from dataclasses import asdict\n'
                                           '                    for key,value in asdict(config).items(): '
                                           'f.attrs[key]=value\n'
                                           '                    for key,value in '
                                           "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'model_names':np.asarray(names,dtype='S40'),'model_design':A,'radar_rows':np.r_[pr,rows],'radar_cols':np.r_[pc,cols],'xy_m':np.vstack((pxy,xy)),'source_type':np.r_[np.zeros(nr,'u1'),np.ones(n,'u1')],'source_index':np.r_[ids,np.arange(n)],'control_model_flag':flag,'ds_support_status':d['support_status'][:]}.items(): "
                                           'f.create_dataset(key,data=value)\n'
                                           '                    total=nr+n\n'
                                           "                    def ds(key,shape,dtype='f8',fill=np.nan): return "
                                           'f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(total,128),*tuple(min(x,32) '
                                           'for x in shape[1:])),fillvalue=fill)\n'
                                           "                    stat=ds('point_status',(total,),'u1',255); "
                                           "pars=ds('physical_parameters',(total,2)); "
                                           "cov=ds('physical_parameter_covariance',(total,2,2))\n"
                                           '                    '
                                           "phase=ds('height_corrected_acquisition_phase_rad',(total,ne)); "
                                           "aps=ds('aps_rad',(total,ne)); "
                                           "var=ds('aps_prediction_variance_rad2',(total,ne)); "
                                           "los=ds('aps_corrected_los_mm',(total,ne)); "
                                           "final=ds('deformation_model_parameters_mm',(total,A.shape[1])); "
                                           "rms=ds('deformation_residual_rms_mm',(total,)); "
                                           "cnt=ds('aps_anchor_count',(total,ne),'i4',0)\n"
                                           "                    ac=ds('integer_anchor_count',(total,),'i4',0); "
                                           "nc=ds('consensus_ifg_count',(total,),'i4',0); "
                                           "fc=ds('conflicting_ifg_count',(total,),'i4',0); "
                                           "tdof=ds('temporal_redundancy',(total,),'i4',0); "
                                           "fitr=ds('physical_residual_rms_rad',(total,))\n"
                                           "                    ri=ds('relative_ifg_phase_rad',(total,t)); "
                                           "hi=ds('height_corrected_ifg_phase_rad',(total,t)); "
                                           "tr=ds('temporal_ifg_residual_rad',(total,t)); "
                                           "trms=ds('temporal_residual_rms_rad',(total,))\n"
                                           '                    '
                                           "factor=float(c.attrs['los_phase_sign'])*float(c.attrs['wavelength_m'])*1000/(4*np.pi)\n"
                                           '                    for b0 in range(0,nr,block):\n'
                                           '                        b1=min(nr,b0+block); sl=slice(b0,b1); '
                                           "pp=a['deformation_model_parameters_mm'][sl];\n"
                                           '                        ok=np.isfinite(pp).all(axis=1); '
                                           'stat[sl]=np.where(ok,0,9); pars[sl]=ppar[sl]; '
                                           "cov[sl]=c['node_parameter_covariance'][sl]; "
                                           "phase[sl]=c['acquisition_phase_rad'][sl]; aps[sl]=a['aps_rad'][sl]; "
                                           "var[sl]=a['aps_prediction_variance_rad2'][sl]; "
                                           "los[sl]=a['aps_corrected_los_mm'][sl]; final[sl]=pp; "
                                           "rms[sl]=a['deformation_residual_rms_mm'][sl]; "
                                           "cnt[sl]=a['aps_anchor_count'][sl]; ri[sl]=rel[sl]; "
                                           "hi[sl]=c['height_corrected_ifg_phase_rad'][sl]; "
                                           "tdof[sl]=c['temporal_redundancy'][sl]\n"
                                           "                        if 'temporal_ifg_residual_rad' in c:\n"
                                           "                            r=c['temporal_ifg_residual_rad'][sl]; "
                                           'tr[sl]=r; count=np.isfinite(r).sum(axis=1); '
                                           'trms[sl]=np.sqrt(np.divide(np.nansum(r*r,axis=1),count,out=np.full(len(r),np.nan),where=count>0))\n'
                                           '                    from pystamps.prep.gamma_geometry import '
                                           'calculate_candidate_geometry\n'
                                           '                    for b0 in range(0,n,block):\n'
                                           '                        b1=min(n,b0+block); '
                                           'g=replace(geometry,points=calculate_candidate_geometry(rows[b0:b1],cols[b0:b1],geometry.radar)); '
                                           'H=np.column_stack([g.height_column(j) for j in range(t)])\n'
                                           '                        '
                                           'distances,ix=tree.query(xy[b0:b1],k=k,distance_upper_bound=max_anchor_distance_m,workers=budget.cpu_threads)\n'
                                           "                        raw=d['diff_wrapped_rad'][b0:b1]; "
                                           "linked=d['linked_ifg_rad'][b0:b1]; matched=d['matched_ifg'][b0:b1]; "
                                           "support_status=d['support_status'][b0:b1]\n"
                                           '                        for j,i in enumerate(range(b0,b1)):\n'
                                           '                            p=nr+i\n'
                                           '                            if duplicate[i]: stat[p]=1; continue\n'
                                           '                            if support_status[j]!=0: stat[p]=2; '
                                           'continue\n'
                                           '                            '
                                           'anchor=anchor_ids[ix[j,np.isfinite(distances[j])]]\n'
                                           '                            if len(anchor)<min_anchors: stat[p]=3; '
                                           'continue\n'
                                           '                            '
                                           "result=fit_target(raw[j],linked[j],matched[j],reference_raw,H[j],href,rel[anchor],hc[anchor],ppar[anchor,0]+rh,vcoef,white,config,reference_height_m=rh,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,max_mismatch_rad=float(d.attrs['max_mismatch_rad']),max_fit_rms_rad=max_fit_rms_rad,work_bytes=fit_bytes)\n"
                                           '                            ac[p]=result.anchor_count; '
                                           'nc[p]=result.consensus_count; fc[p]=result.conflict_count\n'
                                           '                            if result.status: '
                                           'stat[p]=result.status+2; continue\n'
                                           '                            '
                                           'z,r,degree,rr,ok=checked_temporal_solution(temporal,result.height_corrected_ifg,min_redundancy=min_temporal_redundancy,max_rms_rad=max_temporal_rms_rad); '
                                           'tdof[p]=degree; tr[p]=r; trms[p]=rr\n'
                                           '                            if not ok: stat[p]=7; continue\n'
                                           '                            stat[p]=8; pars[p]=result.parameters; '
                                           'cov[p]=result.covariance; fitr[p]=result.residual_rms_rad; '
                                           'ri[p]=result.relative_ifg; hi[p]=result.height_corrected_ifg; '
                                           'phase[p]=z\n'
                                           '                        if b0==0 or b1==n or (b0//block)%20==0: '
                                           "print(f'[DENSIFY] {b1}/{n} DS targets',flush=True)\n"
                                           '                    # No target contributes to its own APS or to '
                                           'other DS targets.\n'
                                           '                    for j in range(ne):\n'
                                           '                        z=phase[nr:,j]; observed=np.isfinite(z)\n'
                                           '                        if not '
                                           "np.isfinite(c['acquisition_phase_rad'][ref,j]): p=np.full(n,np.nan); "
                                           "v=p.copy(); count=np.zeros(n,'i4')\n"
                                           '                        elif j==ref_epoch: '
                                           "p=np.where(observed,0.,np.nan); v=p.copy(); count=np.zeros(n,'i4')\n"
                                           '                        else: '
                                           'p,v,count=predict_new_targets(pxy,np.asarray(res[j]),apseligible,xy,observed,pxy[ref],apscfg,workers=budget.cpu_threads,block=block)\n'
                                           '                        aps[nr:,j]=p; var[nr:,j]=v; cnt[nr:,j]=count; '
                                           'los[nr:,j]=(z-p)*factor\n'
                                           '                    accepted=0\n'
                                           '                    for b0 in range(0,n,block):\n'
                                           '                        b1=min(n,b0+block); y=los[nr+b0:nr+b1]; '
                                           'codes=stat[nr+b0:nr+b1]\n'
                                           '                        for j,i in enumerate(range(b0,b1)):\n'
                                           '                            if codes[j]!=8: continue\n'
                                           '                            good=np.isfinite(y[j]); '
                                           'good[ref_epoch]=False\n'
                                           '                            if '
                                           'good.sum()<max(apscfg.min_observations,A.shape[1]+1) or '
                                           'np.linalg.matrix_rank(A[good])!=A.shape[1]: los[nr+i]=np.nan; '
                                           'continue\n'
                                           '                            '
                                           'p=np.linalg.lstsq(A[good],y[j,good],rcond=None)[0]; final[nr+i]=p; '
                                           'rms[nr+i]=np.sqrt(np.mean((y[j,good]-A[good]@p)**2)); stat[nr+i]=0; '
                                           'accepted+=1\n'
                                           "                    f.attrs['control_count']=nr; "
                                           "f.attrs['ds_target_count']=n; f.attrs['ds_accepted_count']=accepted\n"
                                           '                if '
                                           'gamma_metadata_signature(project)!=source_signature: raise '
                                           "RuntimeError('GAMMA source metadata changed during densification')\n"
                                           '                os.link(tmp,out)\n'
                                           '            finally: tmp.unlink(missing_ok=True)\n'
                                           '            del rel,hc,res\n'
                                           '    return out\n',
 'pystamps/workflows/geodetic_densify_cli.py': '"""S04 support-aligned DS and conditional geodetic densification '
                                               'commands."""\n'
                                               'from dataclasses import fields,MISSING\n'
                                               'import numpy as np\n'
                                               'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                                               'from pystamps.runtime.resources import ResourceBudget\n'
                                               '\n'
                                               "SUPPORT_OPTIONS=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad','min_match_fraction','min_samples','min_support_fraction','min_model_score','emi_regularization','backend','tile_size')\n"
                                               "SUPPORT_REQUIRED=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad')\n"
                                               'FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig) if '
                                               "f.name!='max_geometry_error_rad')\n"
                                               "DENSIFY_OPTIONS=('max_anchor_distance_m','neighbors','min_anchors','min_consensus_fraction','min_temporal_redundancy','max_temporal_rms_rad','max_fit_rms_rad','anchor_policy','scratch_dir',*FIT_OPTIONS)\n"
                                               "DENSIFY_REQUIRED=('max_anchor_distance_m',*(f.name for f in "
                                               'fields(ArcFitConfig) if f.default is MISSING))\n'
                                               '\n'
                                               '\n'
                                               'def register_densify_commands(subparsers):\n'
                                               "    p=subparsers.add_parser('geodetic-support',help='S04 DS "
                                               "linking on complete GAMMA multilook support')\n"
                                               "    for key in ('gamma-root','input','output','xy-crs'): "
                                               "p.add_argument('--'+key,required=True)\n"
                                               "    for key in ('range-looks','azimuth-looks','reference-epoch'): "
                                               "p.add_argument('--'+key,type=int,required=True)\n"
                                               '    '
                                               "p.add_argument('--phase-aligned',action='store_true',required=True)\n"
                                               '    '
                                               "p.add_argument('--phase-sign',type=int,choices=(-1,1),required=True)\n"
                                               "    for key in ('max-ks','max-mismatch-rad'): "
                                               "p.add_argument('--'+key,type=float,required=True)\n"
                                               '    '
                                               "p.add_argument('--min-match-fraction',type=float,default=.75); "
                                               "p.add_argument('--min-samples',type=int,default=8)\n"
                                               '    '
                                               "p.add_argument('--min-support-fraction',type=float,default=.5); "
                                               "p.add_argument('--min-model-score',type=float,default=.7)\n"
                                               '    '
                                               "p.add_argument('--estimator',choices=('emi','evd'),default='emi'); "
                                               "p.add_argument('--emi-regularization',type=float,default=.1)\n"
                                               '    '
                                               "p.add_argument('--backend',choices=('auto','python','native'),default='auto'); "
                                               "p.add_argument('--tile-size',type=int,default=32)\n"
                                               "    p=subparsers.add_parser('geodetic-densify',help='S04 "
                                               "DS-assisted physical densification and APS correction')\n"
                                               "    for key in ('gamma-root','network','aps','support','output'): "
                                               "p.add_argument('--'+key,required=True)\n"
                                               '    '
                                               "p.add_argument('--max-anchor-distance-m',type=float,required=True); "
                                               "p.add_argument('--neighbors',type=int,default=6); "
                                               "p.add_argument('--min-anchors',type=int,default=2)\n"
                                               '    '
                                               "p.add_argument('--min-consensus-fraction',type=float,default=.75); "
                                               "p.add_argument('--min-temporal-redundancy',type=int,default=1); "
                                               "p.add_argument('--max-temporal-rms-rad',type=float,default=.6); "
                                               "p.add_argument('--max-fit-rms-rad',type=float,default=2.)\n"
                                               '    '
                                               "p.add_argument('--anchor-policy',choices=('unflagged','all_estimable'),default='unflagged'); "
                                               "p.add_argument('--scratch-dir')\n"
                                               '    for f in fields(ArcFitConfig):\n'
                                               '        if f.name not in FIT_OPTIONS: continue\n'
                                               "        kw={'type':int if f.name in "
                                               "('min_observations','max_seeds','max_iterations','max_grid_candidates') "
                                               'else float}\n'
                                               "        if f.default is MISSING: kw['required']=True\n"
                                               "        else: kw['default']=f.default\n"
                                               "        p.add_argument('--'+f.name.replace('_','-'),**kw)\n"
                                               "    for key in ('geodetic-support','geodetic-densify'):\n"
                                               '        q=subparsers.choices[key]; '
                                               "q.add_argument('--cpu-threads',type=int); "
                                               "q.add_argument('--work-mib',type=int,default=1024)\n"
                                               '\n'
                                               '\n'
                                               'def run_densify_command(args):\n'
                                               '    from pystamps.io.gamma import import_gamma_project\n'
                                               '    project=import_gamma_project(args.gamma_root)\n'
                                               '    '
                                               'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                               "    if args.command=='geodetic-support':\n"
                                               '        from pystamps.workflows.geodetic_support import '
                                               'prepare_ds_support\n'
                                               '        with np.load(args.input,allow_pickle=False) as inp:\n'
                                               '            if not '
                                               "np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates) "
                                               "or inp['ifg_pairs'].dtype.kind not in 'iu' or not "
                                               "np.array_equal(inp['ifg_pairs'],project.network.pairs): raise "
                                               "ValueError('input acquisition and directed IFG order must match "
                                               "GAMMA')\n"
                                               '            '
                                               "out=prepare_ds_support(project,inp['rows'],inp['cols'],inp['xy_m'],args.output,\n"
                                               '                '
                                               "budget=budget,estimator=args.estimator,amplitude_scale=inp['amplitude_scale'] "
                                               "if 'amplitude_scale' in inp else None,\n"
                                               '                **{k:getattr(args,k) for k in SUPPORT_OPTIONS})\n'
                                               "    elif args.command=='geodetic-densify':\n"
                                               '        from pystamps.workflows.geodetic_densify import '
                                               'densify_geodetic\n'
                                               '        cfg=ArcFitConfig(**{k:getattr(args,k) for k in '
                                               'FIT_OPTIONS})\n'
                                               '        '
                                               'out=densify_geodetic(project,args.network,args.aps,args.support,args.output,config=cfg,budget=budget,\n'
                                               '                **{k:getattr(args,k) for k in DENSIFY_OPTIONS if '
                                               'k not in FIT_OPTIONS})\n'
                                               "    else: raise ValueError('unknown S04 command')\n"
                                               "    print(f'[S04_RESEARCH] {out}',flush=True)\n"
                                               '    return 0\n',
 'tests/test_v2_s04.py': 'import numpy as np\n'
                         'import h5py\n'
                         'import pytest\n'
                         'from types import SimpleNamespace\n'
                         'from pystamps.runtime.resources import ResourceBudget\n'
                         'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                         'from pystamps.estimation.stochastic import MaskWhitening\n'
                         'from pystamps.phase.geodetic_densify import fit_target,integer_consensus,wrap\n'
                         'from pystamps.scatterers.multilook_support import '
                         'link_footprint,directed_linked_ifgs,support_agreement\n'
                         'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig\n'
                         'from pystamps.workflows.geodetic_densify import predict_new_targets\n'
                         '\n'
                         '\n'
                         'def test_footprint_and_signed_ifg():\n'
                         "    p=np.array([.3,-1.2,2.,4.,.7]); z=np.exp(1j*p); s=np.tile(z,(2,10,1)).astype('c8')\n"
                         "    for method in ('emi','evd'):\n"
                         '        '
                         "f=link_footprint(s,reference=2,max_ks=.2,min_samples=12,min_support_fraction=.6,estimator=method,backend='python')\n"
                         '        assert f.status==0 and f.shp_count==20 and f.model_score>.99999\n'
                         '        np.testing.assert_allclose(f.phasor,z*z[2].conj(),atol=1e-6)\n'
                         '        pairs=np.array([[0,1],[2,1],[3,4]])\n'
                         '        linked=directed_linked_ifgs(f.phasor,pairs,sign=-1)\n'
                         '        '
                         'np.testing.assert_allclose(wrap(linked+p[pairs[:,1]]-p[pairs[:,0]]),0,atol=1e-6)\n'
                         '        raw=wrap(linked+np.array([.1,1.5,np.nan])); '
                         'keep,delta=support_agreement(raw,linked,max_mismatch_rad=.3)\n'
                         '        np.testing.assert_array_equal(keep,[True,False,False]); '
                         'np.testing.assert_allclose(delta[:2],[.1,1.5],atol=1e-6)\n'
                         '    s[:1,:4]=0\n'
                         '    assert '
                         "link_footprint(s,reference=0,max_ks=.2,min_samples=18,min_support_fraction=.9,backend='python').status==1\n"
                         '\n'
                         '\n'
                         'def test_integer_consensus_rejects_conflict_and_missing():\n'
                         '    raw=np.array([.2,-.3,1.,2.,np.nan]); '
                         'p=np.array([[1.,2.,1.,np.nan,1.],[1.,3.,1.,2.,1.],[1.,np.nan,1.,np.nan,1.]])\n'
                         '    y,ok,bad=integer_consensus(p,raw,min_anchors=2)\n'
                         '    np.testing.assert_array_equal(ok,[True,False,True,False,False]); '
                         'np.testing.assert_array_equal(bad,[False,True,False,False,False]); '
                         'np.testing.assert_allclose(y[ok],raw[ok]+2*np.pi)\n'
                         '\n'
                         '\n'
                         'def test_exact_endpoint_fit_uses_measured_diff_and_covariance():\n'
                         '    rng=np.random.default_rng(42); t=27; h=rng.uniform(-.45,.45,t); '
                         'hr=h+.03*rng.normal(size=t); '
                         'ah=np.stack([h+.02*rng.normal(size=t),h+.04*rng.normal(size=t)])\n'
                         '    v=rng.uniform(-.8,.8,t); rh=2.; heights=np.array([4.1,-2.5]); target_height=5.3; '
                         'target_velocity=-9.2\n'
                         '    ref=wrap(hr*rh+np.linspace(.1,2.,t)); '
                         'ar=ah*heights[:,None]-hr*rh+np.array([-2.3,3.8])[:,None]*v\n'
                         '    relative=h*target_height-hr*rh+v*target_velocity\n'
                         '    raw=wrap(relative+ref); linked=wrap(raw+.02*np.sin(np.arange(t))); '
                         'match=np.ones(t,bool); match[3]=False\n'
                         '    Q=.02*np.eye(t)+.003*np.ones((t,t)); '
                         'cfg=ArcFitConfig(12,.5,25.,1.,15.,min_observations=8,min_coherence=.9,min_objective_gap=.1,max_seeds=32)\n'
                         '    '
                         'r=fit_target(raw,linked,match,ref,h,hr,ar,ah,heights,v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)\n'
                         '    assert r.status==0 and r.anchor_count==2 and r.consensus_count==t-1\n'
                         '    '
                         'np.testing.assert_allclose(r.parameters,[target_height-rh,target_velocity],atol=1e-8)\n'
                         '    np.testing.assert_allclose(r.relative_ifg[match],relative[match],atol=1e-8)\n'
                         '    '
                         'np.testing.assert_allclose(r.height_corrected_ifg[match],v[match]*target_velocity,atol=1e-8)\n'
                         '    A=np.column_stack((h[match],v[match])); '
                         'np.testing.assert_allclose(r.covariance,np.linalg.inv(A.T@np.linalg.solve(Q[np.ix_(match,match)],A)),atol=1e-10)\n'
                         '    '
                         'r2=fit_target(raw,linked,match,ref,h,hr,ar[:1],ah[:1],heights[:1],v,MaskWhitening(Q),cfg,reference_height_m=rh,min_anchors=2,max_mismatch_rad=.2)\n'
                         '    assert r2.status==1 and np.isnan(r2.relative_ifg).all()\n'
                         '\n'
                         '\n'
                         'def test_ps_only_aps_prediction_reference_invariance():\n'
                         '    xy=np.column_stack((np.arange(6)*100.,np.zeros(6))); '
                         'target=np.array([[150.,200.],[400.,100.],[10000.,0.]])\n'
                         '    '
                         "cfg=APSConfig(1000.,.3,.01,1000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear'); "
                         'y=np.arange(6)*.1\n'
                         '    eligible=np.ones(6,bool); eligible[0]=False; observed=np.ones(3,bool)\n'
                         '    p,v,c=predict_new_targets(xy,y,eligible,target,observed,xy[0],cfg)\n'
                         '    p2,v2,c2=predict_new_targets(xy,y+123,eligible,target,observed,xy[0],cfg)\n'
                         '    np.testing.assert_allclose(p,p2,atol=1e-10,equal_nan=True); '
                         'np.testing.assert_allclose(v,v2,equal_nan=True); np.testing.assert_array_equal(c,c2)\n'
                         '    assert np.isfinite(p[:2]).all() and (v[:2]>=0).all() and np.isnan(p[2])\n'
                         '\n'
                         '\n'
                         'def _project(tmp_path):\n'
                         '    from pystamps.io.gamma import GammaRasterReader\n'
                         '    from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                         "    par=tmp_path/'ref.rslc.par'; par.write_text('''range_samples: 40\n"
                         'azimuth_lines: 20\n'
                         'range_pixel_spacing: 2.3\n'
                         'near_range_slc: 800000\n'
                         'center_range_slc: 800045\n'
                         'sar_to_earth_center: 7071000\n'
                         'earth_radius_below_sensor: 6371000\n'
                         'prf: 1600\n'
                         'heading: -13\n'
                         'radar_frequency: 5400000000\n'
                         "''')\n"
                         "    ml=tmp_path/'ref.mli.par'; ml.write_text('range_looks: 10\\nazimuth_looks: 2\\n')\n"
                         '    days=np.array([0,17,43,86,149,239,371,506,600,712,810,925]); '
                         "dates=np.datetime64('2020-01-01')+days.astype('timedelta64[D]')\n"
                         '    pairs=np.array(sorted({(i,i+1) for i in range(len(days)-1)}|{(i,i+2) for i in '
                         'range(len(days)-2)}|{(i,i+3) for i in range(len(days)-3)}))\n'
                         "    acqs=tuple(SimpleNamespace(par=par,mli_par=ml,rslc=tmp_path/f'{j}.rslc',mli=None) "
                         'for j in range(len(dates)))\n'
                         '    rng=np.random.default_rng(321); baseline=rng.uniform(-150,150,len(dates)); ifgs=[]\n'
                         '    for j,(u,v) in enumerate(pairs):\n'
                         "        base=tmp_path/f'{j}.base'; base.write_text(f'initial_baseline(TCN): 0 "
                         "{baseline[v]-baseline[u]} 0\\ninitial_baseline_rate: 0 0 0\\n')\n"
                         '        '
                         "ifgs.append(SimpleNamespace(base=base,diff=tmp_path/f'{j}.diff',diff_par=None,off=None,coherence=None))\n"
                         "    tab=tmp_path/'RSLC_tab'; tab.write_text('synthetic source identity'); "
                         "itab=tmp_path/'itab'; np.savetxt(itab,pairs+1,fmt='%d')\n"
                         '    '
                         'source=SimpleNamespace(width=4,length=10,acquisitions=acqs,interferograms=tuple(ifgs),rslc_tab=tab,itab=itab)\n'
                         '    '
                         'project=SimpleNamespace(source=source,network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs))\n'
                         '    project.interferogram=lambda '
                         "i:GammaRasterReader.open(ifgs[i].diff,width=4,length=10,dtype='fcomplex')\n"
                         '    project.rslc=lambda '
                         "i:GammaRasterReader.open(acqs[i].rslc,width=40,length=20,dtype='fcomplex')\n"
                         '    rows=np.array([0,1,2,3,4,5,6,7,8]); cols=np.ones(len(rows),int); '
                         'xy=np.column_stack((rows*100.,cols*100.))\n'
                         '    h=np.array([1.7,2.4,-1.7,4.2,1.,-2.,3.,5.3,-.4]); '
                         'vel=np.array([2.3,-5.7,8.2,3.,-4.,1.,-1.,-9.2,4.])\n'
                         '    '
                         'geometry=GammaArcGeometry.from_project(project,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)\n'
                         '    H=np.column_stack([geometry.height_column(j) for j in range(len(pairs))]); '
                         'vcoef=geometry.velocity_rad_per_mm_yr\n'
                         '    D=np.eye(len(dates))[pairs[:,1]]-np.eye(len(dates))[pairs[:,0]]; '
                         'phi=H*h[:,None]+vcoef*vel[:,None]\n'
                         '    epoch=np.linalg.lstsq(D[:,1:],phi.T,rcond=None)[0]; '
                         'epoch=np.column_stack((np.zeros(len(rows)),epoch.T))\n'
                         '    for j,a in enumerate(acqs):\n'
                         "        z=np.ones((20,40),dtype='c8')\n"
                         '        for i,(r,c) in enumerate(zip(rows,cols)): '
                         'z[2*r:2*r+2,10*c:10*c+10]=np.exp(1j*epoch[i,j])\n'
                         "        z.astype('>c8').tofile(a.rslc)\n"
                         '    for j,f in enumerate(ifgs):\n'
                         "        z=np.ones((10,4),dtype='c8'); z[rows,cols]=np.exp(1j*phi[:,j]); "
                         "z[rows[-1],cols[-1]]*=np.exp(1.5j); z.astype('>c8').tofile(f.diff)\n"
                         '    return project,geometry,rows,cols,xy,h,vel,H,vcoef,phi\n'
                         '\n'
                         '\n'
                         'def test_real_gamma_support_and_densification(tmp_path):\n'
                         '    from pystamps.workflows.geodetic_support import prepare_ds_support\n'
                         '    from pystamps.workflows.geodetic_densify import densify_geodetic\n'
                         '    from pystamps.workflows.geodetic_aps import correct_geodetic_aps\n'
                         '    p,g,rows,cols,xy,h,vel,H,vcoef,phi=_project(tmp_path)\n'
                         '    dates=p.network.acquisitions.dates; pairs=p.network.pairs; n=7; ref=2; '
                         'Q=.01*np.eye(len(pairs)); relative=phi[:n]-phi[0]\n'
                         '    corrected=relative-(H[:n]*h[:n,None]-H[0]*h[0]); '
                         "day=(dates-dates[ref]).astype('int64')/365.2425; "
                         'phase=-(4*np.pi/(1000*g.radar.wavelength))*(vel[:n]-vel[0])[:,None]*day\n'
                         "    src=tmp_path/'network.h5'; aps=tmp_path/'aps.h5'; support=tmp_path/'support.h5'; "
                         "out=tmp_path/'psds.h5'; budget=ResourceBudget(1,128*1024**2)\n"
                         "    with h5py.File(src,'w') as f:\n"
                         '        '
                         "f.attrs.update(schema='pystamps.geodetic_network.v1',reference_point_id=0,reference_epoch=ref,wavelength_m=g.radar.wavelength,los_phase_sign=-1,topo_phase_sign=1,xy_crs='EPSG:32650',reference_height_m=h[0],geometry_epoch=0,range_looks=10,azimuth_looks=2,rslc_shape=(20,40),ifg_shape=(10,4))\n"
                         '        for k,z in '
                         "dict(dates=dates.astype('S10'),ifg_pairs=pairs,point_ids=np.arange(n),xy_m=xy[:n],radar_rows=rows[:n],radar_cols=cols[:n],node_model_flag=np.zeros(n,'u1'),node_parameters=np.column_stack((h[:n]-h[0],vel[:n]-vel[0])),node_parameter_covariance=np.zeros((n,2,2)),acquisition_phase_rad=phase,relative_ifg_phase_rad=relative,height_corrected_ifg_phase_rad=corrected,height_coefficient_rad_per_m=H[:n],velocity_coefficient_rad_per_mm_yr=vcoef,point_ifg_covariance_rad2=Q,temporal_redundancy=np.full(n,len(pairs)-len(dates)+1)).items(): "
                         'f.create_dataset(k,data=z)\n'
                         '    '
                         "c=APSConfig(1000.,.3,.01,3000.,neighbors=5,min_neighbors=3,min_observations=5,deformation_model='linear')\n"
                         '    correct_geodetic_aps(src,aps,config=c,budget=budget)\n'
                         '    '
                         "prepare_ds_support(p,rows[n:],cols[n:],xy[n:],support,xy_crs='EPSG:32650',range_looks=10,azimuth_looks=2,reference_epoch=ref,phase_aligned=True,phase_sign=1,max_ks=.2,max_mismatch_rad=.2,min_samples=8,min_support_fraction=.5,backend='python',tile_size=2,budget=budget)\n"
                         '    with h5py.File(support) as f: '
                         "np.testing.assert_array_equal(f['support_status'][:],[0,4]); assert "
                         "f['shp_count'][0]==20\n"
                         '    '
                         'cfg=ArcFitConfig(12,.5,30.,1.,15.,min_observations=8,min_coherence=.85,min_objective_gap=.01,max_seeds=40)\n'
                         '    '
                         'densify_geodetic(p,src,aps,support,out,config=cfg,max_anchor_distance_m=3000.,neighbors=5,min_anchors=2,budget=budget)\n'
                         '    with h5py.File(out) as f:\n'
                         "        assert f.attrs['ds_accepted_count']==1 and f['point_status'][n]==0 and "
                         "f['point_status'][n+1]==2\n"
                         '        '
                         "np.testing.assert_allclose(f['physical_parameters'][n],[h[n]-h[0],vel[n]-vel[0]],atol=3e-5)\n"
                         '        '
                         "np.testing.assert_allclose(f['aps_corrected_los_mm'][n],(vel[n]-vel[0])*day,atol=3e-5)\n"
                         '        '
                         "np.testing.assert_allclose(f['deformation_model_parameters_mm'][n,0],vel[n]-vel[0],atol=3e-5)\n"
                         "        assert np.isnan(f['aps_corrected_los_mm'][n+1]).all() and "
                         "f['integer_anchor_count'][n]>=2\n"
                         '    # Metadata mismatch must block reuse, even though axes still agree.\n'
                         "    p.source.rslc_tab.write_text('changed')\n"
                         "    with pytest.raises(ValueError,match='unchanged GAMMA'):\n"
                         '        '
                         "densify_geodetic(p,src,aps,support,tmp_path/'stale.h5',config=cfg,max_anchor_distance_m=3000.,budget=budget)\n"
                         '\n'
                         '\n'
                         'def test_application_new_profile_and_dependencies(tmp_path):\n'
                         '    from pystamps.workflows.application import '
                         'select_steps,task_args,DEPS,NETWORK,APS,SUPPORT,DENSIFY,_validate_research_argv\n'
                         "    assert select_steps('geodetic-psi')[-1]==APS\n"
                         "    assert select_steps('geodetic-psds')[-2:]==(SUPPORT,DENSIFY) and "
                         'DEPS[DENSIFY]==(NETWORK,APS,SUPPORT)\n'
                         '    '
                         "raw={'network_adjustment':{'output':'net.h5'},'geodetic_aps':{'output':'aps.h5'},'ds_support':{'input':'points.npz','output':'support.h5','method':'footprint_emi_ks','xy_crs':'EPSG:32650','range_looks':10,'azimuth_looks':2,'reference_epoch':0,'phase_aligned':True,'phase_sign':1,'max_ks':.2,'max_mismatch_rad':.3},'geodetic_densification':{'method':'integer_consensus_gls','output':'combined.h5','max_anchor_distance_m':3000.,'height_bound_m':12.,'height_step_m':.5,'velocity_bound_mm_yr':30.,'velocity_step_mm_yr':1.,'max_abs_node_height_m':15.},'adaptive_resources':{'work_mib':128}}\n"
                         "    argv,inputs,out=task_args(raw,SUPPORT,tmp_path,tmp_path,tmp_path/'gamma'); assert "
                         "argv[0]=='geodetic-support' and argv[argv.index('--estimator')+1]=='emi'; "
                         '_validate_research_argv(argv)\n'
                         "    argv,inputs,out=task_args(raw,DENSIFY,tmp_path,tmp_path,tmp_path/'gamma'); assert "
                         "argv[0]=='geodetic-densify' and inputs==[tmp_path/x for x in "
                         "('net.h5','aps.h5','support.h5')]; _validate_research_argv(argv)\n"
                         '\n'
                         '\n'
                         'def test_temporal_integer_loop_gate():\n'
                         '    from pystamps.estimation.correlated_network import TemporalProjector\n'
                         '    from pystamps.workflows.geodetic_densify import checked_temporal_solution\n'
                         '    pairs=np.array([[0,1],[1,2],[0,2]])\n'
                         '    p=TemporalProjector(pairs,np.eye(3),n_epochs=3,reference=0)\n'
                         '    '
                         'x,r,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.]),min_redundancy=1,max_rms_rad=.5)\n'
                         '    assert ok and dof==1 and rms<1e-12\n'
                         '    np.testing.assert_allclose(x,[0.,1.,3.])\n'
                         '    '
                         '_,_,dof,rms,ok=checked_temporal_solution(p,np.array([1.,2.,3.+2*np.pi]),min_redundancy=1,max_rms_rad=.5)\n'
                         '    assert not ok and rms>2.\n'}

def replace_once(src,old,new,path):
    if src.count(old)!=1: raise RuntimeError(f'{path}: expected one anchor: {old[:120]!r}, got {src.count(old)}')
    return src.replace(old,new,1)

def patch_application(src):
    path='pystamps/workflows/application.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,path)
    rep("APS = 'corrections.aps'\n", "APS = 'corrections.aps'\nSUPPORT = 'ds.support'\nDENSIFY = 'points.densify'\nfrom pystamps.workflows.geodetic_densify_cli import SUPPORT_OPTIONS,SUPPORT_REQUIRED,DENSIFY_OPTIONS,DENSIFY_REQUIRED\n")
    rep("'geodetic-psi': (GEODETIC, NETWORK, APS)}", "'geodetic-psi': (GEODETIC, NETWORK, APS),\n            'geodetic-psds': (GEODETIC, NETWORK, APS, SUPPORT, DENSIFY)}")
    rep('APS: (NETWORK,)}','APS: (NETWORK,), SUPPORT: (), DENSIFY: (NETWORK, APS, SUPPORT)}')
    rep("APS:'geodetic_aps'}","APS:'geodetic_aps', SUPPORT:'ds_support', DENSIFY:'geodetic_densification'}")
    rep("APS:'geodetic-aps'}","APS:'geodetic-aps', SUPPORT:'geodetic-support', DENSIFY:'geodetic-densify'}")
    rep("APS:('local_differential_kriging',)}","APS:('local_differential_kriging',), SUPPORT:('footprint_emi_ks','footprint_evd_ks'), DENSIFY:('integer_consensus_gls',)}")
    rep('    APS: APS_OPTIONS,','    APS: APS_OPTIONS,\n    SUPPORT: SUPPORT_OPTIONS,\n    DENSIFY: DENSIFY_OPTIONS,')
    rep('    APS: APS_REQUIRED,','    APS: APS_REQUIRED,\n    SUPPORT: SUPPORT_REQUIRED,\n    DENSIFY: DENSIFY_REQUIRED,')
    rep("'network_adjustment','geodetic_aps'}","'network_adjustment','geodetic_aps','ds_support','geodetic_densification'}")
    # DENSIFY has no external primary input; its actual three dependencies are included below.
    src=src.replace('(NETWORK,APS)', '(NETWORK,APS,DENSIFY)')
    rep("    if task in (NETWORK,APS,DENSIFY):\n        args=[COMMANDS[task],'--arcs' if task==NETWORK else '--network',str(input_path),'--output',str(output)]", "    if task==DENSIFY:\n        args=[COMMANDS[task],'--gamma-root',str(data),'--network',str(input_path),'--output',str(output)]\n    elif task in (NETWORK,APS):\n        args=[COMMANDS[task],'--arcs' if task==NETWORK else '--network',str(input_path),'--output',str(output)]")
    rep('    if task==FUSE:\n        for dep,flag in',"    if task==SUPPORT:\n        args.extend(('--estimator','emi' if opts['method']=='footprint_emi_ks' else 'evd'))\n    if task==DENSIFY:\n        for dep,flag in ((APS,'--aps'),(SUPPORT,'--support')):\n            p=task_output(raw,dep,work)\n            if p==output: raise ValueError('densification output must differ from dependency products')\n            args.extend((flag,str(p))); inputs.append(p)\n    if task==FUSE:\n        for dep,flag in")
    rep('(CONTROL,DS,FUSE,GEODETIC,NETWORK,APS) if t in required','(CONTROL,DS,FUSE,GEODETIC,NETWORK,APS,SUPPORT,DENSIFY) if t in required')
    # A direct dependency receipt alone is not sufficient after a grandparent config change.
    rep("        for task in tasks:\n            for dep in DEPS[task]:\n                if not receipt_matches(state.get(dep),signature(dep),specs[dep][2]):\n                    raise RuntimeError(f'{task} requires current {dep}; run that step first (or rerun the range)')", "        def require_current(dep):\n            for ancestor in DEPS[dep]: require_current(ancestor)\n            if not receipt_matches(state.get(dep),signature(dep),specs[dep][2]):\n                raise RuntimeError(f'workflow requires current {dep}; run that step first (or rerun the range)')\n        for task in tasks:\n            for dep in DEPS[task]: require_current(dep)")
    return src

def patch_adaptive(src):
    path='pystamps/workflows/adaptive_cli.py'
    src=replace_once(src,'    register_aps_commands(subparsers)\n','    register_aps_commands(subparsers)\n    from pystamps.workflows.geodetic_densify_cli import register_densify_commands\n    register_densify_commands(subparsers)\n',path)
    return replace_once(src,'def run_adaptive_command(args):\n',"def run_adaptive_command(args):\n    if args.command in ('geodetic-support','geodetic-densify'):\n        from pystamps.workflows.geodetic_densify_cli import run_densify_command\n        return run_densify_command(args)\n",path)

def patch_cli(src):
    return replace_once(src,'    if args.command in {"control-estimate", "ds-link", "geodetic-arcs", "geodetic-network", "geodetic-aps"}:','    if args.command in {"control-estimate", "ds-link", "geodetic-arcs", "geodetic-network", "geodetic-aps", "geodetic-support", "geodetic-densify"}:','pystamps/cli.py')

TEMPLATE='''# S04: DS phase linking over the full original SLC support of each DIFF cell.
# Input NPZ: rows, cols (zero-based multilook), xy_m, dates, ifg_pairs;
# optional amplitude_scale. Source RSLC phase corrections and sign must be verified.
ds_support:
  method: footprint_emi_ks         # footprint_emi_ks | footprint_evd_ks
  input: null
  output: research/geodetic_support.h5
  xy_crs: null
  range_looks: null
  azimuth_looks: null
  reference_epoch: null
  phase_aligned: false             # explicit common deterministic phase correction
  phase_sign: null                 # +1 or -1 maps S_slave conj(S_master) to DIFF
  max_ks: null
  max_mismatch_rad: null           # less than pi; per-IFG DIFF/link disagreement limit
  min_match_fraction: 0.75         # fraction of all IFGs
  min_samples: 8
  min_support_fraction: 0.5        # fraction of complete look footprint selected
  min_model_score: 0.7
  emi_regularization: 0.1
  backend: auto                    # auto | python | native KS kernel
  tile_size: 32                    # multilook cells per side; clipped by work_mib

# S04: joint PS-control + DS-assisted raw-DIFF densification. Consumes current
# network_adjustment, geodetic_aps and ds_support outputs. No independent NPZ.
geodetic_densification:
  method: integer_consensus_gls
  output: research/geodetic_psds.h5
  max_anchor_distance_m: null
  neighbors: 6
  min_anchors: 2
  min_consensus_fraction: 0.75
  min_temporal_redundancy: 1
  max_temporal_rms_rad: 0.6        # reject temporally inconsistent integer lifts
  max_fit_rms_rad: 2.0
  anchor_policy: unflagged         # unflagged | all_estimable
  height_bound_m: null             # target-anchor differential height search
  height_step_m: null
  velocity_bound_mm_yr: null       # target-anchor differential velocity search
  velocity_step_mm_yr: null
  max_abs_node_height_m: null      # physical bound on absolute residual height
  min_coherence: 0.75
  min_objective_gap: 9.0           # search diagnostic, not fix probability
  min_observations: 8
  max_seeds: 8
  max_iterations: 12
  max_condition: 10000.0
  max_grid_candidates: 100000
  scratch_dir: null
'''

def patch_yaml(src):
    src=src.replace('stamps-sbas | adaptive-psi | ds-link | hybrid-psds | geodetic-psi','stamps-sbas | adaptive-psi | ds-link | hybrid-psds | geodetic-psi | geodetic-psds')
    return src.rstrip()+'\n\n'+TEMPLATE

PATCHERS={'pystamps/workflows/application.py':patch_application,'pystamps/workflows/adaptive_cli.py':patch_adaptive,'pystamps/cli.py':patch_cli,'pystamps/data/production.yaml':patch_yaml}


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def dirty_paths():
    raw=subprocess.check_output(['git','status','--porcelain=v1','-z','--untracked-files=all'])
    paths=set()
    for entry in raw.decode().split('\0'):
        if not entry: continue
        if 'R' in entry[:2] or 'C' in entry[:2]: raise RuntimeError('unexpected staged rename/copy')
        paths.add(entry[3:])
    return paths


def migrate(root):
    writes=dict(FILES)
    for path,fn in PATCHERS.items(): writes[path]=fn((root/path).read_text(encoding='utf-8'))
    path='README.md'
    writes[path]=(root/path).read_text(encoding='utf-8').rstrip()+"\n\n## S04: common observation support and geodetic PS/DS densification\n\nThe research `geodetic-psds` profile extends the geodetic control/APS pipeline with `ds.support` and `points.densify`. See [S04 documentation](docs/V2_S04_PSDS.md).\n"
    allowed=set(PATCHERS)|{'pystamps/data/production.yaml','README.md'}
    for path,src in writes.items():
        if (root/path).exists() and path not in allowed: raise RuntimeError(f'refusing to overwrite {path}')
        if path.endswith('.py'): ast.parse(src,filename=path)
    # Preflight all replacements and syntax before writing any file.
    for path,src in writes.items():
        p=root/path; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(src.rstrip()+'\n',encoding='utf-8')
    print(f'[MIGRATED] {len(writes)} files',flush=True)
    return set(writes)


def run_logged(cmd,log,env):
    print('\n[RUN]', ' '.join(map(str,cmd)),flush=True)
    with log.open('w',encoding='utf-8') as out:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) as proc:
            for line in proc.stdout: print(line,end='',flush=True); out.write(line)
            code=proc.wait()
    if code: raise RuntimeError(f'command failed ({code}); log: {log}')


def main():
    import tempfile
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true',help='commit and push after available regression tests pass')
    ap.add_argument('--resume',action='store_true',help='retest changes left by this migration after failure')
    args=ap.parse_args()
    os.environ.update(GIT_PAGER='cat',PAGER='cat')
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE):
        raise RuntimeError(f'expected {BRANCH} at {BASE}')
    allowed=set(FILES)|set(PATCHERS)|{'pystamps/data/production.yaml','README.md'}
    dirty=dirty_paths()-{VERSION}
    if args.resume:
        if not (root/MARKER).is_file() or dirty-allowed or not allowed.issubset(dirty):
            raise RuntimeError(f'cannot resume: missing migration files or unrelated changes: {sorted(dirty-allowed)}')
        changed=dirty
    else:
        if dirty or git('diff','--cached','--name-only'):
            raise RuntimeError(f'clean tree and index required (except unstaged generated version): {sorted(dirty)}')
        changed=migrate(root)
    env=os.environ.copy(); env.update(PYSTAMPS_TEST_PYTHON=sys.executable,
        PYSTAMPS_REQUIRE_NATIVE_KS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    logs=root.parent/('pystamps-v2-s04-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s04.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s04-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psds}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-densify','--help'],logs/'geodetic-help.log',env)
    run_logged(['cargo','test','--release','--workspace','--','--test-threads=1'],logs/'rust.log',env)
    if env.get('PYSTAMPS_GOLDEN_ROOT'):
        run_logged(['cargo','test','--release','-p','pystamps-core','--lib','validation_stage1','--','--ignored','--test-threads=1'],logs/'golden.log',env)
    else: print('[BLOCKED] External Golden dataset not configured',flush=True)
    print('[BLOCKED] Real DePSI/GAMMA precision and performance equivalence not measured',flush=True)
    unexpected=dirty_paths()-changed-{VERSION}
    if unexpected: raise RuntimeError(f'unexpected changes: {sorted(unexpected)}')
    if git('diff','--name-only','--',*sorted(changed)):
        raise RuntimeError('migration files changed after staging; inspect before resume')
    run_logged(['git','diff','--cached','--check'],logs/'final-diff-check.log',env)
    print('[PASS] Available tests; logs:',logs,flush=True)
    if args.push:
        subprocess.run(['git','--no-pager','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','feat: align GAMMA DS observation support and add conditional geodetic densification'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] Scientific audit, independent validation and performance profiling; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
