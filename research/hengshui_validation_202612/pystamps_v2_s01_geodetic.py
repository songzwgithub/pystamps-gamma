#!/usr/bin/env python3
"""S01 migration: GAMMA physical geodetic arcs on b5d8d8d.

Adds a separate opt-in arc-estimation task. Does not change the audited
StaMPS production path, execute a real project or modify its data.
"""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import time

BASE='b5d8d8d'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S01_GEODETIC.md'
VERSION='pystamps/_version.py'

FILES = {'docs/V2_S01_GEODETIC.md': '# S01: physical GAMMA arc estimation\n'
                            '\n'
                            'Base: `b5d8d8d`. The audited StaMPS-SBAS production workflow, old control/DS/hybrid\n'
                            'profiles and Rust ABI are unchanged. The new `geodetic-psi` research profile\n'
                            'contains `arcs.estimate`. It writes a versioned arc product for S02 network\n'
                            'adaptation, not a displacement time series. Use the same `pystamps process`\n'
                            'configuration, plan, step selection, receipts, and explicit `--rerun` behavior.\n'
                            '\n'
                            '## DePSI comparison\n'
                            '\n'
                            "The reference is Van Leijen's geodetic PSI approach and the Python DePSI\n"
                            '`depsi/arc_estimation.py` (`periodogram`, `_periodogram_arc`, `_compute_dd`):\n'
                            'height/velocity model, complex-domain initial search, integer estimation and\n'
                            'phase-domain refinement. See '
                            'https://github.com/TUDelftGeodesy/DePSI/blob/main/depsi/arc_estimation.py .\n'
                            'The implementation here is independent: exact per-arc mean endpoint geometry\n'
                            'at the search stage, no free constant offset in directed differential IFGs,\n'
                            'multiple local peaks, full covariance GLS. It is not a port or equivalence claim.\n'
                            '\n'
                            '## Geometry and stochastic model\n'
                            '\n'
                            "GAMMA's existing `build_radar_geometry`, `calculate_candidate_geometry`,\n"
                            '`read_baseline_model` and `calculate_bperp_column` are reused. The multilook\n'
                            'pixel centre is mapped to the coextensive single-look radar grid; this is a\n'
                            'coordinate mapping, not a complex phase resampling. Only complete multilooks\n'
                            'with common origin are accepted. The reference acquisition for geometry is\n'
                            'explicit (default first RSLC). The spherical look geometry approximation is\n'
                            'inherited from the production path. Sign calibration and flat-earth/DEM\n'
                            'subtraction must be confirmed by the operator. LOS positive is toward radar.\n'
                            '\n'
                            'For each point and IFG, export `b = topo_sign*4*pi/lambda*Bperp/(R*sin(incidence))`\n'
                            '(rad/m), and `v = los_sign*4*pi/(1000*lambda)*dt_years` (rad/(mm/year)).\n'
                            'Arc v-u uses `mean(b_u,b_v)*(h_v-h_u) + v*(velocity_v-velocity_u)`. The exact\n'
                            'height contribution is `b_v*h_v - b_u*h_u`; the omitted term\n'
                            '`(b_v-b_u)*(h_v+h_u)/2` is bounded using declared `max_abs_node_height_m`.\n'
                            'Arcs exceeding `max_geometry_error_rad` on available observations are rejected.\n'
                            "Absolute endpoint coefficients are exported for S02's node-based model. A full\n"
                            'per-master orbit/terrain geometry and arbitrary crop offsets are not implemented.\n'
                            '\n'
                            'The assumed per-point IFG covariance is `D diag(epoch_sigma_rad^2) D.T +\n'
                            'diag(ifg_sigma_rad^2)`. The directed incidence matrix preserves negative\n'
                            'covariance for opposite shared endpoints. Independent equal-noise spatial\n'
                            'endpoints give marginal arc covariance `2Q`. Cross-arc covariance from shared\n'
                            'nodes must be considered in network adjustment; no independent-arc precision\n'
                            'claim. Input sigmas are assumptions or calibrated values supplied by the user,\n'
                            'not estimated by this algorithm. Optional aligned sigma vectors in the NPZ\n'
                            'override scalar YAML values. Missing/zero complex samples are excluded per\n'
                            'arc, and missing-pattern Cholesky factors are cached within a bounded LRU.\n'
                            '\n'
                            '## Estimation and output\n'
                            '\n'
                            'Search a symmetric, explicitly bounded height and velocity grid using separable\n'
                            'complex products and diagonal inverse-variance weighted cosine. Search all\n'
                            'coarse grid points, identify local maxima, and refine up to `max_seeds` distinct\n'
                            'peaks with iterative integer rounding and full covariance GLS; compare\n'
                            'converged distinct integer hypotheses by Mahalanobis objective. Reject low\n'
                            'fixed-datum weighted mean cosine (the `min_coherence` setting), ill-conditioning, '
                            'geometric mismatch, boundary solutions and\n'
                            'insufficient separation of tested hypotheses. `arc_objective_gap=NaN` means\n'
                            'no second converged hypothesis was tested; acceptance is local, not global\n'
                            'integer certification. `arc_candidate_peaks` and `arc_tested_hypotheses` expose\n'
                            'search coverage. Parameter covariance is conditional on fixed integers and\n'
                            'assumed observation covariance, excludes APS and geometry error, and is NaN at\n'
                            'active bounds. No MHT or independent statistical validation is implied.\n'
                            '\n'
                            'Input NPZ contains only scatterer metadata: `rows`, `cols` (zero-based multilook\n'
                            'DIFF pixel coordinates), `xy_m` (projected metric coordinates), `quality`\n'
                            '(higher is better), `dates` (ISO acquisition order), `ifg_pairs` (zero-based\n'
                            'ordered directed pairs). No external design or candidate grid required. S01\n'
                            'still requires candidate metadata; automatic quality/STM discovery is S03.\n'
                            '\n'
                            'Example (illustrative settings, signs and scales must be verified per project):\n'
                            '\n'
                            '```yaml\n'
                            'application: {workflow: geodetic-psi}\n'
                            'paths: {work_dir: ./geodetic_work, data_dir: /path/to/gamma}\n'
                            'geodetic:\n'
                            '  input: points.npz\n'
                            '  xy_crs: EPSG:32650\n'
                            '  phase_geometry_confirmed: true\n'
                            '  topo_sign: 1\n'
                            '  los_sign: -1\n'
                            '  cell_m: 1000\n'
                            '  max_arc_m: 3000\n'
                            '  reference_point_id: 0\n'
                            '  epoch_sigma_rad: 0.15\n'
                            '  ifg_sigma_rad: 0.1\n'
                            '  height_bound_m: 20\n'
                            '  height_step_m: 1\n'
                            '  velocity_bound_mm_yr: 100\n'
                            '  velocity_step_mm_yr: 2\n'
                            '  max_abs_node_height_m: 20\n'
                            '```\n'
                            '\n'
                            '```sh\n'
                            'pystamps process pystamps.yaml --plan\n'
                            'pystamps process pystamps.yaml --dostep arcs.estimate\n'
                            'pystamps geodetic-arcs --help\n'
                            '```\n'
                            '\n'
                            'Output `research/geodetic_arcs.h5` contains node coordinates, geometry, IFG\n'
                            'covariance, raw node phase, arc parameters, conditional covariance, integers,\n'
                            'validity, unwrapped arc phase, model residuals and status codes, plus input\n'
                            'signs and estimation settings. Raw node histories/height coefficients use\n'
                            'scratch memmaps, arc fits are written in blocks, grid search uses separable\n'
                            'BLAS products; the per-arc outer loop is serial in S01. Existing Rust production\n'
                            'kernels are untouched. The budget estimates arrays, not total process RSS.\n'
                            '\n'
                            '## Remaining gates\n'
                            '\n'
                            'S02: network redundancy and MHT, cross-arc covariance, exact joint node model,\n'
                            'spatial/temporal integer adaptation. S03: quality selection, corrected\n'
                            'single-/multi-look PS/DS observations, EMI, APS and corrected displacement.\n'
                            'S04: scalable native kernels, real DePSI/StaMPS/geodetic validation. Do not\n'
                            'promote this arc-only profile to a production displacement workflow.\n',
 'pystamps/estimation/stochastic.py': '"""IFG covariance from explicit acquisition and independent IFG noise '
                                      'terms."""\n'
                                      'from __future__ import annotations\n'
                                      'from collections import OrderedDict\n'
                                      'import numpy as np\n'
                                      'from scipy.linalg import cholesky, solve_triangular\n'
                                      '\n'
                                      '\n'
                                      'def _sigmas(values,n,name,allow_zero=False):\n'
                                      '    a=np.asarray(values,dtype=float)\n'
                                      '    if a.ndim==0: a=np.full(n,float(a))\n'
                                      '    if a.shape!=(n,) or not np.isfinite(a).all() or np.any(a<0 if '
                                      'allow_zero else a<=0):\n'
                                      "        raise ValueError(f'{name} must be a scalar or aligned finite sigma "
                                      "vector')\n"
                                      '    return a\n'
                                      '\n'
                                      '\n'
                                      'def ifg_covariance(n_epochs,pairs,epoch_sigma_rad,ifg_sigma_rad):\n'
                                      '    """Per-point Q = D diag(sigma_epoch^2) D^T + diag(sigma_ifg^2).\n'
                                      '\n'
                                      '    This is an assumed noise model, not an empirical estimate of APS. An\n'
                                      '    independent positive IFG component ensures positive definiteness on a\n'
                                      '    redundant temporal graph. Two equal independent endpoints yield 2*Q.\n'
                                      '    Arcs sharing endpoints remain correlated and S02 must account for '
                                      'that.\n'
                                      '    """\n'
                                      '    from pystamps.network.adjustment import incidence_matrix\n'
                                      '    D=incidence_matrix(n_epochs,pairs)\n'
                                      "    se=_sigmas(epoch_sigma_rad,n_epochs,'epoch sigma',True)\n"
                                      "    si=_sigmas(ifg_sigma_rad,D.shape[0],'IFG sigma')\n"
                                      '    q=(D.multiply(se[None,:]**2)@D.T).toarray()\n'
                                      '    q.flat[::len(q)+1]+=si**2\n'
                                      '    return q,se,si\n'
                                      '\n'
                                      '\n'
                                      'class MaskWhitening:\n'
                                      '    """Bounded LRU for observation-mask-specific covariance factors."""\n'
                                      '    def __init__(self,covariance,*,max_bytes=32*1024**2):\n'
                                      '        self.q=np.asarray(covariance,dtype=float)\n'
                                      '        if self.q.ndim!=2 or self.q.shape[0]!=self.q.shape[1] or not '
                                      'np.isfinite(self.q).all() or not '
                                      'np.allclose(self.q,self.q.T,rtol=1e-10,atol=1e-12):\n'
                                      "            raise ValueError('finite symmetric covariance required')\n"
                                      "        if max_bytes<8*self.q.size: raise MemoryError('whitening cache too "
                                      "small for one full factor')\n"
                                      '        self.max_bytes=int(max_bytes); self.cache=OrderedDict(); '
                                      'self.bytes=0\n'
                                      '\n'
                                      '    def factor(self,valid):\n'
                                      '        valid=np.asarray(valid,dtype=bool)\n'
                                      '        if valid.shape!=(len(self.q),) or not valid.any(): raise '
                                      "ValueError('invalid observation mask')\n"
                                      '        key=np.packbits(valid).tobytes()\n'
                                      '        if key in self.cache:\n'
                                      '            self.cache.move_to_end(key); return self.cache[key]\n'
                                      '        i=np.flatnonzero(valid); C=self.q[np.ix_(i,i)]\n'
                                      '        L=cholesky(C,lower=True,check_finite=False)\n'
                                      '        diag=1/np.diag(C); value=(L,diag/diag.sum())\n'
                                      '        size=L.nbytes+value[1].nbytes+len(key)+128\n'
                                      '        while self.cache and self.bytes+size>self.max_bytes:\n'
                                      '            k,(old,w)=self.cache.popitem(last=False); '
                                      'self.bytes-=old.nbytes+w.nbytes+len(k)+128\n'
                                      '        if size<=self.max_bytes:\n'
                                      '            self.cache[key]=value; self.bytes+=size\n'
                                      '        return value\n'
                                      '\n'
                                      '\n'
                                      'def whiten(L,A):\n'
                                      '    return solve_triangular(L,A,lower=True,check_finite=False)\n',
 'pystamps/io/gamma/geodetic_geometry.py': '"""Physical GAMMA geometry for multi-look differential phase '
                                           'observations.\n'
                                           '\n'
                                           'Reuse the production TCN baseline and radar-centre geometry '
                                           'functions. Signs\n'
                                           'are explicit; a common co-registered radar origin is a precondition. '
                                           'Do not\n'
                                           'resample raw wrapped phase or identify a multilooked phase with one '
                                           'SLC pixel.\n'
                                           '"""\n'
                                           'from __future__ import annotations\n'
                                           'from dataclasses import dataclass\n'
                                           'import numpy as np\n'
                                           '\n'
                                           '@dataclass(frozen=True, slots=True)\n'
                                           'class MultilookGrid:\n'
                                           '    slc_shape: tuple[int, int]\n'
                                           '    ifg_shape: tuple[int, int]\n'
                                           '    range_looks: int\n'
                                           '    azimuth_looks: int\n'
                                           '\n'
                                           '    def __post_init__(self):\n'
                                           '        for source, target, looks in zip(self.slc_shape, '
                                           'self.ifg_shape,\n'
                                           '                                         (self.azimuth_looks, '
                                           'self.range_looks)):\n'
                                           '            if type(looks) is not int or looks < 1 or source < 1 or '
                                           'target < 1:\n'
                                           "                raise ValueError('positive radar sizes and integer "
                                           "looks required')\n"
                                           '            # Accept complete looks only; a partial last cell has a '
                                           'different support.\n'
                                           '            if target != source // looks:\n'
                                           "                raise ValueError('DIFF must represent complete looks "
                                           "on the declared coextensive RSLC grid')\n"
                                           '\n'
                                           '    def centers(self, rows, cols):\n'
                                           '        r, c = np.asarray(rows), np.asarray(cols)\n'
                                           '        if r.ndim != 1 or r.shape != c.shape or r.dtype.kind not in '
                                           "'iu' or c.dtype.kind not in 'iu':\n"
                                           "            raise ValueError('aligned integer multilook coordinates "
                                           "required')\n"
                                           '        if np.any(r < 0) or np.any(c < 0) or np.any(r >= '
                                           'self.ifg_shape[0]) or np.any(c >= self.ifg_shape[1]):\n'
                                           "            raise ValueError('point outside multilook radar grid')\n"
                                           '        return '
                                           '(r.astype(float)*self.azimuth_looks+(self.azimuth_looks-1)/2,\n'
                                           '                '
                                           'c.astype(float)*self.range_looks+(self.range_looks-1)/2)\n'
                                           '\n'
                                           '    def bounds(self, row, col):\n'
                                           '        self.centers(np.asarray([row]), np.asarray([col]))\n'
                                           '        return (row*self.azimuth_looks, (row+1)*self.azimuth_looks,\n'
                                           '                col*self.range_looks, (col+1)*self.range_looks)\n'
                                           '\n'
                                           '\n'
                                           'def height_phase_coefficient(bperp_m, slant_range_m, incidence_rad, '
                                           'wavelength_m, *, sign):\n'
                                           '    if sign not in (-1, 1) or not np.isfinite(wavelength_m) or '
                                           'wavelength_m <= 0:\n'
                                           "        raise ValueError('explicit topographic phase sign and "
                                           "positive wavelength required')\n"
                                           '    b = np.asarray(bperp_m, dtype=float)\n'
                                           '    r = np.asarray(slant_range_m, dtype=float)\n'
                                           '    inc = np.asarray(incidence_rad, dtype=float)\n'
                                           '    if not np.isfinite(b).all() or not np.isfinite(r).all() or not '
                                           'np.isfinite(inc).all() or np.any(r<=0) or '
                                           'np.any((inc<=0)|(inc>=np.pi/2)):\n'
                                           "        raise ValueError('invalid physical radar geometry')\n"
                                           '    return sign*(4*np.pi/wavelength_m)*b/(r*np.sin(inc))\n'
                                           '\n'
                                           '\n'
                                           'def velocity_phase_coefficient(dates, pairs, wavelength_m, *, sign):\n'
                                           '    """Radians per mm/year of positive-toward-radar LOS velocity."""\n'
                                           "    day = np.asarray(dates, dtype='datetime64[D]'); e = "
                                           'np.asarray(pairs)\n'
                                           '    if day.ndim != 1 or np.isnat(day).any() or len(np.unique(day)) != '
                                           'len(day):\n'
                                           "        raise ValueError('unique acquisition dates required')\n"
                                           "    if e.ndim != 2 or e.shape[1] != 2 or e.dtype.kind not in 'iu' or "
                                           'not len(e) or e.min()<0 or e.max()>=len(day) or '
                                           'np.any(e[:,0]==e[:,1]):\n'
                                           "        raise ValueError('invalid directed IFG pairs')\n"
                                           '    if sign not in (-1,1) or not np.isfinite(wavelength_m) or '
                                           'wavelength_m<=0:\n'
                                           "        raise ValueError('explicit LOS phase sign and positive "
                                           "wavelength required')\n"
                                           '    dt=(day[e[:,1]]-day[e[:,0]]).astype(np.int64)/365.2425\n'
                                           '    return sign*4*np.pi/(1000*wavelength_m)*dt\n'
                                           '\n'
                                           '\n'
                                           '@dataclass(frozen=True, slots=True)\n'
                                           'class GammaArcGeometry:\n'
                                           '    radar: object\n'
                                           '    grid: MultilookGrid\n'
                                           '    points: object\n'
                                           '    baselines: tuple\n'
                                           '    velocity_rad_per_mm_yr: np.ndarray\n'
                                           '    topo_sign: int\n'
                                           '    los_sign: int\n'
                                           '    geometry_epoch: int\n'
                                           '\n'
                                           '    @classmethod\n'
                                           '    def from_project(cls, project, rows, cols, *, geometry_epoch=0, '
                                           'range_looks=None,\n'
                                           '                     azimuth_looks=None, topo_sign, los_sign, '
                                           'phase_geometry_confirmed):\n'
                                           '        if phase_geometry_confirmed is not True:\n'
                                           "            raise ValueError('confirm DIFF flat-earth/DEM "
                                           "subtraction, TCN orientation and common RSLC/DIFF origin')\n"
                                           '        from pystamps.prep.gamma_geometry import '
                                           '(build_radar_geometry, calculate_candidate_geometry,\n'
                                           '                                                  '
                                           'read_baseline_model)\n'
                                           '        src=project.source\n'
                                           '        if not 0<=geometry_epoch<len(src.acquisitions): raise '
                                           "ValueError('invalid geometry acquisition index')\n"
                                           '        acq=src.acquisitions[geometry_epoch]\n'
                                           '        if src.width is None or src.length is None: raise '
                                           "ValueError('GAMMA DIFF dimensions unknown')\n"
                                           '        '
                                           'radar=build_radar_geometry(acq.par,multilook_width=src.width,multilook_length=src.length,\n'
                                           '                  '
                                           'mli_parameter_file=acq.mli_par,range_looks=range_looks,azimuth_looks=azimuth_looks)\n'
                                           '        '
                                           'grid=MultilookGrid((radar.rslc_length,radar.rslc_width),(src.length,src.width),\n'
                                           '                            radar.range_looks,radar.azimuth_looks)\n'
                                           '        rr,cc=grid.centers(rows,cols)\n'
                                           '        points=calculate_candidate_geometry(rows,cols,radar)\n'
                                           '        if not np.allclose(points.azimuth_original,rr) or not '
                                           'np.allclose(points.range_original,cc):\n'
                                           "            raise ValueError('inconsistent radar centre mapping')\n"
                                           '        if not np.isfinite(radar.prf) or radar.prf<=0: raise '
                                           "ValueError('invalid radar PRF')\n"
                                           '        # Validate denominator and signs even before the first '
                                           'baseline is read.\n'
                                           '        '
                                           'height_phase_coefficient(np.zeros_like(rr),points.slant_range,points.incidence_angle,radar.wavelength,sign=topo_sign)\n'
                                           '        baselines=tuple(read_baseline_model(i.base) for i in '
                                           'src.interferograms)\n'
                                           '        '
                                           'v=velocity_phase_coefficient(project.network.acquisitions.dates,project.network.pairs,radar.wavelength,sign=los_sign)\n'
                                           '        return '
                                           'cls(radar,grid,points,baselines,v,topo_sign,los_sign,geometry_epoch)\n'
                                           '\n'
                                           '    def height_column(self, index):\n'
                                           '        from pystamps.prep.gamma_geometry import '
                                           'calculate_bperp_column\n'
                                           '        '
                                           'b=calculate_bperp_column(self.points,self.radar,self.baselines[index])\n'
                                           '        return '
                                           'height_phase_coefficient(b,self.points.slant_range,self.points.incidence_angle,\n'
                                           '                                        '
                                           'self.radar.wavelength,sign=self.topo_sign)\n',
 'pystamps/phase/geodetic_arc.py': '"""Per-arc physical periodogram, multiple integer hypotheses and GLS '
                                   'refinement.\n'
                                   '\n'
                                   'Directed differential interferograms have a fixed zero phase model offset.\n'
                                   'Search a bounded height/LOS-velocity grid using a diagonal circular score,\n'
                                   'then compare distinct locally converged integer hypotheses using full GLS.\n'
                                   'This is not a globally certified integer least-squares or MHT solution.\n'
                                   '"""\n'
                                   'from __future__ import annotations\n'
                                   'from dataclasses import dataclass\n'
                                   'import numpy as np\n'
                                   'from scipy.ndimage import maximum_filter\n'
                                   'from scipy.optimize import lsq_linear\n'
                                   'from pystamps.estimation.stochastic import whiten\n'
                                   '\n'
                                   'MISSING_INTEGER=np.iinfo(np.int32).min\n'
                                   "STATUS={0:'accepted',1:'too few observations',2:'rank/condition "
                                   "failure',3:'geometry approximation exceeds limit',4:'no converged integer "
                                   "hypothesis',5:'low fixed-datum circular fit',6:'ambiguous tested "
                                   "hypotheses',7:'parameter at search bound'}\n"
                                   '\n'
                                   '@dataclass(frozen=True,slots=True)\n'
                                   'class ArcFitConfig:\n'
                                   '    height_bound_m: float\n'
                                   '    height_step_m: float\n'
                                   '    velocity_bound_mm_yr: float\n'
                                   '    velocity_step_mm_yr: float\n'
                                   '    max_abs_node_height_m: float\n'
                                   '    max_geometry_error_rad: float=0.3\n'
                                   '    min_coherence: float=0.75\n'
                                   '    min_objective_gap: float=9.0\n'
                                   '    min_observations: int=8\n'
                                   '    max_seeds: int=8\n'
                                   '    max_iterations: int=12\n'
                                   '    max_condition: float=1e4\n'
                                   '    max_grid_candidates: int=100_000\n'
                                   '\n'
                                   '    def __post_init__(self):\n'
                                   '        for v in '
                                   '(self.height_bound_m,self.height_step_m,self.velocity_bound_mm_yr,self.velocity_step_mm_yr,self.max_abs_node_height_m,self.max_geometry_error_rad,self.max_condition):\n'
                                   "            if not np.isfinite(v) or v<=0: raise ValueError('positive finite "
                                   "arc search bounds, steps and geometry limit required')\n"
                                   '        if not np.isfinite(self.min_objective_gap) or '
                                   'self.min_objective_gap<0 or not 0<=self.min_coherence<=1:\n'
                                   "            raise ValueError('invalid arc quality limits')\n"
                                   '        if any(type(x) is not int for x in '
                                   '(self.min_observations,self.max_seeds,self.max_iterations,self.max_grid_candidates)) '
                                   'or self.min_observations<3 or self.max_seeds<2 or '
                                   'min(self.max_iterations,self.max_grid_candidates)<1:\n'
                                   "            raise ValueError('invalid integer search controls')\n"
                                   '        self.grid_sizes()\n'
                                   '\n'
                                   '    def grid_sizes(self):\n'
                                   '        sizes=[]\n'
                                   '        for bound,step in '
                                   '((self.height_bound_m,self.height_step_m),(self.velocity_bound_mm_yr,self.velocity_step_mm_yr)):\n'
                                   '            ratio=bound/step\n'
                                   '            if not np.isfinite(ratio) or ratio>self.max_grid_candidates: '
                                   "raise ValueError('candidate grid exceeds cap')\n"
                                   '            sizes.append(2*max(1,int(np.ceil(ratio)))+1)\n'
                                   '        if sizes[0]*sizes[1]>self.max_grid_candidates: raise '
                                   "ValueError('candidate grid exceeds cap')\n"
                                   '        return tuple(sizes)\n'
                                   '\n'
                                   '    def axes(self):\n'
                                   '        h,v=self.grid_sizes()\n'
                                   '        return '
                                   'np.linspace(-self.height_bound_m,self.height_bound_m,h),np.linspace(-self.velocity_bound_mm_yr,self.velocity_bound_mm_yr,v)\n'
                                   '\n'
                                   '@dataclass(frozen=True,slots=True)\n'
                                   'class GeodeticArcFit:\n'
                                   '    parameters: np.ndarray\n'
                                   '    covariance: np.ndarray\n'
                                   '    integers: np.ndarray\n'
                                   '    unwrapped: np.ndarray\n'
                                   '    residual: np.ndarray\n'
                                   '    valid: np.ndarray\n'
                                   '    status: int\n'
                                   '    coherence: float\n'
                                   '    model_score: float\n'
                                   '    objective: float\n'
                                   '    objective_gap: float\n'
                                   '    tested_hypotheses: int\n'
                                   '    candidate_peaks: int\n'
                                   '    geometry_error_bound_rad: float\n'
                                   '    condition: float\n'
                                   '    dof: int\n'
                                   '\n'
                                   '\n'
                                   'def fit_geodetic_arc(wrapped, height_u, height_v, velocity, whitening, '
                                   'config, *, work_bytes=64*1024**2):\n'
                                   '    y=np.asarray(wrapped,dtype=float); hu=np.asarray(height_u,dtype=float); '
                                   'hv=np.asarray(height_v,dtype=float); v=np.asarray(velocity,dtype=float)\n'
                                   '    if y.ndim!=1 or any(x.shape!=y.shape for x in (hu,hv,v)) or not '
                                   'np.isfinite(hu).all() or not np.isfinite(hv).all() or not '
                                   'np.isfinite(v).all():\n'
                                   "        raise ValueError('aligned phase and finite geometry vectors "
                                   "required')\n"
                                   '    valid=np.isfinite(y)\n'
                                   "    if np.any(np.abs(y[valid])>np.pi+1e-6): raise ValueError('wrapped phase "
                                   "outside [-pi,pi]')\n"
                                   '    n=int(valid.sum()); dof=n-2\n'
                                   '    k_out=np.full(len(y),MISSING_INTEGER,dtype=np.int32); '
                                   'unwrapped=np.full(len(y),np.nan); residual=unwrapped.copy()\n'
                                   '    nan_params=np.full(2,np.nan); nan_cov=np.full((2,2),np.nan)\n'
                                   '    '
                                   'bound=float(np.max(np.abs(hv[valid]-hu[valid]))*config.max_abs_node_height_m) '
                                   'if n else np.nan\n'
                                   '    condition=np.nan\n'
                                   '    def failed(code):\n'
                                   '        return '
                                   'GeodeticArcFit(nan_params,nan_cov,k_out,unwrapped,residual,valid,code,np.nan,np.nan,np.nan,np.nan,0,0,bound,condition,max(0,dof))\n'
                                   '    if n<config.min_observations: return failed(1)\n'
                                   '    if bound>config.max_geometry_error_rad: return failed(3)\n'
                                   '    # b_v h_v - b_u h_u = mean(b)*(h_v-h_u) + (b_v-b_u)*mean(h).\n'
                                   '    # Bound the neglected second term, and export both original node '
                                   'coefficients.\n'
                                   '    A=np.column_stack(((hu[valid]+hv[valid])*0.5,v[valid])); phi=y[valid]\n'
                                   '    L,w=whitening.factor(valid); Aw=whiten(L,A)\n'
                                   '    scale=np.linalg.norm(Aw,axis=0)\n'
                                   '    if np.any(scale<=np.finfo(float).tiny): return failed(2)\n'
                                   '    U,s,Vt=np.linalg.svd(Aw/scale,full_matrices=False)\n'
                                   '    condition=float(s[0]/s[-1]) if s[-1]>0 else np.inf\n'
                                   '    if not np.isfinite(condition) or condition>config.max_condition: return '
                                   'failed(2)\n'
                                   '    pinv=(Vt.T/s)@U.T/scale[:,None]\n'
                                   '    Q=(pinv@pinv.T)\n'
                                   '    h,vel=config.axes(); nh,nv=len(h),len(vel)\n'
                                   '    # Separable exact per-arc grid: O(nh*nv*n), without a 3-D candidate '
                                   'tensor.\n'
                                   '    need=128*(nh*n+n*nv+nh*nv)+64*n*n\n'
                                   "    if need>work_bytes: raise MemoryError('per-arc grid/GLS scratch exceeds "
                                   "working budget')\n"
                                   '    lhs=np.exp(-1j*h[:,None]*A[None,:,0])*(w*np.exp(1j*phi))[None,:]\n'
                                   '    rhs=np.exp(-1j*A[:,1,None]*vel[None,:])\n'
                                   '    score=(lhs@rhs).real\n'
                                   '    # Distinct local maxima, with stable tie-breaking. Keep the number of\n'
                                   '    # detected peaks so a capped search is visible in the product.\n'
                                   "    peaks=np.flatnonzero(score==maximum_filter(score,size=3,mode='nearest'))\n"
                                   "    order=peaks[np.argsort(-score.ravel()[peaks],kind='stable')]\n"
                                   '    del lhs,rhs,score\n'
                                   '    limits=np.array([config.height_bound_m,config.velocity_bound_mm_yr]); '
                                   'cycle=2*np.pi\n'
                                   '    solutions={}\n'
                                   '    for flat in order[:config.max_seeds]:\n'
                                   '        i,j=np.unravel_index(flat,(nh,nv)); p=np.array([h[i],vel[j]])\n'
                                   '        seen=set()\n'
                                   '        for _ in range(config.max_iterations):\n'
                                   '            k_float=np.rint((A@p-phi)/cycle)\n'
                                   '            if np.any(np.abs(k_float)>=np.iinfo(np.int32).max): raise '
                                   "OverflowError('arc integers exceed int32')\n"
                                   '            k=k_float.astype(np.int32); key=k.tobytes()\n'
                                   '            if key in seen: break\n'
                                   '            seen.add(key)\n'
                                   '            obs=phi+cycle*k; yw=whiten(L,obs); pnew=pinv@yw\n'
                                   '            if np.any(np.abs(pnew)>limits):\n'
                                   '                fit=lsq_linear(Aw,yw,bounds=(-limits,limits),tol=1e-10)\n'
                                   '                if not fit.success: break\n'
                                   '                pnew=fit.x\n'
                                   '            if np.array_equal(np.rint((A@pnew-phi)/cycle),k):\n'
                                   '                rw=yw-Aw@pnew; obj=float(rw@rw)\n'
                                   '                r=obs-A@pnew\n'
                                   '                coh=float(np.abs(np.sum(w*np.exp(1j*r))))\n'
                                   '                # same integer hypothesis may be reached from several grid '
                                   'peaks\n'
                                   '                old=solutions.get(key)\n'
                                   '                if old is None or obj<old[0]: '
                                   'solutions[key]=(obj,pnew,k,obs,r,coh)\n'
                                   '                break\n'
                                   '            p=pnew\n'
                                   '    if not solutions:\n'
                                   '        return '
                                   'GeodeticArcFit(nan_params,nan_cov,k_out,unwrapped,residual,valid,4,np.nan,np.nan,np.nan,np.nan,0,len(peaks),bound,condition,dof)\n'
                                   '    ranked=sorted(solutions.values(),key=lambda z:z[0]); '
                                   'obj,p,k,obs,r,coh=ranked[0]\n'
                                   '    gap=float(ranked[1][0]-obj) if len(ranked)>1 else np.nan\n'
                                   '    at_bound=np.any(np.isclose(np.abs(p),limits,rtol=1e-8,atol=1e-10))\n'
                                   '    model_score=float(np.sum(w*np.cos(r)))\n'
                                   '    status=7 if at_bound else (5 if model_score<config.min_coherence else (6 '
                                   'if np.isfinite(gap) and gap<config.min_objective_gap else 0))\n'
                                   '    # Covariance is conditional on fixed integers and unconstrained interior '
                                   'GLS.\n'
                                   '    # At a bound, the unconstrained covariance is not an uncertainty '
                                   'certificate.\n'
                                   '    if at_bound: Q=nan_cov\n'
                                   '    k_out[valid]=k; unwrapped[valid]=obs; residual[valid]=r\n'
                                   '    return '
                                   'GeodeticArcFit(p,Q,k_out,unwrapped,residual,valid,status,coh,model_score,obj,gap,len(ranked),len(peaks),bound,condition,dof)\n',
 'pystamps/workflows/geodetic_arcs.py': '"""S01: GAMMA-native control arc observation and estimation product.\n'
                                        '\n'
                                        'Produces a versioned arc table for the subsequent network-adjustment '
                                        'stage.\n'
                                        'The point and arc tables use the original multilook DIFF observation '
                                        'grid.\n'
                                        'No displacement or corrected time series is published by this step.\n'
                                        '"""\n'
                                        'from __future__ import annotations\n'
                                        'from dataclasses import asdict\n'
                                        'import os\n'
                                        'from pathlib import Path\n'
                                        'import shutil\n'
                                        'import tempfile\n'
                                        'import h5py\n'
                                        'import numpy as np\n'
                                        'from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                                        'from pystamps.estimation.stochastic import ifg_covariance, '
                                        'MaskWhitening\n'
                                        'from pystamps.phase.geodetic_arc import ArcFitConfig, fit_geodetic_arc, '
                                        'MISSING_INTEGER, STATUS\n'
                                        'from pystamps.network.control import build_control_network\n'
                                        'from pystamps.runtime.resources import ResourceBudget\n'
                                        '\n'
                                        '\n'
                                        'def estimate_gamma_geodetic_arcs(project, rows, cols, xy_m, quality, '
                                        'output, *,\n'
                                        '         config: ArcFitConfig, cell_m, reference_point_id, max_arc_m,\n'
                                        '         topo_sign, los_sign, phase_geometry_confirmed, epoch_sigma_rad, '
                                        'ifg_sigma_rad,\n'
                                        '         xy_crs, geometry_epoch=0, range_looks=None, '
                                        'azimuth_looks=None,\n'
                                        '         neighbors=6, per_cell=4, min_quality=0., budget=None, '
                                        'scratch_dir=None):\n'
                                        '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                        '    rows=np.asarray(rows); cols=np.asarray(cols); '
                                        'xy=np.asarray(xy_m,dtype=float); '
                                        'quality=np.asarray(quality,dtype=float)\n'
                                        '    n=len(xy)\n'
                                        '    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in '
                                        "'iu' or cols.dtype.kind not in 'iu':\n"
                                        "        raise ValueError('aligned integer multilook radar coordinates "
                                        "required')\n"
                                        '    if not isinstance(xy_crs,str) or not xy_crs.strip(): raise '
                                        "ValueError('explicit projected metric coordinate system required')\n"
                                        '    if not np.isfinite(max_arc_m) or max_arc_m<=0: raise '
                                        "ValueError('finite positive physical arc length limit required')\n"
                                        '    if type(reference_point_id) is not int or not '
                                        "0<=reference_point_id<n: raise ValueError('explicit original point "
                                        "reference index required')\n"
                                        "    if phase_geometry_confirmed is not True: raise ValueError('phase "
                                        "geometry confirmation is required')\n"
                                        '    output=Path(output).expanduser().resolve()\n'
                                        '    if output.exists(): raise FileExistsError(output)\n'
                                        '    if not output.parent.is_dir(): raise '
                                        'FileNotFoundError(output.parent)\n'
                                        '    scratch=Path(scratch_dir).expanduser().resolve() if scratch_dir else '
                                        'None\n'
                                        '    if scratch is not None and not scratch.is_dir(): raise '
                                        'FileNotFoundError(scratch)\n'
                                        '    dates=project.network.acquisitions.dates; '
                                        'pairs=project.network.pairs; t=len(pairs)\n'
                                        "    if t<config.min_observations: raise ValueError('project has fewer "
                                        "IFGs than required observations per arc')\n"
                                        '    # Build sparse graph once; S02 owns rejection/reconnection and final '
                                        'datum.\n'
                                        '    '
                                        'net=build_control_network(xy,quality,cell_m=cell_m,per_cell=per_cell,min_quality=min_quality,\n'
                                        '          neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)\n'
                                        '    ids=net.point_ids; nr=len(ids); m=len(net.edges)\n'
                                        "    if not np.any(ids==reference_point_id): raise ValueError('reference "
                                        "point not selected; adjust quality/cell selection')\n"
                                        "    if m==0: raise ValueError('no arcs within declared radius')\n"
                                        '    if '
                                        'len(np.unique(np.column_stack((rows[ids],cols[ids])),axis=0))!=nr:\n'
                                        "        raise ValueError('duplicate control radar positions')\n"
                                        '    '
                                        'geometry=GammaArcGeometry.from_project(project,rows[ids],cols[ids],geometry_epoch=geometry_epoch,\n'
                                        '        '
                                        'range_looks=range_looks,azimuth_looks=azimuth_looks,topo_sign=topo_sign,los_sign=los_sign,\n'
                                        '        phase_geometry_confirmed=phase_geometry_confirmed)\n'
                                        '    nh,nv=config.grid_sizes()\n'
                                        '    # Reserve geometry, covariance, mask cache and estimated grid/GLS '
                                        'scratch.\n'
                                        '    reserve=192*n+256*nr+96*m+80*t*t+256*t\n'
                                        '    fit_bytes=128*(nh*t+t*nv+nh*nv)+64*t*t\n'
                                        '    cache_bytes=max(8*t*t,min(32*1024**2,budget.work_bytes//8))\n'
                                        '    free=budget.work_bytes-reserve-fit_bytes-cache_bytes\n'
                                        '    if free<max(128*nr,128*t): raise '
                                        "MemoryError('geometry/covariance/grid exceeds working budget; reduce "
                                        "control density or grid')\n"
                                        '    '
                                        'Q,se,si=ifg_covariance(len(dates),pairs,epoch_sigma_rad,ifg_sigma_rad)\n'
                                        '    whitening=MaskWhitening(2*Q,max_bytes=cache_bytes)\n'
                                        '    # Bound I/O row blocks and HDF5 chunks. Dense histories stay on '
                                        'disk.\n'
                                        '    block=min(m,512,max(1,free//max(1,128*t)))\n'
                                        '    order=np.lexsort((cols[ids],rows[ids])); rr=rows[ids][order]; '
                                        'cc=cols[ids][order]\n'
                                        '    '
                                        "fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); "
                                        'os.close(fd); tmpout=Path(name)\n'
                                        '    try:\n'
                                        '        with '
                                        "tempfile.TemporaryDirectory(prefix='pystamps-geodetic-',dir=scratch) as "
                                        'td:\n'
                                        '            if shutil.disk_usage(td).free < 16*nr*t+1024**2: raise '
                                        "OSError('insufficient geodetic scratch space')\n"
                                        '            '
                                        "node=np.memmap(Path(td)/'node_phase.f32',mode='w+',dtype=np.float32,shape=(nr,t))\n"
                                        '            '
                                        "hc=np.memmap(Path(td)/'height_coeff.f64',mode='w+',dtype=np.float64,shape=(nr,t))\n"
                                        '            try:\n'
                                        '                for j in range(t):\n'
                                        '                    reader=project.interferogram(j)\n'
                                        '                    if reader.shape!=geometry.grid.ifg_shape or '
                                        "np.dtype(reader.dtype).kind!='c': raise ValueError('unexpected GAMMA "
                                        "DIFF geometry or dtype')\n"
                                        '                    z=reader.sample(rr,cc); amp=np.abs(z)\n'
                                        '                    ok=np.isfinite(z)&np.isfinite(amp)&(amp>0)\n'
                                        '                    p=np.full(nr,np.nan,dtype=np.float32); '
                                        'p[ok]=np.angle(z[ok])\n'
                                        '                    node[order,j]=p; hc[:,j]=geometry.height_column(j)\n'
                                        '                node.flush(); hc.flush()\n'
                                        "                with h5py.File(tmpout,'w') as f:\n"
                                        '                    '
                                        "f.attrs.update(schema='pystamps.geodetic_arcs.v1',status='arc_estimation_only',\n"
                                        "                        phase_orientation='directed GAMMA DIFF; arc=v-u; "
                                        "no free IFG offset',\n"
                                        '                        '
                                        "parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',\n"
                                        "                        los_positive='toward "
                                        "radar',topo_phase_sign=topo_sign,los_phase_sign=los_sign,\n"
                                        '                        '
                                        'wavelength_m=geometry.radar.wavelength,xy_crs=xy_crs,geometry_epoch=geometry_epoch,\n'
                                        '                        '
                                        'range_looks=geometry.grid.range_looks,azimuth_looks=geometry.grid.azimuth_looks,\n'
                                        '                        '
                                        'rslc_shape=geometry.grid.slc_shape,ifg_shape=geometry.grid.ifg_shape,\n'
                                        '                        '
                                        'reference_point_id=reference_point_id,initial_components=net.component_count,\n'
                                        "                        covariance_model='per point D "
                                        'diag(epoch_sigma_rad^2) D.T + diag(ifg_sigma_rad^2); arc marginal=2Q; '
                                        "shared endpoints correlated',\n"
                                        "                        covariance_interpretation='conditional on fixed "
                                        'integers and assumed noise; geometry/APS/ambiguity uncertainty not '
                                        "included',\n"
                                        "                        geometry_model='production spherical look "
                                        'geometry; mean endpoint coefficient for differential height; discarded '
                                        "term bounded by max_abs_node_height_m',\n"
                                        "                        search_method='per-arc separable coarse grid, "
                                        "distinct local peaks, iterative integer GLS; not globally certified',\n"
                                        "                        fit_quality='arc_coherence=weighted magnitude; "
                                        "acceptance uses arc_model_score=weighted mean cosine at fixed datum',\n"
                                        "                        status_codes='; '.join(f'{k}: {v}' for k,v in "
                                        'STATUS.items()))\n'
                                        '                    for key,value in asdict(config).items(): '
                                        'f.attrs[key]=value\n'
                                        '                    for key,value in '
                                        "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'point_ids':ids,'xy_m':net.xy_m,\n"
                                        '                        '
                                        "'quality':quality[ids],'radar_rows':rows[ids],'radar_cols':cols[ids],\n"
                                        '                        '
                                        "'rslc_center_rows':geometry.points.azimuth_original,'rslc_center_cols':geometry.points.range_original,\n"
                                        '                        '
                                        "'slant_range_m':geometry.points.slant_range,'incidence_rad':geometry.points.incidence_angle,\n"
                                        '                        '
                                        "'look_angle_rad':geometry.points.look_angle,'edges':net.edges,'component_labels':net.component_labels,\n"
                                        '                        '
                                        "'velocity_coefficient_rad_per_mm_yr':geometry.velocity_rad_per_mm_yr,\n"
                                        '                        '
                                        "'point_ifg_covariance_rad2':Q,'epoch_sigma_rad':se,'ifg_sigma_rad':si}.items(): "
                                        'f.create_dataset(key,data=value)\n'
                                        '                    bn=min(nr,256)\n'
                                        '                    '
                                        "hp=f.create_dataset('height_coefficient_rad_per_m',shape=(nr,t),dtype='float64',chunks=(bn,t))\n"
                                        '                    '
                                        "npd=f.create_dataset('node_wrapped_phase_rad',shape=(nr,t),dtype='float32',chunks=(bn,t))\n"
                                        '                    for a in range(0,nr,bn): hp[a:a+bn]=hc[a:a+bn]; '
                                        'npd[a:a+bn]=node[a:a+bn]\n'
                                        '                    def dataset(key,shape,dtype,fill):\n'
                                        '                        return '
                                        'f.create_dataset(key,shape=shape,dtype=dtype,chunks=(min(m,block),*shape[1:]),fillvalue=fill)\n'
                                        '                    '
                                        "params=dataset('arc_parameters',(m,2),'float64',np.nan)\n"
                                        '                    '
                                        "pcov=dataset('arc_parameter_covariance',(m,2,2),'float64',np.nan)\n"
                                        '                    '
                                        "ints=dataset('arc_integers',(m,t),'int32',MISSING_INTEGER)\n"
                                        "                    valid=dataset('arc_valid',(m,t),'bool',False)\n"
                                        '                    '
                                        "unwrapped=dataset('arc_unwrapped_rad',(m,t),'float64',np.nan)\n"
                                        '                    '
                                        "residual=dataset('arc_model_residual_rad',(m,t),'float64',np.nan)\n"
                                        "                    status=dataset('arc_status',(m,),'uint8',255)\n"
                                        "                    metrics={k:dataset(k,(m,),'float64',np.nan) for k in "
                                        "('arc_coherence','arc_model_score','arc_objective','arc_objective_gap','arc_geometry_error_bound_rad','arc_condition')}\n"
                                        "                    counts={k:dataset(k,(m,),'int32',0) for k in "
                                        "('arc_tested_hypotheses','arc_candidate_peaks','arc_dof')}\n"
                                        '                    accepted=0\n'
                                        '                    for a in range(0,m,block):\n'
                                        '                        b=min(a+block,m); e=net.edges[a:b]; u,v=e.T\n'
                                        '                        '
                                        'diff=np.asarray(node[v],dtype=float)-np.asarray(node[u],dtype=float)\n'
                                        '                        diff=(diff+np.pi)%(2*np.pi)-np.pi\n'
                                        '                        hu=hc[u]; hv=hc[v]\n'
                                        '                        '
                                        'fits=[fit_geodetic_arc(diff[i],hu[i],hv[i],geometry.velocity_rad_per_mm_yr,whitening,config,work_bytes=fit_bytes) '
                                        'for i in range(len(e))]\n'
                                        '                        sl=slice(a,b); params[sl]=[x.parameters for x in '
                                        'fits]; pcov[sl]=[x.covariance for x in fits]\n'
                                        '                        ints[sl]=[x.integers for x in fits]; '
                                        'valid[sl]=[x.valid for x in fits]\n'
                                        '                        unwrapped[sl]=[x.unwrapped for x in fits]; '
                                        'residual[sl]=[x.residual for x in fits]\n'
                                        '                        codes=np.array([x.status for x in '
                                        'fits],dtype=np.uint8); status[sl]=codes; '
                                        'accepted+=int(np.sum(codes==0))\n'
                                        '                        for k,attr in '
                                        "[('arc_coherence','coherence'),('arc_model_score','model_score'),('arc_objective','objective'),('arc_objective_gap','objective_gap'),('arc_geometry_error_bound_rad','geometry_error_bound_rad'),('arc_condition','condition')]: "
                                        'metrics[k][sl]=[getattr(x,attr) for x in fits]\n'
                                        '                        for k,attr in '
                                        "[('arc_tested_hypotheses','tested_hypotheses'),('arc_candidate_peaks','candidate_peaks'),('arc_dof','dof')]: "
                                        'counts[k][sl]=[getattr(x,attr) for x in fits]\n'
                                        '                        if a==0 or b==m or (a//block)%20==0: '
                                        "print(f'[GEODETIC] {b}/{m} arcs, {accepted} locally "
                                        "accepted',flush=True)\n"
                                        "                    f.attrs['accepted_arc_count']=accepted\n"
                                        '            finally:\n'
                                        '                del node,hc\n'
                                        '        os.link(tmpout,output)\n'
                                        '    finally: tmpout.unlink(missing_ok=True)\n'
                                        '    return output\n',
 'pystamps/workflows/geodetic_cli.py': '"""CLI options for the S01 physical arc estimator."""\n'
                                       'from __future__ import annotations\n'
                                       'from dataclasses import fields\n'
                                       'import numpy as np\n'
                                       'from pystamps.phase.geodetic_arc import ArcFitConfig\n'
                                       'from pystamps.runtime.resources import ResourceBudget\n'
                                       '\n'
                                       'FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig))\n'
                                       "OPTIONS=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','geometry_epoch','range_looks','azimuth_looks',\n"
                                       '         '
                                       "'cell_m','reference_point_id','max_arc_m','neighbors','per_cell','min_quality','epoch_sigma_rad','ifg_sigma_rad','scratch_dir',*FIT_OPTIONS)\n"
                                       "REQUIRED=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','cell_m','reference_point_id','max_arc_m',\n"
                                       '          '
                                       "'epoch_sigma_rad','ifg_sigma_rad','height_bound_m','height_step_m','velocity_bound_mm_yr','velocity_step_mm_yr','max_abs_node_height_m')\n"
                                       '\n'
                                       '\n'
                                       'def register_geodetic_commands(subparsers):\n'
                                       "    p=subparsers.add_parser('geodetic-arcs',help='GAMMA physical arc "
                                       "estimation (S01, no displacement output)')\n"
                                       "    for key in ('gamma-root','input','output'): "
                                       "p.add_argument('--'+key,required=True)\n"
                                       '    '
                                       "p.add_argument('--phase-geometry-confirmed',action='store_true',required=True)\n"
                                       "    p.add_argument('--xy-crs',required=True)\n"
                                       "    for key in ('topo-sign','los-sign'): "
                                       "p.add_argument('--'+key,type=int,choices=(-1,1),required=True)\n"
                                       "    p.add_argument('--geometry-epoch',type=int,default=0)\n"
                                       "    p.add_argument('--range-looks',type=int); "
                                       "p.add_argument('--azimuth-looks',type=int)\n"
                                       "    p.add_argument('--reference-point-id',type=int,required=True)\n"
                                       "    for key in ('cell-m','max-arc-m','epoch-sigma-rad','ifg-sigma-rad'): "
                                       "p.add_argument('--'+key,type=float,required=True)\n"
                                       "    p.add_argument('--neighbors',type=int,default=6); "
                                       "p.add_argument('--per-cell',type=int,default=4)\n"
                                       "    p.add_argument('--min-quality',type=float,default=0.)\n"
                                       "    p.add_argument('--scratch-dir'); "
                                       "p.add_argument('--cpu-threads',type=int); "
                                       "p.add_argument('--work-mib',type=int,default=1024)\n"
                                       '    from dataclasses import MISSING\n'
                                       '    for f in fields(ArcFitConfig):\n'
                                       "        kw={'type':int if f.name in "
                                       "('min_observations','max_seeds','max_iterations','max_grid_candidates') "
                                       'else float}\n'
                                       "        if f.default is MISSING: kw['required']=True\n"
                                       "        else: kw['default']=f.default\n"
                                       "        p.add_argument('--'+f.name.replace('_','-'),**kw)\n"
                                       '\n'
                                       '\n'
                                       'def run_geodetic_command(args):\n'
                                       '    from pystamps.io.gamma import import_gamma_project\n'
                                       '    from pystamps.workflows.geodetic_arcs import '
                                       'estimate_gamma_geodetic_arcs\n'
                                       '    cfg=ArcFitConfig(**{k:getattr(args,k) for k in FIT_OPTIONS})\n'
                                       '    '
                                       'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                       '    project=import_gamma_project(args.gamma_root)\n'
                                       '    with np.load(args.input,allow_pickle=False) as inp:\n'
                                       '        if not '
                                       "np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates): "
                                       "raise ValueError('input dates must match original GAMMA order')\n"
                                       "        if inp['ifg_pairs'].dtype.kind not in 'iu' or not "
                                       "np.array_equal(inp['ifg_pairs'],project.network.pairs): raise "
                                       "ValueError('input IFG pairs must match directed GAMMA network')\n"
                                       '        options={k:getattr(args,k) for k in OPTIONS if k not in '
                                       'FIT_OPTIONS}\n'
                                       '        # Optional calibrated vectors override the scalar settings; exact '
                                       'axes validated.\n'
                                       "        for k in ('epoch_sigma_rad','ifg_sigma_rad'):\n"
                                       '            if k in inp: options[k]=inp[k]\n'
                                       '        '
                                       "output=estimate_gamma_geodetic_arcs(project,inp['rows'],inp['cols'],inp['xy_m'],inp['quality'],args.output,\n"
                                       '                 config=cfg,budget=budget,**options)\n'
                                       "    print(f'[ARC_ESTIMATION_ONLY] {output}')\n"
                                       '    return 0\n',
 'tests/test_v2_geodetic.py': 'import numpy as np\n'
                              'import pytest\n'
                              'import h5py\n'
                              'from types import SimpleNamespace\n'
                              'from pystamps.io.gamma.geodetic_geometry import '
                              '(MultilookGrid,height_phase_coefficient,\n'
                              '    velocity_phase_coefficient,GammaArcGeometry)\n'
                              'from pystamps.estimation.stochastic import ifg_covariance,MaskWhitening\n'
                              'from pystamps.phase.geodetic_arc import '
                              'ArcFitConfig,fit_geodetic_arc,MISSING_INTEGER\n'
                              'from pystamps.runtime.resources import ResourceBudget\n'
                              '\n'
                              '\n'
                              'def test_multilook_and_signed_model():\n'
                              '    g=MultilookGrid((20,100),(10,10),10,2)\n'
                              '    rr,cc=g.centers(np.array([0,9]),np.array([0,9]))\n'
                              '    np.testing.assert_array_equal(rr,[.5,18.5]); '
                              'np.testing.assert_array_equal(cc,[4.5,94.5])\n'
                              '    assert g.bounds(9,9)==(18,20,90,100)\n'
                              '    with pytest.raises(ValueError): MultilookGrid((21,101),(11,11),10,2)\n'
                              '    with pytest.raises(ValueError): g.centers(np.array([10]),np.array([0]))\n'
                              '    '
                              'np.testing.assert_allclose(height_phase_coefficient([100.,-100.],800000.,np.pi/6,.056,sign=-1),[-4*np.pi*100/(.056*400000),4*np.pi*100/(.056*400000)])\n'
                              "    d=np.array(['2020-01-01','2021-01-01'],dtype='datetime64[D]')\n"
                              '    out=velocity_phase_coefficient(d,np.array([[0,1],[1,0]]),.056,sign=-1)\n'
                              '    '
                              'np.testing.assert_allclose(out,[-4*np.pi*366/(365.2425*56),4*np.pi*366/(365.2425*56)])\n'
                              '\n'
                              '\n'
                              'def test_correlated_ifg_covariance_and_missing_factor():\n'
                              '    p=np.array([[0,1],[1,2],[0,2]])\n'
                              '    Q,se,si=ifg_covariance(3,p,[.1,.2,.3],.05)\n'
                              '    D=np.array([[-1,1,0],[0,-1,1],[-1,0,1]])\n'
                              '    expected=(D*se**2)@D.T+np.diag(si**2)\n'
                              '    np.testing.assert_allclose(Q,expected); assert Q[0,1]<0 and Q[0,2]>0\n'
                              '    cache=MaskWhitening(2*Q); mask=np.array([True,False,True]); '
                              'L,w=cache.factor(mask)\n'
                              '    np.testing.assert_allclose(L@L.T,2*Q[np.ix_(mask,mask)])\n'
                              '    assert cache.factor(mask)[0] is L\n'
                              '    with pytest.raises(ValueError): ifg_covariance(3,p,.1,0)\n'
                              '\n'
                              '\n'
                              'def _problem():\n'
                              '    rng=np.random.default_rng(42); t=22\n'
                              '    h=rng.uniform(-.45,.45,t); v=rng.uniform(-.8,.8,t)\n'
                              '    C=.012*np.eye(t)+.002*np.ones((t,t))\n'
                              '    '
                              'cfg=ArcFitConfig(10,1,20,2,5,min_observations=8,min_coherence=.9,min_objective_gap=1,max_seeds=16)\n'
                              '    return h,v,C,cfg\n'
                              '\n'
                              '\n'
                              'def test_continuous_gls_and_missing_epochs():\n'
                              '    h,v,C,cfg=_problem(); A=np.column_stack((h,v)); truth=np.array([3.27,-7.41]); '
                              'phi=np.angle(np.exp(1j*(A@truth)))\n'
                              '    phi[[2,7]]=np.nan; fit=fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg)\n'
                              '    assert fit.status==0; '
                              'np.testing.assert_allclose(fit.parameters,truth,atol=1e-10)\n'
                              '    keep=np.isfinite(phi); Ak=A[keep]; Ck=C[np.ix_(keep,keep)]\n'
                              '    '
                              'np.testing.assert_allclose(fit.covariance,np.linalg.inv(Ak.T@np.linalg.solve(Ck,Ak)),atol=1e-12)\n'
                              '    np.testing.assert_allclose(fit.unwrapped[keep],(A@truth)[keep],atol=1e-10)\n'
                              '    assert fit.dof==keep.sum()-2 and np.all(fit.integers[~keep]==MISSING_INTEGER)\n'
                              '    assert np.isnan(fit.unwrapped[~keep]).all()\n'
                              '\n'
                              '\n'
                              'def test_correlated_noise_gls_matches_oracle():\n'
                              '    h,v,C,cfg=_problem(); A=np.column_stack((h,v)); rng=np.random.default_rng(1)\n'
                              '    obs=A@np.array([3.27,-7.41])+rng.multivariate_normal(np.zeros(len(h)),C)\n'
                              '    fit=fit_geodetic_arc(np.angle(np.exp(1j*obs)),h,h,v,MaskWhitening(C),cfg)\n'
                              '    assert fit.status==0\n'
                              '    x=np.linalg.solve(A.T@np.linalg.solve(C,A),A.T@np.linalg.solve(C,obs))\n'
                              '    np.testing.assert_allclose(fit.parameters,x,atol=1e-10)\n'
                              '    '
                              'np.testing.assert_allclose(fit.objective,fit.residual@np.linalg.solve(C,fit.residual),atol=1e-9)\n'
                              '\n'
                              '\n'
                              'def test_ambiguity_alias_and_geometry_guard():\n'
                              '    rng=np.random.default_rng(0); h=rng.uniform(-.3,.3,12); '
                              'v=np.arange(1,13)*2*np.pi/10\n'
                              '    C=np.eye(12)*.01; '
                              'cfg=ArcFitConfig(5,.5,20,1,5,min_observations=6,max_seeds=40,min_objective_gap=1)\n'
                              '    phi=np.angle(np.exp(1j*(h*1.1+v*2)))\n'
                              '    fit=fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg)\n'
                              '    assert fit.status==6 and fit.tested_hypotheses>=2 and fit.objective_gap<1e-6\n'
                              '    assert fit_geodetic_arc(phi,h,h+.2,v,MaskWhitening(C),cfg).status==3\n'
                              '    assert fit_geodetic_arc(phi,h,h,h,MaskWhitening(C),cfg).status==2\n'
                              '    assert '
                              'fit_geodetic_arc(np.full(12,np.nan),h,h,v,MaskWhitening(C),cfg).status==1\n'
                              '    with pytest.raises(MemoryError): '
                              'fit_geodetic_arc(phi,h,h,v,MaskWhitening(C),cfg,work_bytes=1)\n'
                              '\n'
                              '\n'
                              'def _synthetic_project(tmp_path):\n'
                              '    from pystamps.io.gamma import GammaRasterReader\n'
                              '    # Actual legacy GAMMA geometry parser and binary reader are exercised here.\n'
                              "    p=tmp_path/'ref.rslc.par'; p.write_text('''range_samples: 40\n"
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
                              "    ml=tmp_path/'ref.mli.par'; ml.write_text('range_looks: 10\\nazimuth_looks: "
                              "2\\n')\n"
                              '    '
                              "dates=np.datetime64('2020-01-01')+np.array([0,17,43,86,149,239,371,506]).astype('timedelta64[D]')\n"
                              '    '
                              'pairs=np.array([[0,1],[0,2],[1,3],[2,4],[3,5],[4,6],[5,7],[0,7],[1,6],[2,7],[0,4],[3,7]])\n'
                              '    acqs=tuple(SimpleNamespace(par=p,mli_par=ml) for _ in dates)\n'
                              '    rng=np.random.default_rng(321)\n'
                              '    ifgs=[]\n'
                              '    for i,b in enumerate(rng.uniform(-160,160,len(pairs))):\n'
                              "        base=tmp_path/f'{i}.base'; base.write_text(f'initial_baseline(TCN): 0 {b} "
                              "0\\ninitial_baseline_rate: 0 0 0\\n')\n"
                              "        ifgs.append(SimpleNamespace(base=base,diff=tmp_path/f'{i}.diff'))\n"
                              '    '
                              'source=SimpleNamespace(width=4,length=10,acquisitions=acqs,interferograms=tuple(ifgs))\n'
                              '    '
                              'project=SimpleNamespace(source=source,network=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs))\n'
                              '    project.interferogram=lambda '
                              "i:GammaRasterReader.open(ifgs[i].diff,width=4,length=10,dtype='fcomplex')\n"
                              '    return project\n'
                              '\n'
                              '\n'
                              'def test_real_gamma_geometry_and_arc_product(tmp_path):\n'
                              '    from pystamps.workflows.geodetic_arcs import estimate_gamma_geodetic_arcs\n'
                              '    p=_synthetic_project(tmp_path); rows=np.array([1,4,7]); '
                              'cols=np.ones(3,dtype=int)\n'
                              '    '
                              'g=GammaArcGeometry.from_project(p,rows,cols,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True)\n'
                              '    assert (g.grid.range_looks,g.grid.azimuth_looks)==(10,2)\n'
                              '    heights=np.array([0.,2.4,-1.7]); velocity=np.array([0.,-5.7,8.2])\n'
                              '    for j,f in enumerate(p.source.interferograms):\n'
                              '        z=np.ones((10,4),dtype=np.complex64)\n'
                              '        '
                              'z[rows,cols]=np.exp(1j*(g.height_column(j)*heights+g.velocity_rad_per_mm_yr[j]*velocity))\n'
                              '        if j==3: z[rows[-1],cols[-1]]=0\n'
                              "        z.astype('>c8').tofile(f.diff)\n"
                              '    '
                              'cfg=ArcFitConfig(8,.5,20,1,5,min_observations=8,max_seeds=24,min_objective_gap=.01)\n'
                              '    '
                              "out=estimate_gamma_geodetic_arcs(p,rows,cols,np.array([[0.,0.],[10.,0.],[20.,0.]]),np.ones(3),tmp_path/'arcs.h5',\n"
                              '        '
                              'config=cfg,cell_m=100,reference_point_id=0,max_arc_m=100,topo_sign=1,los_sign=-1,phase_geometry_confirmed=True,\n'
                              '        '
                              "epoch_sigma_rad=.05,ifg_sigma_rad=.05,xy_crs='EPSG:32650',neighbors=2,budget=ResourceBudget(1,64*1024**2))\n"
                              '    with h5py.File(out) as f:\n'
                              "        u,v=f['edges'][:].T\n"
                              "        assert f.attrs['schema']=='pystamps.geodetic_arcs.v1' and "
                              "f.attrs['accepted_arc_count']==3\n"
                              '        '
                              "np.testing.assert_allclose(f['arc_parameters'][:],np.column_stack((heights[v]-heights[u],velocity[v]-velocity[u])),atol=2e-5)\n"
                              "        np.testing.assert_array_equal(f['arc_valid'][:,3],(u!=2)&(v!=2))\n"
                              "        assert f['point_ifg_covariance_rad2'].shape==(12,12)\n"
                              "        assert 'acquisition_phase_rad' not in f\n"
                              '\n'
                              '\n'
                              'def test_geodetic_application_plan(tmp_path):\n'
                              '    from pystamps.workflows.application import '
                              '(load_project_config,select_steps,task_args,project_locations,\n'
                              '        _validate_research_argv,GEODETIC)\n'
                              "    path=tmp_path/'pystamps.yaml'; path.write_text('''application: {workflow: "
                              'geodetic-psi}\n'
                              'paths: {work_dir: work, data_dir: ../gamma}\n'
                              'geodetic:\n'
                              '  input: points.npz\n'
                              '  phase_geometry_confirmed: true\n'
                              '  xy_crs: EPSG:32650\n'
                              '  topo_sign: 1\n'
                              '  los_sign: -1\n'
                              '  cell_m: 1000\n'
                              '  reference_point_id: 0\n'
                              '  max_arc_m: 2000\n'
                              '  epoch_sigma_rad: 0.1\n'
                              '  ifg_sigma_rad: 0.1\n'
                              '  height_bound_m: 10\n'
                              '  height_step_m: 1\n'
                              '  velocity_bound_mm_yr: 30\n'
                              '  velocity_step_mm_yr: 2\n'
                              '  max_abs_node_height_m: 10\n'
                              "''')\n"
                              '    raw=load_project_config(path); assert '
                              "select_steps('geodetic-psi')==(GEODETIC,)\n"
                              '    base,work,data=project_locations(raw,path); '
                              'argv,inputs,out=task_args(raw,GEODETIC,base,work,data)\n'
                              "    assert argv[0]=='geodetic-arcs' and '--phase-geometry-confirmed' in argv and "
                              "'--height-bound-m' in argv\n"
                              "    assert out==work/'research/geodetic_arcs.h5'\n"
                              '    _validate_research_argv(argv)\n'}
TEMPLATE = '# S01 physical arc estimation. Null required values must be set explicitly.\n# This profile stops at the arc product for subsequent network adjustment.\ngeodetic:\n  method: periodogram_gls\n  input: null  # NPZ rows, cols, xy_m, quality, dates, ifg_pairs\n  output: research/geodetic_arcs.h5\n  phase_geometry_confirmed: false\n  xy_crs: null\n  topo_sign: null  # -1 | 1; calibrated Bperp/DIFF height phase sign\n  los_sign: null   # -1 | 1; positive-toward-radar LOS to source radians\n  geometry_epoch: 0\n  range_looks: null\n  azimuth_looks: null\n  cell_m: null\n  reference_point_id: null\n  max_arc_m: null\n  neighbors: 6\n  per_cell: 4\n  min_quality: 0.0\n  epoch_sigma_rad: null\n  ifg_sigma_rad: null\n  height_bound_m: null\n  height_step_m: null\n  velocity_bound_mm_yr: null\n  velocity_step_mm_yr: null\n  max_abs_node_height_m: null\n  max_geometry_error_rad: 0.3\n  min_coherence: 0.75  # fixed-datum weighted mean cosine, not a significance test\n  min_objective_gap: 9.0\n  min_observations: 8\n  max_seeds: 8\n  max_iterations: 12\n  max_condition: 10000.0\n  max_grid_candidates: 100000\n  scratch_dir: null\n'

def replace_once(src,old,new,path):
    if src.count(old)!=1: raise RuntimeError(f'anchor mismatch: {path}: {old[:120]}')
    return src.replace(old,new,1)


def patch_application(src):
    path='pystamps/workflows/application.py'
    src=replace_once(src,'FUSE = \'hybrid.fuse\'\n','''FUSE = 'hybrid.fuse'
GEODETIC = 'arcs.estimate'
from pystamps.workflows.geodetic_cli import OPTIONS as GEODETIC_OPTIONS, REQUIRED as GEODETIC_REQUIRED
''',path)
    src=replace_once(src,"'ds-link': (DS,), 'hybrid-psds': (CONTROL, DS, FUSE)}","'ds-link': (DS,), 'hybrid-psds': (CONTROL, DS, FUSE), 'geodetic-psi': (GEODETIC,)}",path)
    src=replace_once(src,'DEPS = {CONTROL: (), DS: (), FUSE: (CONTROL, DS)}','DEPS = {CONTROL: (), DS: (), FUSE: (CONTROL, DS), GEODETIC: ()}',path)
    src=replace_once(src,"SECTIONS = {CONTROL:'control', DS:'ds', FUSE:'hybrid'}","SECTIONS = {CONTROL:'control', DS:'ds', FUSE:'hybrid', GEODETIC:'geodetic'}",path)
    src=replace_once(src,"COMMANDS = {CONTROL:'control-estimate', DS:'ds-link', FUSE:'hybrid-fuse'}","COMMANDS = {CONTROL:'control-estimate', DS:'ds-link', FUSE:'hybrid-fuse', GEODETIC:'geodetic-arcs'}",path)
    src=replace_once(src,"METHODS = {CONTROL:('ols','huber'), DS:('evd_ks',), FUSE:('multi_anchor',)}","METHODS = {CONTROL:('ols','huber'), DS:('evd_ks',), FUSE:('multi_anchor',), GEODETIC:('periodogram_gls',)}",path)
    src=replace_once(src,'TASK_OPTIONS = {\n','TASK_OPTIONS = {\n    GEODETIC: GEODETIC_OPTIONS,\n',path)
    src=replace_once(src,'REQUIRED = {\n','REQUIRED = {\n    GEODETIC: GEODETIC_REQUIRED,\n',path)
    src=replace_once(src,"'adaptive_resources','control','ds','hybrid'}","'adaptive_resources','control','ds','hybrid','geodetic'}",path)
    if src.count("('phase_aligned','same_geometry')")!=2: raise RuntimeError('confirmation anchors changed')
    src=src.replace("('phase_aligned','same_geometry')","('phase_aligned','same_geometry','phase_geometry_confirmed')")
    src=replace_once(src,'for t in (CONTROL,DS,FUSE) if t in required','for t in (CONTROL,DS,FUSE,GEODETIC) if t in required',path)
    return src


def patch_adaptive(src):
    path='pystamps/workflows/adaptive_cli.py'
    src=replace_once(src,'def register_adaptive_commands(subparsers):\n','''def register_adaptive_commands(subparsers):
    from pystamps.workflows.geodetic_cli import register_geodetic_commands
    register_geodetic_commands(subparsers)
''',path)
    src=replace_once(src,'def run_adaptive_command(args):\n','''def run_adaptive_command(args):
    if args.command=='geodetic-arcs':
        from pystamps.workflows.geodetic_cli import run_geodetic_command
        return run_geodetic_command(args)
''',path)
    return src


def patch_cli(src):
    return replace_once(src,'    if args.command in {"control-estimate", "ds-link"}:','    if args.command in {"control-estimate", "ds-link", "geodetic-arcs"}:','pystamps/cli.py')

PATCHERS={'pystamps/workflows/application.py':patch_application,'pystamps/workflows/adaptive_cli.py':patch_adaptive,'pystamps/cli.py':patch_cli}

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
    path='pystamps/data/production.yaml'
    old=(root/path).read_text(encoding='utf-8')
    old=replace_once(old,'# stamps-sbas | adaptive-psi | ds-link | hybrid-psds','# stamps-sbas | adaptive-psi | ds-link | hybrid-psds | geodetic-psi',path)
    writes[path]=old.rstrip()+'\n\n'+TEMPLATE
    path='README.md'
    writes[path]=(root/path).read_text(encoding='utf-8').rstrip()+'''

## S01: physical geodetic arc estimation

The experimental `geodetic-psi` profile builds physical residual-height and
LOS-velocity coefficients directly from GAMMA geometry and estimates arcs
using multiple periodogram hypotheses and correlated-noise GLS refinement.
The output is an arc estimation product, not a displacement solution.
See [S01 geodetic arc estimation](docs/V2_S01_GEODETIC.md).
'''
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
    logs=root.parent/('pystamps-v2-s01-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_geodetic.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s01-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psi}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--dostep','arcs.estimate','--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-arcs','--help'],logs/'geodetic-help.log',env)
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
        subprocess.run(['git','commit','-m','feat: add physical GAMMA arc geometry and correlated geodetic GLS estimation'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] S02 network adaptation and integer consistency; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
