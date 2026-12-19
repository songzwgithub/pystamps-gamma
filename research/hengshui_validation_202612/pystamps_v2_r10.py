#!/usr/bin/env python3
"""One-shot R10 hybrid research workflow and production acceptance bundle.
Run in the existing pystamps-v2 checkout, base 4bc1e89. No project data is
modified by this migration. Complete available local tests gate commit/push.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

BASE='4bc1e89'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_MIGRATION_R10.md'
VERSION='pystamps/_version.py'
EXPECTED_BASE={
    'pystamps/workflows/control_parameters.py':'9c9dd97396b0e4a7c010a54fd6b2a6103b2cc501cccbe9538e3e5848f6c32211',
    'pystamps/workflows/adaptive_cli.py':'4dfe52724769aa13d7b2f895a9e845b2e09aae85b79ddec5f352004ab59d44f2',
}
FILES = {'docs/V2_MIGRATION_R10.md': '# R10: hybrid phase densification and production regression gate\n'
                             '\n'
                             'Base: `4bc1e89`. The production compatibility workflow (`stamps-sbas`) is '
                             'unchanged. R10 adds an **experimental** hybrid phase path and an actual '
                             'engineering-product regression comparator. It does not certify DePSI-equivalent '
                             'MHT, global integer ambiguity resolution, independent geodetic accuracy, corrected '
                             'hybrid displacement, or production performance.\n'
                             '\n'
                             '## Hybrid workflow\n'
                             '\n'
                             '1. `pystamps control-estimate`: independent arc model search and prior-constrained '
                             'integer adjustment. Optional `parameter_scales` in its existing NPZ input (one '
                             "positive scale in each candidate parameter's units) enables Huber IRLS on vector "
                             'arc residuals. Export weights, residuals and convergence status. No arcs are '
                             'deleted and no significance level is inferred. The positive relative weights are '
                             'used for the spatial integer adjustment. A redundant graph is required when robust '
                             'adjustment is enabled.\n'
                             '2. `pystamps ds-link`: existing aligned RSLC SHP/complex coherence EVD output. The '
                             'original acquisition and radar-target order is retained.\n'
                             '3. `pystamps hybrid-fuse`: sample RSLC phasors at PS control points and compare '
                             'their wrapped phase differences against the control solution. Require identical '
                             'dates, directed interferogram order, reference epoch, equal radar dimensions, and '
                             'an explicitly declared common radar grid, phase preprocessing and metric CRS. A '
                             'phase sign is explicitly supplied. Anchors with excessive phase mismatch are '
                             'excluded.\n'
                             '4. For each DS, evaluate candidate differential temporal models against its '
                             'relative linked phase to each nearby eligible anchor. The acquisition design is '
                             'zero at the reference epoch; the search uses mean cosine residual without a free '
                             "phase offset. Apply the nearest modeled integer cycle, add the anchor's integrated "
                             'phase, and retain the nearest accepted anchor only when enough nearby anchor '
                             'solutions agree. Reject candidate ties and insufficient quality, preserve NaN and '
                             'explicit status codes. Multi-anchor agreement is a diagnostic: shared integer '
                             'errors remain possible, especially with overly restrictive parameter grids. This is '
                             'not a globally certified ambiguity solution.\n'
                             '5. The combined HDF5 holds PS and DS rows with `source_type` (0=PS control, 1=DS '
                             'target), source index, radar coordinates, metric coordinates, phase series, '
                             'reference, status, SHP counts, per-anchor candidate indices, model scores and score '
                             'gaps, and inter-anchor spread. Duplicate DS/PS radar positions are rejected. '
                             'Optional wavelength and explicit phase-to-LOS sign produce `los_equivalent_mm`, '
                             'positive toward radar; this is source-phase equivalent, not independently '
                             'atmosphere-corrected displacement. No automatic vertical projection or APS '
                             'correction is applied. There is no claim of independent uncertainty from correlated '
                             'anchor fits.\n'
                             '\n'
                             '### Input preparation and execution\n'
                             '\n'
                             'The `control-estimate`, `ds-link`, and `hybrid-fuse` NPZ inputs use the exact '
                             'acquisition order from `import_gamma_project`. For hybrid input supply `rows`, '
                             '`cols`, `xy_m`, `dates`, `acquisition_design`, and `candidates`. Coordinates and '
                             'dates must align exactly to the DS product. The design maps differential parameters '
                             'to phase radians; for a linear parameter in rad/year use `years = '
                             '(dates-dates[reference]).astype(int)/365.2425` and `acquisition_design = '
                             'years[:,None]`. For the control input a compatible linear interferogram design is '
                             '`acquisition_design[pairs[:,1]]-acquisition_design[pairs[:,0]]`. Specify a '
                             'candidate grid that spans physically plausible **differential** rates and checks '
                             'possible aliases; a grid adequate for a control network is not automatically '
                             'adequate for DS. For a common model with annual terms, subtract the design row at '
                             'the datum before searching. Source DIFF sign and wavelength conversion must be '
                             'verified before interpretation. See all arguments using `pystamps hybrid-fuse '
                             '--help`.\n'
                             '\n'
                             'A multilooked DIFF grid cannot be combined directly with full-resolution RSLC '
                             'indices. Align/geocode the products explicitly before fusion; identical dimensions '
                             'alone are not proof of identical geometry. Deterministic phase ramps and unmodeled '
                             'terrain effects must be corrected consistently before linking. Independent source '
                             'path identities and processing histories must be checked by the operator. '
                             'ResourceBudget bounds estimated dense work arrays and the HDF5 phase product is '
                             'streamed by target blocks; sparse factorization fill, filesystem buffers and '
                             'system-wide RSS require real measurements.\n'
                             '\n'
                             '## Engineering production regression\n'
                             '\n'
                             'Use distinct baseline and candidate work/product directories generated with the '
                             'same inputs, reference, configuration, workload and hardware. Do not run V2 against '
                             'the sole historical output directory. Capture each actual production run with '
                             '`LC_ALL=C /usr/bin/time -v -o /path/to/time.log ...`; use comparable cache '
                             'conditions and thread counts. GNU time reports max RSS, not concurrent aggregate '
                             'process-tree RSS.\n'
                             '\n'
                             '```bash\n'
                             'pystamps v2-acceptance --baseline /path/to/baseline/products \\\n'
                             '    --candidate /path/to/v2/products --output /path/to/acceptance.json \\\n'
                             '    --baseline-time-log /path/to/baseline-time.log \\\n'
                             '    --candidate-time-log /path/to/v2-time.log --work-mib 2048\n'
                             '```\n'
                             '\n'
                             'This reads `corrected_timeseries.h5`, `velocity_full.npz`, and '
                             '`annual_velocity.npz` directly. Exact coordinate order, dates, reference IDs, '
                             'sign/formula metadata and annual-model epoch metadata are required. No silent '
                             'nearest-neighbor matching or reference shift is allowed. Compare cumulative and '
                             'master-referenced LOS time series, full-period/endpoint/annual rates, residual RMS, '
                             'final cumulative displacement, finite/NaN patterns, bias, RMSE and maximum absolute '
                             'difference. HDF5 is read in row blocks; NPZ compressed members are bounded by a '
                             'configurable memory estimate. Default migration acceptance tolerances are 0.1 mm '
                             'and 0.1 mm/year maximum absolute difference, with 1.10 maximum runtime and peak-RSS '
                             'ratios. These are configurable engineering choices, not observational accuracy '
                             'thresholds. Exit code 0 = numerical and measured performance regression gates '
                             'passed; 1 = numerical/performance failure; 2 = numerical gate passed but '
                             'performance not measured. This comparison does not certify external Golden or '
                             'leveling/GNSS accuracy.\n'
                             '\n'
                             '## Release checklist\n'
                             '\n'
                             '- All available Python/Rust tests, including native KS parity: run by the migration '
                             'script.\n'
                             '- External StaMPS Golden tests: explicitly run with the actual dataset '
                             '(`PYSTAMPS_GOLDEN_ROOT`); otherwise BLOCKED.\n'
                             '- Real GAMMA production regression: run the comparator on independent baseline and '
                             'V2 products; measure full workload and actual process-tree memory as needed.\n'
                             '- Experimental hybrid validation: run known-motion tests and then independent '
                             'field/reference and spatial/temporal holdout tests with realistic aliasing, missing '
                             'observations, APS and DEM errors. Test large scenes before selecting a default.\n'
                             '- No version bump, release tag or merge to main is performed automatically. The '
                             'compatibility executor still implements the legacy Stage 1–8 semantics; the named '
                             'workflow is a mapping, not a fully independent DAG. Full DePSI MHT, independently '
                             'calibrated uncertainty, EMI/advanced phase linking and a production-scale '
                             'integrated hybrid correction pipeline remain research tasks.\n',
 'pystamps/network/robust.py': '"""Robust parameter-network adjustment with explicit parameter scales.\n'
                               '\n'
                               'This is Huber IRLS on vector arc residuals, not an MHT significance test.\n'
                               'Positive weights retain every accepted edge and preserve connectivity.\n'
                               '"""\n'
                               'from __future__ import annotations\n'
                               'from dataclasses import dataclass\n'
                               'import numpy as np\n'
                               'from pystamps.network.adjustment import NetworkSolution, adjust_network\n'
                               '\n'
                               '\n'
                               '@dataclass(frozen=True, slots=True)\n'
                               'class RobustNetworkSolution:\n'
                               '    solution: NetworkSolution\n'
                               '    weights: np.ndarray\n'
                               '    scaled_residual: np.ndarray\n'
                               '    iterations: int\n'
                               '    converged: bool\n'
                               '\n'
                               '\n'
                               'def robust_adjust_network(n_nodes, edges, observations, *, parameter_scales,\n'
                               '                          reference=0, huber_delta=1.5, max_iterations=30,\n'
                               '                          tolerance=1e-5):\n'
                               '    y = np.asarray(observations, dtype=np.float64)\n'
                               '    scales = np.asarray(parameter_scales, dtype=np.float64)\n'
                               '    if y.ndim != 2 or not y.shape[1] or scales.shape != (y.shape[1],):\n'
                               "        raise ValueError('one explicit scale per arc parameter required')\n"
                               '    if not np.isfinite(scales).all() or np.any(scales <= 0):\n'
                               "        raise ValueError('positive finite parameter scales required')\n"
                               '    if not np.isfinite(huber_delta) or huber_delta <= 0 or max_iterations < 1 or '
                               'tolerance <= 0:\n'
                               "        raise ValueError('invalid robust adjustment settings')\n"
                               '    if len(edges) <= n_nodes - 1:\n'
                               "        raise ValueError('robust residual screening requires redundant arcs')\n"
                               '    weights = np.ones(len(edges), dtype=np.float64)\n'
                               '    converged = False\n'
                               '    for iteration in range(1, max_iterations + 1):\n'
                               '        solution = adjust_network(n_nodes, edges, y, weights=weights, '
                               'reference=reference)\n'
                               '        residual = np.sqrt(np.mean((solution.residuals / scales)**2, axis=1))\n'
                               '        proposed = np.maximum(1e-6, huber_delta / np.maximum(residual, '
                               'huber_delta))\n'
                               '        if np.max(np.abs(proposed - weights)) <= tolerance:\n'
                               '            converged = True\n'
                               '            break\n'
                               '        weights = proposed\n'
                               '    # Export the actual weights used by the final solve, not the next iterate.\n'
                               '    solution = adjust_network(n_nodes, edges, y, weights=weights, '
                               'reference=reference)\n'
                               '    residual = np.sqrt(np.mean((solution.residuals / scales)**2, axis=1))\n'
                               '    return RobustNetworkSolution(solution, weights, residual, iteration, '
                               'converged)\n',
 'pystamps/phase/referenced_search.py': '"""Model-based integer initialization for phase series with a fixed '
                                        'datum.\n'
                                        '\n'
                                        'The score is mean cosine of the model residual (not a probability). No\n'
                                        'constant offset is profiled out, because the reference epoch is fixed.\n'
                                        '"""\n'
                                        'from __future__ import annotations\n'
                                        'from dataclasses import dataclass\n'
                                        'import numpy as np\n'
                                        'from pystamps.runtime.resources import ResourceBudget\n'
                                        '\n'
                                        '\n'
                                        '@dataclass(frozen=True, slots=True)\n'
                                        'class ReferencedSearchResult:\n'
                                        '    phase_rad: np.ndarray\n'
                                        '    score: np.ndarray\n'
                                        '    score_gap: np.ndarray\n'
                                        '    candidate_index: np.ndarray\n'
                                        '\n'
                                        '\n'
                                        'def search_referenced_phase(phasor, design, candidates, *, reference, '
                                        'budget=None):\n'
                                        '    z = np.asarray(phasor)\n'
                                        '    A = np.asarray(design, dtype=np.float64)\n'
                                        '    H = np.asarray(candidates, dtype=np.float64)\n'
                                        '    if z.ndim != 2 or not np.iscomplexobj(z) or A.ndim != 2 or '
                                        'A.shape[0] != z.shape[1] or not A.shape[1]:\n'
                                        "        raise ValueError('complex phasors and acquisition design must "
                                        "align')\n"
                                        '    n, t = z.shape\n'
                                        '    if t < 2 or not 0 <= reference < t or H.ndim != 2 or H.shape[1] != '
                                        'A.shape[1] or len(H) < 2:\n'
                                        "        raise ValueError('invalid reference or candidate grid (at least "
                                        "two candidates required)')\n"
                                        '    if not np.isfinite(A).all() or not np.isfinite(H).all() or not '
                                        'np.isfinite(z).all() or np.any(np.abs(z) == 0):\n'
                                        "        raise ValueError('finite nonzero phasors and finite model "
                                        "required')\n"
                                        '    if np.linalg.matrix_rank(A) != A.shape[1] or '
                                        'np.max(np.abs(A[reference])) > 1e-10:\n'
                                        "        raise ValueError('design must be full rank and zero at reference "
                                        "epoch')\n"
                                        '    if not np.allclose(z[:, reference] / np.abs(z[:, reference]), 1, '
                                        'atol=1e-5, rtol=0):\n'
                                        "        raise ValueError('phasors must be referenced to the declared "
                                        "acquisition')\n"
                                        '    if len(np.unique(H, axis=0)) != len(H):\n'
                                        "        raise ValueError('duplicate candidate parameter rows')\n"
                                        '    budget = budget or ResourceBudget.detect()\n'
                                        '    # Conservative bound for candidate kernels, score blocks and '
                                        'output.\n'
                                        '    reserve = 40*n*t + 64*n + 16*H.size + 16*A.size\n'
                                        '    available = budget.work_bytes - reserve\n'
                                        '    if available < 128*t:\n'
                                        "        raise MemoryError('referenced search output exceeds working "
                                        "budget')\n"
                                        '    cb = min(len(H), 512, max(1, available // (128*t)))\n'
                                        '    rb = min(max(1, n), max(1, (available - 48*t*cb) // (48*(t+cb))))\n'
                                        '    if 48*t*cb + 48*(t+cb) > available:\n'
                                        "        raise MemoryError('referenced search scratch exceeds budget')\n"
                                        '    out = np.empty((n,t), dtype=np.float64)\n'
                                        '    best = np.full(n, -np.inf); second = best.copy()\n'
                                        '    idx = np.full(n, -1, dtype=np.int64)\n'
                                        '    keep = np.arange(t) != reference\n'
                                        '    for a in range(0,n,rb):\n'
                                        '        b=min(n,a+rb)\n'
                                        '        q = np.asarray(z[a:b,keep], dtype=np.complex128)\n'
                                        '        q /= np.abs(q)\n'
                                        '        rows = np.arange(b-a)\n'
                                        '        for c in range(0,len(H),cb):\n'
                                        '            d=min(len(H),c+cb)\n'
                                        '            kernel=np.exp(-1j*(A[keep]@H[c:d].T))\n'
                                        '            score=(q@kernel).real/(t-1)\n'
                                        '            j=np.argmax(score,axis=1); val=score[rows,j]\n'
                                        '            # Keep the second-best distinct candidate, including across '
                                        'blocks.\n'
                                        '            if d-c>1:\n'
                                        '                score[rows,j]=-np.inf\n'
                                        '                runner=np.max(score,axis=1)\n'
                                        '            else:\n'
                                        '                runner=np.full(b-a,-np.inf)\n'
                                        '            prev=best[a:b].copy(); better=val>prev\n'
                                        '            '
                                        'second[a:b]=np.maximum(second[a:b],np.where(better,np.maximum(prev,runner),val))\n'
                                        '            best[a:b]=np.maximum(prev,val)\n'
                                        '            idx[a:b][better]=c+j[better]\n'
                                        '        pred=H[idx[a:b]]@A.T\n'
                                        '        phi=np.angle(z[a:b]).astype(np.float64)\n'
                                        '        cycles=np.rint((pred-phi)/(2*np.pi))\n'
                                        '        out[a:b]=phi+2*np.pi*cycles\n'
                                        '        out[a:b,reference]=0\n'
                                        '    return '
                                        'ReferencedSearchResult(out,best,np.maximum(0,best-second),idx)\n',
 'pystamps/workflows/acceptance.py': '"""Read-only numerical and performance acceptance for existing engineering '
                                     'products.\n'
                                     '\n'
                                     'Compare the exact ordered PS coordinates, acquisition dates, and reference\n'
                                     'metadata before comparing values. HDF5 time series are streamed by rows.\n'
                                     'No external measurements or Golden certification are inferred from parity.\n'
                                     '"""\n'
                                     'from __future__ import annotations\n'
                                     'from dataclasses import dataclass\n'
                                     'from pathlib import Path\n'
                                     'import json\n'
                                     'import re\n'
                                     'import os\n'
                                     'import tempfile\n'
                                     'import h5py\n'
                                     'import numpy as np\n'
                                     'from pystamps.runtime.resources import ResourceBudget\n'
                                     '\n'
                                     '\n'
                                     '@dataclass\n'
                                     'class Difference:\n'
                                     '    count: int=0\n'
                                     '    nan_mask_mismatch: int=0\n'
                                     '    invalid_count: int=0\n'
                                     '    sum_diff: float=0.0\n'
                                     '    sum_sq: float=0.0\n'
                                     '    max_abs: float=0.0\n'
                                     '\n'
                                     '    def update(self,a,b):\n'
                                     '        a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)\n'
                                     "        if a.shape!=b.shape: raise ValueError('comparison shape mismatch')\n"
                                     '        '
                                     'self.nan_mask_mismatch+=int(np.count_nonzero(np.isnan(a)!=np.isnan(b)))\n'
                                     '        self.invalid_count+=int(np.count_nonzero(np.isinf(a)|np.isinf(b)))\n'
                                     '        good=np.isfinite(a)&np.isfinite(b)\n'
                                     '        if np.any(good):\n'
                                     '            v=b[good]-a[good]\n'
                                     '            self.count+=len(v); self.sum_diff+=float(np.sum(v)); '
                                     'self.sum_sq+=float(v@v)\n'
                                     '            self.max_abs=max(self.max_abs,float(np.max(np.abs(v))))\n'
                                     '\n'
                                     '    def report(self,tolerance):\n'
                                     '        passed=self.count>0 and self.nan_mask_mismatch==0 and '
                                     'self.invalid_count==0 and self.max_abs<=tolerance\n'
                                     '        return '
                                     'dict(finite_pairs=self.count,nan_mask_mismatch=self.nan_mask_mismatch,\n'
                                     '                    '
                                     'infinite_values=self.invalid_count,bias=self.sum_diff/self.count if '
                                     'self.count else None,\n'
                                     '                    rmse=(self.sum_sq/self.count)**.5 if self.count else '
                                     'None,\n'
                                     '                    max_abs=self.max_abs if self.count else '
                                     'None,tolerance=tolerance,passed=bool(passed))\n'
                                     '\n'
                                     '\n'
                                     'def _compare_arrays(a,b,tolerance,budget):\n'
                                     '    if a.shape!=b.shape or not len(a.shape) or a.shape[0]<1:\n'
                                     "        raise ValueError('empty or unequal product shape')\n"
                                     '    width=int(np.prod(a.shape[1:],dtype=np.int64))\n'
                                     '    '
                                     'step=budget.block_rows(total_rows=a.shape[0],bytes_per_row=max(1,80*width))\n'
                                     '    diff=Difference()\n'
                                     '    for i in range(0,a.shape[0],step): '
                                     'diff.update(a[i:i+step],b[i:i+step])\n'
                                     '    return diff.report(tolerance)\n'
                                     '\n'
                                     '\n'
                                     'def _identity(a,b,label,budget):\n'
                                     "    if a.shape!=b.shape: raise ValueError(f'{label} shape differs')\n"
                                     '    if not len(a.shape):\n'
                                     "        if not np.array_equal(a[()],b[()]): raise ValueError(f'{label} "
                                     "differs')\n"
                                     '        return\n'
                                     '    '
                                     'step=budget.block_rows(total_rows=a.shape[0],bytes_per_row=max(1,32*int(np.prod(a.shape[1:],dtype=np.int64))))\n'
                                     '    for i in range(0,a.shape[0],max(1,step)):\n'
                                     '        if not np.array_equal(a[i:i+step],b[i:i+step]): raise '
                                     "ValueError(f'{label} differs in rows beginning at {i}')\n"
                                     '\n'
                                     '\n'
                                     'def _load_velocity_pair(a,b,key,budget,n,width=1):\n'
                                     '    # NPZ members must be decompressed whole; reject a too-small budget '
                                     'first.\n'
                                     '    if 64*n*max(1,width)>budget.work_bytes:\n'
                                     "        raise MemoryError(f'NPZ member {key} exceeds working budget; "
                                     "increase --work-mib')\n"
                                     '    return a[key],b[key]\n'
                                     '\n'
                                     '\n'
                                     'def _time_log(path):\n'
                                     "    text=Path(path).read_text(encoding='utf-8',errors='replace')\n"
                                     "    elapsed=re.findall(r'Elapsed \\(wall clock\\) time \\(h:mm:ss or "
                                     "m:ss\\):\\s*([0-9:.]+)',text)\n"
                                     "    rss=re.findall(r'Maximum resident set size "
                                     "\\(kbytes\\):\\s*(\\d+)',text)\n"
                                     "    status=re.findall(r'Exit status:\\s*(\\d+)',text)\n"
                                     '    if len(elapsed)!=1 or len(rss)!=1 or len(status)!=1 or '
                                     'int(status[0])!=0:\n'
                                     "        raise ValueError('exactly one successful GNU /usr/bin/time -v "
                                     "record required per log')\n"
                                     "    parts=[float(x) for x in elapsed[0].split(':')]\n"
                                     '    seconds=sum(x*60**i for i,x in enumerate(reversed(parts)))\n'
                                     "    if seconds<=0 or int(rss[0])<=0: raise ValueError('invalid GNU time "
                                     "measurements')\n"
                                     "    return {'elapsed_sec':seconds,'peak_rss_kib':int(rss[0])}\n"
                                     '\n'
                                     '\n'
                                     'def '
                                     'compare_production_products(baseline,candidate,*,timeseries_tolerance_mm=0.1,\n'
                                     '                                velocity_tolerance_mm_yr=0.1,budget=None,\n'
                                     '                                '
                                     'baseline_time_log=None,candidate_time_log=None,\n'
                                     '                                '
                                     'max_runtime_ratio=1.10,max_rss_ratio=1.10):\n'
                                     '    baseline=Path(baseline).resolve(); candidate=Path(candidate).resolve()\n'
                                     '    if baseline==candidate or not baseline.is_dir() or not '
                                     'candidate.is_dir():\n'
                                     "        raise ValueError('two distinct existing product directories "
                                     "required')\n"
                                     '    if any(not np.isfinite(x) or x<=0 for x in '
                                     '(timeseries_tolerance_mm,velocity_tolerance_mm_yr,max_runtime_ratio,max_rss_ratio)):\n'
                                     "        raise ValueError('positive finite comparison tolerances/ratios "
                                     "required')\n"
                                     '    if (baseline_time_log is None)!=(candidate_time_log is None): raise '
                                     "ValueError('supply both GNU time logs or neither')\n"
                                     '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                     '    metrics={}\n'
                                     "    with h5py.File(baseline/'corrected_timeseries.h5','r') as "
                                     "a,h5py.File(candidate/'corrected_timeseries.h5','r') as b:\n"
                                     '        for key in '
                                     "('lonlat','day','date_yyyymmdd','master_ix_1based','reference_ps_0based'):\n"
                                     '            _identity(a[key],b[key],key,budget)\n'
                                     '        for key in '
                                     "('formula_phase','phase_to_los_mm','sign_convention','cumulative_reference'):\n"
                                     '            if key not in a.attrs or key not in b.attrs or not '
                                     'np.array_equal(a.attrs[key],b.attrs[key]):\n'
                                     "                raise ValueError(f'phase/reference attribute {key} differs "
                                     "or is missing')\n"
                                     "        n=a['lonlat'].shape[0]; t=a['date_yyyymmdd'].size\n"
                                     "        if a['lonlat'].shape!=(n,2) or not n or not t: raise "
                                     "ValueError('invalid production coordinates or dates')\n"
                                     "        for key in ('los_master_ref_mm','cumulative_mm'):\n"
                                     '            if a[key].shape!=(n,t) or b[key].shape!=(n,t): raise '
                                     "ValueError(f'{key} shape not aligned with coordinates and dates')\n"
                                     '            '
                                     'metrics[key]=_compare_arrays(a[key],b[key],timeseries_tolerance_mm,budget)\n'
                                     '        for filename,keys in '
                                     "(('velocity_full.npz',('velocity_mm_yr','endpoint_velocity_mm_yr','residual_rms_mm','cumulative_last_mm')),\n"
                                     '                              '
                                     "('annual_velocity.npz',('velocity_mm_yr','residual_rms_mm'))):\n"
                                     '            with np.load(baseline/filename,allow_pickle=False) as '
                                     'x,np.load(candidate/filename,allow_pickle=False) as y:\n'
                                     "                xx,yy=_load_velocity_pair(x,y,'lonlat',budget,n,2)\n"
                                     "                _identity(xx,a['lonlat'],filename+' baseline "
                                     "lonlat',budget); _identity(yy,b['lonlat'],filename+' candidate "
                                     "lonlat',budget)\n"
                                     '                del xx,yy\n'
                                     "                if filename=='annual_velocity.npz':\n"
                                     "                    for key in ('years','n_obs','span_days'):\n"
                                     '                        if not np.array_equal(x[key],y[key]): raise '
                                     "ValueError(f'annual metadata {key} differs')\n"
                                     "                    width=len(x['years'])\n"
                                     '                else:\n'
                                     '                    for key in '
                                     "('n_obs','master_ix_1based','wavelength_m'):\n"
                                     '                        if not np.array_equal(x[key],y[key]): raise '
                                     "ValueError(f'full-period metadata {key} differs')\n"
                                     '                    width=1\n'
                                     '                for key in keys:\n'
                                     '                    xx,yy=_load_velocity_pair(x,y,key,budget,n,width)\n'
                                     '                    expected_shape=(n,width) if '
                                     "filename=='annual_velocity.npz' else (n,)\n"
                                     '                    if xx.shape!=expected_shape or '
                                     "yy.shape!=expected_shape: raise ValueError(f'{filename}:{key} shape "
                                     "mismatch')\n"
                                     "                    tol=timeseries_tolerance_mm if key.endswith('_mm') else "
                                     'velocity_tolerance_mm_yr\n'
                                     '                    # Reduce the block budget by the resident decompressed '
                                     'NPZ arrays.\n'
                                     '                    free=budget.work_bytes-xx.nbytes-yy.nbytes\n'
                                     "                    if free<1: raise MemoryError('NPZ arrays consume "
                                     "working budget')\n"
                                     '                    '
                                     "metrics[filename+':'+key]=_compare_arrays(xx,yy,tol,ResourceBudget(budget.cpu_threads,free))\n"
                                     '                    del xx,yy\n'
                                     "    numerical=all(v['passed'] for v in metrics.values())\n"
                                     '    perf=None\n'
                                     '    if baseline_time_log is not None:\n'
                                     '        if '
                                     'Path(baseline_time_log).resolve()==Path(candidate_time_log).resolve(): '
                                     "raise ValueError('distinct baseline and candidate time logs required')\n"
                                     '        a=_time_log(baseline_time_log); b=_time_log(candidate_time_log)\n'
                                     "        rt=b['elapsed_sec']/a['elapsed_sec']; "
                                     "rr=b['peak_rss_kib']/a['peak_rss_kib']\n"
                                     '        '
                                     'perf=dict(baseline=a,candidate=b,runtime_ratio=rt,rss_ratio=rr,max_runtime_ratio=max_runtime_ratio,\n'
                                     '                  '
                                     'max_rss_ratio=max_rss_ratio,passed=bool(rt<=max_runtime_ratio and '
                                     'rr<=max_rss_ratio),\n'
                                     "                  rss_definition='GNU time max resident set size; not "
                                     "simultaneous aggregate process-tree RSS')\n"
                                     "    status='FAIL' if not numerical or (perf is not None and not "
                                     "perf['passed']) else ('PASS_REGRESSION' if perf is not None else "
                                     "'BLOCKED_PERFORMANCE_NOT_MEASURED')\n"
                                     '    return '
                                     "dict(schema='pystamps.production_acceptance.v1',status=status,baseline=str(baseline),candidate=str(candidate),\n"
                                     '                '
                                     'point_count=n,epoch_count=t,numerical_passed=numerical,metrics=metrics,performance=perf,\n'
                                     '                '
                                     "external_golden='NOT_CERTIFIED_BY_THIS_COMPARISON',external_geodetic_validation='NOT_MEASURED',\n"
                                     "                comparability='caller must ensure identical source inputs, "
                                     "configuration, workload, hardware and cache conditions')\n"
                                     '\n'
                                     '\n'
                                     'def write_report(path, report):\n'
                                     '    path=Path(path).resolve()\n'
                                     '    if path.exists(): raise FileExistsError(path)\n'
                                     '    '
                                     "fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent); "
                                     'os.close(fd); tmp=Path(name)\n'
                                     '    try:\n'
                                     '        '
                                     "tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\\n',encoding='utf-8')\n"
                                     '        os.link(tmp,path)\n'
                                     '    finally: tmp.unlink(missing_ok=True)\n'
                                     '    return path\n',
 'pystamps/workflows/adaptive_cli.py': '"""CLI for experimental control-network and DS research products."""\n'
                                       'from __future__ import annotations\n'
                                       'import os\n'
                                       'import tempfile\n'
                                       'from pathlib import Path\n'
                                       'import h5py\n'
                                       'import numpy as np\n'
                                       'from pystamps.io.gamma import import_gamma_project\n'
                                       'from pystamps.runtime.resources import ResourceBudget\n'
                                       '\n'
                                       '\n'
                                       'def register_adaptive_commands(subparsers):\n'
                                       "    p = subparsers.add_parser('control-estimate', help='Experimental "
                                       "GAMMA control-network estimation')\n"
                                       "    p.add_argument('--gamma-root', required=True)\n"
                                       "    p.add_argument('--input', required=True, help='NPZ: rows, cols, xy_m, "
                                       "quality, dates, ifg_pairs, design, candidates')\n"
                                       "    p.add_argument('--output', required=True, help='New HDF5 output')\n"
                                       "    p.add_argument('--cell-m', type=float, required=True)\n"
                                       "    p.add_argument('--reference-point-id', type=int, required=True)\n"
                                       "    p.add_argument('--reference-epoch', type=int, required=True)\n"
                                       "    p.add_argument('--min-coherence', type=float, required=True)\n"
                                       "    p.add_argument('--neighbors', type=int, default=6)\n"
                                       "    p.add_argument('--per-cell', type=int, default=4)\n"
                                       "    p.add_argument('--max-arc-m', type=float, default=np.inf)\n"
                                       "    p.add_argument('--prior-weight', type=float, default=0.05)\n"
                                       "    p.add_argument('--huber-delta', type=float, default=1.5, help='Used "
                                       "when NPZ includes parameter_scales')\n"
                                       "    p.add_argument('--scratch-dir')\n"
                                       "    p = subparsers.add_parser('ds-link', help='Experimental GAMMA RSLC "
                                       "neighborhood phase linking')\n"
                                       "    p.add_argument('--gamma-root', required=True)\n"
                                       "    p.add_argument('--input', required=True, help='NPZ: rows, cols, "
                                       "dates; optional amplitude_scale')\n"
                                       "    p.add_argument('--output', required=True, help='New HDF5 output')\n"
                                       "    p.add_argument('--phase-aligned', action='store_true', "
                                       'required=True,\n'
                                       "                   help='Confirm calibrated, coregistered and "
                                       "phase-aligned RSLC inputs')\n"
                                       "    p.add_argument('--max-ks', type=float, required=True)\n"
                                       "    p.add_argument('--radius', type=int, default=3)\n"
                                       "    p.add_argument('--min-samples', type=int, default=8)\n"
                                       "    p.add_argument('--reference-epoch', type=int, required=True)\n"
                                       "    p.add_argument('--tile-size', type=int, default=128)\n"
                                       "    p.add_argument('--backend', choices=('auto','python','native'), "
                                       "default='auto')\n"
                                       "    for key in ('control-estimate','ds-link'):\n"
                                       '        q = subparsers.choices[key]\n'
                                       "        q.add_argument('--cpu-threads', type=int, default=None)\n"
                                       "        q.add_argument('--work-mib', type=int, default=256)\n"
                                       '\n'
                                       '\n'
                                       'def _check_dates(project, values):\n'
                                       "    dates=np.asarray(values).astype('datetime64[D]')\n"
                                       '    if not np.array_equal(dates,project.network.acquisitions.dates):\n'
                                       "        raise ValueError('input dates must exactly match GAMMA "
                                       "acquisition order (ISO YYYY-MM-DD)')\n"
                                       '\n'
                                       '\n'
                                       'def _write_control(output, project, result, input_data):\n'
                                       '    output=Path(output).expanduser().resolve()\n'
                                       '    if output.exists(): raise FileExistsError(output)\n'
                                       '    if not output.parent.is_dir(): raise '
                                       'FileNotFoundError(output.parent)\n'
                                       '    '
                                       "fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); "
                                       'os.close(fd)\n'
                                       '    tmp=Path(name)\n'
                                       '    try:\n'
                                       "        with h5py.File(tmp,'w') as f:\n"
                                       '            '
                                       "f.attrs.update(schema='pystamps.control_phase.v1',status='experimental',\n"
                                       '                '
                                       'reference_point_id=result.reference_point_id,reference_epoch=result.reference_epoch,\n'
                                       "                phase_units='rad',phase_orientation='source GAMMA DIFF "
                                       "sign; arc = node_v - node_u',\n"
                                       "                ambiguity_method='prior-constrained local coordinate "
                                       "search; not global integer certification')\n"
                                       '            '
                                       "arrays={'dates':project.network.acquisitions.dates.astype('S10'),'ifg_pairs':project.network.pairs,\n"
                                       '                '
                                       "'point_ids':result.network.point_ids,'xy_m':result.network.xy_m,'edges':result.network.edges,\n"
                                       '                '
                                       "'radar_rows':input_data['rows'][result.network.point_ids], "
                                       "'radar_cols':input_data['cols'][result.network.point_ids],\n"
                                       '                '
                                       "'design_rad_per_parameter':input_data['design'],'candidate_parameters':input_data['candidates'],\n"
                                       '                '
                                       "'arc_parameters':result.arc_estimates.parameters,'arc_coherence':result.arc_estimates.coherence,\n"
                                       '                '
                                       "'arc_offset_rad':result.arc_estimates.offset_rad,'accepted_arcs':result.accepted_arcs,\n"
                                       '                '
                                       "'node_parameters':result.adjustment.nodes,'parameter_residuals':result.adjustment.residuals,\n"
                                       '                '
                                       "'node_ifg_phase_rad':result.phase_adjustment.node_phase_rad,'arc_integers':result.phase_adjustment.integers,\n"
                                       '                '
                                       "'arc_residual_rad':result.phase_adjustment.residual_rad,'arc_weighted_rss':result.phase_adjustment.weighted_rss,\n"
                                       '                '
                                       "'arc_objective':result.phase_adjustment.objective,'arc_updates':result.phase_adjustment.updates,\n"
                                       '                '
                                       "'arc_status':result.phase_adjustment.status,'acquisition_phase_rad':result.acquisition_adjustment.nodes.T,\n"
                                       '                '
                                       "'temporal_ifg_residual_rad':result.acquisition_adjustment.residuals.T,\n"
                                       '                '
                                       "'temporal_weighted_rss':result.acquisition_adjustment.weighted_rss}\n"
                                       '            for k,v in arrays.items(): f.create_dataset(k,data=v)\n'
                                       '            '
                                       "f.attrs['spatial_redundancy']=result.phase_adjustment.redundancy\n"
                                       '            '
                                       "f.attrs['temporal_redundancy']=result.acquisition_adjustment.redundancy\n"
                                       '            robust=result.robust_adjustment\n'
                                       '            if robust is not None:\n'
                                       '                '
                                       "f.create_dataset('parameter_arc_weights',data=robust.weights)\n"
                                       '                '
                                       "f.create_dataset('parameter_scaled_residual',data=robust.scaled_residual)\n"
                                       '                '
                                       "f.create_dataset('parameter_scales',data=input_data['parameter_scales'])\n"
                                       "                f.attrs['robust_iterations']=robust.iterations\n"
                                       "                f.attrs['robust_converged']=robust.converged\n"
                                       '        os.link(tmp,output)\n'
                                       '    finally: tmp.unlink(missing_ok=True)\n'
                                       '    return output\n'
                                       '\n'
                                       '\n'
                                       'def run_adaptive_command(args):\n'
                                       "    if args.command not in ('control-estimate','ds-link'): raise "
                                       "ValueError('unknown adaptive command')\n"
                                       '    '
                                       'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                       '    project=import_gamma_project(args.gamma_root)\n'
                                       '    with np.load(args.input,allow_pickle=False) as inp:\n'
                                       "        _check_dates(project,inp['dates'])\n"
                                       "        if args.command=='ds-link':\n"
                                       '            from pystamps.workflows.ds_gamma import link_gamma_targets\n'
                                       '            '
                                       "output=link_gamma_targets(project,inp['rows'],inp['cols'],args.output,\n"
                                       '                '
                                       'phase_aligned=args.phase_aligned,max_ks=args.max_ks,radius=args.radius,\n'
                                       '                '
                                       'min_samples=args.min_samples,reference=args.reference_epoch,tile_size=args.tile_size,\n'
                                       '                '
                                       "backend=args.backend,budget=budget,amplitude_scale=inp['amplitude_scale'] "
                                       "if 'amplitude_scale' in inp else None)\n"
                                       '        else:\n'
                                       '            from pystamps.workflows.control_parameters import '
                                       'estimate_gamma_control_parameters\n'
                                       "            pairs=inp['ifg_pairs']\n"
                                       "            if pairs.dtype.kind not in 'iu' or not "
                                       'np.array_equal(pairs,project.network.pairs):\n'
                                       "                raise ValueError('ifg_pairs must exactly match directed "
                                       "zero-based GAMMA network order')\n"
                                       '            '
                                       "result=estimate_gamma_control_parameters(project,inp['rows'],inp['cols'],inp['xy_m'],inp['quality'],\n"
                                       '                '
                                       "inp['design'],inp['candidates'],cell_m=args.cell_m,reference_point_id=args.reference_point_id,\n"
                                       '                '
                                       'min_coherence=args.min_coherence,neighbors=args.neighbors,per_cell=args.per_cell,max_arc_m=args.max_arc_m,\n'
                                       '                '
                                       'budget=budget,scratch_dir=args.scratch_dir,reference_epoch=args.reference_epoch,prior_weight=args.prior_weight,\n'
                                       "                parameter_scales=inp['parameter_scales'] if "
                                       "'parameter_scales' in inp else None,huber_delta=args.huber_delta)\n"
                                       '            output=_write_control(args.output,project,result,inp)\n'
                                       "    print(f'[EXPERIMENTAL] {output}')\n"
                                       '    return 0\n',
 'pystamps/workflows/control_parameters.py': '"""Experimental DePSI-inspired control-parameter estimation on '
                                             'GAMMA DIFF.\n'
                                             '\n'
                                             'The caller supplies projected coordinates, quality, physical phase '
                                             'design,\n'
                                             'candidate grid and references. Optional prior-constrained integer '
                                             'adjustment\n'
                                             'and temporal inversion yield source-phase time series, not '
                                             'displacement.\n'
                                             '"""\n'
                                             'from __future__ import annotations\n'
                                             'from dataclasses import dataclass\n'
                                             'from pathlib import Path\n'
                                             'import shutil\n'
                                             'import tempfile\n'
                                             'import numpy as np\n'
                                             'from pystamps.network.control import ControlNetwork, '
                                             'build_control_network\n'
                                             'from pystamps.network.adjustment import NetworkSolution, '
                                             'adjust_network\n'
                                             'from pystamps.network.robust import RobustNetworkSolution, '
                                             'robust_adjust_network\n'
                                             'from pystamps.network.ambiguity import AmbiguitySolution, '
                                             'resolve_arc_ambiguities\n'
                                             'from pystamps.phase.arc_estimation import ArcSearchResult, '
                                             'search_arc_parameters\n'
                                             'from pystamps.runtime.resources import ResourceBudget\n'
                                             '\n'
                                             '@dataclass(frozen=True, slots=True)\n'
                                             'class ControlParameterResult:\n'
                                             '    network: ControlNetwork\n'
                                             '    arc_estimates: ArcSearchResult\n'
                                             '    accepted_arcs: np.ndarray\n'
                                             '    adjustment: NetworkSolution\n'
                                             '    reference_point_id: int\n'
                                             '    phase_adjustment: AmbiguitySolution | None = None\n'
                                             '    acquisition_adjustment: NetworkSolution | None = None\n'
                                             '    reference_epoch: int | None = None\n'
                                             '    robust_adjustment: RobustNetworkSolution | None = None\n'
                                             '\n'
                                             'def estimate_gamma_control_parameters(project, radar_rows, '
                                             'radar_cols, xy_m, quality,\n'
                                             '                                      design, candidates, *, '
                                             'cell_m,\n'
                                             '                                      reference_point_id, '
                                             'min_coherence,\n'
                                             '                                      per_cell=4, min_quality=0.0, '
                                             'neighbors=6,\n'
                                             '                                      max_arc_m=np.inf, '
                                             'budget=None, scratch_dir=None,\n'
                                             '                                      reference_epoch=None, '
                                             'prior_weight=0.05,\n'
                                             '                                      parameter_scales=None, '
                                             'huber_delta=1.5):\n'
                                             '    """Sample only control points; keep arc phase observations on '
                                             'scratch disk.\n'
                                             '\n'
                                             '    Design rows must align exactly to project.network.pairs. '
                                             'Parameters\n'
                                             '    correspond to signed source-phase differences; explicit '
                                             'conversion to\n'
                                             "    LOS/vertical displacement belongs to the caller's design. All "
                                             'selected\n'
                                             '    points must have finite nonzero complex samples; missing '
                                             'patterns are\n'
                                             '    not yet supported. Adjusted node parameters are relative to the '
                                             'datum,\n'
                                             '    using equal weights by default. Optional explicit parameter '
                                             'scales enable\n'
                                             '    robust relative weighting; coherence is not an absolute '
                                             'variance.\n'
                                             '    """\n'
                                             '    budget=budget or ResourceBudget.detect()\n'
                                             '    rows=np.asarray(radar_rows); cols=np.asarray(radar_cols)\n'
                                             '    n=len(xy_m)\n'
                                             '    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not '
                                             "in 'iu' or cols.dtype.kind not in 'iu':\n"
                                             "        raise ValueError('zero-based integer radar coordinates must "
                                             "align with scatterers')\n"
                                             "    if not 0<=min_coherence<=1: raise ValueError('min_coherence "
                                             "outside [0,1]')\n"
                                             '    A=np.asarray(design,dtype=np.float64)\n'
                                             '    t=len(project.network.pairs)\n'
                                             "    if A.ndim!=2 or len(A)!=t or t<2: raise ValueError('design must "
                                             "align to GAMMA interferogram order')\n"
                                             '    '
                                             'net=build_control_network(xy_m,quality,cell_m=cell_m,per_cell=per_cell,\n'
                                             '         '
                                             'min_quality=min_quality,neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)\n'
                                             "    if net.component_count!=1: raise ValueError('initial control "
                                             "network is disconnected')\n"
                                             '    ids=net.point_ids; '
                                             'refs=np.flatnonzero(ids==reference_point_id)\n'
                                             "    if len(refs)!=1: raise ValueError('reference point not in "
                                             "selected control network')\n"
                                             '    m=len(net.edges); scratch=Path(scratch_dir) if scratch_dir is '
                                             'not None else None\n'
                                             '    if scratch is not None and not scratch.is_dir(): raise '
                                             "ValueError('scratch_dir must exist')\n"
                                             '    # Sort radar coordinates for locality, then restore network '
                                             'node order.\n'
                                             '    order=np.lexsort((cols[ids],rows[ids])); '
                                             'radar_r=rows[ids][order]; radar_c=cols[ids][order]\n'
                                             '    if '
                                             'np.unique(np.column_stack((radar_r,radar_c)),axis=0).shape[0]!=len(ids):\n'
                                             "        raise ValueError('duplicate control radar coordinates')\n"
                                             '    if 64*len(ids)>budget.work_bytes:\n'
                                             "        raise MemoryError('control sample buffer exceeds working "
                                             "budget; reduce control density')\n"
                                             '    u,v=net.edges.T\n'
                                             '    with '
                                             "tempfile.TemporaryDirectory(prefix='pystamps-control-',dir=scratch) "
                                             'as tmp:\n'
                                             '        if shutil.disk_usage(tmp).free < 4*m*t+1024**2: raise '
                                             "OSError('insufficient scratch space')\n"
                                             '        '
                                             "arcs=np.memmap(Path(tmp)/'arc_phase.f32',mode='w+',dtype=np.float32,shape=(m,t))\n"
                                             '        try:\n'
                                             '            # Process one interferogram at a time; no full raster '
                                             'or PS history loaded.\n'
                                             '            for j in range(t):\n'
                                             '                '
                                             'z_sorted=project.interferogram(j).sample(radar_r,radar_c)\n'
                                             '                if not np.iscomplexobj(z_sorted) or not '
                                             'np.isfinite(z_sorted).all() or np.any(np.abs(z_sorted)==0):\n'
                                             "                    raise ValueError(f'nonfinite, zero or "
                                             "noncomplex control phase in IFG {j}')\n"
                                             '                z=np.empty(len(ids),dtype=np.complex64); '
                                             'z[order]=z_sorted\n'
                                             '                z/=np.abs(z)\n'
                                             '                '
                                             'block=budget.block_rows(total_rows=m,bytes_per_row=64)\n'
                                             '                for a in range(0,m,block):\n'
                                             '                    b=min(a+block,m)\n'
                                             '                    '
                                             'arcs[a:b,j]=np.angle(z[v[a:b]]*z[u[a:b]].conj())\n'
                                             '            arcs.flush()\n'
                                             '            '
                                             'estimates=search_arc_parameters(arcs,A,candidates,budget=budget)\n'
                                             '            accepted=estimates.coherence>=min_coherence\n'
                                             '            m_ok=int(accepted.sum())\n'
                                             "            if m_ok<len(ids)-1: raise ValueError('too few accepted "
                                             "control arcs')\n"
                                             '            phase_solution=None; acquisition_solution=None; '
                                             'robust=None\n'
                                             '            if parameter_scales is not None:\n'
                                             '                '
                                             'robust=robust_adjust_network(len(ids),net.edges[accepted],estimates.parameters[accepted],\n'
                                             '                    '
                                             'parameter_scales=parameter_scales,reference=int(refs[0]),huber_delta=huber_delta)\n'
                                             '            if reference_epoch is not None:\n'
                                             '                n_epoch=len(project.network.acquisitions.dates)\n'
                                             '                if not 0<=reference_epoch<n_epoch: raise '
                                             "ValueError('invalid temporal reference')\n"
                                             '                # Explicit output and dense-array budget before '
                                             'materialization.\n'
                                             '                '
                                             'reserve=12*m_ok*t+24*len(ids)*t+8*len(ids)*n_epoch+128*(m_ok+len(ids)+n_epoch)\n'
                                             '                if reserve>=budget.work_bytes:\n'
                                             "                    raise MemoryError('control phase product "
                                             "exceeds budget; reduce control density or epoch span')\n"
                                             '                '
                                             'prior=estimates.parameters[accepted]@A.T+estimates.offset_rad[accepted,None]\n'
                                             '                independent=arcs[accepted]\n'
                                             '                '
                                             'sub=ResourceBudget(budget.cpu_threads,budget.work_bytes-reserve)\n'
                                             '                '
                                             'phase_solution=resolve_arc_ambiguities(len(ids),net.edges[accepted],independent,prior,\n'
                                             '                    '
                                             'reference=int(refs[0]),prior_weight=prior_weight,budget=sub,\n'
                                             '                    weights=robust.weights if robust is not None '
                                             'else None)\n'
                                             '                del prior,independent\n'
                                             '                '
                                             'acquisition_solution=adjust_network(n_epoch,project.network.pairs,phase_solution.node_phase_rad.T,\n'
                                             '                    reference=reference_epoch)\n'
                                             '        finally:\n'
                                             '            del arcs\n'
                                             '    accepted=estimates.coherence>=min_coherence\n'
                                             "    if np.count_nonzero(accepted)<len(ids)-1: raise ValueError('too "
                                             "few accepted control arcs')\n"
                                             '    solution=(robust.solution if robust is not None else\n'
                                             '              '
                                             'adjust_network(len(ids),net.edges[accepted],estimates.parameters[accepted],reference=int(refs[0])))\n'
                                             '    return '
                                             'ControlParameterResult(net,estimates,accepted,solution,int(reference_point_id),\n'
                                             '                                  '
                                             'phase_solution,acquisition_solution,reference_epoch,robust)\n',
 'pystamps/workflows/final_cli.py': '"""R10 hybrid workflow and read-only production acceptance commands."""\n'
                                    'from __future__ import annotations\n'
                                    'import json\n'
                                    'from pathlib import Path\n'
                                    'import numpy as np\n'
                                    'from pystamps.runtime.resources import ResourceBudget\n'
                                    '\n'
                                    '\n'
                                    'def register_final_commands(subparsers):\n'
                                    "    p=subparsers.add_parser('hybrid-fuse',help='Experimental PS-control "
                                    "constrained DS phase densification')\n"
                                    "    p.add_argument('--gamma-root',required=True)\n"
                                    "    p.add_argument('--control',required=True,help='control-estimate HDF5 "
                                    "output')\n"
                                    "    p.add_argument('--linked',required=True,help='ds-link HDF5 output')\n"
                                    "    p.add_argument('--input',required=True,help='NPZ: rows, cols, xy_m, "
                                    "dates, acquisition_design, candidates')\n"
                                    "    p.add_argument('--output',required=True,help='New hybrid HDF5 product')\n"
                                    "    p.add_argument('--same-geometry',action='store_true',required=True,\n"
                                    "                   help='Confirm the same radar grid, metric CRS and phase "
                                    "preprocessing for DIFF and aligned RSLC')\n"
                                    "    p.add_argument('--xy-crs',required=True,help='Projected metric CRS "
                                    "shared by control and target coordinates')\n"
                                    '    '
                                    "p.add_argument('--phase-sign',type=int,choices=(-1,1),required=True,help='Map "
                                    "SLC linked phase to directed GAMMA DIFF sign')\n"
                                    "    p.add_argument('--max-anchor-distance-m',type=float,required=True)\n"
                                    "    p.add_argument('--max-control-mismatch-rad',type=float,required=True)\n"
                                    "    p.add_argument('--max-anchor-spread-rad',type=float,required=True)\n"
                                    "    p.add_argument('--min-dominant-fraction',type=float,required=True)\n"
                                    "    p.add_argument('--min-model-score',type=float,required=True)\n"
                                    "    p.add_argument('--min-shp',type=int,default=8)\n"
                                    "    p.add_argument('--min-score-gap',type=float,default=0)\n"
                                    "    p.add_argument('--neighbors',type=int,default=4)\n"
                                    "    p.add_argument('--min-anchors',type=int,default=2)\n"
                                    "    p.add_argument('--wavelength-m',type=float)\n"
                                    "    p.add_argument('--phase-to-los-sign',type=int,choices=(-1,1),help='Map "
                                    "source phase to positive-toward-radar LOS equivalent')\n"
                                    "    p.add_argument('--cpu-threads',type=int,default=None)\n"
                                    "    p.add_argument('--work-mib',type=int,default=1024)\n"
                                    "    p=subparsers.add_parser('v2-acceptance',help='Read-only regression "
                                    "comparison of production engineering products')\n"
                                    "    p.add_argument('--baseline',required=True,help='Directory containing "
                                    "baseline corrected_timeseries.h5 and velocity NPZ files')\n"
                                    "    p.add_argument('--candidate',required=True,help='Separate V2 "
                                    "engineering-product directory')\n"
                                    "    p.add_argument('--output',required=True,help='New JSON acceptance "
                                    "report')\n"
                                    "    p.add_argument('--timeseries-tolerance-mm',type=float,default=0.1)\n"
                                    "    p.add_argument('--velocity-tolerance-mm-yr',type=float,default=0.1)\n"
                                    "    p.add_argument('--baseline-time-log',help='Successful GNU /usr/bin/time "
                                    "-v baseline record')\n"
                                    "    p.add_argument('--candidate-time-log',help='Successful GNU /usr/bin/time "
                                    "-v candidate record')\n"
                                    "    p.add_argument('--max-runtime-ratio',type=float,default=1.10)\n"
                                    "    p.add_argument('--max-rss-ratio',type=float,default=1.10)\n"
                                    "    p.add_argument('--work-mib',type=int,default=1024)\n"
                                    '\n'
                                    '\n'
                                    'def run_final_command(args):\n'
                                    '    '
                                    "budget=ResourceBudget.detect(cpu_threads=getattr(args,'cpu_threads',None),work_bytes=args.work_mib*1024**2)\n"
                                    "    if args.command=='hybrid-fuse':\n"
                                    '        from pystamps.io.gamma import import_gamma_project\n'
                                    '        from pystamps.workflows.hybrid import fuse_gamma_ps_ds\n'
                                    '        project=import_gamma_project(args.gamma_root)\n'
                                    '        with np.load(args.input,allow_pickle=False) as inp:\n'
                                    '            '
                                    'path=fuse_gamma_ps_ds(project,args.control,args.linked,inp,args.output,\n'
                                    '                '
                                    'same_geometry=args.same_geometry,phase_sign=args.phase_sign,xy_crs=args.xy_crs,\n'
                                    '                '
                                    'max_anchor_distance_m=args.max_anchor_distance_m,max_control_mismatch_rad=args.max_control_mismatch_rad,\n'
                                    '                '
                                    'max_anchor_spread_rad=args.max_anchor_spread_rad,min_dominant_fraction=args.min_dominant_fraction,\n'
                                    '                '
                                    'min_model_score=args.min_model_score,min_shp=args.min_shp,min_score_gap=args.min_score_gap,\n'
                                    '                '
                                    'neighbors=args.neighbors,min_anchors=args.min_anchors,budget=budget,wavelength_m=args.wavelength_m,\n'
                                    '                phase_to_los_sign=args.phase_to_los_sign)\n'
                                    "        print(f'[EXPERIMENTAL] {path}')\n"
                                    '        return 0\n'
                                    "    if args.command=='v2-acceptance':\n"
                                    '        from pystamps.workflows.acceptance import '
                                    'compare_production_products,write_report\n'
                                    '        if Path(args.output).exists(): raise FileExistsError(args.output)\n'
                                    '        '
                                    'report=compare_production_products(args.baseline,args.candidate,budget=budget,\n'
                                    '                '
                                    'timeseries_tolerance_mm=args.timeseries_tolerance_mm,velocity_tolerance_mm_yr=args.velocity_tolerance_mm_yr,\n'
                                    '                '
                                    'baseline_time_log=args.baseline_time_log,candidate_time_log=args.candidate_time_log,\n'
                                    '                '
                                    'max_runtime_ratio=args.max_runtime_ratio,max_rss_ratio=args.max_rss_ratio)\n'
                                    '        write_report(args.output,report)\n'
                                    '        print(json.dumps(report,indent=2,allow_nan=False))\n'
                                    '        return '
                                    "{'PASS_REGRESSION':0,'BLOCKED_PERFORMANCE_NOT_MEASURED':2,'FAIL':1}[report['status']]\n"
                                    "    raise ValueError('unknown final workflow command')\n",
 'pystamps/workflows/hybrid.py': '"""PS-control/DS densification in a shared source-phase datum.\n'
                                 '\n'
                                 'Input DIFF and aligned RSLC products must describe the same radar grid and\n'
                                 'phase preprocessing. This research path is model-dependent; agreement\n'
                                 'between anchors that share a DS observation does not certify integer fixes.\n'
                                 '"""\n'
                                 'from __future__ import annotations\n'
                                 'from pathlib import Path\n'
                                 'import os\n'
                                 'import tempfile\n'
                                 'import h5py\n'
                                 'import numpy as np\n'
                                 'from scipy.spatial import cKDTree\n'
                                 'from pystamps.phase.referenced_search import search_referenced_phase\n'
                                 'from pystamps.runtime.resources import ResourceBudget\n'
                                 '\n'
                                 "STATUS = {0: 'accepted', 1: 'invalid DS quality', 2: 'insufficient accepted "
                                 "anchors',\n"
                                 "          3: 'inconsistent anchor solutions', 4: 'duplicate PS radar "
                                 "position'}\n"
                                 '\n'
                                 '\n'
                                 'def _phase_reference(z, reference):\n'
                                 '    z=np.asarray(z,dtype=np.complex64)\n'
                                 '    amp=np.abs(z)\n'
                                 '    '
                                 'valid=np.isfinite(z).all(axis=1)&np.isfinite(amp).all(axis=1)&(amp>0).all(axis=1)\n'
                                 '    out=np.full(z.shape,np.nan+1j*np.nan,dtype=np.complex64)\n'
                                 '    unit=z[valid]/amp[valid]\n'
                                 '    out[valid]=unit*unit[:,reference,None].conj()\n'
                                 '    return out,valid\n'
                                 '\n'
                                 '\n'
                                 'def _sample_anchors(project, rows, cols, shape, reference, sign):\n'
                                 '    order=np.lexsort((cols,rows)); t=len(project.network.acquisitions.dates)\n'
                                 '    z=np.empty((len(rows),t),dtype=np.complex64)\n'
                                 '    for i in range(t):\n'
                                 '        reader=project.rslc(i)\n'
                                 "        if reader.shape!=shape or np.dtype(reader.dtype).kind!='c':\n"
                                 "            raise ValueError('aligned RSLC and DIFF must use the same complex "
                                 "radar grid')\n"
                                 '        z[order,i]=reader.sample(rows[order],cols[order])\n'
                                 '    z,valid=_phase_reference(z,reference)\n'
                                 '    if sign==-1: z=z.conj()\n'
                                 '    return z,valid\n'
                                 '\n'
                                 '\n'
                                 'def fuse_gamma_ps_ds(project, control_path, linked_path, target_data, output, '
                                 '*,\n'
                                 '                     same_geometry, phase_sign, xy_crs, max_anchor_distance_m,\n'
                                 '                     max_control_mismatch_rad, max_anchor_spread_rad,\n'
                                 '                     min_dominant_fraction, min_model_score, min_shp=8,\n'
                                 '                     min_score_gap=0.0, neighbors=4, min_anchors=2,\n'
                                 '                     budget=None, wavelength_m=None, phase_to_los_sign=None):\n'
                                 '    """Densify from multiple PS anchors using bounded differential-phase '
                                 'hypotheses.\n'
                                 '\n'
                                 '    target_data is an NPZ-like mapping: rows, cols, xy_m, dates,\n'
                                 '    acquisition_design (epochs, parameters), candidates (hypotheses, '
                                 'parameters).\n'
                                 '    The design maps *differential* parameter values to source-phase radians.\n'
                                 '    It must be zero at the same acquisition datum. Output includes all PS and '
                                 'DS\n'
                                 '    rows, but rejected DS rows remain NaN. No interpolation replaces '
                                 'observations.\n'
                                 '    """\n'
                                 '    if same_geometry is not True or not isinstance(xy_crs,str) or not '
                                 'xy_crs.strip():\n'
                                 "        raise ValueError('explicit common radar geometry and projected metric "
                                 "CRS required')\n"
                                 '    if phase_sign not in (-1,1) or not np.isfinite(max_anchor_distance_m) or '
                                 'max_anchor_distance_m<=0:\n'
                                 "        raise ValueError('explicit phase sign and positive finite anchor radius "
                                 "required')\n"
                                 '    if not (0<max_control_mismatch_rad<=np.pi and '
                                 '0<max_anchor_spread_rad<np.pi):\n'
                                 "        raise ValueError('phase mismatch/spread limits must be positive and "
                                 "below one half cycle')\n"
                                 '    if not (0<=min_dominant_fraction<=1 and -1<=min_model_score<=1 and '
                                 '0<=min_score_gap<=2):\n'
                                 "        raise ValueError('invalid phase quality limits')\n"
                                 '    if not (2<=min_anchors<=neighbors and min_shp>=2):\n'
                                 "        raise ValueError('require at least two anchors and two SHP samples')\n"
                                 '    if (wavelength_m is None)!=(phase_to_los_sign is None):\n'
                                 "        raise ValueError('wavelength and phase-to-LOS sign must be specified "
                                 "together')\n"
                                 '    if wavelength_m is not None and (not np.isfinite(wavelength_m) or '
                                 'wavelength_m<=0 or phase_to_los_sign not in (-1,1)):\n'
                                 "        raise ValueError('invalid wavelength or LOS sign')\n"
                                 '    budget=budget or ResourceBudget.detect()\n'
                                 "    dates=project.network.acquisitions.dates.astype('datetime64[D]')\n"
                                 '    t=len(dates)\n'
                                 "    rows=np.asarray(target_data['rows']); cols=np.asarray(target_data['cols']); "
                                 "xy=np.asarray(target_data['xy_m'],dtype=np.float64)\n"
                                 "    A=np.asarray(target_data['acquisition_design'],dtype=np.float64); "
                                 "H=np.asarray(target_data['candidates'],dtype=np.float64)\n"
                                 '    n=len(rows)\n'
                                 "    if rows.shape!=(n,) or cols.shape!=(n,) or rows.dtype.kind not in 'iu' or "
                                 "cols.dtype.kind not in 'iu' or xy.shape!=(n,2) or not np.isfinite(xy).all() or "
                                 'n<1:\n'
                                 "        raise ValueError('finite target coordinates and integer radar indices "
                                 "required')\n"
                                 '    if not '
                                 "np.array_equal(np.asarray(target_data['dates']).astype('datetime64[D]'),dates):\n"
                                 "        raise ValueError('target dates differ from GAMMA source order')\n"
                                 '    if A.ndim!=2 or A.shape[0]!=t or not A.shape[1] or H.ndim!=2 or '
                                 'H.shape[1]!=A.shape[1] or len(H)<2:\n'
                                 "        raise ValueError('invalid differential-phase model or candidate grid')\n"
                                 '    if not np.isfinite(A).all() or not np.isfinite(H).all() or '
                                 'np.linalg.matrix_rank(A)!=A.shape[1] or len(np.unique(H,axis=0))!=len(H):\n'
                                 "        raise ValueError('full-rank finite design and distinct finite candidate "
                                 "rows required')\n"
                                 '    output=Path(output).expanduser().resolve()\n'
                                 '    if output.exists(): raise FileExistsError(output)\n'
                                 '    if not output.parent.is_dir(): raise FileNotFoundError(output.parent)\n'
                                 "    with h5py.File(control_path,'r') as c,h5py.File(linked_path,'r') as d:\n"
                                 "        if c.attrs.get('schema')!='pystamps.control_phase.v1' or "
                                 "d.attrs.get('schema')!='pystamps.ds_linked_phase.v1':\n"
                                 "            raise ValueError('unsupported control or linked-phase schema')\n"
                                 "        if not bool(d.attrs.get('phase_aligned',False)) or "
                                 "d.attrs.get('phase_convention')!='S_epoch * conj(S_reference)':\n"
                                 "            raise ValueError('unsupported DS phase convention or alignment')\n"
                                 '        for f in (c,d):\n'
                                 '            if not '
                                 "np.array_equal(f['dates'][:].astype('datetime64[D]'),dates):\n"
                                 "                raise ValueError('input product dates differ from GAMMA "
                                 "order')\n"
                                 "        if not np.array_equal(c['ifg_pairs'][:],project.network.pairs):\n"
                                 "            raise ValueError('control interferogram network differs from "
                                 "GAMMA')\n"
                                 "        ref=int(c.attrs['reference_epoch'])\n"
                                 "        if not 0<=ref<t or int(d.attrs['reference_epoch'])!=ref or "
                                 'np.max(np.abs(A[ref]))>1e-10:\n'
                                 "            raise ValueError('control, DS and design must share the same "
                                 "temporal datum')\n"
                                 "        if c['arc_status'].shape!=(len(project.network.pairs),) or "
                                 "c.attrs['spatial_redundancy']<1 or c.attrs['temporal_redundancy']<1 or "
                                 "np.any(c['arc_status'][:]!=0):\n"
                                 "            raise ValueError('redundant control graph and completed local "
                                 "integer search required')\n"
                                 "        if 'robust_converged' in c.attrs and not "
                                 "bool(c.attrs['robust_converged']):\n"
                                 "            raise ValueError('control robust adjustment has not converged')\n"
                                 "        if d['phasor'].dtype.kind!='c' or d['phasor'].shape!=(n,t) or "
                                 "d['radar_rows'].shape!=(n,) or d['radar_cols'].shape!=(n,) or "
                                 "d['shp_count'].shape!=(n,) or d['dominant_fraction'].shape!=(n,) or "
                                 "d['eigen_gap'].shape!=(n,):\n"
                                 "            raise ValueError('invalid DS product dimensions')\n"
                                 "        nr=c['point_ids'].shape[0]\n"
                                 "        if c['point_ids'].ndim!=1 or c['point_ids'].dtype.kind not in 'iu' or "
                                 "nr<min_anchors or c['acquisition_phase_rad'].shape!=(nr,t):\n"
                                 "            raise ValueError('invalid control product dimensions')\n"
                                 '        # Reserve arrays that persist across blocks; sparse inputs are not '
                                 'loaded as dense grids.\n'
                                 '        persistent=192*n+192*nr+96*nr*t+32*(A.size+H.size)+256*t*t\n'
                                 '        remaining=budget.work_bytes-persistent\n'
                                 "        if remaining<=0: raise MemoryError('control/target metadata exceeds "
                                 "working budget')\n"
                                 "        pr=c['radar_rows'][:]; pc=c['radar_cols'][:]; pxy=c['xy_m'][:]; "
                                 "ids=c['point_ids'][:]; pphase=c['acquisition_phase_rad'][:]\n"
                                 '        if pr.shape!=(nr,) or pc.shape!=(nr,) or pxy.shape!=(nr,2) or '
                                 "pr.dtype.kind not in 'iu' or pc.dtype.kind not in 'iu' or not "
                                 'np.isfinite(pxy).all() or not np.isfinite(pphase).all() or '
                                 'len(np.unique(ids))!=nr:\n'
                                 "            raise ValueError('invalid PS coordinates, identities or phase')\n"
                                 "        rid=np.flatnonzero(ids==int(c.attrs['reference_point_id']))\n"
                                 '        if len(rid)!=1 or not np.allclose(pphase[rid[0]],0,atol=1e-6,rtol=0) or '
                                 'not np.allclose(pphase[:,ref],0,atol=1e-6,rtol=0):\n'
                                 "            raise ValueError('control spatial or temporal datum is not zero')\n"
                                 '        shape=project.rslc(0).shape; height,width=shape\n'
                                 '        for i in range(len(project.network.pairs)):\n'
                                 '            if project.interferogram(i).shape!=shape:\n'
                                 "                raise ValueError('DIFF and RSLC radar grids differ; explicit "
                                 "geocoding/resampling is required')\n"
                                 '        for r,q in ((pr,pc),(rows,cols)):\n'
                                 '            if np.any(r<0) or np.any(q<0) or np.any(r>=height) or '
                                 'np.any(q>=width):\n'
                                 "                raise ValueError('radar index outside common grid')\n"
                                 '        pskeys=pr.astype(np.int64)*width+pc.astype(np.int64)\n'
                                 '        dskeys=rows.astype(np.int64)*width+cols.astype(np.int64)\n'
                                 '        if len(np.unique(pskeys))!=nr or len(np.unique(dskeys))!=n:\n'
                                 "            raise ValueError('duplicate radar positions within input product')\n"
                                 '        duplicate=np.isin(dskeys,pskeys)\n'
                                 '        z,valid=_sample_anchors(project,pr,pc,shape,ref,phase_sign)\n'
                                 "        if not valid[rid[0]]: raise ValueError('spatial reference has invalid "
                                 "RSLC samples')\n"
                                 '        mismatch=np.full(nr,np.nan)\n'
                                 '        '
                                 'mismatch[valid]=np.sqrt(np.mean(np.angle(z[valid]*z[rid[0]].conj()*np.exp(-1j*pphase[valid]))**2,axis=1))\n'
                                 '        good=np.flatnonzero(valid & (mismatch<=max_control_mismatch_rad))\n'
                                 '        if len(good)<min_anchors:\n'
                                 "            raise ValueError('too few PS anchors agree with aligned RSLC source "
                                 "phase; check sign/preprocessing')\n"
                                 '        tree=cKDTree(pxy[good]); k=min(neighbors,len(good))\n'
                                 '        # Half of remaining memory for per-target arrays, half for model '
                                 'search.\n'
                                 '        row_bytes=256*k*t+256*t+512*k+512\n'
                                 '        block=min(n,max(1,(remaining//2)//row_bytes),4096)\n'
                                 "        if row_bytes>remaining//2: raise MemoryError('insufficient hybrid "
                                 "target scratch budget')\n"
                                 '        sub=ResourceBudget(budget.cpu_threads,remaining//2)\n'
                                 '        '
                                 "fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); "
                                 'os.close(fd); tmp=Path(name)\n'
                                 '        try:\n'
                                 "            with h5py.File(tmp,'w') as f:\n"
                                 '                '
                                 "f.attrs.update(schema='pystamps.hybrid_phase.v1',status='experimental',phase_units='rad',\n"
                                 '                    '
                                 "reference_point_id=int(c.attrs['reference_point_id']),reference_epoch=ref,\n"
                                 '                    '
                                 'source_phase_sign=int(phase_sign),xy_crs=xy_crs,control_source=str(Path(control_path).resolve()),\n'
                                 '                    '
                                 'ds_source=str(Path(linked_path).resolve()),same_geometry=True,\n'
                                 "                    model='referenced differential candidate search; local "
                                 "model-dependent integer initialization',\n"
                                 '                    '
                                 'max_anchor_distance_m=max_anchor_distance_m,max_control_mismatch_rad=max_control_mismatch_rad,\n'
                                 '                    '
                                 'max_anchor_spread_rad=max_anchor_spread_rad,min_dominant_fraction=min_dominant_fraction,\n'
                                 '                    '
                                 'min_model_score=min_model_score,min_score_gap=min_score_gap,min_shp=min_shp,min_anchors=min_anchors,\n'
                                 "                    status_codes='; '.join(f'{key}: {value}' for key,value in "
                                 'STATUS.items()))\n'
                                 "                f.create_dataset('dates',data=dates.astype('S10')); "
                                 "f.create_dataset('ifg_pairs',data=project.network.pairs)\n"
                                 '                '
                                 "f.create_dataset('acquisition_design_rad_per_parameter',data=A); "
                                 "f.create_dataset('candidate_parameters',data=H)\n"
                                 "                f.create_dataset('radar_rows',data=np.r_[pr,rows]); "
                                 "f.create_dataset('radar_cols',data=np.r_[pc,cols]); "
                                 "f.create_dataset('xy_m',data=np.vstack((pxy,xy)))\n"
                                 '                '
                                 "f.create_dataset('source_type',data=np.r_[np.zeros(nr,np.uint8),np.ones(n,np.uint8)])\n"
                                 "                f.create_dataset('source_index',data=np.r_[ids,np.arange(n)])\n"
                                 "                f.create_dataset('control_anchor_mismatch_rad',data=mismatch)\n"
                                 '                '
                                 "f.create_dataset('control_anchor_eligible',data=np.isin(np.arange(nr),good))\n"
                                 '                chunk=(min(nr+n,256),t)\n'
                                 '                '
                                 "ph=f.create_dataset('acquisition_phase_rad',shape=(nr+n,t),dtype='float64',chunks=chunk,fillvalue=np.nan); "
                                 'ph[:nr]=pphase\n'
                                 '                '
                                 "status=f.create_dataset('point_status',shape=(nr+n,),dtype='uint8',fillvalue=0)\n"
                                 '                '
                                 "count=f.create_dataset('anchor_count',shape=(nr+n,),dtype='int32',fillvalue=0)\n"
                                 '                '
                                 "spread=f.create_dataset('anchor_spread_rad',shape=(nr+n,),dtype='float32',fillvalue=np.nan)\n"
                                 '                '
                                 "aid=f.create_dataset('anchor_point_ids',shape=(nr+n,k),dtype='int64',fillvalue=-1)\n"
                                 '                '
                                 "score_ds=f.create_dataset('anchor_model_score',shape=(nr+n,k),dtype='float32',fillvalue=np.nan)\n"
                                 '                '
                                 "gap_ds=f.create_dataset('anchor_score_gap',shape=(nr+n,k),dtype='float32',fillvalue=np.nan)\n"
                                 '                '
                                 "index_ds=f.create_dataset('anchor_candidate_index',shape=(nr+n,k),dtype='int64',fillvalue=-1)\n"
                                 '                '
                                 "f.create_dataset('ds_shp_count',shape=(nr+n,),dtype='int32',fillvalue=0)\n"
                                 '                '
                                 "f.create_dataset('ds_dominant_fraction',shape=(nr+n,),dtype='float32',fillvalue=np.nan)\n"
                                 '                los=None; factor=None\n'
                                 '                if wavelength_m is not None:\n'
                                 '                    factor=phase_to_los_sign*wavelength_m*1000/(4*np.pi)\n'
                                 '                    '
                                 "f.attrs.update(wavelength_m=wavelength_m,phase_to_los_sign=int(phase_to_los_sign),los_positive='toward "
                                 "radar',los_units='mm',los_interpretation='source-phase equivalent; not "
                                 "independently atmosphere-corrected displacement')\n"
                                 '                    '
                                 "los=f.create_dataset('los_equivalent_mm',shape=(nr+n,t),dtype='float32',chunks=chunk,fillvalue=np.nan); "
                                 'los[:nr]=pphase*factor\n'
                                 '                for a in range(0,n,block):\n'
                                 '                    b=min(n,a+block); size=b-a; sl=slice(nr+a,nr+b)\n'
                                 "                    if not np.array_equal(rows[a:b],d['radar_rows'][a:b]) or "
                                 "not np.array_equal(cols[a:b],d['radar_cols'][a:b]):\n"
                                 "                        raise ValueError('target radar indices differ from DS "
                                 "product order')\n"
                                 "                    z_ds=d['phasor'][a:b]\n"
                                 '                    raw,valid_ds=_phase_reference(z_ds,ref)\n'
                                 '                    valid_ds &= np.abs(z_ds[:,ref]-1)<=1e-5\n'
                                 '                    if phase_sign==-1: raw=raw.conj()\n'
                                 "                    shp=d['shp_count'][a:b]; frac=d['dominant_fraction'][a:b]; "
                                 "eg=d['eigen_gap'][a:b]\n"
                                 "                    f['ds_shp_count'][sl]=shp; "
                                 "f['ds_dominant_fraction'][sl]=frac\n"
                                 '                    '
                                 'ok=valid_ds&(shp>=min_shp)&np.isfinite(frac)&(frac>=min_dominant_fraction)&np.isfinite(eg)&(eg>0)&~duplicate[a:b]\n'
                                 '                    '
                                 'st=np.where(duplicate[a:b],4,np.where(ok,2,1)).astype(np.uint8)\n'
                                 '                    '
                                 'dist,j=tree.query(xy[a:b],k=k,distance_upper_bound=max_anchor_distance_m,workers=budget.cpu_threads)\n'
                                 '                    keep=ok[:,None] & np.isfinite(dist) & (j<len(good))\n'
                                 '                    rr,kk=np.where(keep)\n'
                                 '                    estimate=np.full((size,k,t),np.nan); '
                                 'score=np.full((size,k),np.nan); gaps=score.copy(); '
                                 'ai=np.full((size,k),-1,dtype=np.int64); ci=ai.copy()\n'
                                 '                    if len(rr):\n'
                                 '                        control_ix=good[j[rr,kk]]\n'
                                 '                        diff=raw[rr]*z[control_ix].conj()\n'
                                 '                        '
                                 'result=search_referenced_phase(diff,A,H,reference=ref,budget=sub)\n'
                                 '                        score[rr,kk]=result.score; '
                                 'gaps[rr,kk]=result.score_gap; ai[rr,kk]=ids[control_ix]; '
                                 'ci[rr,kk]=result.candidate_index\n'
                                 '                        '
                                 'fit=(result.score>=min_model_score)&(result.score_gap>max(1e-10,min_score_gap))\n'
                                 '                        '
                                 'estimate[rr[fit],kk[fit]]=result.phase_rad[fit]+pphase[control_ix[fit]]\n'
                                 '                    accepted=np.isfinite(estimate).all(axis=2); '
                                 'counts=accepted.sum(axis=1)\n'
                                 '                    eligible=np.flatnonzero(counts>=min_anchors)\n'
                                 '                    out=np.full((size,t),np.nan); spr=np.full(size,np.nan)\n'
                                 '                    if len(eligible):\n'
                                 '                        vals=estimate[eligible]; '
                                 'spr[eligible]=np.max(np.nanmax(vals,axis=1)-np.nanmin(vals,axis=1),axis=1)\n'
                                 '                        agreed=eligible[spr[eligible]<=max_anchor_spread_rad]; '
                                 'st[eligible]=3; st[agreed]=0\n'
                                 '                        # Use nearest accepted anchor; do not treat correlated '
                                 'anchors as independent weights.\n'
                                 '                        primary=np.argmax(accepted[agreed],axis=1)\n'
                                 '                        out[agreed]=estimate[agreed,primary]; '
                                 'out[agreed,ref]=0\n'
                                 '                    ph[sl]=out; status[sl]=st; count[sl]=counts; '
                                 'spread[sl]=spr; aid[sl]=ai; score_ds[sl]=score; gap_ds[sl]=gaps; '
                                 'index_ds[sl]=ci\n'
                                 '                    if los is not None: los[sl]=out*factor\n'
                                 "                f.attrs['ps_count']=nr; f.attrs['ds_count']=n; "
                                 "f.attrs['ds_accepted_count']=sum(int(np.count_nonzero(status[a:min(nr+n,a+4096)]==0)) "
                                 'for a in range(nr,nr+n,4096))\n'
                                 '            os.link(tmp,output)\n'
                                 '        finally: tmp.unlink(missing_ok=True)\n'
                                 '    return output\n',
 'tests/test_v2_final.py': 'from types import SimpleNamespace\n'
                           'from pathlib import Path\n'
                           'import itertools\n'
                           'import h5py\n'
                           'import numpy as np\n'
                           'import pytest\n'
                           'from pystamps.runtime.resources import ResourceBudget\n'
                           'from pystamps.network.adjustment import adjust_network\n'
                           'from pystamps.network.robust import robust_adjust_network\n'
                           'from pystamps.phase.referenced_search import search_referenced_phase\n'
                           'from pystamps.io.gamma import GammaRasterReader\n'
                           'from pystamps.workflows.control_parameters import estimate_gamma_control_parameters\n'
                           'from pystamps.workflows.adaptive_cli import _write_control\n'
                           'from pystamps.workflows.ds_gamma import link_gamma_targets\n'
                           'from pystamps.workflows.hybrid import fuse_gamma_ps_ds\n'
                           'from pystamps.workflows.acceptance import compare_production_products, write_report\n'
                           '\n'
                           'BUDGET=ResourceBudget(2,32*1024**2)\n'
                           '\n'
                           '\n'
                           'def test_robust_parameter_graph():\n'
                           '    n=6; e=np.array(list(itertools.combinations(range(n),2)))\n'
                           '    truth=np.column_stack((np.arange(n)*.4,np.arange(n)*5.))\n'
                           '    y=truth[e[:,1]]-truth[e[:,0]]\n'
                           '    y[0]+=[30.,150.]\n'
                           '    plain=adjust_network(n,e,y)\n'
                           '    robust=robust_adjust_network(n,e,y,parameter_scales=[.1,.5],max_iterations=100)\n'
                           '    assert robust.converged and robust.weights[0]<.02 and np.all(robust.weights>0)\n'
                           '    assert '
                           'np.linalg.norm(robust.solution.nodes-truth)<np.linalg.norm(plain.nodes-truth)/10\n'
                           "    with pytest.raises(ValueError,match='redundant'):\n"
                           '        '
                           'robust_adjust_network(2,np.array([[0,1]]),np.ones((1,1)),parameter_scales=[1])\n'
                           '\n'
                           '\n'
                           'def test_referenced_phase_multiple_cycles_and_alias():\n'
                           '    A=np.array([0.,.71,1.87,3.8,5.7])[:,None]; H=np.arange(-4.,5.)[:,None]\n'
                           '    truth=np.array([2.,-3.])[:,None]@A.T\n'
                           '    z=np.exp(1j*truth)\n'
                           '    s=search_referenced_phase(z,A,H,reference=0,budget=BUDGET)\n'
                           '    np.testing.assert_allclose(s.phase_rad,truth,atol=1e-10)\n'
                           '    np.testing.assert_allclose(s.score,1,atol=1e-10)\n'
                           '    assert np.all(s.score_gap>0.01)\n'
                           '    # Exact alias on an integer-spaced temporal axis is not uniquely resolved.\n'
                           '    a=np.arange(5.)[:,None]\n'
                           '    '
                           'r=search_referenced_phase(np.ones((1,5),complex),a,np.array([[0.],[2*np.pi]]),reference=0,budget=BUDGET)\n'
                           '    assert r.score_gap[0]<1e-10\n'
                           "    with pytest.raises(ValueError,match='zero at reference'):\n"
                           '        search_referenced_phase(z,A+1,H,reference=0,budget=BUDGET)\n'
                           '\n'
                           '\n'
                           'def _reader_series(tmp_path,arrays,name):\n'
                           '    out=[]\n'
                           '    for i,z in enumerate(arrays):\n'
                           "        p=tmp_path/f'{i}.{name}'; z.astype('>c8').tofile(p)\n"
                           '        '
                           "out.append(GammaRasterReader.open(p,width=z.shape[1],length=z.shape[0],dtype='fcomplex'))\n"
                           '    return out\n'
                           '\n'
                           '\n'
                           'def _hybrid_fixture(tmp_path):\n'
                           '    '
                           "dates=np.array(['2020-01-01','2020-01-03','2020-01-07','2020-01-12','2020-01-23'],dtype='datetime64[D]')\n"
                           '    t=np.array([0.,.71,1.87,3.8,5.7]); design=t[:,None]; '
                           'pairs=np.array(list(itertools.combinations(range(len(t)),2)))\n'
                           '    A=design[pairs[:,1]]-design[pairs[:,0]]; H=np.arange(-4.,5.)[:,None]\n'
                           '    slopes=np.full((9,12),3.); slopes[1,[1,5,9]]=[0.,1.,2.]\n'
                           '    arrays=[np.exp(1j*slopes*p) for p in t]\n'
                           '    for z in arrays: z[8,0]=0\n'
                           "    rs=_reader_series(tmp_path,arrays,'rslc')\n"
                           '    diff=_reader_series(tmp_path,[arrays[j]*arrays[i].conj() for i,j in '
                           "pairs],'diff')\n"
                           '    net=SimpleNamespace(acquisitions=SimpleNamespace(dates=dates),pairs=pairs)\n'
                           '    project=SimpleNamespace(network=net,rslc=lambda i:rs[i],interferogram=lambda '
                           'i:diff[i])\n'
                           '    pr=np.array([1,1,1]); pc=np.array([1,5,9]); pxy=np.column_stack((pc*10.,pr*10.))\n'
                           '    '
                           'control=estimate_gamma_control_parameters(project,pr,pc,pxy,np.ones(3),A,H,cell_m=100,\n'
                           '                '
                           'reference_point_id=0,min_coherence=.99,reference_epoch=0,neighbors=2,budget=BUDGET,\n'
                           '                parameter_scales=np.array([.5]))\n'
                           '    '
                           "control_path=_write_control(tmp_path/'control.h5',project,control,dict(rows=pr,cols=pc,design=A,candidates=H,parameter_scales=np.array([.5])))\n"
                           '    rows=np.array([6,1,8]); cols=np.array([5,5,0]); '
                           'xy=np.column_stack((cols*10.,rows*10.))\n'
                           '    '
                           "linked=link_gamma_targets(project,rows,cols,tmp_path/'ds.h5',phase_aligned=True,max_ks=.2,\n"
                           "            radius=1,min_samples=4,reference=0,budget=BUDGET,backend='python')\n"
                           '    '
                           'inp=dict(rows=rows,cols=cols,xy_m=xy,dates=dates,acquisition_design=design,candidates=H)\n'
                           "    kwargs=dict(same_geometry=True,phase_sign=1,xy_crs='test metric "
                           "CRS',max_anchor_distance_m=200.,\n"
                           '                '
                           'max_control_mismatch_rad=.2,max_anchor_spread_rad=.1,min_dominant_fraction=.8,\n'
                           '                '
                           'min_model_score=.99,min_shp=4,min_anchors=2,neighbors=3,budget=BUDGET)\n'
                           '    return project,control_path,linked,inp,kwargs,t\n'
                           '\n'
                           '\n'
                           'def test_hybrid_end_to_end_and_qc(tmp_path):\n'
                           '    project,c,d,inp,kw,t=_hybrid_fixture(tmp_path)\n'
                           '    with h5py.File(c) as f:\n'
                           "        assert f.attrs['robust_converged']\n"
                           "        np.testing.assert_allclose(f['parameter_arc_weights'][:],1.)\n"
                           '    '
                           "out=fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'hybrid.h5',**kw,wavelength_m=.0555,phase_to_los_sign=-1)\n"
                           '    with h5py.File(out) as f:\n'
                           "        np.testing.assert_array_equal(f['source_type'][:],[0,0,0,1,1,1])\n"
                           "        np.testing.assert_array_equal(f['point_status'][:],[0,0,0,0,4,1])\n"
                           '        '
                           "np.testing.assert_allclose(f['acquisition_phase_rad'][:4],np.arange(4.)[:,None]*t,atol=2e-6)\n"
                           "        assert np.isnan(f['acquisition_phase_rad'][4:]).all()\n"
                           "        assert f['anchor_count'][3]==3 and f['anchor_spread_rad'][3]<1e-5\n"
                           '        '
                           "np.testing.assert_allclose(f['los_equivalent_mm'][3],-3*t*.0555*1000/(4*np.pi),atol=2e-5)\n"
                           "        assert f.attrs['ds_accepted_count']==1\n"
                           '    with pytest.raises(FileExistsError): fuse_gamma_ps_ds(project,c,d,inp,out,**kw)\n'
                           "    with pytest.raises(ValueError,match='geometry'):\n"
                           '        '
                           "fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'invalid.h5',**dict(kw,same_geometry=False))\n"
                           "    with pytest.raises(ValueError,match='too few PS anchors'):\n"
                           '        '
                           "fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'wrong-sign.h5',**dict(kw,phase_sign=-1))\n"
                           '    # A too-restrictive distance gate must reject rather than interpolate.\n'
                           '    '
                           "f2=fuse_gamma_ps_ds(project,c,d,inp,tmp_path/'far.h5',**dict(kw,max_anchor_distance_m=1))\n"
                           "    with h5py.File(f2) as f: assert f['point_status'][3]==2 and "
                           "np.isnan(f['acquisition_phase_rad'][3]).all()\n"
                           '\n'
                           '\n'
                           'def _production_fixture(root,delta=0.,bad_nan=False):\n'
                           '    root.mkdir(); xy=np.array([[110.,37.],[110.1,37.1],[110.2,37.2]])\n'
                           '    v=np.arange(12.,dtype=np.float32).reshape(3,4); v[0,2]=np.nan\n'
                           '    if bad_nan: v[0,2]=0\n'
                           "    with h5py.File(root/'corrected_timeseries.h5','w') as f:\n"
                           '        for k,a in '
                           'dict(lonlat=xy,day=np.arange(4.),date_yyyymmdd=np.array([20200101,20200102,20200103,20200104]),\n'
                           '                    '
                           'master_ix_1based=np.array(1),reference_ps_0based=np.array([0]),los_master_ref_mm=v+delta,cumulative_mm=v+delta).items():\n'
                           '            f.create_dataset(k,data=a)\n'
                           "        f.attrs.update(formula_phase='test "
                           "formula',phase_to_los_mm=-4.5,sign_convention='toward "
                           "radar',cumulative_reference='first acquisition = 0 mm')\n"
                           '    z=np.arange(3.)+delta\n'
                           '    '
                           "np.savez_compressed(root/'velocity_full.npz',lonlat=xy,velocity_mm_yr=z,endpoint_velocity_mm_yr=z,residual_rms_mm=z,\n"
                           '                      '
                           'cumulative_last_mm=z,n_obs=4,master_ix_1based=1,wavelength_m=.0555)\n'
                           '    a=np.column_stack((z,z+1))\n'
                           '    '
                           "np.savez_compressed(root/'annual_velocity.npz',lonlat=xy,velocity_mm_yr=a,residual_rms_mm=a,\n"
                           '                      '
                           'years=np.array([2020,2021]),n_obs=np.array([4,4]),span_days=np.array([180.,180.]))\n'
                           '\n'
                           '\n'
                           'def _time_fixture(path,elapsed,rss):\n'
                           "    path.write_text(f'Elapsed (wall clock) time (h:mm:ss or m:ss): "
                           "{elapsed}\\nMaximum resident set size (kbytes): {rss}\\nExit status: 0\\n')\n"
                           '\n'
                           '\n'
                           'def test_production_acceptance_and_performance(tmp_path):\n'
                           "    a=tmp_path/'old'; b=tmp_path/'new'; _production_fixture(a); "
                           '_production_fixture(b,.01)\n'
                           '    report=compare_production_products(a,b,budget=BUDGET)\n'
                           "    assert report['numerical_passed'] and "
                           "report['status']=='BLOCKED_PERFORMANCE_NOT_MEASURED'\n"
                           "    assert report['metrics']['cumulative_mm']['finite_pairs']==11\n"
                           "    assert report['metrics']['cumulative_mm']['rmse']==pytest.approx(.01,abs=1e-6)\n"
                           "    l0=tmp_path/'time0'; l1=tmp_path/'time1'; _time_fixture(l0,'1:00.00',1000); "
                           "_time_fixture(l1,'1:05.00',1050)\n"
                           '    '
                           'report=compare_production_products(a,b,budget=BUDGET,baseline_time_log=l0,candidate_time_log=l1)\n'
                           "    assert report['status']=='PASS_REGRESSION'\n"
                           "    out=write_report(tmp_path/'acceptance.json',report); assert out.is_file()\n"
                           '    with pytest.raises(FileExistsError): write_report(out,report)\n'
                           "    _time_fixture(l1,'2:00.00',1050)\n"
                           '    assert '
                           "compare_production_products(a,b,budget=BUDGET,baseline_time_log=l0,candidate_time_log=l1)['status']=='FAIL'\n"
                           "    c=tmp_path/'bad'; _production_fixture(c,bad_nan=True)\n"
                           "    assert compare_production_products(a,c,budget=BUDGET)['status']=='FAIL'\n"
                           "    with h5py.File(b/'corrected_timeseries.h5','r+') as f: "
                           "f['reference_ps_0based'][0]=1\n"
                           "    with pytest.raises(ValueError,match='reference_ps'): "
                           'compare_production_products(a,b,budget=BUDGET)\n'
                           '\n'
                           '\n'
                           'def test_final_cli_help_and_explicit_parameters():\n'
                           '    import argparse\n'
                           '    from pystamps.workflows.final_cli import register_final_commands\n'
                           "    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True); "
                           'register_final_commands(s)\n'
                           '    '
                           "a=p.parse_args(['v2-acceptance','--baseline','a','--candidate','b','--output','c'])\n"
                           '    assert a.timeseries_tolerance_mm==.1\n'
                           "    assert 'hybrid-fuse' in s.choices\n"}


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def dirty_paths():
    raw=subprocess.check_output(['git','status','--porcelain=v1','-z','--untracked-files=all'])
    paths=set()
    for entry in raw.decode().split('\0'):
        if not entry: continue
        if 'R' in entry[:2] or 'C' in entry[:2]:
            raise RuntimeError('unexpected staged rename or copy; inspect git status')
        paths.add(entry[3:])
    return paths


def replace_once(src,old,new,path):
    if src.count(old)!=1: raise RuntimeError(f'anchor mismatch: {path}: {old[:80]}')
    return src.replace(old,new,1)


def migrate(root):
    writes=dict(FILES)
    for path,expected in EXPECTED_BASE.items():
        actual=hashlib.sha256((root/path).read_bytes()).hexdigest()
        if actual!=expected:
            raise RuntimeError(f'baseline mismatch: {path}; refusing to overwrite unexpected source')
    path='pystamps/cli.py'; src=(root/path).read_text(encoding='utf-8')
    src=replace_once(src,'    register_adaptive_commands(subparsers)\n','    register_adaptive_commands(subparsers)\n    from pystamps.workflows.final_cli import register_final_commands\n    register_final_commands(subparsers)\n',path)
    src=replace_once(src,'    if args.command in {"control-estimate", "ds-link"}:', '''    if args.command in {"hybrid-fuse", "v2-acceptance"}:
        from pystamps.workflows.final_cli import run_final_command
        return run_final_command(args)

    if args.command in {"control-estimate", "ds-link"}:''',path)
    writes[path]=src
    path='README.md'; src=(root/path).read_text(encoding='utf-8')
    marker='## V2 development workflows and regression gate'
    if marker in src: raise RuntimeError('README V2 marker already present')
    writes[path]=src.rstrip()+'''\n\n## V2 development workflows and regression gate

The named compatibility workflow is available through
`pystamps plan --workflow stamps-sbas`; legacy stage arguments remain supported.
The experimental control-network, DS phase-linking and PS/DS densification
commands are `control-estimate`, `ds-link` and `hybrid-fuse`. They do not replace
the established SBAS production workflow. `v2-acceptance` compares existing
engineering products and measured runtime/memory across versions. See
[R10 workflow and validation](docs/V2_MIGRATION_R10.md) and
[R08/R09 scientific interfaces](docs/V2_MIGRATION_R08_R09.md).
'''
    allowed_existing=set(EXPECTED_BASE)|{'pystamps/cli.py','README.md'}
    for path,src in writes.items():
        if (root/path).exists() and path not in allowed_existing:
            raise RuntimeError(f'refusing to overwrite existing file: {path}')
        if path.endswith('.py'): ast.parse(src,filename=path)
    for path,src in writes.items():
        p=root/path; p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(src.rstrip()+'\n',encoding='utf-8')
    print(f'[MIGRATED] {len(writes)} files',flush=True)
    return set(writes)


def run_logged(cmd,log,env):
    print('\n[RUN]', ' '.join(map(str,cmd)),flush=True)
    with log.open('w',encoding='utf-8') as out:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True); out.write(line)
            code=proc.wait()
    if code: raise RuntimeError(f'command failed ({code}); log: {log}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true',help='commit and push after all available tests pass')
    ap.add_argument('--resume',action='store_true',help='retest changes left after a failed run')
    args=ap.parse_args()
    os.environ.update(GIT_PAGER='cat',PAGER='cat')
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE):
        raise RuntimeError(f'expected {BRANCH} at {BASE}')
    allowed=set(FILES)|{'pystamps/cli.py','README.md'}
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
    logs=root.parent/('pystamps-v2-r10-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    # No Rust source or extension ABI change in R10: reuse the installed native
    # extension but explicitly verify it is available before complete regression.
    run_logged([sys.executable,'-c','from pystamps.kernels._stage2_native import ks_distance_sorted_rows; print(ks_distance_sorted_rows)'],logs/'native-import.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    for command in (['plan','--workflow','stamps-sbas'],['control-estimate','--help'],['ds-link','--help'],['hybrid-fuse','--help'],['v2-acceptance','--help']):
        run_logged([sys.executable,'-m','pystamps.cli',*command],logs/(command[0]+'.log'),env)
    run_logged(['cargo','test','--release','--workspace','--','--test-threads=1'],logs/'rust.log',env)
    if env.get('PYSTAMPS_GOLDEN_ROOT'):
        run_logged(['cargo','test','--release','-p','pystamps-core','--lib','validation_stage1','--','--ignored','--test-threads=1'],logs/'golden.log',env)
    else:
        (logs/'golden.log').write_text('BLOCKED_MISSING_DATASET: external Golden tests not run\n')
        print('[BLOCKED] External Golden dataset not configured',flush=True)
    (logs/'production-acceptance.log').write_text('BLOCKED: run v2-acceptance with separate real production output directories and comparable time logs.\n')
    print('[BLOCKED] Real GAMMA production performance and independent geodetic validation not measured',flush=True)
    unexpected=dirty_paths()-changed-{VERSION}
    if unexpected: raise RuntimeError(f'unexpected changes: {sorted(unexpected)}')
    if git('diff','--name-only','--',*sorted(changed)):
        raise RuntimeError('migration files changed after staging; inspect before resume')
    run_logged(['git','diff','--cached','--check'],logs/'final-diff-check.log',env)
    print('[PASS] Available tests; logs:',logs,flush=True)
    if args.push:
        subprocess.run(['git','--no-pager','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','feat: add hybrid PS DS research workflow and production regression acceptance'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] Real-data acceptance; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
