#!/usr/bin/env python3
"""S06: bounded multiple integer errors and point-dependent stochastic models.

Guarded migration from 9da9273; preserve the StaMPS production numerical path.
Run inside the existing local repository. Tests gate commit/push.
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

BASE='9da9273'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S06_INTEGER_STOCHASTIC.md'
VERSION='pystamps/_version.py'

FILES = {'docs/V2_S06_INTEGER_STOCHASTIC.md': '# S06: bounded multiple-integer hypotheses and heteroscedastic GLS\n'
                                      '\n'
                                      'Base `9da9273`. The established StaMPS-SBAS path and native kernels remain '
                                      'unchanged. The new geodetic workflows retain their S01–S04 HDF5 schemas; '
                                      'the added fields are backward-compatible. Older products without a '
                                      'variance-scale field imply scale=1, not a calibrated uncertainty.\n'
                                      '\n'
                                      '## Spatial integer consistency\n'
                                      '\n'
                                      '`network_adjustment.integer_solver` selects `tree_exchange` (legacy) or '
                                      '`conflict_branch` (new template default). The latter searches '
                                      'inconsistent-cycle hitting sets. Each branch excludes one edge of an '
                                      'inconsistent cycle. A candidate must keep the original spatial-reference '
                                      'component connected and satisfy `min_redundancy`. It minimizes the number '
                                      'of inconsistent arcs subject to `spatial_max_errors`; `min_consensus_gap` '
                                      'applies to the distinct connected integer assignments, with a conservative '
                                      'lower bound on candidates outside the allowed error count. '
                                      '`spatial_max_states` bounds exploration and pending states. The solver '
                                      'rejects a capped search (status 3), competing assignments (2), and an '
                                      'exhausted search without a feasible assignment (4). It never accepts a '
                                      'partially searched optimum. Bridge-dependent nodes follow the existing '
                                      'bridge policy. Quality is only a deterministic search-order heuristic, not '
                                      'a calibrated probability or inverse variance. This is a bounded '
                                      'maximum-consensus search, not global geodetic integer least squares or a '
                                      'complete DePSI MHT. Large inconsistent components may require subnetwork '
                                      'decomposition or a larger error budget; no unbounded performance claim '
                                      'follows.\n'
                                      '\n'
                                      '## Temporal integer hypotheses\n'
                                      '\n'
                                      'The existing correlated closure projection removes arbitrary acquisition '
                                      'deformation and the residual-height column. `temporal_max_errors=1` '
                                      'retains single-coordinate tests; `2` evaluates every one- and two-IFG '
                                      'signed-cycle alternative on detectable closure columns within '
                                      '`temporal_max_cycles`. For projected closure gradient g and Gram G, '
                                      'objective improvement is `-2*d.T@g-d.T@G@d`, with d in radians. A cap on '
                                      'required hypotheses (`temporal_max_hypotheses`) produces status 4, not a '
                                      'truncated candidate. A conservative chi-square bound over real-valued '
                                      'support alternatives and a Bonferroni factor, a minimum objective gap, and '
                                      'a passing alternative residual test are all required to label a candidate '
                                      'unique within the searched family. Post-selection probabilities are '
                                      'diagnostics; invisible epoch-consistent integer shifts and larger error '
                                      'supports are not certified. Candidate corrections are NOT applied. '
                                      '`temporal_qc=reject` excludes nonpassing point histories as before.\n'
                                      '\n'
                                      'New datasets: `temporal_qc_candidate_ifgs` (two zero-based IFG indices, -1 '
                                      'padding), `temporal_qc_candidate_cycle_vector` (additive signed cycles, '
                                      'zero padding), `temporal_qc_hypotheses` (required non-null hypotheses; on '
                                      'cap these were not evaluated). The old scalar index/cycle fields represent '
                                      'only single-IFG alternatives; for two-error proposals they are -1/0. '
                                      'Combined PS/DS products copy the control diagnostics and compute target '
                                      'diagnostics with their own settings.\n'
                                      '\n'
                                      '## Arc search policy\n'
                                      '\n'
                                      '`geodetic.search_policy` and `geodetic_densification.search_policy` select '
                                      '`local` (legacy default) or `strict`. Strict mode rejects an otherwise '
                                      'locally accepted solution if the grid peak count exceeds `max_seeds`, a '
                                      'selected local seed does not converge, or fewer than two distinct integer '
                                      'hypotheses converge. Status 8 denotes incomplete local integer search. '
                                      'This is intentionally conservative and may reduce coverage; even visiting '
                                      'every discrete grid peak does not certify the global correlated integer '
                                      'solution. The grid remains a two-parameter height/linear-velocity model.\n'
                                      '\n'
                                      '## Calibrated point-dependent covariance\n'
                                      '\n'
                                      'Optional `point_variance_scale` in each S01 or S04 input NPZ is a finite '
                                      'positive dimensionless **variance**, not standard-deviation, multiplier '
                                      'per input point. Its ordering must match rows/cols/xy_m. Missing scales '
                                      'explicitly default to one. The base point covariance remains `Q = D '
                                      'diag(epoch_sigma_rad^2) D.T + diag(ifg_sigma_rad^2)`, with calibration '
                                      'supplied by the user. For independent point noises with `Cov(e_i)=s_i Q`, '
                                      'the marginal arc covariance is `(s_u+s_v)Q`, and the spatial-reference '
                                      'relative covariance is `Cov(y_i,y_j)=delta_ij*s_i*Q+s_ref*Q`. Cholesky '
                                      'factors are reused with scalar rescaling. The joint GLS Schur elimination '
                                      'uses the actual individual and reference scales. Temporal residual '
                                      'projection is unchanged by a scalar covariance factor; closure tests, '
                                      'variance propagation and target GLS use the scaled covariance. The output '
                                      'scale vector is retained in arc, network, support and combined products. '
                                      'For DS, the linked phase still supplies integer proposals only; the final '
                                      'variance model is for measured DIFF. The DS-linked proposal covariance is '
                                      'a search metric, not a calibrated DS covariance. No automatic noise-scale '
                                      'calibration, spatial APS covariance in GLS, or complete APS '
                                      'cross-covariance is introduced.\n'
                                      '\n'
                                      '## Configuration and execution\n'
                                      '\n'
                                      '```yaml\n'
                                      'geodetic:\n'
                                      '  search_policy: local\n'
                                      '  max_seeds: 16\n'
                                      'network_adjustment:\n'
                                      '  integer_solver: conflict_branch\n'
                                      '  spatial_max_errors: 2\n'
                                      '  spatial_max_states: 4096\n'
                                      '  min_consensus_gap: 1\n'
                                      '  temporal_qc: diagnose\n'
                                      '  temporal_max_errors: 2\n'
                                      '  temporal_max_cycles: 2\n'
                                      '  temporal_max_hypotheses: 4000000\n'
                                      'geodetic_densification:\n'
                                      '  search_policy: local\n'
                                      '  temporal_qc: diagnose\n'
                                      '  temporal_max_errors: 2\n'
                                      '  temporal_max_hypotheses: 4000000\n'
                                      '```\n'
                                      '\n'
                                      'Run `pystamps process pystamps.yaml --plan` and the existing named '
                                      'workflow. Software-signature changes invalidate prior receipts; use a '
                                      'fresh work directory or rerun the dependent tasks. In managed execution '
                                      'the new solver is the template default; direct API/CLI defaults retain the '
                                      'previous solver and single-error tests for compatibility. Full regression '
                                      'is gated by the migration driver. Independent small-graph enumeration, '
                                      'full dense GLS, and synthetic HDF5 tests serve as numerical oracles. Real '
                                      'GAMMA performance and precision equivalence to DePSI are still required.\n',
 'pystamps/estimation/correlated_network.py': '"""Exact endpoint physical GLS with shared spatial-reference '
                                              'noise.\n'
                                              '\n'
                                              'For fixed integers and independent point noises with covariance '
                                              's_i Q,\n'
                                              'relative observations have covariance delta_ij s_i Q + s_ref Q, '
                                              'with missing masks.\n'
                                              "Eliminate each point's two parameters, solve a small epoch-domain "
                                              'Schur\n'
                                              'system for the common reference noise, and back-substitute. No '
                                              'dense\n'
                                              '(point*IFG)^2 matrix or independent-arc covariance fiction.\n'
                                              '"""\n'
                                              'from dataclasses import dataclass\n'
                                              'from collections import OrderedDict\n'
                                              'import numpy as np\n'
                                              'from scipy.linalg import cho_factor, cho_solve\n'
                                              'from scipy.stats import chi2\n'
                                              '\n'
                                              '@dataclass(frozen=True, slots=True)\n'
                                              'class PhysicalNetworkFit:\n'
                                              '    parameters: np.ndarray\n'
                                              '    covariance: np.ndarray\n'
                                              '    marginal_objective: np.ndarray\n'
                                              '    marginal_p: np.ndarray\n'
                                              '    dof: np.ndarray\n'
                                              '    reference_noise: np.ndarray\n'
                                              '    objective: float\n'
                                              '    degrees_of_freedom: int\n'
                                              '    p_value: float\n'
                                              '\n'
                                              '\n'
                                              'def _factor(Q):\n'
                                              '    return cho_factor(Q,lower=True,check_finite=True)\n'
                                              '\n'
                                              '\n'
                                              'def joint_physical_gls(relative, height, velocity, Q, *, '
                                              'reference, reference_height_m,\n'
                                              '                       min_observations=8, max_condition=1e4, '
                                              'cache_masks=4, point_variance_scale=None):\n'
                                              '    n,t=relative.shape; Q=np.asarray(Q,dtype=float); '
                                              'v=np.asarray(velocity,dtype=float)\n'
                                              '    if height.shape!=(n,t) or Q.shape!=(t,t) or v.shape!=(t,) or '
                                              'not np.isfinite(Q).all() or not np.allclose(Q,Q.T) or not '
                                              'np.isfinite(v).all() or not 0<=reference<n or not '
                                              'np.isfinite(reference_height_m):\n'
                                              "        raise ValueError('invalid physical network arrays or "
                                              "datum')\n"
                                              '    if min_observations<3 or max_condition<=1 or cache_masks<1: '
                                              "raise ValueError('invalid fit controls')\n"
                                              '    hr=np.asarray(height[reference],dtype=float)\n'
                                              "    if not np.isfinite(hr).all(): raise ValueError('reference "
                                              "height coefficients missing')\n"
                                              '    from pystamps.estimation.stochastic import '
                                              'point_variance_scales\n'
                                              '    vs=point_variance_scales(point_variance_scale,n); '
                                              'sr=vs[reference]\n'
                                              '    invQ=cho_solve(_factor(Q),np.eye(t))/sr; S=invQ.copy(); '
                                              'rhs=np.zeros(t)\n'
                                              '    cache=OrderedDict(); params=np.full((n,2),np.nan); '
                                              'cov=np.full((n,2,2),np.nan)\n'
                                              '    marginal=np.full(n,np.nan); pval=marginal.copy(); '
                                              'dof=np.zeros(n,dtype=np.int32)\n'
                                              '    def terms(i):\n'
                                              '        h=np.asarray(height[i],dtype=float); '
                                              'obs=np.asarray(relative[i],dtype=float)\n'
                                              "        if not np.isfinite(h).all(): raise ValueError('nonfinite "
                                              "endpoint geometry')\n"
                                              '        ix=np.flatnonzero(np.isfinite(obs))\n'
                                              '        if len(ix)<min_observations: return None\n'
                                              '        A=np.column_stack((h[ix],v[ix])); '
                                              'y=obs[ix]-(h[ix]-hr[ix])*reference_height_m\n'
                                              '        key=ix.tobytes()\n'
                                              '        if key in cache: W=cache.pop(key); cache[key]=W\n'
                                              '        else:\n'
                                              '            '
                                              'W=cho_solve(_factor(Q[np.ix_(ix,ix)]),np.eye(len(ix)))\n'
                                              '            cache[key]=W\n'
                                              '            if len(cache)>cache_masks: cache.popitem(last=False)\n'
                                              '        W=W/vs[i]\n'
                                              '        WA=W@A; N=A.T@WA; scale=np.sqrt(np.maximum(np.diag(N),0))\n'
                                              '        if np.any(scale<=np.finfo(float).tiny): return None\n'
                                              '        Ns=N/scale[:,None]/scale[None,:]\n'
                                              '        lam=np.linalg.eigvalsh(Ns)\n'
                                              '        if lam[0]<=0 or np.sqrt(lam[-1]/lam[0])>max_condition: '
                                              'return None\n'
                                              '        '
                                              'C=cho_solve(_factor(Ns),np.eye(2))/scale[:,None]/scale[None,:]\n'
                                              '        G=C@WA.T\n'
                                              '        return ix,A,y,W,WA,C,G\n'
                                              '    total_dof=0\n'
                                              '    for i in range(n):\n'
                                              '        if i==reference: continue\n'
                                              '        d=terms(i)\n'
                                              '        if d is None: continue\n'
                                              '        ix,A,y,W,WA,C,G=d\n'
                                              '        P=W-WA@G; P=(P+P.T)/2\n'
                                              '        S[np.ix_(ix,ix)]+=P; rhs[ix]-=P@y\n'
                                              '        r=y-A@(G@y); marginal[i]=float(r@W@r*vs[i]/(vs[i]+sr)); '
                                              'dof[i]=len(ix)-2\n'
                                              '        pval[i]=chi2.sf(marginal[i],dof[i]); total_dof+=dof[i]\n'
                                              "    if total_dof==0: raise ValueError('no estimable nonreference "
                                              "points after integer synchronization')\n"
                                              '    fac=_factor((S+S.T)/2); ref_noise=cho_solve(fac,rhs); '
                                              'Sinv=cho_solve(fac,np.eye(t))\n'
                                              '    objective=float(ref_noise@invQ@ref_noise)\n'
                                              '    params[reference]=0; cov[reference]=0\n'
                                              '    for i in np.flatnonzero(dof):\n'
                                              '        ix,A,y,W,WA,C,G=terms(int(i)); corrected=y+ref_noise[ix]\n'
                                              '        params[i]=G@corrected; cov[i]=C+G@Sinv[np.ix_(ix,ix)]@G.T\n'
                                              '        r=corrected-A@params[i]; objective+=float(r@W@r)\n'
                                              '    return '
                                              'PhysicalNetworkFit(params,cov,marginal,pval,dof,ref_noise,objective,int(total_dof),float(chi2.sf(objective,total_dof)))\n'
                                              '\n'
                                              '\n'
                                              'class TemporalProjector:\n'
                                              '    """Reuse a bounded temporal GLS projector by actual valid-IFG '
                                              'pattern."""\n'
                                              '    def '
                                              '__init__(self,pairs,Q,*,n_epochs,reference,cache_masks=4):\n'
                                              '        self.e=np.asarray(pairs); '
                                              'self.Q=np.asarray(Q,dtype=float)\n'
                                              '        self.n_epochs=n_epochs; self.reference=reference; '
                                              'self.cache_masks=cache_masks\n'
                                              '        if self.e.ndim!=2 or self.e.shape[1]!=2 or '
                                              "self.e.dtype.kind not in 'iu' or np.any(self.e<0) or "
                                              'np.any(self.e>=n_epochs) or '
                                              'self.Q.shape!=(len(self.e),len(self.e)) or not '
                                              '0<=reference<n_epochs or cache_masks<1:\n'
                                              "            raise ValueError('invalid temporal graph or "
                                              "covariance')\n"
                                              '        self.cache=OrderedDict()\n'
                                              '\n'
                                              '    def solve(self,y):\n'
                                              '        from scipy.sparse import coo_matrix\n'
                                              '        from scipy.sparse.csgraph import connected_components\n'
                                              '        e=self.e; y=np.asarray(y,dtype=float)\n'
                                              "        if y.shape!=(len(e),): raise ValueError('invalid temporal "
                                              "observations')\n"
                                              '        ix=np.flatnonzero(np.isfinite(y)); key=ix.tobytes()\n'
                                              '        out=np.full(self.n_epochs,np.nan); '
                                              'residual=np.full(len(e),np.nan)\n'
                                              '        if key in self.cache:\n'
                                              '            value=self.cache.pop(key); self.cache[key]=value\n'
                                              '        else:\n'
                                              '            a,b=e[ix].T\n'
                                              '            '
                                              '_,labels=connected_components(coo_matrix((np.ones(len(ix)*2),(np.r_[a,b],np.r_[b,a])),shape=(self.n_epochs,self.n_epochs)).tocsr(),directed=False)\n'
                                              '            nodes=np.flatnonzero(labels==labels[self.reference]); '
                                              'value=None\n'
                                              '            if len(nodes)>=2:\n'
                                              '                '
                                              'use=ix[(labels[a]==labels[self.reference])&(labels[b]==labels[self.reference])]; '
                                              'keep=nodes[nodes!=self.reference]\n'
                                              '                '
                                              'A=(e[use,1,None]==keep).astype(float)-(e[use,0,None]==keep).astype(float)\n'
                                              '                '
                                              'W=cho_solve(_factor(self.Q[np.ix_(use,use)]),np.eye(len(use)))\n'
                                              '                WA=W@A; fac=_factor(A.T@WA); '
                                              'P=cho_solve(fac,WA.T)\n'
                                              '                '
                                              'base=np.diag(cho_solve(fac,np.eye(len(keep)))).copy()\n'
                                              '                value=(use,keep,A,P,base)\n'
                                              '            self.cache[key]=value\n'
                                              '            if len(self.cache)>self.cache_masks: '
                                              'self.cache.popitem(last=False)\n'
                                              '        if value is None: return out,residual,0\n'
                                              '        use,keep,A,P,base=value; p=P@y[use]; '
                                              'out[self.reference]=0; out[keep]=p\n'
                                              '        residual[use]=y[use]-A@p\n'
                                              '        return out,residual,len(use)-len(keep)\n'
                                              '\n'
                                              '\n'
                                              '    def '
                                              'conditional_variance(self,y,height,velocity,parameter_covariance,*,spatial_reference=False,covariance_scale=1.):\n'
                                              '        """Use the same reference-connected GLS projection and '
                                              'fixed-integer BLUE covariance."""\n'
                                              '        from pystamps.estimation.phase_uncertainty import '
                                              'propagated_phase_diagonal\n'
                                              '        y=np.asarray(y,dtype=float); '
                                              'h=np.asarray(height,dtype=float); '
                                              'v=np.asarray(velocity,dtype=float)\n'
                                              '        if y.shape!=(len(self.e),) or h.shape!=y.shape or '
                                              'v.shape!=y.shape:\n'
                                              "            raise ValueError('invalid phase uncertainty axes')\n"
                                              '        if not np.isfinite(covariance_scale) or '
                                              'covariance_scale<=0: raise ValueError("invalid temporal covariance '
                                              'scale")\n'
                                              '        key=np.flatnonzero(np.isfinite(y)).tobytes()\n'
                                              '        if key not in self.cache: self.solve(y)\n'
                                              '        value=self.cache[key]\n'
                                              '        out=np.full(self.n_epochs,np.nan)\n'
                                              '        if value is None: return out\n'
                                              '        use,keep,A,P,base=value\n'
                                              '        if spatial_reference:\n'
                                              '            out[keep]=0.\n'
                                              '        else:\n'
                                              '            '
                                              'out[keep]=propagated_phase_diagonal(P,base*covariance_scale,h[use],v[use],parameter_covariance)\n'
                                              '        out[self.reference]=0.\n'
                                              '        return out\n'
                                              '\n'
                                              '\n'
                                              'def temporal_gls(y,pairs,Q,*,n_epochs,reference):\n'
                                              '    """Invert reference-connected temporal component; return NaN '
                                              'elsewhere."""\n'
                                              '    return '
                                              'TemporalProjector(pairs,Q,n_epochs=n_epochs,reference=reference).solve(y)\n',
 'pystamps/estimation/sparse_integer.py': '"""Exhaustive bounded one/two-coordinate integer alternatives in '
                                          'whitened closure space."""\n'
                                          'from dataclasses import dataclass\n'
                                          'import math\n'
                                          'import numpy as np\n'
                                          '\n'
                                          '@dataclass(frozen=True,slots=True)\n'
                                          'class SparseIntegerSearch:\n'
                                          '    indices: tuple\n'
                                          '    cycles: tuple\n'
                                          '    improvement: float\n'
                                          '    gap: float\n'
                                          '    count: int\n'
                                          '    capped: bool\n'
                                          '\n'
                                          '\n'
                                          'def sparse_integer_search(gradient, norms, gram_column, *, '
                                          'max_cycles=2, max_errors=2, max_hypotheses=1000000):\n'
                                          '    """Maximize -2 d\'g-d\'Gd over 1/2 nonzero integer cycle '
                                          'corrections.\n'
                                          '\n'
                                          '    gram_column(i) returns the ith column of the *projected* Gram '
                                          'matrix.\n'
                                          '    No full Gram is needed. All detectable coordinates and signed '
                                          'cycles\n'
                                          '    within the configured support are searched. Null included as '
                                          'competitor.\n'
                                          '    """\n'
                                          '    g=np.asarray(gradient,dtype=float); '
                                          'n=np.asarray(norms,dtype=float)\n'
                                          '    if g.ndim!=1 or n.shape!=g.shape or not np.isfinite(g).all() or '
                                          'not np.isfinite(n).all() or np.any(n<0) or type(max_cycles) is not int '
                                          'or not 1<=max_cycles<=16 or max_errors not in (1,2) or '
                                          'type(max_hypotheses) is not int or max_hypotheses<1:\n'
                                          "        raise ValueError('invalid sparse integer search')\n"
                                          '    ix=np.flatnonzero(n>1e-10*max(1.,float(n.max(initial=0))))\n'
                                          '    c=np.r_[np.arange(-max_cycles,0),np.arange(1,max_cycles+1)]; '
                                          'd=2*np.pi*c\n'
                                          '    total=len(ix)*len(c)+(math.comb(len(ix),2)*len(c)**2 if '
                                          'max_errors==2 and len(ix)>=2 else 0)\n'
                                          '    if total>max_hypotheses: return '
                                          'SparseIntegerSearch((),(),np.nan,np.nan,total,True)\n'
                                          '    best=0.; runner=-np.inf; bi=(); bc=()\n'
                                          '    def offer(vals,decode):\n'
                                          '        nonlocal best,runner,bi,bc\n'
                                          '        flat=vals.ravel()\n'
                                          '        if not len(flat): return\n'
                                          '        j=int(np.argmax(flat)); val=float(flat[j])\n'
                                          '        second=float(np.max(np.delete(flat,j),initial=-np.inf))\n'
                                          '        if val>best:\n'
                                          '            runner=max(best,second,runner); best=val; '
                                          'bi,bc=decode(np.unravel_index(j,vals.shape))\n'
                                          '        else: runner=max(runner,val)\n'
                                          '    single=-2*g[ix,None]*d-d*d*n[ix,None]\n'
                                          '    offer(single,lambda rc:((int(ix[rc[0]]),),(int(c[rc[1]]),)))\n'
                                          '    if max_errors==2:\n'
                                          '        for a,i in enumerate(ix[:-1]):\n'
                                          '            others=ix[a+1:]; '
                                          'cross=np.asarray(gram_column(int(i)),dtype=float)[others]\n'
                                          '            '
                                          'vals=single[a,None,:,None]+single[a+1:,:,None].transpose(0,2,1)-2*cross[:,None,None]*d[None,:,None]*d[None,None,:]\n'
                                          '            offer(vals,lambda '
                                          'rc:((int(i),int(others[rc[0]])),(int(c[rc[1]]),int(c[rc[2]]))))\n'
                                          '    return '
                                          'SparseIntegerSearch(bi,bc,best,best-max(0.,runner),total,False)\n',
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
                                      '    return solve_triangular(L,A,lower=True,check_finite=False)\n'
                                      '\n'
                                      '\n'
                                      'def point_variance_scales(values,n):\n'
                                      '    """Calibrated positive variance multipliers, aligned to the point '
                                      'axis."""\n'
                                      '    v=np.ones(n,dtype=float) if values is None else '
                                      'np.asarray(values,dtype=float)\n'
                                      '    if v.shape!=(n,) or not np.isfinite(v).all() or np.any(v<=0): raise '
                                      "ValueError('positive point variance scales required')\n"
                                      '    return v\n'
                                      '\n'
                                      '\n'
                                      'class ScaledWhitening:\n'
                                      '    """Reuse a base covariance factor for a positive scalar multiple."""\n'
                                      '    def __init__(self,base,variance_scale):\n'
                                      '        if not np.isfinite(variance_scale) or variance_scale<=0: raise '
                                      "ValueError('invalid variance scale')\n"
                                      '        self.base=base; self.scale=float(variance_scale)\n'
                                      '    def factor(self,valid):\n'
                                      '        L,w=self.base.factor(valid)\n'
                                      '        return (L if self.scale==1. else L*np.sqrt(self.scale)),w\n',
 'pystamps/estimation/temporal_hypothesis.py': '"""Correlated temporal-network screening of bounded one/two-IFG '
                                               'integer alternatives.\n'
                                               '\n'
                                               'The null model includes arbitrary acquisition phase and an '
                                               'unknown residual\n'
                                               'height. Thus non-linear deformation is not rejected merely for '
                                               'being non-linear.\n'
                                               'Epoch-consistent integer shifts are in the null space and cannot '
                                               'be detected.\n'
                                               'Probabilities are model diagnostics conditional on the supplied '
                                               'covariance and\n'
                                               'observation set, not certified after the spatial integer '
                                               'selection.\n'
                                               '"""\n'
                                               'from collections import OrderedDict\n'
                                               'from dataclasses import dataclass\n'
                                               'import numpy as np\n'
                                               'from scipy.linalg import cholesky, solve_triangular, svd\n'
                                               'from scipy.stats import chi2\n'
                                               'from pystamps.estimation.sparse_integer import '
                                               'sparse_integer_search\n'
                                               '\n'
                                               '\n'
                                               '@dataclass(frozen=True, slots=True)\n'
                                               'class TemporalHypothesis:\n'
                                               '    status: int  # 0 null passes; 1 unique tested alternative; 2 '
                                               'failed/ambiguous; 3 no redundancy; 4 capped\n'
                                               '    dof: int\n'
                                               '    objective: float\n'
                                               '    p_value: float\n'
                                               '    candidate_ifg: int\n'
                                               '    candidate_cycles: int  # additive correction, never applied '
                                               'here\n'
                                               '    improvement: float\n'
                                               '    gap: float\n'
                                               '    alternative_p: float\n'
                                               '    candidate_ifgs: tuple = ()\n'
                                               '    candidate_cycle_vector: tuple = ()\n'
                                               '    hypotheses: int = 0\n'
                                               '\n'
                                               '\n'
                                               'class TemporalHypothesisTest:\n'
                                               '    def __init__(self, pairs, covariance, *, n_epochs, alpha=.01, '
                                               'max_cycles=2,\n'
                                               '                 min_gap=9., cache_bytes=64*1024**2, '
                                               'max_errors=1, max_hypotheses=1000000):\n'
                                               '        e=np.asarray(pairs); '
                                               'Q=np.asarray(covariance,dtype=float)\n'
                                               "        if e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' "
                                               'or not len(e) or n_epochs<2 or np.any(e<0) or np.any(e>=n_epochs) '
                                               'or np.any(e[:,0]==e[:,1]):\n'
                                               "            raise ValueError('invalid directed temporal "
                                               "network')\n"
                                               '        if Q.shape!=(len(e),len(e)) or not np.isfinite(Q).all() '
                                               'or not np.allclose(Q,Q.T,rtol=1e-10,atol=1e-12): raise '
                                               "ValueError('invalid covariance')\n"
                                               '        if not 0<alpha<1 or type(max_cycles) is not int or not '
                                               '1<=max_cycles<=16 or not np.isfinite(min_gap) or min_gap<0 or '
                                               "cache_bytes<0: raise ValueError('invalid hypothesis controls')\n"
                                               '        '
                                               'self.D=(e[:,1,None]==np.arange(n_epochs)).astype(float)-(e[:,0,None]==np.arange(n_epochs)).astype(float)\n'
                                               '        if type(max_errors) is not int or max_errors not in (1,2) '
                                               'or type(max_hypotheses) is not int or max_hypotheses<1: raise '
                                               'ValueError("invalid sparse hypothesis bounds")\n'
                                               '        self.max_errors=max_errors; '
                                               'self.max_hypotheses=max_hypotheses\n'
                                               '        self.Q=Q; self.alpha=alpha; self.max_cycles=max_cycles; '
                                               'self.min_gap=min_gap\n'
                                               '        self.cache=OrderedDict(); self.cache_bytes=cache_bytes; '
                                               'self.bytes=0\n'
                                               '\n'
                                               '    def _basis(self, mask):\n'
                                               '        key=mask.tobytes()\n'
                                               '        if key in self.cache:\n'
                                               '            val=self.cache.pop(key); self.cache[key]=val; return '
                                               'val\n'
                                               '        ix=np.flatnonzero(mask); n=len(ix)\n'
                                               '        if n==0: return ix,np.empty((0,0)),np.empty(0),0.\n'
                                               '        L=cholesky(self.Q[np.ix_(ix,ix)],lower=True)\n'
                                               '        W=solve_triangular(L,np.eye(n),lower=True)\n'
                                               '        '
                                               'U,s,_=svd(W@self.D[ix],full_matrices=True,check_finite=False)\n'
                                               '        '
                                               'rank=int(np.count_nonzero(s>max(self.D.shape)*np.finfo(float).eps*s[0])) '
                                               'if len(s) and s[0]>0 else 0\n'
                                               '        B=U[:,rank:].T@W  # independent unit-variance closure '
                                               'coordinates\n'
                                               '        norm2=np.einsum("ij,ij->j",B,B); '
                                               'fnorm=float(np.sqrt(norm2.sum()))\n'
                                               '        val=(ix,B,norm2,fnorm); '
                                               'size=ix.nbytes+B.nbytes+norm2.nbytes\n'
                                               '        while self.cache and self.bytes+size>self.cache_bytes:\n'
                                               '            _,old=self.cache.popitem(last=False); '
                                               'self.bytes-=old[0].nbytes+old[1].nbytes+old[2].nbytes\n'
                                               '        if size<=self.cache_bytes: self.cache[key]=val; '
                                               'self.bytes+=size\n'
                                               '        return val\n'
                                               '\n'
                                               '    def test(self, relative, height, reference_height, '
                                               'reference_height_m, *, variance_scale=1.):\n'
                                               '        y=np.asarray(relative,dtype=float); '
                                               'h=np.asarray(height,dtype=float); '
                                               'hr=np.asarray(reference_height,dtype=float)\n'
                                               '        if y.shape!=(len(self.Q),) or h.shape!=y.shape or '
                                               'hr.shape!=y.shape or not np.isfinite(h).all() or not '
                                               'np.isfinite(hr).all() or not np.isfinite(reference_height_m): '
                                               "raise ValueError('invalid phase/height model')\n"
                                               '        if not np.isfinite(variance_scale) or variance_scale<=0: '
                                               'raise ValueError("invalid temporal variance scale")\n'
                                               '        ix,B,norm2,fnorm=self._basis(np.isfinite(y)); dof=len(B)\n'
                                               '        if not dof: return '
                                               'TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)\n'
                                               "        # Project out the target's unknown differential height "
                                               'after removing\n'
                                               '        # the known reference-height contribution. No dense '
                                               'per-point QR/SVD.\n'
                                               '        z=y[ix]-(h[ix]-hr[ix])*reference_height_m\n'
                                               '        q=B@h[ix]; qnorm=np.linalg.norm(q); r=B@z\n'
                                               '        gradient=B.T@r; cross=None\n'
                                               '        if qnorm>1e-10*max(1.,fnorm*np.linalg.norm(h[ix])):\n'
                                               '            a=q/qnorm; cross=B.T@a; ar=float(a@r)\n'
                                               '            r=r-a*ar; gradient-=cross*ar; '
                                               'norm2=np.maximum(0.,norm2-cross*cross); dof-=1\n'
                                               '        if dof<=0: return '
                                               'TemporalHypothesis(3,0,np.nan,np.nan,-1,0,np.nan,np.nan,np.nan)\n'
                                               '        obj=float(r@r)/variance_scale; p=float(chi2.sf(obj,dof))\n'
                                               '        if p>=self.alpha: return '
                                               'TemporalHypothesis(0,dof,obj,p,-1,0,0.,np.nan,np.nan)\n'
                                               '        # Exact enumeration of the declared one/two-error '
                                               'support. Neither\n'
                                               '        # an invisible epoch integer shift nor larger supports '
                                               'are certified.\n'
                                               '        def gram_column(i):\n'
                                               '            c=B.T@B[:,i]\n'
                                               '            return (c if cross is None else '
                                               'c-cross*cross[i])/variance_scale\n'
                                               '        '
                                               'search=sparse_integer_search(gradient/variance_scale,norm2/variance_scale,gram_column,max_cycles=self.max_cycles,\n'
                                               '                                     '
                                               'max_errors=self.max_errors,max_hypotheses=self.max_hypotheses)\n'
                                               '        if search.capped: return '
                                               'TemporalHypothesis(4,dof,obj,p,-1,0,np.nan,np.nan,np.nan,hypotheses=search.count)\n'
                                               '        if not search.indices: return '
                                               'TemporalHypothesis(2,dof,obj,p,-1,0,search.improvement,search.gap,np.nan,hypotheses=search.count)\n'
                                               '        # Conservative familywise bound over each tested '
                                               'coordinate support;\n'
                                               '        # the unconstrained real shift improvement has chi-square '
                                               'rank <=2.\n'
                                               '        '
                                               'm=int(np.count_nonzero(norm2/variance_scale>1e-10*max(1.,float((norm2/variance_scale).max(initial=0)))))\n'
                                               '        families=m+(m*(m-1)//2 if self.max_errors==2 else 0)\n'
                                               '        '
                                               'threshold=float(chi2.isf(self.alpha/max(1,families),self.max_errors))\n'
                                               '        alt=float(chi2.sf(max(0.,obj-search.improvement),dof))\n'
                                               '        unique=search.improvement>=threshold and '
                                               'search.gap>=self.min_gap and alt>=self.alpha\n'
                                               '        indices=tuple(int(ix[j]) for j in search.indices); '
                                               'cycles=search.cycles\n'
                                               '        return TemporalHypothesis(1 if unique else '
                                               '2,dof,obj,p,indices[0] if len(indices)==1 else -1,cycles[0] if '
                                               'len(indices)==1 else '
                                               '0,search.improvement,search.gap,alt,indices,cycles,search.count)\n',
 'pystamps/network/conflict_branch.py': '"""Bounded exact maximum-consensus integer synchronization.\n'
                                        '\n'
                                        'Enumerate inconsistent-cycle hitting sets, not just one exchange from '
                                        'one\n'
                                        'spanning tree. Objective: number of rejected arcs in the original '
                                        'reference\n'
                                        'component, constrained to at most max_errors. A feasible solution must '
                                        'retain\n'
                                        'that entire component connected. Exhaustion certifies this bounded '
                                        'discrete\n'
                                        'objective only; no stochastic fix probability or global physical '
                                        'ambiguity\n'
                                        'certificate follows. Quality is a search-order heuristic, not a '
                                        'variance.\n'
                                        '"""\n'
                                        'import hashlib\n'
                                        'import numpy as np\n'
                                        'from pystamps.network.integer_sync import IntegerSync, MISSING, '
                                        'synchronize_integers\n'
                                        '\n'
                                        '\n'
                                        'def synchronize_conflicts(n, edges, offsets, quality, *, reference,\n'
                                        '                          max_errors=2, max_states=4096, '
                                        'min_consensus_gap=1,\n'
                                        '                          min_redundancy=1):\n'
                                        '    e=np.asarray(edges); k=np.asarray(offsets); '
                                        'q=np.asarray(quality,dtype=float)\n'
                                        "    if n<2 or e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' or "
                                        'np.any(e<0) or np.any(e>=n) or np.any(e[:,0]==e[:,1]) or '
                                        "k.shape!=(len(e),) or k.dtype.kind not in 'iu' or q.shape!=k.shape or "
                                        'not np.isfinite(q).all() or not 0<=reference<n:\n'
                                        "        raise ValueError('invalid integer graph or reference')\n"
                                        '    if type(max_errors) is not int or not 0<=max_errors<=16 or '
                                        'type(max_states) is not int or max_states<1 or type(min_consensus_gap) '
                                        'is not int or min_consensus_gap<1 or min_redundancy<1:\n'
                                        "        raise ValueError('invalid bounded search settings')\n"
                                        '    if k.size and np.max(np.abs(k.astype(float)))*n>=2**52: raise '
                                        "OverflowError('integer path exceeds safe range')\n"
                                        '    u,v=e.T; order=np.lexsort((np.arange(len(e)),-q)); adj=[[] for _ in '
                                        'range(n)]\n'
                                        '    for i in order:\n'
                                        '        a,b=int(u[i]),int(v[i]); adj[a].append((b,int(i),int(k[i]))); '
                                        'adj[b].append((a,int(i),-int(k[i])))\n'
                                        '    def traverse(removed):\n'
                                        '        z=np.full(n,MISSING,dtype=np.int64); z[reference]=0\n'
                                        '        parent=np.full(n,-1,dtype=np.int64); pe=parent.copy(); '
                                        'depth=np.zeros(n,dtype=np.int64); visit=[reference]\n'
                                        '        for a in visit:\n'
                                        '            for b,i,d in adj[a]:\n'
                                        '                if i in removed or z[b]!=MISSING: continue\n'
                                        '                z[b]=z[a]+d; parent[b]=a; pe[b]=i; depth[b]=depth[a]+1; '
                                        'visit.append(b)\n'
                                        '        reached=z!=MISSING\n'
                                        '        tested=reached[u]&reached[v]; good=np.zeros(len(e),bool); '
                                        'good[tested]=z[v[tested]]-z[u[tested]]==k[tested]\n'
                                        '        return z,parent,pe,depth,visit,tested,good\n'
                                        '    initial=traverse(frozenset()); tested=initial[5]; '
                                        'size=len(initial[4]); redundancy=int(tested.sum()-size+1)\n'
                                        '    def reject(code,states,disagreements=0):\n'
                                        '        return '
                                        'IntegerSync(np.full(n,MISSING,np.int64),np.zeros(len(e),bool),tested,np.zeros(n,bool),code,redundancy,disagreements,states)\n'
                                        '    if size<2 or redundancy<min_redundancy: return reject(1,1)\n'
                                        '    pending=[frozenset()]; queued={frozenset()}; states=0; seen=set(); '
                                        'best=None; runner=np.inf\n'
                                        '    while pending:\n'
                                        '        if states>=max_states: return reject(3,states)\n'
                                        '        removed=pending.pop(); states+=1\n'
                                        '        z,parent,pe,depth,visit,here,good=initial if not removed else '
                                        'traverse(removed)\n'
                                        '        if len(visit)!=size: continue  # never discard a disconnected '
                                        'subset silently\n'
                                        '        active_conflict=[int(i) for i in np.flatnonzero(tested&~good) if '
                                        'int(i) not in removed]\n'
                                        '        if not active_conflict:\n'
                                        '            cost=int((tested&~good).sum())\n'
                                        '            if cost<=max_errors and good.sum()-size+1>=min_redundancy:\n'
                                        '                key=hashlib.sha256(z.tobytes()).digest()\n'
                                        '                if key not in seen:\n'
                                        '                    seen.add(key)\n'
                                        '                    if best is None or cost<best[0]:\n'
                                        '                        if best is not None: runner=min(runner,best[0])\n'
                                        '                        best=(cost,z,good)\n'
                                        '                    else: runner=min(runner,cost)\n'
                                        '            continue\n'
                                        '        if len(removed)>=max_errors: continue\n'
                                        '        # Any feasible solution must violate at least one edge of this '
                                        'cycle.\n'
                                        '        i=active_conflict[0]; a,b=int(u[i]),int(v[i]); cycle=[i]\n'
                                        '        while a!=b:\n'
                                        '            if depth[a]<depth[b]: a,b=b,a\n'
                                        '            cycle.append(int(pe[a])); a=int(parent[a])\n'
                                        '        # Push high-quality first so low-quality removal is tried first '
                                        '(LIFO).\n'
                                        '        for j in sorted(set(cycle),key=lambda j:(q[j],j),reverse=True):\n'
                                        '            nxt=removed|{j}\n'
                                        '            if nxt not in queued:\n'
                                        '                if len(queued)>=max_states: return reject(3,states)\n'
                                        '                queued.add(nxt); pending.append(nxt)\n'
                                        '    if best is None: return reject(4,states)\n'
                                        '    cost,z,good=best\n'
                                        '    # Alternatives outside the bounded error support cost >= '
                                        'max_errors+1.\n'
                                        '    runner=min(runner,max_errors+1)\n'
                                        '    if runner-cost<min_consensus_gap: return reject(2,states,cost)\n'
                                        '    # Reuse the established bridge/redundancy diagnostics on the '
                                        'consistent graph.\n'
                                        '    '
                                        'clean=synchronize_integers(n,e[good],k[good],q[good],reference=reference,min_redundancy=min_redundancy)\n'
                                        '    if clean.status!=0 or not np.array_equal(clean.integers,z): raise '
                                        "ArithmeticError('inconsistent supported graph')\n"
                                        '    return '
                                        'IntegerSync(z,good,tested,clean.redundant_nodes,0,clean.redundancy,cost,states)\n',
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
                                   "hypotheses',7:'parameter at search bound',8:'incomplete local integer "
                                   "search'}\n"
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
                                   '    search_policy: str="local"\n'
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
                                   '        if self.search_policy not in ("local","strict"): raise '
                                   'ValueError("unsupported search policy")\n'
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
                                   '    solutions={}; converged=0\n'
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
                                   '                converged+=1\n'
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
                                   '    if status==0 and config.search_policy=="strict" and '
                                   '(len(order)>config.max_seeds or converged<len(order) or len(ranked)<2): '
                                   'status=8\n'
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
                                        'MaskWhitening, ScaledWhitening, point_variance_scales\n'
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
                                        'scratch_dir=None,\n'
                                        '         epoch_valid=None, amplitude_break_count=None, '
                                        'quality_source="external", point_variance_scale=None):\n'
                                        '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                        '    rows=np.asarray(rows); cols=np.asarray(cols); '
                                        'xy=np.asarray(xy_m,dtype=float); '
                                        'quality=np.asarray(quality,dtype=float)\n'
                                        '    n=len(xy); '
                                        'variance_scales=point_variance_scales(point_variance_scale,n)\n'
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
                                        '    if epoch_valid is not None:\n'
                                        '        epoch_valid=np.asarray(epoch_valid)\n'
                                        '        if epoch_valid.shape!=(n,len(dates)) or '
                                        "epoch_valid.dtype.kind!='b': raise ValueError('amplitude validity must "
                                        "align to point/epoch axes')\n"
                                        '    if amplitude_break_count is not None and '
                                        "np.shape(amplitude_break_count)!=(n,): raise ValueError('amplitude break "
                                        "counts must align to points')\n"
                                        "    if t<config.min_observations: raise ValueError('project has fewer "
                                        "IFGs than required observations per arc')\n"
                                        '    # Build sparse graph once; S02 owns rejection/reconnection and final '
                                        'datum.\n'
                                        '    '
                                        'net=build_control_network(xy,quality,cell_m=cell_m,per_cell=per_cell,min_quality=min_quality,\n'
                                        '          neighbors=neighbors,max_arc_m=max_arc_m,budget=budget)\n'
                                        '    ids=net.point_ids; nr=len(ids); m=len(net.edges); '
                                        'vs=variance_scales[ids]\n'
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
                                        '    reserve=192*n+256*nr+96*m+80*t*t+256*t+(epoch_valid.nbytes if '
                                        'epoch_valid is not None else 0)\n'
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
                                        '                    if epoch_valid is not None:\n'
                                        '                        i0,i1=pairs[j]; ordered_ids=ids[order]\n'
                                        '                        ok &= '
                                        'epoch_valid[ordered_ids,i0]&epoch_valid[ordered_ids,i1]\n'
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
                                        "                        covariance_model='point i: scale_i * Q; Q=D "
                                        'diag(epoch_sigma_rad^2) D.T + diag(ifg_sigma_rad^2); arc '
                                        "marginal=(scale_u+scale_v)*Q; shared endpoints correlated',\n"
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
                                        "'point_ifg_covariance_rad2':Q,'point_variance_scale':vs,'epoch_sigma_rad':se,'ifg_sigma_rad':si}.items(): "
                                        'f.create_dataset(key,data=value)\n'
                                        "                    f.attrs['quality_source']=quality_source\n"
                                        '                    if amplitude_break_count is not None: '
                                        "f.create_dataset('amplitude_break_count',data=np.asarray(amplitude_break_count)[ids])\n"
                                        '                    if epoch_valid is not None: '
                                        "f.create_dataset('amplitude_epoch_valid',data=epoch_valid[ids],chunks=(min(nr,256),len(dates)))\n"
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
                                        'fits=[fit_geodetic_arc(diff[i],hu[i],hv[i],geometry.velocity_rad_per_mm_yr,ScaledWhitening(whitening,(vs[u[i]]+vs[v[i]])/2),config,work_bytes=fit_bytes) '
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
                                       "'cell_m','reference_point_id','max_arc_m','neighbors','per_cell','min_quality','epoch_sigma_rad','ifg_sigma_rad','scratch_dir',\n"
                                       '         '
                                       "'quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment',*FIT_OPTIONS)\n"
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
                                       '    '
                                       "p.add_argument('--quality-method',choices=('external','segmented_amplitude'),default='external')\n"
                                       "    p.add_argument('--amplitude-window-epochs',type=int,default=8)\n"
                                       "    p.add_argument('--amplitude-log-shift',type=float,default=0.5)\n"
                                       "    p.add_argument('--amplitude-outlier-sigma',type=float,default=6.)\n"
                                       "    p.add_argument('--amplitude-min-segment',type=int,default=8)\n"
                                       "    p.add_argument('--scratch-dir'); "
                                       "p.add_argument('--cpu-threads',type=int); "
                                       "p.add_argument('--work-mib',type=int,default=1024)\n"
                                       '    from dataclasses import MISSING\n'
                                       '    for f in fields(ArcFitConfig):\n'
                                       "        kw={'choices':('local','strict')} if f.name=='search_policy' else "
                                       "{'type':int if f.name in "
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
                                       '        '
                                       "quality_keys=('quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment')\n"
                                       '        options={k:getattr(args,k) for k in OPTIONS if k not in '
                                       'FIT_OPTIONS and k not in quality_keys}\n'
                                       "        method=getattr(args,'quality_method','external'); "
                                       "quality=inp['quality'] if method=='external' else None\n"
                                       "        if method=='segmented_amplitude':\n"
                                       '            from pystamps.quality.segmented import '
                                       'segmented_amplitude_quality\n'
                                       '            '
                                       "q=segmented_amplitude_quality(inp['amplitude'],project.network.acquisitions.dates,window_epochs=args.amplitude_window_epochs,\n"
                                       '                '
                                       'log_shift=args.amplitude_log_shift,outlier_sigma=args.amplitude_outlier_sigma,min_segment=args.amplitude_min_segment,work_bytes=budget.work_bytes)\n'
                                       '            quality=q.quality; '
                                       'options.update(epoch_valid=q.valid,amplitude_break_count=q.break_count,quality_source=method)\n'
                                       '        # Optional calibrated vectors override the scalar settings; exact '
                                       'axes validated.\n'
                                       "        for k in ('epoch_sigma_rad','ifg_sigma_rad'):\n"
                                       '            if k in inp: options[k]=inp[k]\n'
                                       '        if "point_variance_scale" in inp: '
                                       'options["point_variance_scale"]=inp["point_variance_scale"]\n'
                                       '        '
                                       "output=estimate_gamma_geodetic_arcs(project,inp['rows'],inp['cols'],inp['xy_m'],quality,args.output,\n"
                                       '                 config=cfg,budget=budget,**options)\n'
                                       "    print(f'[ARC_ESTIMATION_ONLY] {output}')\n"
                                       '    return 0\n',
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
                                           'from pystamps.estimation.stochastic import MaskWhitening, '
                                           'ScaledWhitening, point_variance_scales\n'
                                           'from pystamps.estimation.correlated_network import TemporalProjector\n'
                                           'from pystamps.corrections.atmosphere.geodetic_aps import APSConfig, '
                                           'deformation_design, '
                                           'temporal_atmosphere_residual,differential_prediction\n'
                                           'from pystamps.io.gamma.geodetic_geometry import GammaArcGeometry\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.io.gamma.source_identity import '
                                           'gamma_metadata_signature\n'
                                           'from pystamps.estimation.aps_temporal_cache import '
                                           'APSResidualProjector\n'
                                           'from pystamps.estimation.temporal_hypothesis import '
                                           'TemporalHypothesisTest\n'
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
                                           '                      '
                                           'budget=None,scratch_dir=None,temporal_qc="diagnose",temporal_alpha=.01,temporal_max_cycles=2,temporal_min_gap=9.,temporal_max_errors=1,temporal_max_hypotheses=1000000):\n'
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    if not np.isfinite(max_anchor_distance_m) or '
                                           'max_anchor_distance_m<=0 or not 2<=min_anchors<=neighbors<=64 or not '
                                           '0<min_consensus_fraction<=1 or min_temporal_redundancy<1 or not '
                                           'np.isfinite(max_temporal_rms_rad) or max_temporal_rms_rad<=0 or not '
                                           'np.isfinite(max_fit_rms_rad) or max_fit_rms_rad<=0 or anchor_policy '
                                           "not in ('unflagged','all_estimable'):\n"
                                           "        raise ValueError('invalid densification controls')\n"
                                           '    if type(temporal_max_errors) is not int or temporal_max_errors '
                                           'not in (1,2) or type(temporal_max_hypotheses) is not int or '
                                           'temporal_max_hypotheses<1: raise ValueError("invalid temporal '
                                           'hypothesis bounds")\n'
                                           "    if temporal_qc not in ('off','diagnose','reject') or not "
                                           '0<temporal_alpha<1 or type(temporal_max_cycles) is not int or not '
                                           '1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or '
                                           "temporal_min_gap<0: raise ValueError('invalid temporal hypothesis "
                                           "settings')\n"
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
                                           '        ref=int(ref[0]); '
                                           'cvs=point_variance_scales(c["point_variance_scale"][:] if '
                                           '"point_variance_scale" in c else None,nr); '
                                           'dvs=point_variance_scales(d["point_variance_scale"][:] if '
                                           '"point_variance_scale" in d else None,n); '
                                           "width=int(c.attrs['ifg_shape'][1]); "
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
                                           '        '
                                           'tester=TemporalHypothesisTest(pairs,Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//8,32*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses) '
                                           "if temporal_qc!='off' else None\n"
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
                                           'block=max(1,min(256,(free*3//4)//max(1,256*(t+ne)+128*k)))\n'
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
                                           '            '
                                           'projector=APSResidualProjector(dates,ref_epoch,A,apscfg,cache_bytes=min(32*1024**2,free//8))\n'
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
                                           'res[:,i]=projector.apply(y[i-b0])\n'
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
                                           'parameter covariance from assumed (scale_target+scale_ref)*Q; not '
                                           "total corrected displacement uncertainty',\n"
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
                                           "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'model_names':np.asarray(names,dtype='S40'),'model_design':A,'radar_rows':np.r_[pr,rows],'radar_cols':np.r_[pc,cols],'xy_m':np.vstack((pxy,xy)),'source_type':np.r_[np.zeros(nr,'u1'),np.ones(n,'u1')],'source_index':np.r_[ids,np.arange(n)],'point_variance_scale':np.r_[cvs,dvs],'control_model_flag':flag,'ds_support_status':d['support_status'][:]}.items(): "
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
                                           "                    pst=ds('height_corrected_los_std_mm',(total,ne)); "
                                           "ast=ds('aps_prediction_std_mm',(total,ne))\n"
                                           '                    '
                                           "f.attrs['uncertainty_interpretation']='conditional pre-APS BLUE "
                                           'measurement standard deviation and separate conditional APS '
                                           'prediction standard deviation; cross covariance not modeled; not '
                                           "total corrected LOS uncertainty'\n"
                                           "                    ac=ds('integer_anchor_count',(total,),'i4',0); "
                                           "nc=ds('consensus_ifg_count',(total,),'i4',0); "
                                           "fc=ds('conflicting_ifg_count',(total,),'i4',0); "
                                           "tdof=ds('temporal_redundancy',(total,),'i4',0); "
                                           "fitr=ds('physical_residual_rms_rad',(total,))\n"
                                           '                    '
                                           'f.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,\n'
                                           "                        temporal_qc_interpretation='conditional "
                                           'closure diagnostics; proposed integer changes not applied; reject '
                                           "mode excludes nonpassing DS targets',temporal_qc_codes='0: null "
                                           'passes; 1: unique tested bounded alternative; 2: failed or ambiguous; '
                                           "3: no redundancy; 4: hypothesis cap; 255: not tested')\n"
                                           "                    qs=ds('temporal_qc_status',(total,),'u1',255); "
                                           "qd=ds('temporal_qc_dof',(total,),'i4',0); "
                                           "qi=ds('temporal_qc_candidate_ifg',(total,),'i4',-1); "
                                           "qk=ds('temporal_qc_candidate_cycles',(total,),'i4',0)\n"
                                           '                    '
                                           "qix=ds('temporal_qc_candidate_ifgs',(total,2),'i4',-1); "
                                           "qvec=ds('temporal_qc_candidate_cycle_vector',(total,2),'i4',0); "
                                           "qhyp=ds('temporal_qc_hypotheses',(total,),'i8',0)\n"
                                           "                    qp=ds('temporal_qc_p_diagnostic',(total,)); "
                                           "qg=ds('temporal_qc_candidate_gap',(total,))\n"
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
                                           '                        for key,ds_qc in '
                                           "[('temporal_qc_status',qs),('temporal_qc_dof',qd),('temporal_qc_candidate_ifg',qi),('temporal_qc_candidate_cycles',qk),('temporal_qc_candidate_ifgs',qix),('temporal_qc_candidate_cycle_vector',qvec),('temporal_qc_hypotheses',qhyp),('temporal_qc_p_diagnostic',qp),('temporal_qc_candidate_gap',qg)]:\n"
                                           '                            if key in c: ds_qc[sl]=c[key][sl]\n'
                                           "                        if 'height_corrected_los_std_mm' in a: "
                                           "pst[sl]=a['height_corrected_los_std_mm'][sl]\n"
                                           '                        ast[sl]=np.sqrt(var[sl])*abs(factor)\n'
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
                                           "result=fit_target(raw[j],linked[j],matched[j],reference_raw,H[j],href,rel[anchor],hc[anchor],ppar[anchor,0]+rh,vcoef,ScaledWhitening(white,(dvs[i]+cvs[ref])/2),config,reference_height_m=rh,min_anchors=min_anchors,min_consensus_fraction=min_consensus_fraction,max_mismatch_rad=float(d.attrs['max_mismatch_rad']),max_fit_rms_rad=max_fit_rms_rad,work_bytes=fit_bytes)\n"
                                           '                            ac[p]=result.anchor_count; '
                                           'nc[p]=result.consensus_count; fc[p]=result.conflict_count\n'
                                           '                            if result.status: '
                                           'stat[p]=result.status+2; continue\n'
                                           '                            if tester is not None:\n'
                                           '                                '
                                           'q=tester.test(result.relative_ifg,H[j],href,rh,variance_scale=(dvs[i]+cvs[ref])/2)\n'
                                           '                                qs[p]=q.status; qd[p]=q.dof; '
                                           'qi[p]=q.candidate_ifg; qk[p]=q.candidate_cycles; qp[p]=q.p_value; '
                                           'qg[p]=q.gap\n'
                                           '                                if q.candidate_ifgs:\n'
                                           '                                    '
                                           'qix[p,:len(q.candidate_ifgs)]=q.candidate_ifgs; '
                                           'qvec[p,:len(q.candidate_cycle_vector)]=q.candidate_cycle_vector\n'
                                           '                                qhyp[p]=q.hypotheses\n'
                                           "                                if temporal_qc=='reject' and "
                                           'q.status!=0: stat[p]=7; continue\n'
                                           '                            '
                                           'z,r,degree,rr,ok=checked_temporal_solution(temporal,result.height_corrected_ifg,min_redundancy=min_temporal_redundancy,max_rms_rad=max_temporal_rms_rad); '
                                           'tdof[p]=degree; tr[p]=r; trms[p]=rr\n'
                                           '                            if not ok: stat[p]=7; continue\n'
                                           '                            '
                                           'pst[p]=np.sqrt(temporal.conditional_variance(result.height_corrected_ifg,H[j],vcoef,result.covariance,covariance_scale=(dvs[i]+cvs[ref])/2))*abs(factor)\n'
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
                                           'los[nr:,j]=(z-p)*factor; ast[nr:,j]=np.sqrt(v)*abs(factor)\n'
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
                                               "DENSIFY_OPTIONS=('max_anchor_distance_m','neighbors','min_anchors','min_consensus_fraction','min_temporal_redundancy','max_temporal_rms_rad','max_fit_rms_rad','anchor_policy','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap','temporal_max_errors','temporal_max_hypotheses',*FIT_OPTIONS)\n"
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
                                               '    '
                                               "p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')\n"
                                               "    p.add_argument('--temporal-alpha',type=float,default=.01); "
                                               "p.add_argument('--temporal-max-cycles',type=int,default=2); "
                                               "p.add_argument('--temporal-min-gap',type=float,default=9.)\n"
                                               '    '
                                               "p.add_argument('--temporal-max-errors',type=int,choices=(1,2),default=1); "
                                               "p.add_argument('--temporal-max-hypotheses',type=int,default=1000000)\n"
                                               '    for f in fields(ArcFitConfig):\n'
                                               '        if f.name not in FIT_OPTIONS: continue\n'
                                               "        kw={'choices':('local','strict')} if "
                                               "f.name=='search_policy' else {'type':int if f.name in "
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
                                               "                point_variance_scale=inp['point_variance_scale'] "
                                               "if 'point_variance_scale' in inp else None,\n"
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
 'pystamps/workflows/geodetic_network.py': '"""S02 spatial integer consistency and exact-endpoint physical '
                                           'network GLS."""\n'
                                           'from __future__ import annotations\n'
                                           'import os\n'
                                           'import shutil\n'
                                           'import tempfile\n'
                                           'from pathlib import Path\n'
                                           'import h5py\n'
                                           'import numpy as np\n'
                                           'from pystamps.network.integer_sync import synchronize_integers, '
                                           'MISSING, CYCLE\n'
                                           'from pystamps.network.conflict_branch import synchronize_conflicts\n'
                                           'from pystamps.estimation.stochastic import point_variance_scales\n'
                                           'from pystamps.estimation.correlated_network import '
                                           'joint_physical_gls, TemporalProjector\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           'from pystamps.estimation.temporal_hypothesis import '
                                           'TemporalHypothesisTest\n'
                                           '\n'
                                           '\n'
                                           'def adjust_geodetic_network(arcs_path, output, *, reference_height_m, '
                                           'reference_epoch,\n'
                                           '        min_observations=8, max_condition=1e4, min_redundancy=1, '
                                           'max_tree_trials=128,\n'
                                           '        min_consensus_gap=1, allow_bridge_nodes=False, alpha=0.01, '
                                           'budget=None, scratch_dir=None,\n'
                                           '        temporal_qc="diagnose", temporal_alpha=.01, '
                                           'temporal_max_cycles=2, temporal_min_gap=9.,\n'
                                           '        integer_solver="tree_exchange", spatial_max_errors=2, '
                                           'spatial_max_states=4096,\n'
                                           '        temporal_max_errors=1, temporal_max_hypotheses=1000000):\n'
                                           '    """Use S01\'s locally accepted arcs only. Source phase remains '
                                           'APS/orbit contaminated.\n'
                                           '\n'
                                           '    All formal parameter uncertainties are conditional on fixed '
                                           'integers,\n'
                                           '    exact specified geometry/reference height, and the S01 noise '
                                           'covariance.\n'
                                           '    Marginal/global chi-square probabilities are screening '
                                           'diagnostics after\n'
                                           '    data-dependent selection, not calibrated integer-fix '
                                           'probabilities.\n'
                                           '    """\n'
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    if not np.isfinite(reference_height_m) or not 0<alpha<1 or '
                                           'type(allow_bridge_nodes) is not bool:\n'
                                           "        raise ValueError('explicit finite reference height, alpha in "
                                           "(0,1), and bridge switch required')\n"
                                           '    if min_observations<3 or not np.isfinite(max_condition) or '
                                           'max_condition<=1 or min_redundancy<1 or max_tree_trials<1 or '
                                           'min_consensus_gap<1:\n'
                                           "        raise ValueError('invalid network controls')\n"
                                           "    if temporal_qc not in ('off','diagnose','reject') or not "
                                           '0<temporal_alpha<1 or type(temporal_max_cycles) is not int or not '
                                           '1<=temporal_max_cycles<=16 or not np.isfinite(temporal_min_gap) or '
                                           'temporal_min_gap<0:\n'
                                           "        raise ValueError('invalid temporal hypothesis settings')\n"
                                           '    if integer_solver not in ("tree_exchange","conflict_branch") or '
                                           'type(spatial_max_errors) is not int or not 0<=spatial_max_errors<=16 '
                                           'or type(spatial_max_states) is not int or spatial_max_states<1 or '
                                           'type(temporal_max_errors) is not int or temporal_max_errors not in '
                                           '(1,2) or type(temporal_max_hypotheses) is not int or '
                                           'temporal_max_hypotheses<1:\n'
                                           '        raise ValueError("invalid bounded integer search controls")\n'
                                           '    src=Path(arcs_path).expanduser().resolve(); '
                                           'out=Path(output).expanduser().resolve()\n'
                                           '    if out.exists(): raise FileExistsError(out)\n'
                                           '    if not out.parent.is_dir(): raise FileNotFoundError(out.parent)\n'
                                           '    scratch=Path(scratch_dir).expanduser().resolve() if scratch_dir '
                                           'else None\n'
                                           '    if scratch is not None and not scratch.is_dir(): raise '
                                           'FileNotFoundError(scratch)\n'
                                           "    with h5py.File(src,'r') as f:\n"
                                           "        if f.attrs.get('schema')!='pystamps.geodetic_arcs.v1': raise "
                                           "ValueError('S01 geodetic arc schema required')\n"
                                           "        if f.attrs.get('phase_orientation')!='directed GAMMA DIFF; "
                                           "arc=v-u; no free IFG offset': raise ValueError('unsupported source "
                                           "phase orientation')\n"
                                           '        if '
                                           "abs(reference_height_m)>float(f.attrs['max_abs_node_height_m']): "
                                           "raise ValueError('reference height exceeds S01 geometry bound')\n"
                                           "        n,t=f['node_wrapped_phase_rad'].shape; m=f['edges'].shape[0]; "
                                           "ne=len(f['dates'])\n"
                                           '        if n<2 or t<min_observations or not 0<=reference_epoch<ne: '
                                           "raise ValueError('invalid network dimensions or temporal datum')\n"
                                           '        # Bound in-memory graph, covariance, mask cache and one '
                                           'column/block.\n'
                                           '        # Large histories are transposed to disk for sequential '
                                           'per-IFG access.\n'
                                           '        reserve=1024*(n+m)+192*t*t+128*t*ne+64*ne*ne\n'
                                           '        free=budget.work_bytes-reserve\n'
                                           "        if free<max(1024**2,64*t): raise MemoryError('network "
                                           'metadata and covariance exceed working budget; increase work_mib or '
                                           "reduce control density')\n"
                                           "        e=f['edges'][:]; ids=f['point_ids'][:]; "
                                           "pairs=f['ifg_pairs'][:]; Q=f['point_ifg_covariance_rad2'][:]; "
                                           "vcoef=f['velocity_coefficient_rad_per_mm_yr'][:]\n"
                                           "        if e.shape!=(m,2) or e.dtype.kind not in 'iu' or np.any(e<0) "
                                           'or np.any(e>=n) or np.any(e[:,0]==e[:,1]) or '
                                           'len(np.unique(np.sort(e,axis=1),axis=0))!=m:\n'
                                           "            raise ValueError('invalid or duplicate spatial arcs')\n"
                                           '        if ids.shape!=(n,) or len(np.unique(ids))!=n or '
                                           "pairs.shape!=(t,2) or pairs.dtype.kind not in 'iu' or np.any(pairs<0) "
                                           'or np.any(pairs>=ne) or np.any(pairs[:,0]==pairs[:,1]):\n'
                                           "            raise ValueError('invalid spatial or temporal "
                                           "identities')\n"
                                           "        dates=f['dates'][:].astype('datetime64[D]')\n"
                                           '        if np.isnat(dates).any() or len(np.unique(dates))!=ne: raise '
                                           "ValueError('invalid date axis')\n"
                                           "        ref=np.flatnonzero(ids==f.attrs['reference_point_id'])\n"
                                           "        if len(ref)!=1: raise ValueError('spatial reference "
                                           "missing')\n"
                                           '        ref=int(ref[0]); '
                                           'vs=point_variance_scales(f["point_variance_scale"][:] if '
                                           '"point_variance_scale" in f else None,n); '
                                           "local=f['arc_status'][:]==0; quality=f['arc_model_score'][:]\n"
                                           '        if quality.shape!=(m,) or local.shape!=(m,) or not '
                                           "np.isfinite(quality[local]).all(): raise ValueError('invalid locally "
                                           "accepted arcs')\n"
                                           "        if f['height_coefficient_rad_per_m'].shape!=(n,t) or "
                                           "f['arc_unwrapped_rad'].shape!=(m,t) or f['arc_valid'].shape!=(m,t): "
                                           "raise ValueError('inconsistent S01 history axes')\n"
                                           '        with '
                                           "tempfile.TemporaryDirectory(prefix='pystamps-network-',dir=scratch) "
                                           'as td:\n'
                                           '            disk=8*t*(3*n+m)+n*t+1024**2\n'
                                           '            if shutil.disk_usage(td).free<disk: raise '
                                           "OSError('insufficient network scratch space')\n"
                                           '            # Keep raw phase and arc observations IFG-major; physical '
                                           'fit node-major.\n'
                                           '            '
                                           "node=np.memmap(Path(td)/'node.f64',mode='w+',dtype='f8',shape=(t,n))\n"
                                           '            '
                                           "arc=np.memmap(Path(td)/'arc.f64',mode='w+',dtype='f8',shape=(t,m))\n"
                                           '            '
                                           "h=np.memmap(Path(td)/'height.f64',mode='w+',dtype='f8',shape=(n,t))\n"
                                           '            '
                                           "rel=np.memmap(Path(td)/'relative.f64',mode='w+',dtype='f8',shape=(n,t)); "
                                           'rel[:]=np.nan\n'
                                           '            '
                                           "bridge=np.memmap(Path(td)/'bridge.u8',mode='w+',dtype='u1',shape=(n,t)); "
                                           'bridge[:]=0\n'
                                           '            block=max(1,min(1024,free//(64*t)))\n'
                                           '            for a in range(0,n,block):\n'
                                           '                b=min(n,a+block); '
                                           "node[:,a:b]=f['node_wrapped_phase_rad'][a:b].T; "
                                           "h[a:b]=f['height_coefficient_rad_per_m'][a:b]\n"
                                           '            for a in range(0,m,block):\n'
                                           "                b=min(m,a+block); z=f['arc_unwrapped_rad'][a:b]; "
                                           "mask=f['arc_valid'][a:b]\n"
                                           '                if np.any(~np.isfinite(z[mask & local[a:b,None]])): '
                                           "raise ValueError('accepted arc missing valid phase')\n"
                                           '                z[~mask|~local[a:b,None]]=np.nan; arc[:,a:b]=z.T\n'
                                           '            node.flush(); arc.flush(); h.flush()\n'
                                           '            status=np.full(t,1,dtype=np.uint8); '
                                           'redundancy=np.zeros(t,dtype=np.int32); conflicts=redundancy.copy(); '
                                           'trials=redundancy.copy()\n'
                                           '            tested=np.zeros(m,dtype=np.int32); bad=tested.copy(); '
                                           'support_count=tested.copy()\n'
                                           '            for j in range(t):\n'
                                           '                y=node[j]; u,w=e.T; '
                                           'good=np.isfinite(arc[j])&np.isfinite(y[u])&np.isfinite(y[w])\n'
                                           '                ix=np.flatnonzero(good)\n'
                                           '                if not len(ix) or not np.isfinite(y[ref]): continue\n'
                                           '                raw=y[w[ix]]-y[u[ix]]; delta=(arc[j,ix]-raw)/CYCLE; '
                                           'k=np.rint(delta)\n'
                                           '                if not np.isfinite(k).all() or '
                                           'np.max(np.abs(k))>=2**31 or np.max(np.abs(delta-k))>1e-5:\n'
                                           "                    raise ValueError(f'arc unwrapped phase is not an "
                                           "integer lift of raw node phase at IFG {j}')\n"
                                           '                if integer_solver=="conflict_branch":\n'
                                           '                    '
                                           's=synchronize_conflicts(n,e[ix],k.astype(np.int64),quality[ix],reference=ref,max_errors=spatial_max_errors,\n'
                                           '                        '
                                           'max_states=spatial_max_states,min_consensus_gap=min_consensus_gap,min_redundancy=min_redundancy)\n'
                                           '                else:\n'
                                           '                    '
                                           's=synchronize_integers(n,e[ix],k.astype(np.int64),quality[ix],reference=ref,\n'
                                           '                        '
                                           'max_tree_trials=max_tree_trials,min_consensus_gap=min_consensus_gap,min_redundancy=min_redundancy)\n'
                                           '                status[j]=s.status; redundancy[j]=s.redundancy; '
                                           'conflicts[j]=s.disagreements; trials[j]=s.trials\n'
                                           '                if s.status!=0: continue\n'
                                           '                tested[ix]+=s.tested; bad[ix]+=s.tested&~s.supported; '
                                           'support_count[ix]+=s.supported\n'
                                           '                valid=s.integers!=MISSING\n'
                                           '                bridge[valid&~s.redundant_nodes,j]=1\n'
                                           '                if not allow_bridge_nodes: valid &= '
                                           's.redundant_nodes\n'
                                           '                rel[valid,j]=y[valid]-y[ref]+CYCLE*s.integers[valid]\n'
                                           '                rel[ref,j]=0\n'
                                           '            rel.flush(); bridge.flush()\n'
                                           '            # Test temporal closure after projecting out exact height '
                                           'geometry and\n'
                                           '            # arbitrary acquisition deformation. Never silently '
                                           'change integer lifts.\n'
                                           "            qc_status=np.full(n,255,'u1'); qc_dof=np.zeros(n,'i4'); "
                                           "qc_ifg=np.full(n,-1,'i4'); qc_cycles=np.zeros(n,'i4')\n"
                                           '            qc_values=np.full((n,5),np.nan)\n'
                                           '            qc_indices=np.full((n,2),-1,"i4"); '
                                           'qc_vector=np.zeros((n,2),"i4"); qc_hypotheses=np.zeros(n,"i8")\n'
                                           "            if temporal_qc!='off':\n"
                                           '                '
                                           'tester=TemporalHypothesisTest(pairs,2*Q,n_epochs=ne,alpha=temporal_alpha,max_cycles=temporal_max_cycles,min_gap=temporal_min_gap,cache_bytes=min(free//4,64*1024**2),max_errors=temporal_max_errors,max_hypotheses=temporal_max_hypotheses)\n'
                                           '                for i in range(n):\n'
                                           '                    if i==ref: continue\n'
                                           '                    '
                                           'q=tester.test(rel[i],h[i],h[ref],reference_height_m,variance_scale=(vs[i]+vs[ref])/2)\n'
                                           '                    qc_status[i]=q.status; qc_dof[i]=q.dof; '
                                           'qc_ifg[i]=q.candidate_ifg; qc_cycles[i]=q.candidate_cycles\n'
                                           '                    '
                                           'qc_values[i]=[q.objective,q.p_value,q.improvement,q.gap,q.alternative_p]\n'
                                           '                    '
                                           'qc_indices[i,:len(q.candidate_ifgs)]=q.candidate_ifgs; '
                                           'qc_vector[i,:len(q.candidate_cycle_vector)]=q.candidate_cycle_vector; '
                                           'qc_hypotheses[i]=q.hypotheses\n'
                                           "                    if temporal_qc=='reject' and q.status!=0: "
                                           'rel[i]=np.nan\n'
                                           '                del tester\n'
                                           '                rel.flush()\n'
                                           '            '
                                           'fit=joint_physical_gls(rel,h,vcoef,Q,reference=ref,reference_height_m=reference_height_m,\n'
                                           '                      '
                                           'min_observations=min_observations,max_condition=max_condition,point_variance_scale=vs)\n'
                                           '            # Conservative Bonferroni screening on marginal '
                                           'residuals; do not\n'
                                           '            # claim calibrated significance after selection or '
                                           'automatically remove\n'
                                           '            # large physical residuals (APS/nonlinear deformation may '
                                           'cause them).\n'
                                           '            nfit=int(np.count_nonzero(fit.dof)); '
                                           'flag=np.full(n,2,dtype=np.uint8)\n'
                                           '            valid=np.isfinite(fit.marginal_p); '
                                           'flag[valid]=(fit.marginal_p[valid]<alpha/max(1,nfit)).astype(np.uint8); '
                                           'flag[ref]=0\n'
                                           '            outside=np.isfinite(fit.parameters[:,0]) & '
                                           "(np.abs(fit.parameters[:,0]+reference_height_m)>float(f.attrs['max_abs_node_height_m']))\n"
                                           '            flag[outside]=3\n'
                                           '            '
                                           "fd,name=tempfile.mkstemp(prefix=out.name+'.',suffix='.tmp',dir=out.parent); "
                                           'os.close(fd); tmp=Path(name)\n'
                                           '            try:\n'
                                           "                with h5py.File(tmp,'w') as o:\n"
                                           '                    for key in '
                                           "('dates','ifg_pairs','point_ids','xy_m','radar_rows','radar_cols','rslc_center_rows','rslc_center_cols','slant_range_m','incidence_rad','look_angle_rad','edges','point_ifg_covariance_rad2','velocity_coefficient_rad_per_mm_yr'):\n"
                                           '                        f.copy(key,o)\n'
                                           '                    for key in '
                                           "('wavelength_m','los_positive','los_phase_sign','topo_phase_sign','xy_crs','geometry_epoch','range_looks','azimuth_looks','rslc_shape','ifg_shape','reference_point_id','phase_orientation'):\n"
                                           '                        o.attrs[key]=f.attrs[key]\n'
                                           "                    o.create_dataset('point_variance_scale',data=vs)\n"
                                           '                    '
                                           "o.attrs.update(schema='pystamps.geodetic_network.v1',status='network_estimation_only',source_arcs=str(src),\n"
                                           '                        '
                                           'reference_height_m=reference_height_m,reference_epoch=reference_epoch,\n'
                                           '                        '
                                           "parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',\n"
                                           "                        parameter_covariance='conditional marginal "
                                           '2x2 blocks of joint exact-endpoint GLS; '
                                           'Cov(y_i,y_j)=delta_ij*s_i*Q+s_ref*Q; APS/geometry/integer uncertainty '
                                           "excluded',\n"
                                           '                        '
                                           'integer_method=integer_solver,spatial_max_errors=spatial_max_errors,spatial_max_states=spatial_max_states,\n'
                                           "                        integer_interpretation='bounded connected "
                                           'maximum consensus; quality orders search; not stochastic fix '
                                           "probability',\n"
                                           "                        ifg_status_codes='0: accepted; 1: "
                                           'insufficient redundant reference component; 2: competing consensus; '
                                           "3: search capped; 4: no feasible solution within error bound',\n"
                                           "                        node_model_flag_codes='0: not flagged; 1: "
                                           'marginal chi-square screening flag; 2: not estimable; 3: inferred '
                                           "absolute height exceeds S01 bound',\n"
                                           '                        '
                                           'global_objective=fit.objective,global_dof=fit.degrees_of_freedom,global_p_diagnostic=fit.p_value,\n'
                                           '                        '
                                           'screening_alpha=alpha,allow_bridge_nodes=allow_bridge_nodes,min_observations=min_observations,\n'
                                           '                        '
                                           'max_condition=max_condition,min_redundancy=min_redundancy,max_tree_trials=max_tree_trials,min_consensus_gap=min_consensus_gap,\n'
                                           "                        temporal_interpretation='source relative "
                                           'phase after modeled residual height subtraction only; APS and orbit '
                                           "not removed; conditional temporal marginal variance only')\n"
                                           '                    for key,value in '
                                           "{'node_parameters':fit.parameters,'node_parameter_covariance':fit.covariance,\n"
                                           '                        '
                                           "'node_marginal_objective':fit.marginal_objective,'node_marginal_p_diagnostic':fit.marginal_p,'node_model_dof':fit.dof,\n"
                                           '                        '
                                           "'node_model_flag':flag,'reference_noise_estimate_rad':fit.reference_noise,\n"
                                           '                        '
                                           "'ifg_integer_status':status,'ifg_spatial_redundancy':redundancy,'ifg_arc_disagreements':conflicts,'ifg_tree_trials':trials,\n"
                                           '                        '
                                           "'arc_test_count':tested,'arc_inconsistent_count':bad,'arc_support_count':support_count,'arc_locally_accepted':local}.items(): "
                                           'o.create_dataset(key,data=value)\n'
                                           '                    '
                                           'o.attrs.update(temporal_qc=temporal_qc,temporal_alpha=temporal_alpha,temporal_max_cycles=temporal_max_cycles,temporal_min_gap=temporal_min_gap,temporal_max_errors=temporal_max_errors,temporal_max_hypotheses=temporal_max_hypotheses,\n'
                                           "                        temporal_qc_codes='0: null passes; 1: unique "
                                           'tested bounded alternative; 2: failed or ambiguous; 3: no redundant '
                                           "residual space; 4: hypothesis cap; 255: not tested',\n"
                                           "                        temporal_qc_interpretation='diagnostic "
                                           'conditional on S01/S02 selection and assumed covariance; candidate '
                                           'additive cycles are never applied; reject mode excludes entire failed '
                                           "node history',\n"
                                           '                        '
                                           "acquisition_variance_interpretation='conditional pre-APS marginal "
                                           'variance; includes BLUE height subtraction cross covariance; excludes '
                                           "geometry, orbit, APS and integer-selection uncertainty')\n"
                                           '                    for key,value in '
                                           "{'temporal_qc_status':qc_status,'temporal_qc_dof':qc_dof,'temporal_qc_candidate_ifg':qc_ifg,'temporal_qc_candidate_cycles':qc_cycles,\n"
                                           '                        '
                                           "'temporal_qc_candidate_ifgs':qc_indices,'temporal_qc_candidate_cycle_vector':qc_vector,'temporal_qc_hypotheses':qc_hypotheses,\n"
                                           '                        '
                                           "'temporal_qc_objective':qc_values[:,0],'temporal_qc_p_diagnostic':qc_values[:,1],'temporal_qc_improvement':qc_values[:,2],'temporal_qc_candidate_gap':qc_values[:,3],'temporal_qc_alternative_p_diagnostic':qc_values[:,4]}.items(): "
                                           'o.create_dataset(key,data=value)\n'
                                           '                    shape=(n,t); chunks=(min(n,256),t)\n'
                                           '                    '
                                           "hd=o.create_dataset('height_coefficient_rad_per_m',shape=shape,dtype='f8',chunks=chunks)\n"
                                           '                    '
                                           "rd=o.create_dataset('relative_ifg_phase_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)\n"
                                           '                    '
                                           "bd=o.create_dataset('bridge_node_observation',shape=shape,dtype='u1',chunks=chunks)\n"
                                           '                    '
                                           "corrected=o.create_dataset('height_corrected_ifg_phase_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)\n"
                                           '                    '
                                           "ts=o.create_dataset('acquisition_phase_rad',shape=(n,ne),dtype='f8',chunks=(min(n,256),ne),fillvalue=np.nan)\n"
                                           '                    '
                                           "pv=o.create_dataset('acquisition_phase_variance_rad2',shape=(n,ne),dtype='f8',chunks=(min(n,256),ne),fillvalue=np.nan)\n"
                                           '                    '
                                           "tr=o.create_dataset('temporal_ifg_residual_rad',shape=shape,dtype='f8',chunks=chunks,fillvalue=np.nan)\n"
                                           '                    '
                                           "tdof=o.create_dataset('temporal_redundancy',shape=(n,),dtype='i4')\n"
                                           '                    hr=np.asarray(h[ref]); '
                                           'temporal=TemporalProjector(pairs,2*Q,n_epochs=ne,reference=reference_epoch)\n'
                                           '                    for a in range(0,n,block):\n'
                                           '                        b=min(n,a+block); hd[a:b]=h[a:b]; '
                                           'rd[a:b]=rel[a:b]; bd[a:b]=bridge[a:b]\n'
                                           '                        for i in range(a,b):\n'
                                           '                            if flag[i] in (2,3) or not '
                                           'np.isfinite(fit.parameters[i]).all(): continue\n'
                                           '                            '
                                           'y=np.asarray(rel[i])-(np.asarray(h[i])*(fit.parameters[i,0]+reference_height_m)-hr*reference_height_m)\n'
                                           '                            corrected[i]=y\n'
                                           '                            x,r,d=temporal.solve(y)\n'
                                           '                            ts[i]=x; tr[i]=r; tdof[i]=d\n'
                                           '                            '
                                           'pv[i]=temporal.conditional_variance(y,h[i],vcoef,fit.covariance[i],spatial_reference=i==ref,covariance_scale=(vs[i]+vs[ref])/2)\n'
                                           '                    '
                                           "o.attrs['accepted_ifg_count']=int(np.sum(status==0)); "
                                           "o.attrs['estimable_point_count']=int(np.sum((flag!=2)&(flag!=3)))\n"
                                           '                os.link(tmp,out)\n'
                                           '            finally: tmp.unlink(missing_ok=True)\n'
                                           '            del node,arc,h,rel,bridge\n'
                                           "    print(f'[NETWORK_ESTIMATION_ONLY] {out}',flush=True)\n"
                                           '    return out\n',
 'pystamps/workflows/geodetic_network_cli.py': '"""S02 command; the managed application consumes S01\'s HDF5 '
                                               'output."""\n'
                                               'from pystamps.runtime.resources import ResourceBudget\n'
                                               '\n'
                                               "OPTIONS=('reference_height_m','reference_epoch','min_observations','max_condition','min_redundancy','max_tree_trials','min_consensus_gap','bridge_policy','alpha','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap','temporal_max_errors','temporal_max_hypotheses','integer_solver','spatial_max_errors','spatial_max_states')\n"
                                               "REQUIRED=('reference_height_m','reference_epoch')\n"
                                               '\n'
                                               'def register_network_commands(subparsers):\n'
                                               "    p=subparsers.add_parser('geodetic-network',help='S02 integer "
                                               "consistency and shared-reference physical GLS')\n"
                                               "    p.add_argument('--arcs',required=True); "
                                               "p.add_argument('--output',required=True)\n"
                                               '    '
                                               "p.add_argument('--reference-height-m',required=True,type=float); "
                                               "p.add_argument('--reference-epoch',required=True,type=int)\n"
                                               "    p.add_argument('--min-observations',type=int,default=8); "
                                               "p.add_argument('--max-condition',type=float,default=1e4)\n"
                                               "    p.add_argument('--min-redundancy',type=int,default=1); "
                                               "p.add_argument('--max-tree-trials',type=int,default=128)\n"
                                               "    p.add_argument('--min-consensus-gap',type=int,default=1); "
                                               "p.add_argument('--bridge-policy',choices=('reject','allow'),default='reject')\n"
                                               "    p.add_argument('--alpha',type=float,default=0.01); "
                                               "p.add_argument('--scratch-dir')\n"
                                               '    '
                                               "p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')\n"
                                               "    p.add_argument('--temporal-alpha',type=float,default=.01); "
                                               "p.add_argument('--temporal-max-cycles',type=int,default=2); "
                                               "p.add_argument('--temporal-min-gap',type=float,default=9.)\n"
                                               '    '
                                               "p.add_argument('--temporal-max-errors',type=int,choices=(1,2),default=1); "
                                               "p.add_argument('--temporal-max-hypotheses',type=int,default=1000000)\n"
                                               '    '
                                               "p.add_argument('--integer-solver',choices=('tree_exchange','conflict_branch'),default='tree_exchange')\n"
                                               "    p.add_argument('--spatial-max-errors',type=int,default=2); "
                                               "p.add_argument('--spatial-max-states',type=int,default=4096)\n"
                                               "    p.add_argument('--cpu-threads',type=int); "
                                               "p.add_argument('--work-mib',type=int,default=1024)\n"
                                               '\n'
                                               'def run_network_command(args):\n'
                                               '    from pystamps.workflows.geodetic_network import '
                                               'adjust_geodetic_network\n'
                                               '    '
                                               'budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)\n'
                                               '    opts={k:getattr(args,k) for k in OPTIONS if '
                                               "k!='bridge_policy'}\n"
                                               '    '
                                               "adjust_geodetic_network(args.arcs,args.output,budget=budget,allow_bridge_nodes=args.bridge_policy=='allow',**opts)\n"
                                               '    return 0\n',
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
                                           'from pystamps.estimation.stochastic import point_variance_scales\n'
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
                                           "emi_regularization=0.1,backend='auto',tile_size=32,amplitude_scale=None,budget=None,point_variance_scale=None):\n"
                                           '    budget=budget or ResourceBudget.detect(work_bytes=1024**3)\n'
                                           '    rows=np.asarray(rows); cols=np.asarray(cols); '
                                           'xy=np.asarray(xy_m,dtype=float)\n'
                                           '    n=len(rows); '
                                           'variance_scales=point_variance_scales(point_variance_scale,n); '
                                           'dates=project.network.acquisitions.dates; '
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
                                           "{'dates':dates.astype('S10'),'ifg_pairs':pairs,'radar_rows':rows,'radar_cols':cols,'xy_m':xy,'amplitude_scale':scales,'point_variance_scale':variance_scales}.items(): "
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
 'tests/test_v2_s06.py': '"""Bounded integer search, calibrated heteroscedastic GLS and workflow integration."""\n'
                         'import itertools\n'
                         'from dataclasses import replace\n'
                         'import h5py\n'
                         'import numpy as np\n'
                         'import pytest\n'
                         'from scipy.linalg import block_diag\n'
                         'from pystamps.network.conflict_branch import synchronize_conflicts\n'
                         'from pystamps.network.integer_sync import MISSING\n'
                         'from pystamps.estimation.sparse_integer import sparse_integer_search\n'
                         'from pystamps.estimation.temporal_hypothesis import TemporalHypothesisTest\n'
                         'from pystamps.estimation.correlated_network import joint_physical_gls, '
                         'TemporalProjector\n'
                         'from pystamps.estimation.stochastic import MaskWhitening, ScaledWhitening\n'
                         'from pystamps.phase.geodetic_arc import fit_geodetic_arc\n'
                         '\n'
                         '\n'
                         'def _spatial_oracle(n,e,k,max_errors):\n'
                         '    # Independent exhaustive enumeration of all allowed deleted-edge sets.\n'
                         '    D=np.eye(n)[e[:,1]]-np.eye(n)[e[:,0]]; X=D[:,1:]; sols={}\n'
                         '    for count in range(max_errors+1):\n'
                         '        for deleted in itertools.combinations(range(len(e)),count):\n'
                         '            good=np.ones(len(e),bool); good[list(deleted)]=False\n'
                         '            if np.linalg.matrix_rank(X[good])!=n-1: continue\n'
                         '            '
                         'z=np.r_[0,np.rint(np.linalg.lstsq(X[good],k[good],rcond=None)[0])].astype(int)\n'
                         '            if not np.array_equal(D[good]@z,k[good]): continue\n'
                         '            cost=int(np.count_nonzero(D@z!=k))\n'
                         '            if cost<=max_errors and len(e)-cost>=n: sols[tuple(z)]=cost\n'
                         '    return sorted(sols.items(),key=lambda x:x[1])\n'
                         '\n'
                         '\n'
                         'def test_spatial_two_errors_and_caps():\n'
                         '    e=np.array(list(itertools.combinations(range(6),2))); '
                         'true=np.array([0,2,-3,1,6,-5]); k=true[e[:,1]]-true[e[:,0]]\n'
                         '    k[[0,5]]+=[1,-2]; q=np.ones(len(k));q[[0,5]]=3\n'
                         '    got=synchronize_conflicts(6,e,k,q,reference=0,max_errors=2,max_states=4096)\n'
                         '    assert got.status==0 and got.disagreements==2 and got.redundant_nodes.all()\n'
                         '    np.testing.assert_array_equal(got.integers,true)\n'
                         '    assert synchronize_conflicts(6,e,k,q,reference=0,max_errors=1).status==4\n'
                         '    assert '
                         'synchronize_conflicts(6,e,k,q,reference=0,max_errors=2,max_states=1).status==3\n'
                         '    e=np.array([[0,1],[0,2],[1,2]]); k=np.array([1,0,0]); q=np.ones(3)\n'
                         '    got=synchronize_conflicts(3,e,k,q,reference=0,max_errors=2,min_redundancy=1)\n'
                         '    # A triangle cannot retain a redundant graph after deleting an edge.\n'
                         '    assert got.status==4 and (got.integers==MISSING).all()\n'
                         '\n'
                         '\n'
                         'def test_spatial_search_matches_exhaustive_random():\n'
                         '    rng=np.random.default_rng(42); n=5; '
                         'e=np.array(list(itertools.combinations(range(n),2)))\n'
                         '    for _ in range(24):\n'
                         '        z=rng.integers(-3,4,n);z-=z[0]; k=z[e[:,1]]-z[e[:,0]]\n'
                         '        bad=rng.choice(len(e),size=int(rng.integers(0,4)),replace=False); '
                         'k[bad]+=rng.choice([-2,-1,1,2],len(bad))\n'
                         '        ranked=_spatial_oracle(n,e,k,2); '
                         'got=synchronize_conflicts(n,e,k,rng.random(len(e)),reference=0,max_errors=2,max_states=4096)\n'
                         '        if not ranked: assert got.status==4\n'
                         '        elif len(ranked)>1 and ranked[0][1]==ranked[1][1]: assert got.status==2\n'
                         '        else:\n'
                         '            assert got.status==0 and got.disagreements==ranked[0][1]\n'
                         '            np.testing.assert_array_equal(got.integers,ranked[0][0])\n'
                         '\n'
                         '\n'
                         'def test_sparse_integer_search_matches_full_enumeration():\n'
                         '    rng=np.random.default_rng(19)\n'
                         '    for _ in range(10):\n'
                         '        B=rng.normal(size=(6,7)); r=rng.normal(size=6)*12; g=B.T@r; G=B.T@B\n'
                         '        got=sparse_integer_search(g,np.diag(G),lambda '
                         'i:G[:,i],max_cycles=2,max_errors=2)\n'
                         '        vals=[(0.,(),())]\n'
                         '        for ne in (1,2):\n'
                         '            for ix in itertools.combinations(range(7),ne):\n'
                         '                for cyc in itertools.product((-2,-1,1,2),repeat=ne):\n'
                         '                    q=2*np.pi*np.array(cyc); v=B[:,ix]@q\n'
                         '                    vals.append((float(r@r-(r+v)@(r+v)),ix,cyc))\n'
                         '        vals.sort(reverse=True)\n'
                         '        assert got.improvement==pytest.approx(vals[0][0],abs=1e-10)\n'
                         '        assert got.gap==pytest.approx(vals[0][0]-vals[1][0],abs=1e-10)\n'
                         '        assert got.indices==vals[0][1] and got.cycles==vals[0][2]\n'
                         '        assert got.count==len(vals)-1\n'
                         '    assert sparse_integer_search(g,np.diag(G),lambda i:G[:,i],max_hypotheses=1).capped\n'
                         '\n'
                         '\n'
                         'def test_temporal_double_error_and_scale():\n'
                         '    rng=np.random.default_rng(21); ne=8; '
                         'e=np.array(list(itertools.combinations(range(ne),2))); t=len(e)\n'
                         '    D=np.eye(ne)[e[:,1]]-np.eye(ne)[e[:,0]]; Q=.004*np.eye(t)+.008*(D@D.T); '
                         'h=rng.uniform(-.3,.3,t); hr=h+.03*rng.normal(size=t)\n'
                         '    y=D@rng.normal(size=ne)*12+h*3.1+(h-hr)*2; '
                         'y[[5,18]]+=2*np.pi*np.array([1,-2]);y[0]=np.nan\n'
                         '    test=TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2)\n'
                         '    got=test.test(y,h,hr,2.,variance_scale=3.)\n'
                         '    assert got.status==1 and got.candidate_ifgs==(5,18) and '
                         'got.candidate_cycle_vector==(-1,2)\n'
                         '    assert got.candidate_ifg==-1 and got.candidate_cycles==0 and '
                         'got.alternative_p>.999\n'
                         '    direct=TemporalHypothesisTest(e,3*Q,n_epochs=ne,max_errors=2).test(y,h,hr,2.)\n'
                         '    assert direct.status==got.status and direct.candidate_ifgs==got.candidate_ifgs\n'
                         '    assert direct.objective==pytest.approx(got.objective)\n'
                         '    assert direct.improvement==pytest.approx(got.improvement)\n'
                         '    assert '
                         'TemporalHypothesisTest(e,Q,n_epochs=ne,max_errors=2,max_hypotheses=1).test(y,h,hr,2.).status==4\n'
                         '\n'
                         '\n'
                         'def test_heteroscedastic_joint_gls_matches_full_matrix():\n'
                         '    rng=np.random.default_rng(47); n,t=5,12; R=rng.normal(size=(t,t)); '
                         'Q=(R@R.T+np.eye(t))*.003\n'
                         '    scale=np.array([2.5,.4,1.5,4.,.7]); H=rng.uniform(-.3,.3,(n,t)); '
                         'v=rng.uniform(-.1,.1,t)\n'
                         '    y=rng.normal(size=(n,t)); y[0]=0; y[1,2]=np.nan; y[3,1:3]=np.nan; rh=3.1\n'
                         '    '
                         'f=joint_physical_gls(y,H,v,Q,reference=0,reference_height_m=rh,min_observations=5,point_variance_scale=scale)\n'
                         '    masks=[np.flatnonzero(np.isfinite(y[i])) for i in range(1,n)]\n'
                         '    X=block_diag(*[np.column_stack((H[i,a],v[a])) for i,a in enumerate(masks,1)])\n'
                         '    obs=np.concatenate([y[i,a]-(H[i,a]-H[0,a])*rh for i,a in enumerate(masks,1)])\n'
                         '    C=np.block([[Q[np.ix_(a,b)]*(scale[0]+(scale[i+1] if i==j else 0)) for j,b in '
                         'enumerate(masks)] for i,a in enumerate(masks)])\n'
                         '    W=np.linalg.inv(C); S=np.linalg.inv(X.T@W@X); beta=S@X.T@W@obs\n'
                         '    np.testing.assert_allclose(f.parameters[1:].ravel(),beta,atol=1e-10)\n'
                         '    for i in range(n-1): '
                         'np.testing.assert_allclose(f.covariance[i+1],S[i*2:i*2+2,i*2:i*2+2],atol=1e-10)\n'
                         '    r=obs-X@beta; assert f.objective==pytest.approx(r@W@r)\n'
                         '    with pytest.raises(ValueError): '
                         'joint_physical_gls(y,H,v,Q,reference=0,reference_height_m=rh,point_variance_scale=[1,1,0,1,1])\n'
                         '\n'
                         '\n'
                         'def test_scaled_arc_and_strict_search():\n'
                         '    from test_v2_geodetic import _problem\n'
                         '    h,v,C,cfg=_problem(); y=np.angle(np.exp(1j*(3.27*h-7.41*v))); '
                         'base=MaskWhitening(C)\n'
                         '    a=fit_geodetic_arc(y,h,h,v,base,cfg); '
                         'b=fit_geodetic_arc(y,h,h,v,ScaledWhitening(base,3),cfg)\n'
                         '    assert a.status==b.status==0\n'
                         '    np.testing.assert_allclose(a.parameters,b.parameters,atol=1e-10)\n'
                         '    np.testing.assert_allclose(b.covariance,a.covariance*3,atol=1e-10)\n'
                         '    '
                         "strict=fit_geodetic_arc(y,h,h,v,base,replace(cfg,max_seeds=2,search_policy='strict'))\n"
                         '    assert strict.status==8 and strict.candidate_peaks>2\n'
                         '\n'
                         '\n'
                         'def test_network_workflow_bounded_and_variance_scales(tmp_path):\n'
                         '    from test_v2_geodetic_network import test_h5_network_exact_endpoint_recovery\n'
                         '    from pystamps.workflows.geodetic_network import adjust_geodetic_network\n'
                         '    from pystamps.runtime.resources import ResourceBudget\n'
                         '    test_h5_network_exact_endpoint_recovery(tmp_path)\n'
                         "    src=tmp_path/'arcs.h5'; out=tmp_path/'s06.h5'\n"
                         "    with h5py.File(src,'r+') as f:\n"
                         "        f.create_dataset('point_variance_scale',data=[2.,1.,.5,1.5,3.]); "
                         "y=f['arc_unwrapped_rad'][:,0];y[7]-=2*np.pi;f['arc_unwrapped_rad'][:,0]=y\n"
                         '    '
                         "adjust_geodetic_network(src,out,reference_height_m=2.1,reference_epoch=0,min_observations=8,budget=ResourceBudget(1,64*1024**2),integer_solver='conflict_branch',spatial_max_errors=2,temporal_max_errors=2)\n"
                         '    with h5py.File(out) as f:\n'
                         "        assert f.attrs['integer_method']=='conflict_branch' and "
                         "f['ifg_arc_disagreements'][0]==2\n"
                         "        assert f['ifg_integer_status'][0]==0\n"
                         "        np.testing.assert_allclose(f['point_variance_scale'][:],[2.,1.,.5,1.5,3.])\n"
                         "        assert np.isfinite(f['acquisition_phase_variance_rad2'][1:]).all()\n"
                         "        assert f['temporal_qc_candidate_ifgs'].shape==(5,2)\n"
                         '\n'
                         '\n'
                         'def test_managed_s06_options(tmp_path):\n'
                         '    from pystamps.workflows.application import task_args, NETWORK, '
                         '_validate_research_argv\n'
                         '    '
                         "raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'net.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0,'integer_solver':'conflict_branch','spatial_max_errors':2,'temporal_max_errors':2},'adaptive_resources':{'work_mib':128}}\n"
                         "    argv,inputs,out=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path/'gamma')\n"
                         "    assert argv[argv.index('--integer-solver')+1]=='conflict_branch' and "
                         "argv[argv.index('--temporal-max-errors')+1]=='2'\n"
                         '    _validate_research_argv(argv)\n'}

EXPECTED = {'pystamps/estimation/correlated_network.py': 'a78e1c3dbd460400254b4351754fb83314da541c8de7137375415962acaa210b',
 'pystamps/estimation/stochastic.py': 'c7394e740574fe7f16fd686649d2f4bc358e737743da926c5cc2d82ea811b158',
 'pystamps/estimation/temporal_hypothesis.py': '8f1013a53a4f9845cfac146920ddab69cda3f5685b348cc9f409f769f7d80811',
 'pystamps/phase/geodetic_arc.py': '453fb9fb90323646f048cdd38a7dd88141dc5586c5873ba5c33b4560866de5aa',
 'pystamps/workflows/geodetic_arcs.py': '3a88912a8977775d9ac1adf1521b6070bfc19638e54c04fa2246afdbb66820a0',
 'pystamps/workflows/geodetic_cli.py': '3d1881b723b725f2fffd739678fc1577995e27ed4a0e73e0a981859e7bd97be6',
 'pystamps/workflows/geodetic_densify.py': 'd1eddac59ce6b3b659315a7a9b4b8a1e302d71d8207b22346a545f8667cc178e',
 'pystamps/workflows/geodetic_densify_cli.py': 'a2f188560b331e68926c991b45c6a4da077ffa48a4ed709cfe94f6080fa38a7f',
 'pystamps/workflows/geodetic_network.py': '035fcac68c18445e23826d2f19d235db7444fb62d7cf0159dc886fe13bad61d5',
 'pystamps/workflows/geodetic_network_cli.py': '4f83225a9ddd2f4b8dbcb47d10c8075d787fdd1c94db259ed8a6b3e715882a9c',
 'pystamps/workflows/geodetic_support.py': '997b28055998c8c02b6a295889c2ed74b42d44195e4992efb83a6533aeb5c5fe'}

def rep(s,a,b,n=1):
    if s.count(a)!=n: raise RuntimeError(f'expected {n} matches, found {s.count(a)}: {a[:160]}')
    return s.replace(a,b)

def patch_yaml(s):
    # Scoped changes keep all other project parameters untouched.
    a=s.index('\nnetwork_adjustment:'); b=s.index('\ngeodetic_aps:',a)
    net=s[a:b]; net=rep(net,'  max_tree_trials: 128','  max_tree_trials: 128\n  integer_solver: conflict_branch  # tree_exchange | conflict_branch\n  spatial_max_errors: 2           # bounded rejected arc count\n  spatial_max_states: 4096        # cap; reject rather than return partial optimum')
    s=s[:a]+net+s[b:]
    s=rep(s,'  temporal_min_gap: 9.0','  temporal_min_gap: 9.0\n  temporal_max_errors: 2         # 1 | 2; diagnostic only\n  temporal_max_hypotheses: 4000000 # reject/flag search cap',2)
    s=rep(s,'  max_grid_candidates: 100000','  max_grid_candidates: 100000\n  search_policy: local           # local | strict (require all grid peaks tested and >=2 distinct solutions)',2)
    return s

PATCHERS={"pystamps/data/production.yaml":patch_yaml}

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
    for path,sha in EXPECTED.items():
        value=((root/path).read_text(encoding='utf-8').rstrip()+'\n').encode()
        if hashlib.sha256(value).hexdigest()!=sha:
            raise RuntimeError(f'base source differs: {path}')
    yaml_path='pystamps/data/production.yaml'
    yaml_source=(root/yaml_path).read_text(encoding='utf-8').rstrip()+'\n'
    # Independently retrieved GitHub source checksum, computed on code points.
    h=2166136261
    for c in yaml_source: h=((h^ord(c))*16777619)&0xffffffff
    if len(yaml_source)!=19601 or h!=641639293: raise RuntimeError('base production.yaml differs')
    writes[yaml_path]=patch_yaml(yaml_source)
    writes['README.md']=(root/'README.md').read_text(encoding='utf-8').rstrip()+"\n\n## S06: bounded integer search and calibrated point variance\n\nSee [S06 documentation](docs/V2_S06_INTEGER_STOCHASTIC.md) for connected conflict-cycle search, multiple-IFG hypothesis tests, strict local search, and point-dependent GLS.\n"
    allowed=set(EXPECTED)|{yaml_path,'README.md'}
    for path,src in writes.items():
        if (root/path).exists() and path not in allowed: raise RuntimeError(f'refusing to overwrite {path}')
        if path.endswith('.py'): ast.parse(src,filename=path)
    import yaml
    raw=yaml.safe_load(writes[yaml_path]); assert raw['network_adjustment']['integer_solver']=='conflict_branch'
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
    logs=root.parent/('pystamps-v2-s06-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_s06.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s06-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psds}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-densify','--help'],logs/'geodetic-help.log',env)
    run_logged([sys.executable,'tools/profile_geodetic.py','--help'],logs/'profile-help.log',env)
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
        subprocess.run(['git','commit','-m','feat: add bounded multi-error integer hypotheses and heteroscedastic geodetic GLS'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] S07 direct DS phase inversion and optimal differential APS; full MHT and real precision validation remain; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
