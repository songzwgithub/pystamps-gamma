#!/usr/bin/env python3
"""S02 migration: correlated network adjustment on 88226b7.

Adds a dependent integer consistency and correlated GLS task. Does not change the audited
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

BASE='88226b7'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_S02_NETWORK.md'
VERSION='pystamps/_version.py'

FILES = {'docs/V2_S02_NETWORK.md': '# S02: integer consistency and correlated physical network adjustment\n'
                           '\n'
                           'Base: `88226b7`. The S01 arc file is the only scientific input for this\n'
                           'step. The legacy StaMPS path and native ABI are unchanged. Reference:\n'
                           'DePSI `depsi/network.py` (`spatial_integration`, network adaptation and\n'
                           "ambiguity adaptation) and Van Leijen's geodetic PSI. This implementation\n"
                           'uses a bounded consensus test and correlated GLS, not a port of full MHT.\n'
                           '\n'
                           '## Integer consistency\n'
                           '\n'
                           'For independently model-unwrapped arc observations, convert each lift to\n'
                           'an integer difference with respect to the *raw* two node phases. This\n'
                           'avoids the invalid assumption that principal-valued wrapped arc phases\n'
                           'sum to zero around a cycle. The integers must be differences of node\n'
                           'integers on the reference-connected graph. An initial quality-ordered\n'
                           'spanning tree is tested on all eligible edges. On conflict, evaluate\n'
                           'single-tree-edge exclusions along conflicting fundamental cycles. Compare\n'
                           'numbers of inconsistent arcs; reject tied or insufficiently separated\n'
                           'assignments and reject searches exceeding the configured trial cap. A\n'
                           'uniquely supported assignment is only unique in the evaluated candidate\n'
                           'set. Coherent but wrong node-wise integer shifts are not identifiable by\n'
                           "spatial closure alone. S01's locally rejected arcs are not reinstated.\n"
                           'Disconnected points are missing, not assigned an artificial datum.\n'
                           'Supported cycles identify bridge-dependent points, excluded by default.\n'
                           'The output records per-IFG status, graph redundancy, trials, and per-arc\n'
                           'support/disagreement counts for accepted epochs. No full MHT or global\n'
                           'integer ambiguity certification is claimed.\n'
                           '\n'
                           '## Exact endpoint geometry and shared reference noise\n'
                           '\n'
                           'Given a fixed reference residual height `h0` and relative node height `dh`,\n'
                           'use `b_i*dh + (b_i-b_ref)*h0 + vcoef*dv`, where b is the actual S01\n'
                           'endpoint height coefficient and dv is the relative LOS velocity in mm/yr.\n'
                           'Do not use the average endpoint approximation in this network fit.\n'
                           'The reference height must be supplied, not inferred from zero relative\n'
                           'phase; its uncertainty is not propagated by this version.\n'
                           '\n'
                           'For fixed integer assignments, S01 assumes independent point errors with\n'
                           'shared IFG covariance Q. Referencing to one spatial point gives cross-point\n'
                           "covariance `delta_ij Q + Q`. For each point's valid IFG mask, eliminate its\n"
                           'two model parameters and solve the common reference-noise Schur system in\n'
                           'IFG space. Back-substitution yields the joint GLS estimates and marginal\n'
                           '2x2 covariance blocks, including shared reference noise. This avoids a\n'
                           'large singular full arc covariance and a dense (points*IFGs)^2 matrix.\n'
                           'The conditional covariance does not cover geometry, APS, model or integer\n'
                           'uncertainty. Marginal chi-square and Bonferroni flags and the global model\n'
                           'statistic are diagnostics, not calibrated p-values after data-dependent\n'
                           'selection. Large physical residuals are flagged rather than automatically\n'
                           'removed (they may contain APS or nonlinear motion). Inferred absolute\n'
                           'heights outside the S01 bound are flagged and excluded from the phase\n'
                           'series. The reference noise estimate is not an atmospheric correction.\n'
                           '\n'
                           'After exact modeled residual-height subtraction, GLS integrates the\n'
                           'reference-connected temporal graph, leaving disconnected epochs NaN.\n'
                           'This is source phase with APS and orbit still present. No displacement\n'
                           'product or formal temporal covariance is asserted. A bounded cache reuses\n'
                           'temporal GLS projectors with identical observation masks. Disk-backed\n'
                           'histories avoid materializing all arc-by-IFG observations in RAM; the\n'
                           'network search and Schur accumulation are CPU reference implementations.\n'
                           'Full process RSS, numerical performance at scale and true precision\n'
                           'require real data benchmarking.\n'
                           '\n'
                           '## Use\n'
                           '\n'
                           '`geodetic-psi` now has two steps:\n'
                           '\n'
                           '```sh\n'
                           'pystamps process pystamps.yaml --dostep arcs.estimate\n'
                           'pystamps process pystamps.yaml --dostep network.adjust\n'
                           '```\n'
                           '\n'
                           'The second task requires a current first-task receipt. Add to the project:\n'
                           '\n'
                           '```yaml\n'
                           'network_adjustment:\n'
                           '  method: integer_consensus_gls\n'
                           '  reference_height_m: 0.0  # example only; must establish actual residual-height '
                           'datum\n'
                           '  reference_epoch: 0\n'
                           '  min_redundancy: 1\n'
                           '  max_tree_trials: 128\n'
                           '  min_consensus_gap: 1\n'
                           '  bridge_policy: reject\n'
                           '  alpha: 0.01\n'
                           '```\n'
                           '\n'
                           '`--rerun` archives existing selected research outputs. The software signature\n'
                           'changes with S02, so S01 receipts from the older revision must be refreshed\n'
                           'by rerunning `arcs.estimate` with `--rerun` (or use a separate work_dir).\n'
                           'The standalone `geodetic-network --arcs ... --output ...` can consume a\n'
                           'previous compatible S01 HDF5 file without a managed receipt. Such standalone\n'
                           'files do not automatically satisfy managed task provenance.\n',
 'pystamps/estimation/correlated_network.py': '"""Exact endpoint physical GLS with shared spatial-reference '
                                              'noise.\n'
                                              '\n'
                                              'For fixed integers and independent equal point-noise covariance Q, '
                                              'spatial\n'
                                              'relative observations have covariance delta_ij Q + Q, with missing '
                                              'masks.\n'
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
                                              'cache_masks=4):\n'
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
                                              '    invQ=cho_solve(_factor(Q),np.eye(t)); S=invQ.copy(); '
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
                                              '        r=y-A@(G@y); marginal[i]=float(r@W@r/2); dof[i]=len(ix)-2\n'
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
                                              '                WA=W@A; P=cho_solve(_factor(A.T@WA),WA.T)\n'
                                              '                value=(use,keep,A,P)\n'
                                              '            self.cache[key]=value\n'
                                              '            if len(self.cache)>self.cache_masks: '
                                              'self.cache.popitem(last=False)\n'
                                              '        if value is None: return out,residual,0\n'
                                              '        use,keep,A,P=value; p=P@y[use]; out[self.reference]=0; '
                                              'out[keep]=p\n'
                                              '        residual[use]=y[use]-A@p\n'
                                              '        return out,residual,len(use)-len(keep)\n'
                                              '\n'
                                              '\n'
                                              'def temporal_gls(y,pairs,Q,*,n_epochs,reference):\n'
                                              '    """Invert reference-connected temporal component; return NaN '
                                              'elsewhere."""\n'
                                              '    return '
                                              'TemporalProjector(pairs,Q,n_epochs=n_epochs,reference=reference).solve(y)\n',
 'pystamps/network/integer_sync.py': '"""Integer consistency of independently model-unwrapped spatial arcs.\n'
                                     '\n'
                                     'The raw node phase differences already close modulo 2*pi. The test is on\n'
                                     'integer hypotheses relative to those raw differences, not wrapped closure.\n'
                                     'A bounded set of alternative spanning trees is evaluated. Ambiguous ties\n'
                                     'or capped searches are rejected, not assigned a solution by tie-breaking.\n'
                                     '"""\n'
                                     'from dataclasses import dataclass\n'
                                     'import numpy as np\n'
                                     '\n'
                                     'MISSING = np.iinfo(np.int64).min\n'
                                     'CYCLE = 2*np.pi\n'
                                     '\n'
                                     '@dataclass(frozen=True, slots=True)\n'
                                     'class IntegerSync:\n'
                                     '    integers: np.ndarray\n'
                                     '    supported: np.ndarray\n'
                                     '    tested: np.ndarray\n'
                                     '    redundant_nodes: np.ndarray\n'
                                     '    status: int  # 0 consistent/unique searched consensus, 1 insufficient '
                                     'graph, 2 ambiguous, 3 capped\n'
                                     '    redundancy: int\n'
                                     '    disagreements: int\n'
                                     '    trials: int\n'
                                     '\n'
                                     '\n'
                                     'def synchronize_integers(n, edges, offsets, quality, *, reference, '
                                     'max_tree_trials=128,\n'
                                     '                         min_consensus_gap=1, min_redundancy=1):\n'
                                     '    e=np.asarray(edges); k=np.asarray(offsets); '
                                     'q=np.asarray(quality,dtype=float)\n'
                                     "    if n<2 or e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' or "
                                     '(e.size and (e.min()<0 or e.max()>=n)) or np.any(e[:,0]==e[:,1]):\n'
                                     "        raise ValueError('invalid integer graph')\n"
                                     "    if k.shape!=(len(e),) or k.dtype.kind not in 'iu' or q.shape!=k.shape "
                                     'or not np.isfinite(q).all() or not 0<=reference<n:\n'
                                     "        raise ValueError('invalid integer hypotheses or reference')\n"
                                     '    if not 1<=max_tree_trials or min_consensus_gap<1 or min_redundancy<1:\n'
                                     "        raise ValueError('positive search and redundancy limits required')\n"
                                     '    # Input integers originate in int32 arc cycles. Restrict size to '
                                     'prevent overflow on a path.\n'
                                     '    if k.size and np.max(np.abs(k.astype(float))) * n >= 2**52: raise '
                                     "OverflowError('integer path exceeds safe range')\n"
                                     '    order=np.lexsort((np.arange(len(e)),-q)); u,v=e.T\n'
                                     '    def tree(exclude=-1):\n'
                                     '        parent=np.arange(n); size=np.ones(n,dtype=np.int64)\n'
                                     '        def root(i):\n'
                                     '            while parent[i]!=i:\n'
                                     '                parent[i]=parent[parent[i]]; i=parent[i]\n'
                                     '            return i\n'
                                     '        adj=[[] for _ in range(n)]\n'
                                     '        for i in order:\n'
                                     '            if i==exclude: continue\n'
                                     '            a,b=int(u[i]),int(v[i]); x,y=root(a),root(b)\n'
                                     '            if x==y: continue\n'
                                     '            if size[x]<size[y]: x,y=y,x\n'
                                     '            parent[y]=x; size[x]+=size[y]\n'
                                     '            adj[a].append((b,int(i),int(k[i]))); '
                                     'adj[b].append((a,int(i),-int(k[i])))\n'
                                     '        z=np.full(n,MISSING,dtype=np.int64); z[reference]=0\n'
                                     '        par=np.full(n,-1,dtype=np.int64); pedge=par.copy(); '
                                     'depth=np.zeros(n,dtype=np.int64); visit=[reference]\n'
                                     '        for a in visit:\n'
                                     '            for b,i,d in adj[a]:\n'
                                     '                if z[b]!=MISSING: continue\n'
                                     '                z[b]=z[a]+d; par[b]=a; pedge[b]=i; depth[b]=depth[a]+1; '
                                     'visit.append(b)\n'
                                     '        tested=(z[u]!=MISSING)&(z[v]!=MISSING)\n'
                                     '        support=np.zeros(len(e),bool); '
                                     'support[tested]=z[v[tested]]-z[u[tested]]==k[tested]\n'
                                     '        return z,par,pedge,depth,visit,tested,support\n'
                                     '    def path_edges(a,b,par,pedge,depth):\n'
                                     '        result=[]\n'
                                     '        while a!=b:\n'
                                     '            if depth[a]<depth[b]: a,b=b,a\n'
                                     '            result.append(int(pedge[a])); a=int(par[a])\n'
                                     '        return result\n'
                                     '    first=tree(); z,par,pedge,depth,visit,tested,support=first\n'
                                     '    def rejected(code,trials=1):\n'
                                     '        return '
                                     'IntegerSync(np.full(n,MISSING,dtype=np.int64),np.zeros(len(e),bool),tested,np.zeros(n,bool),code,\n'
                                     '                           '
                                     'int(tested.sum()-len(visit)+1),int((tested&~support).sum()),trials)\n'
                                     '    if len(visit)<2 or tested.sum()-len(visit)+1<min_redundancy: return '
                                     'rejected(1)\n'
                                     '    conflict=np.flatnonzero(tested&~support)\n'
                                     '    trials=1; best=first\n'
                                     '    if len(conflict):\n'
                                     '        alternatives=set()\n'
                                     '        for i in conflict:\n'
                                     '            '
                                     'alternatives.update(path_edges(int(u[i]),int(v[i]),par,pedge,depth))\n'
                                     '            if len(alternatives)+1>max_tree_trials: return rejected(3)\n'
                                     '        # Distinct candidate integer assignments, bounded one-tree-edge '
                                     'exchanges.\n'
                                     '        seen={z.tobytes()}\n'
                                     '        best_cost=len(conflict); runner=np.inf\n'
                                     '        for i in sorted(alternatives):\n'
                                     '            alt=tree(i); trials+=1\n'
                                     '            if not np.array_equal(alt[5],tested): continue\n'
                                     '            key=alt[0].tobytes()\n'
                                     '            if key in seen: continue\n'
                                     '            seen.add(key)\n'
                                     '            cost=int((tested&~alt[6]).sum())\n'
                                     '            if cost<best_cost:\n'
                                     '                runner=best_cost; best_cost=cost; best=alt\n'
                                     '            else: runner=min(runner,cost)\n'
                                     '        if runner-best_cost<min_consensus_gap: return rejected(2,trials)\n'
                                     '    z,par,pedge,depth,visit,tested,support=best\n'
                                     '    redundancy=int(support.sum()-len(visit)+1)\n'
                                     '    if redundancy<min_redundancy: return rejected(1,trials)\n'
                                     '    # A supported non-tree edge supplies an independent topological path.\n'
                                     '    # Tree edges never covered by a supported cycle are bridges.\n'
                                     '    is_tree=np.zeros(len(e),bool); is_tree[pedge[pedge>=0]]=True\n'
                                     '    covered=np.zeros(len(e),bool)\n'
                                     '    for i in np.flatnonzero(support&~is_tree):\n'
                                     '        covered[path_edges(int(u[i]),int(v[i]),par,pedge,depth)]=True\n'
                                     '    redundant=np.zeros(n,bool); redundant[reference]=True\n'
                                     '    for a in visit[1:]: redundant[a]=redundant[par[a]] and '
                                     'covered[pedge[a]]\n'
                                     '    return '
                                     'IntegerSync(z,support,tested,redundant,0,redundancy,int((tested&~support).sum()),trials)\n',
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
                                           'from pystamps.estimation.correlated_network import '
                                           'joint_physical_gls, TemporalProjector\n'
                                           'from pystamps.runtime.resources import ResourceBudget\n'
                                           '\n'
                                           '\n'
                                           'def adjust_geodetic_network(arcs_path, output, *, reference_height_m, '
                                           'reference_epoch,\n'
                                           '        min_observations=8, max_condition=1e4, min_redundancy=1, '
                                           'max_tree_trials=128,\n'
                                           '        min_consensus_gap=1, allow_bridge_nodes=False, alpha=0.01, '
                                           'budget=None, scratch_dir=None):\n'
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
                                           "        ref=int(ref[0]); local=f['arc_status'][:]==0; "
                                           "quality=f['arc_model_score'][:]\n"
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
                                           '                '
                                           's=synchronize_integers(n,e[ix],k.astype(np.int64),quality[ix],reference=ref,\n'
                                           '                     '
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
                                           '            '
                                           'fit=joint_physical_gls(rel,h,vcoef,Q,reference=ref,reference_height_m=reference_height_m,\n'
                                           '                      '
                                           'min_observations=min_observations,max_condition=max_condition)\n'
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
                                           '                    '
                                           "o.attrs.update(schema='pystamps.geodetic_network.v1',status='network_estimation_only',source_arcs=str(src),\n"
                                           '                        '
                                           'reference_height_m=reference_height_m,reference_epoch=reference_epoch,\n'
                                           '                        '
                                           "parameter_names='relative_residual_height_m,relative_los_velocity_mm_yr',\n"
                                           "                        parameter_covariance='conditional marginal "
                                           '2x2 blocks of joint exact-endpoint GLS; shared reference covariance '
                                           "modeled; APS/geometry/integer uncertainty excluded',\n"
                                           "                        integer_method='bounded single-tree-edge "
                                           "exchange consensus; not global integer or MHT certification',\n"
                                           "                        ifg_status_codes='0: accepted; 1: "
                                           'insufficient redundant reference component; 2: competing consensus; '
                                           "3: search capped',\n"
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
                                           "not removed; no formal temporal covariance')\n"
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
                                               "OPTIONS=('reference_height_m','reference_epoch','min_observations','max_condition','min_redundancy','max_tree_trials','min_consensus_gap','bridge_policy','alpha','scratch_dir')\n"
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
 'tests/test_v2_geodetic_network.py': 'import itertools\n'
                                      'from pathlib import Path\n'
                                      'import h5py\n'
                                      'import numpy as np\n'
                                      'import pytest\n'
                                      'from scipy.linalg import block_diag\n'
                                      'from pystamps.network.integer_sync import synchronize_integers, MISSING\n'
                                      'from pystamps.estimation.correlated_network import joint_physical_gls, '
                                      'temporal_gls\n'
                                      'from pystamps.workflows.geodetic_network import adjust_geodetic_network\n'
                                      'from pystamps.runtime.resources import ResourceBudget\n'
                                      '\n'
                                      '\n'
                                      'def test_integer_consensus_reject_one():\n'
                                      '    n=5; e=np.array(list(itertools.combinations(range(n),2))); '
                                      'true=np.array([0,2,-3,1,6]); k=true[e[:,1]]-true[e[:,0]]\n'
                                      '    k[0]+=1; quality=np.ones(len(e)); quality[0]=2 # erroneous edge enters '
                                      'first tree\n'
                                      '    x=synchronize_integers(n,e,k,quality,reference=0)\n'
                                      '    assert x.status==0 and x.disagreements==1 and not x.supported[0]\n'
                                      '    np.testing.assert_array_equal(x.integers,true)\n'
                                      '    assert x.redundant_nodes.all()\n'
                                      '\n'
                                      '\n'
                                      'def test_triangle_is_ambiguous_and_cap_rejected():\n'
                                      '    e=np.array([[0,1],[0,2],[1,2]]); k=np.array([1,0,0]); q=np.ones(3)\n'
                                      '    x=synchronize_integers(3,e,k,q,reference=0)\n'
                                      '    assert x.status==2 and (x.integers==MISSING).all()\n'
                                      '    x=synchronize_integers(3,e,k,q,reference=0,max_tree_trials=1)\n'
                                      '    assert x.status==3\n'
                                      '\n'
                                      '\n'
                                      'def test_bridge_and_missing_component():\n'
                                      '    e=np.array([[0,1],[0,2],[1,2],[2,3],[4,5]]); '
                                      'z=np.array([0,1,-1,3,7,10]); k=z[e[:,1]]-z[e[:,0]]\n'
                                      '    x=synchronize_integers(6,e,k,np.ones(len(e)),reference=0)\n'
                                      '    assert x.status==0 and x.redundancy==1\n'
                                      '    np.testing.assert_array_equal(x.integers[:4],z[:4]); assert '
                                      'np.all(x.integers[4:]==MISSING)\n'
                                      '    np.testing.assert_array_equal(x.redundant_nodes,[1,1,1,0,0,0])\n'
                                      '\n'
                                      '\n'
                                      'def test_joint_gls_matches_full_covariance_missing_nonzero_height():\n'
                                      '    rng=np.random.default_rng(42); n,t=5,12; R=rng.normal(size=(t,t)); '
                                      'Q=(R@R.T+np.eye(t))*.003\n'
                                      '    h=rng.uniform(-.3,.3,(n,t)); v=rng.uniform(-.1,.1,t)\n'
                                      '    p=rng.normal(size=(n,2)); p[0]=0; h0=3.1\n'
                                      '    noise=rng.multivariate_normal(np.zeros(t),Q,size=n)\n'
                                      '    y=h*(p[:,0,None]+h0)-h[0]*h0+v*p[:,1,None]+noise-noise[0]; y[0]=0\n'
                                      '    y[1,1]=np.nan; y[3,3:5]=np.nan\n'
                                      '    '
                                      'fit=joint_physical_gls(y,h,v,Q,reference=0,reference_height_m=h0,min_observations=5)\n'
                                      '    ix=[np.flatnonzero(np.isfinite(y[i])) for i in range(1,n)]\n'
                                      '    design=block_diag(*[np.column_stack((h[i,ix[i-1]],v[ix[i-1]])) for i '
                                      'in range(1,n)])\n'
                                      '    obs=np.concatenate([y[i,ix[i-1]]-(h[i,ix[i-1]]-h[0,ix[i-1]])*h0 for i '
                                      'in range(1,n)])\n'
                                      '    C=np.block([[Q[np.ix_(a,b)]*(2 if i==j else 1) for j,b in '
                                      'enumerate(ix)] for i,a in enumerate(ix)])\n'
                                      '    W=np.linalg.inv(C); covariance=np.linalg.inv(design.T@W@design); '
                                      'beta=covariance@design.T@W@obs; r=obs-design@beta\n'
                                      '    '
                                      'np.testing.assert_allclose(fit.parameters[1:].ravel(),beta,atol=1e-10)\n'
                                      '    for i in range(n-1): '
                                      'np.testing.assert_allclose(fit.covariance[i+1],covariance[2*i:2*i+2,2*i:2*i+2],atol=1e-10)\n'
                                      '    assert fit.objective==pytest.approx(r@W@r,abs=1e-10)\n'
                                      '    assert fit.degrees_of_freedom==len(obs)-2*(n-1)\n'
                                      '\n'
                                      '\n'
                                      'def test_temporal_disconnected():\n'
                                      '    pairs=np.array([[0,1],[1,2],[0,2],[3,4]]); '
                                      'x=np.array([0.,2.,3.,5.,8.]); y=x[pairs[:,1]]-x[pairs[:,0]]\n'
                                      '    a,r,d=temporal_gls(y,pairs,np.eye(4),n_epochs=5,reference=0)\n'
                                      '    np.testing.assert_allclose(a[:3],x[:3]); assert np.isnan(a[3:]).all() '
                                      'and np.isnan(r[-1]) and d==1\n'
                                      '\n'
                                      '\n'
                                      'def test_h5_network_exact_endpoint_recovery(tmp_path):\n'
                                      '    rng=np.random.default_rng(81); n,ne=5,6; '
                                      'e=np.array(list(itertools.combinations(range(n),2))); m=len(e)\n'
                                      '    pairs=np.array(list(itertools.combinations(range(ne),2))); '
                                      't=len(pairs)\n'
                                      '    days=np.array([0,17,60,180,330,480]); '
                                      "dates=np.datetime64('2020-01-01')+days.astype('timedelta64[D]')\n"
                                      '    height=rng.uniform(-.3,.3,(n,t)); '
                                      'v=(days[pairs[:,1]]-days[pairs[:,0]])*.2\n'
                                      '    p=np.array([[0.,0.],[2.5,-.4],[-1.2,.9],[3.3,-.25],[.8,1.2]]); h0=2.1\n'
                                      '    unwrapped=height*(p[:,0,None]+h0)+v*p[:,1,None]; '
                                      "wrapped=((unwrapped+np.pi)%(2*np.pi)-np.pi).astype('f4')\n"
                                      '    u,w=e.T; a=unwrapped[w]-unwrapped[u]\n'
                                      '    # Compute actual integer lifts of float32 samples, as S01 does.\n'
                                      '    raw=wrapped[w].astype(float)-wrapped[u].astype(float); '
                                      'a=raw+2*np.pi*np.rint((a-raw)/(2*np.pi)); a[0,0]+=2*np.pi\n'
                                      '    quality=np.ones(m); quality[0]=1.01\n'
                                      "    path=tmp_path/'arcs.h5'; out=tmp_path/'network.h5'\n"
                                      "    with h5py.File(path,'w') as f:\n"
                                      '        '
                                      "f.attrs.update(schema='pystamps.geodetic_arcs.v1',phase_orientation='directed "
                                      'GAMMA DIFF; arc=v-u; no free IFG '
                                      "offset',max_abs_node_height_m=10.,reference_point_id=0,\n"
                                      "            wavelength_m=.055,los_positive='toward "
                                      "radar',los_phase_sign=1,topo_phase_sign=1,xy_crs='EPSG:32650',geometry_epoch=0,range_looks=10,azimuth_looks=2,rslc_shape=(20,40),ifg_shape=(10,4))\n"
                                      '        '
                                      "arrays={'dates':dates.astype('S10'),'ifg_pairs':pairs,'point_ids':np.arange(n),'xy_m':np.column_stack((np.arange(n),np.zeros(n))), "
                                      "'radar_rows':np.arange(n),'radar_cols':np.zeros(n,int),\n"
                                      '            '
                                      "'rslc_center_rows':np.arange(n)*2+.5,'rslc_center_cols':np.full(n,4.5),'slant_range_m':np.full(n,830000.),'incidence_rad':np.full(n,.7),'look_angle_rad':np.full(n,.6),\n"
                                      '            '
                                      "'edges':e,'point_ifg_covariance_rad2':np.eye(t)*.04,'velocity_coefficient_rad_per_mm_yr':v,'node_wrapped_phase_rad':wrapped,'height_coefficient_rad_per_m':height,\n"
                                      '            '
                                      "'arc_unwrapped_rad':a,'arc_valid':np.ones_like(a,bool),'arc_status':np.zeros(m,np.uint8),'arc_model_score':quality}\n"
                                      '        for k,x in arrays.items(): f.create_dataset(k,data=x)\n'
                                      '    '
                                      'adjust_geodetic_network(path,out,reference_height_m=h0,reference_epoch=0,min_observations=8,budget=ResourceBudget(1,64*1024**2))\n'
                                      '    with h5py.File(out) as f:\n'
                                      "        assert f.attrs['schema']=='pystamps.geodetic_network.v1' and "
                                      "f.attrs['accepted_ifg_count']==t\n"
                                      "        np.testing.assert_allclose(f['node_parameters'][:],p,atol=1e-6)\n"
                                      "        assert f['arc_inconsistent_count'][0]==1\n"
                                      '        '
                                      "np.testing.assert_allclose(f['acquisition_phase_rad'][:],p[:,1,None]*(days*.2),atol=1e-6)\n"
                                      "        assert 'displacement_mm' not in f\n"
                                      '\n'
                                      '\n'
                                      'def test_managed_network_args(tmp_path):\n'
                                      '    from pystamps.workflows.application import '
                                      'task_args,select_steps,DEPS,NETWORK,GEODETIC,_validate_research_argv\n'
                                      "    assert select_steps('geodetic-psi')==(GEODETIC,NETWORK)\n"
                                      "    assert select_steps('geodetic-psi',dostep=NETWORK)==(NETWORK,) and "
                                      'DEPS[NETWORK]==(GEODETIC,)\n'
                                      '    '
                                      "raw={'geodetic':{'output':'arcs.h5'},'network_adjustment':{'output':'network.h5','method':'integer_consensus_gls','reference_height_m':0.,'reference_epoch':0},'adaptive_resources':{'work_mib':128}}\n"
                                      '    '
                                      "argv,inputs,out=task_args(raw,NETWORK,tmp_path,tmp_path,tmp_path/'gamma')\n"
                                      "    assert inputs==[tmp_path/'arcs.h5'] and out==tmp_path/'network.h5'\n"
                                      "    assert argv[0]=='geodetic-network' and '--gamma-root' not in argv and "
                                      "'--arcs' in argv\n"
                                      '    _validate_research_argv(argv)\n'}

TEMPLATE = '# S02 consumes the S01 arc output, not another input NPZ.\nnetwork_adjustment:\n  method: integer_consensus_gls\n  output: research/geodetic_network.h5\n  reference_height_m: null  # required: known residual height of the spatial reference point\n  reference_epoch: null     # required: zero-based acquisition index\n  min_observations: 8\n  max_condition: 10000.0\n  min_redundancy: 1\n  max_tree_trials: 128\n  min_consensus_gap: 1\n  bridge_policy: reject  # reject | allow; bridge-dependent integers cannot be checked by cycles\n  alpha: 0.01            # diagnostic Bonferroni threshold, not calibrated post-selection MHT\n  scratch_dir: null\n'

def replace_once(src,old,new,path):
    if src.count(old)!=1: raise RuntimeError(f'anchor mismatch: {path}: {old[:120]}')
    return src.replace(old,new,1)


def patch_application(src):
    p='pystamps/workflows/application.py'
    def rep(a,b):
        nonlocal src
        src=replace_once(src,a,b,p)
    rep("GEODETIC = 'arcs.estimate'\n", "GEODETIC = 'arcs.estimate'\nNETWORK = 'network.adjust'\nfrom pystamps.workflows.geodetic_network_cli import OPTIONS as NETWORK_OPTIONS, REQUIRED as NETWORK_REQUIRED\n")
    rep("'geodetic-psi': (GEODETIC,)}", "'geodetic-psi': (GEODETIC, NETWORK)}")
    rep('GEODETIC: ()}', 'GEODETIC: (), NETWORK: (GEODETIC,)}')
    rep("GEODETIC:'geodetic'}", "GEODETIC:'geodetic', NETWORK:'network_adjustment'}")
    rep("GEODETIC:'geodetic-arcs'}", "GEODETIC:'geodetic-arcs', NETWORK:'geodetic-network'}")
    rep("GEODETIC:('periodogram_gls',)}", "GEODETIC:('periodogram_gls',), NETWORK:('integer_consensus_gls',)}")
    rep('    GEODETIC: GEODETIC_OPTIONS,','    GEODETIC: GEODETIC_OPTIONS,\n    NETWORK: NETWORK_OPTIONS,')
    rep('    GEODETIC: GEODETIC_REQUIRED,','    GEODETIC: GEODETIC_REQUIRED,\n    NETWORK: NETWORK_REQUIRED,')
    rep("'adaptive_resources','control','ds','hybrid','geodetic'}", "'adaptive_resources','control','ds','hybrid','geodetic','network_adjustment'}")
    rep("        opts=raw[section]\n        if set(opts)", "        opts=raw[section]\n        if task==NETWORK and opts.get('input') is not None:\n            raise ValueError('network_adjustment uses geodetic.output; do not specify input')\n        if set(opts)")
    rep("    missing=[k for k in ('input','output',*REQUIRED[task]) if opts.get(k) is None]\n    if missing: raise ValueError(f'{section}: configure {missing} before running')\n    input_path=_absolute(opts['input'],base)\n    output=task_output(raw,task,work)\n    if output==input_path: raise ValueError('task input and output must be distinct')\n    args=[COMMANDS[task],'--gamma-root',str(data),'--input',str(input_path),'--output',str(output)]\n    inputs=[input_path]", "    mandatory=('output',*REQUIRED[task]) if task==NETWORK else ('input','output',*REQUIRED[task])\n    missing=[k for k in mandatory if opts.get(k) is None]\n    if missing: raise ValueError(f'{section}: configure {missing} before running')\n    input_path=task_output(raw,GEODETIC,work) if task==NETWORK else _absolute(opts['input'],base)\n    output=task_output(raw,task,work)\n    if output==input_path: raise ValueError('task input and output must be distinct')\n    if task==NETWORK:\n        args=[COMMANDS[task],'--arcs',str(input_path),'--output',str(output)]\n    else:\n        args=[COMMANDS[task],'--gamma-root',str(data),'--input',str(input_path),'--output',str(output)]\n    inputs=[input_path]")
    rep('        if FUSE in selected: required.update(DEPS[FUSE])\n        specs={t:task_args(raw,t,base,work,data) for t in (CONTROL,DS,FUSE,GEODETIC) if t in required}', '        pending=list(required)\n        while pending:\n            for dep in DEPS[pending.pop()]:\n                if dep not in required: required.add(dep); pending.append(dep)\n        specs={t:task_args(raw,t,base,work,data) for t in (CONTROL,DS,FUSE,GEODETIC,NETWORK) if t in required}')
    rep('        primary_inputs={s[1][0] for s in specs.values()}', '        primary_inputs={s[1][0] for t,s in specs.items() if t!=NETWORK}')
    rep('            if not inputs[0].is_file(): raise FileNotFoundError(inputs[0])','            if t!=NETWORK and not inputs[0].is_file(): raise FileNotFoundError(inputs[0])')
    rep("'missing':[k for k in ('input',*REQUIRED[task])", "'missing':[k for k in (REQUIRED[task] if task==NETWORK else ('input',*REQUIRED[task]))")
    return src


def patch_adaptive(src):
    p='pystamps/workflows/adaptive_cli.py'
    src=replace_once(src,'    register_geodetic_commands(subparsers)\n','    register_geodetic_commands(subparsers)\n    from pystamps.workflows.geodetic_network_cli import register_network_commands\n    register_network_commands(subparsers)\n',p)
    return replace_once(src,"def run_adaptive_command(args):\n", "def run_adaptive_command(args):\n    if args.command=='geodetic-network':\n        from pystamps.workflows.geodetic_network_cli import run_network_command\n        return run_network_command(args)\n",p)


def patch_cli(src):
    return replace_once(src,'    if args.command in {"control-estimate", "ds-link", "geodetic-arcs"}:','    if args.command in {"control-estimate", "ds-link", "geodetic-arcs", "geodetic-network"}:','pystamps/cli.py')


def patch_old_test(src):
    return replace_once(src,"raw=load_project_config(path); assert select_steps('geodetic-psi')==(GEODETIC,)","raw=load_project_config(path); assert select_steps('geodetic-psi')==(GEODETIC,'network.adjust')",'tests/test_v2_geodetic.py')

PATCHERS={'pystamps/workflows/application.py':patch_application,'pystamps/workflows/adaptive_cli.py':patch_adaptive,'pystamps/cli.py':patch_cli,'tests/test_v2_geodetic.py':patch_old_test}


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
    writes[path]=old.rstrip()+'\n\n'+TEMPLATE
    path='README.md'
    writes[path]=(root/path).read_text(encoding='utf-8').rstrip()+"\n\n## S02: correlated geodetic network estimation\n\nThe experimental `geodetic-psi` workflow adds `network.adjust`: spatial integer consensus, exact endpoint geometry, shared-reference GLS and temporal phase inversion. See [S02](docs/V2_S02_NETWORK.md). No APS-corrected displacement yet.\n"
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
    logs=root.parent/('pystamps-v2-s02-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-m','pytest','tests/test_v2_geodetic_network.py','-v'],logs/'geodetic.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-s02-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'production-plan.log',env)
        custom=Path(tmp)/'geodetic.yaml'; custom.write_text('application: {workflow: geodetic-psi}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'geodetic-plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','geodetic-network','--help'],logs/'geodetic-help.log',env)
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
        subprocess.run(['git','commit','-m','feat: add integer consensus and shared-reference geodetic network adjustment'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] S03 APS, temporal quality and PS/DS phase estimation; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
