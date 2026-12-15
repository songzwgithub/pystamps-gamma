"""Bounded exact maximum-consensus integer synchronization.

Enumerate inconsistent-cycle hitting sets, not just one exchange from one
spanning tree. Objective: number of rejected arcs in the original reference
component, constrained to at most max_errors. A feasible solution must retain
that entire component connected. Exhaustion certifies this bounded discrete
objective only; no stochastic fix probability or global physical ambiguity
certificate follows. Quality is a search-order heuristic, not a variance.
"""
import hashlib
import numpy as np
from pystamps.network.integer_sync import IntegerSync, MISSING, synchronize_integers


def synchronize_conflicts(n, edges, offsets, quality, *, reference,
                          max_errors=2, max_states=4096, min_consensus_gap=1,
                          min_redundancy=1):
    e=np.asarray(edges); k=np.asarray(offsets); q=np.asarray(quality,dtype=float)
    if n<2 or e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' or np.any(e<0) or np.any(e>=n) or np.any(e[:,0]==e[:,1]) or k.shape!=(len(e),) or k.dtype.kind not in 'iu' or q.shape!=k.shape or not np.isfinite(q).all() or not 0<=reference<n:
        raise ValueError('invalid integer graph or reference')
    if type(max_errors) is not int or not 0<=max_errors<=16 or type(max_states) is not int or max_states<1 or type(min_consensus_gap) is not int or min_consensus_gap<1 or min_redundancy<1:
        raise ValueError('invalid bounded search settings')
    if k.size and np.max(np.abs(k.astype(float)))*n>=2**52: raise OverflowError('integer path exceeds safe range')
    u,v=e.T; order=np.lexsort((np.arange(len(e)),-q)); adj=[[] for _ in range(n)]
    for i in order:
        a,b=int(u[i]),int(v[i]); adj[a].append((b,int(i),int(k[i]))); adj[b].append((a,int(i),-int(k[i])))
    def traverse(removed):
        z=np.full(n,MISSING,dtype=np.int64); z[reference]=0
        parent=np.full(n,-1,dtype=np.int64); pe=parent.copy(); depth=np.zeros(n,dtype=np.int64); visit=[reference]
        for a in visit:
            for b,i,d in adj[a]:
                if i in removed or z[b]!=MISSING: continue
                z[b]=z[a]+d; parent[b]=a; pe[b]=i; depth[b]=depth[a]+1; visit.append(b)
        reached=z!=MISSING
        tested=reached[u]&reached[v]; good=np.zeros(len(e),bool); good[tested]=z[v[tested]]-z[u[tested]]==k[tested]
        return z,parent,pe,depth,visit,tested,good
    initial=traverse(frozenset()); tested=initial[5]; size=len(initial[4]); redundancy=int(tested.sum()-size+1)
    def reject(code,states,disagreements=0):
        return IntegerSync(np.full(n,MISSING,np.int64),np.zeros(len(e),bool),tested,np.zeros(n,bool),code,redundancy,disagreements,states)
    if size<2 or redundancy<min_redundancy: return reject(1,1)
    pending=[frozenset()]; queued={frozenset()}; states=0; seen=set(); best=None; runner=np.inf
    while pending:
        if states>=max_states: return reject(3,states)
        removed=pending.pop(); states+=1
        z,parent,pe,depth,visit,here,good=initial if not removed else traverse(removed)
        if len(visit)!=size: continue  # never discard a disconnected subset silently
        active_conflict=[int(i) for i in np.flatnonzero(tested&~good) if int(i) not in removed]
        if not active_conflict:
            cost=int((tested&~good).sum())
            if cost<=max_errors and good.sum()-size+1>=min_redundancy:
                key=hashlib.sha256(z.tobytes()).digest()
                if key not in seen:
                    seen.add(key)
                    if best is None or cost<best[0]:
                        if best is not None: runner=min(runner,best[0])
                        best=(cost,z,good)
                    else: runner=min(runner,cost)
            continue
        if len(removed)>=max_errors: continue
        # Any feasible solution must violate at least one edge of this cycle.
        i=active_conflict[0]; a,b=int(u[i]),int(v[i]); cycle=[i]
        while a!=b:
            if depth[a]<depth[b]: a,b=b,a
            cycle.append(int(pe[a])); a=int(parent[a])
        # Push high-quality first so low-quality removal is tried first (LIFO).
        for j in sorted(set(cycle),key=lambda j:(q[j],j),reverse=True):
            nxt=removed|{j}
            if nxt not in queued:
                if len(queued)>=max_states: return reject(3,states)
                queued.add(nxt); pending.append(nxt)
    if best is None: return reject(4,states)
    cost,z,good=best
    # Alternatives outside the bounded error support cost >= max_errors+1.
    runner=min(runner,max_errors+1)
    if runner-cost<min_consensus_gap: return reject(2,states,cost)
    # Reuse the established bridge/redundancy diagnostics on the consistent graph.
    clean=synchronize_integers(n,e[good],k[good],q[good],reference=reference,min_redundancy=min_redundancy)
    if clean.status!=0 or not np.array_equal(clean.integers,z): raise ArithmeticError('inconsistent supported graph')
    return IntegerSync(z,good,tested,clean.redundant_nodes,0,clean.redundancy,cost,states)
