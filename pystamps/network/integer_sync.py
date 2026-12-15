"""Integer consistency of independently model-unwrapped spatial arcs.

The raw node phase differences already close modulo 2*pi. The test is on
integer hypotheses relative to those raw differences, not wrapped closure.
A bounded set of alternative spanning trees is evaluated. Ambiguous ties
or capped searches are rejected, not assigned a solution by tie-breaking.
"""
from dataclasses import dataclass
import numpy as np

MISSING = np.iinfo(np.int64).min
CYCLE = 2*np.pi

@dataclass(frozen=True, slots=True)
class IntegerSync:
    integers: np.ndarray
    supported: np.ndarray
    tested: np.ndarray
    redundant_nodes: np.ndarray
    status: int  # 0 consistent/unique searched consensus, 1 insufficient graph, 2 ambiguous, 3 capped
    redundancy: int
    disagreements: int
    trials: int


def synchronize_integers(n, edges, offsets, quality, *, reference, max_tree_trials=128,
                         min_consensus_gap=1, min_redundancy=1):
    e=np.asarray(edges); k=np.asarray(offsets); q=np.asarray(quality,dtype=float)
    if n<2 or e.ndim!=2 or e.shape[1]!=2 or e.dtype.kind not in 'iu' or (e.size and (e.min()<0 or e.max()>=n)) or np.any(e[:,0]==e[:,1]):
        raise ValueError('invalid integer graph')
    if k.shape!=(len(e),) or k.dtype.kind not in 'iu' or q.shape!=k.shape or not np.isfinite(q).all() or not 0<=reference<n:
        raise ValueError('invalid integer hypotheses or reference')
    if not 1<=max_tree_trials or min_consensus_gap<1 or min_redundancy<1:
        raise ValueError('positive search and redundancy limits required')
    # Input integers originate in int32 arc cycles. Restrict size to prevent overflow on a path.
    if k.size and np.max(np.abs(k.astype(float))) * n >= 2**52: raise OverflowError('integer path exceeds safe range')
    order=np.lexsort((np.arange(len(e)),-q)); u,v=e.T
    def tree(exclude=-1):
        parent=np.arange(n); size=np.ones(n,dtype=np.int64)
        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]]; i=parent[i]
            return i
        adj=[[] for _ in range(n)]
        for i in order:
            if i==exclude: continue
            a,b=int(u[i]),int(v[i]); x,y=root(a),root(b)
            if x==y: continue
            if size[x]<size[y]: x,y=y,x
            parent[y]=x; size[x]+=size[y]
            adj[a].append((b,int(i),int(k[i]))); adj[b].append((a,int(i),-int(k[i])))
        z=np.full(n,MISSING,dtype=np.int64); z[reference]=0
        par=np.full(n,-1,dtype=np.int64); pedge=par.copy(); depth=np.zeros(n,dtype=np.int64); visit=[reference]
        for a in visit:
            for b,i,d in adj[a]:
                if z[b]!=MISSING: continue
                z[b]=z[a]+d; par[b]=a; pedge[b]=i; depth[b]=depth[a]+1; visit.append(b)
        tested=(z[u]!=MISSING)&(z[v]!=MISSING)
        support=np.zeros(len(e),bool); support[tested]=z[v[tested]]-z[u[tested]]==k[tested]
        return z,par,pedge,depth,visit,tested,support
    def path_edges(a,b,par,pedge,depth):
        result=[]
        while a!=b:
            if depth[a]<depth[b]: a,b=b,a
            result.append(int(pedge[a])); a=int(par[a])
        return result
    first=tree(); z,par,pedge,depth,visit,tested,support=first
    def rejected(code,trials=1):
        return IntegerSync(np.full(n,MISSING,dtype=np.int64),np.zeros(len(e),bool),tested,np.zeros(n,bool),code,
                           int(tested.sum()-len(visit)+1),int((tested&~support).sum()),trials)
    if len(visit)<2 or tested.sum()-len(visit)+1<min_redundancy: return rejected(1)
    conflict=np.flatnonzero(tested&~support)
    trials=1; best=first
    if len(conflict):
        alternatives=set()
        for i in conflict:
            alternatives.update(path_edges(int(u[i]),int(v[i]),par,pedge,depth))
            if len(alternatives)+1>max_tree_trials: return rejected(3)
        # Distinct candidate integer assignments, bounded one-tree-edge exchanges.
        seen={z.tobytes()}
        best_cost=len(conflict); runner=np.inf
        for i in sorted(alternatives):
            alt=tree(i); trials+=1
            if not np.array_equal(alt[5],tested): continue
            key=alt[0].tobytes()
            if key in seen: continue
            seen.add(key)
            cost=int((tested&~alt[6]).sum())
            if cost<best_cost:
                runner=best_cost; best_cost=cost; best=alt
            else: runner=min(runner,cost)
        if runner-best_cost<min_consensus_gap: return rejected(2,trials)
    z,par,pedge,depth,visit,tested,support=best
    redundancy=int(support.sum()-len(visit)+1)
    if redundancy<min_redundancy: return rejected(1,trials)
    # A supported non-tree edge supplies an independent topological path.
    # Tree edges never covered by a supported cycle are bridges.
    is_tree=np.zeros(len(e),bool); is_tree[pedge[pedge>=0]]=True
    covered=np.zeros(len(e),bool)
    for i in np.flatnonzero(support&~is_tree):
        covered[path_edges(int(u[i]),int(v[i]),par,pedge,depth)]=True
    redundant=np.zeros(n,bool); redundant[reference]=True
    for a in visit[1:]: redundant[a]=redundant[par[a]] and covered[pedge[a]]
    return IntegerSync(z,support,tested,redundant,0,redundancy,int((tested&~support).sum()),trials)
