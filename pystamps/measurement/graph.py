"""Physical arc graph, no virtual endpoint edges or fabricated datum ties."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .model import require


def components(n,edges,accepted):
    e=np.asarray(edges);ok=np.asarray(accepted);require(e.ndim==2 and e.shape[1]==2 and e.dtype.kind in 'iu' and np.all(e>=0) and np.all(e<n) and np.all(e[:,0]!=e[:,1]) and ok.dtype.kind=='b' and ok.shape==(len(e),),'invalid arc graph')
    u,v=e[ok].T
    m=coo_matrix((np.ones(2*len(u)),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
    nc,lab=connected_components(m,directed=False);size=np.bincount(lab,minlength=nc);cnt=np.bincount(lab[u],minlength=nc);red=cnt-size+1
    require(np.all(red>=0),'negative redundancy')
    return lab,size,cnt,red


def cycle_audit(n,edges,accepted,los,quality):
    """Fundamental cycle residual of already fitted continuous arc LOS.

    A maximum quality spanning forest provides a diagnostic path, NOT a
    deformation product or a certified integer solution. Every non-tree
    edge is checked against its tree path. Independent support not assumed.
    """
    e=np.asarray(edges);ok=np.asarray(accepted);y=np.asarray(los,float);q=np.asarray(quality,float);lab,size,cnt,red=components(n,e,ok)
    require(y.ndim==2 and y.shape[0]==len(e) and q.shape==(len(e),) and np.isfinite(y[ok]).all() and np.isfinite(q[ok]).all(),'nonfinite accepted arc')
    parent=np.arange(n);rank=np.zeros(n,'i1');adj=[[] for _ in range(n)];tree=np.zeros(len(e),bool)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    ix=np.flatnonzero(ok);ix=ix[np.lexsort((ix,-q[ix]))]
    for i in ix:
        u,v=e[i];a,b=root(u),root(v)
        if a==b:continue
        if rank[a]<rank[b]:a,b=b,a
        parent[b]=a;rank[a]+=rank[a]==rank[b];tree[i]=True;adj[u].append((v,i,1));adj[v].append((u,i,-1))
    val=np.zeros((n,y.shape[1]));seen=np.zeros(n,bool)
    for i in range(n):
        if seen[i]:continue
        seen[i]=True;stack=[i]
        while stack:
            u=stack.pop()
            for v,j,s in adj[u]:
                if seen[v]:continue
                val[v]=val[u]+s*y[j];seen[v]=True;stack.append(v)
    closure=np.full(len(e),np.nan);k=np.flatnonzero(ok&~tree);u,v=e[k].T
    closure[k]=np.sqrt(np.mean((y[k]-(val[v]-val[u]))**2,axis=1));require(len(k)==int(red.sum()),'cycle count mismatch')
    return dict(component=lab,component_size=size,component_arcs=cnt,component_redundancy=red,tree_edge=tree,cycle_los_rms_mm=closure)
