"""Conservative spatial integer synchronization on physical arcs, all epochs.
No virtual ties, no choice between equally plausible conflicting cycles.
"""
import numpy as np
from .graph import components
from .model import require


def forest(n,e,k,q,ok):
    parent=np.arange(n); rank=np.zeros(n,np.int8); adj=[[] for _ in range(n)]; tree=np.zeros(len(e),bool)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    ids=np.flatnonzero(ok);ids=ids[np.lexsort((ids,-q[ids]))]
    for i in ids:
        u,v=e[i];a,b=root(u),root(v)
        if a==b:continue
        if rank[a]<rank[b]:a,b=b,a
        parent[b]=a;rank[a]+=rank[a]==rank[b];tree[i]=True;adj[u].append((v,i,1));adj[v].append((u,i,-1))
    pot=np.zeros((n,)+k.shape[1:],np.int64);par=np.full(n,-1,int);pe=par.copy();depth=np.zeros(n,int)
    for i in range(n):
        if par[i]>=0:continue
        par[i]=i;stack=[i]
        while stack:
            u=stack.pop()
            for v,j,s in adj[u]:
                if par[v]>=0:continue
                par[v]=u;pe[v]=j;depth[v]=depth[u]+1;pot[v]=pot[u]+s*k[j];stack.append(v)
    return pot,tree,par,pe,depth


def mark_path(u,v,par,pe,depth,mark):
    while u!=v:
        if depth[u]>=depth[v]:require(pe[u]>=0,'path root mismatch');mark[pe[u]]=True;u=par[u]
        else:require(pe[v]>=0,'path root mismatch');mark[pe[v]]=True;v=par[v]


def synchronize(n,e,k,q):
    e=np.asarray(e,int);k=np.asarray(k);q=np.asarray(q,float);require(k.ndim>=2 and k.shape[0]==len(e) and k.dtype.kind in 'iu' and q.shape==(len(e),) and np.isfinite(q).all(),'integer graph inputs')
    ok=np.ones(len(e),bool);p,t,par,pe,dep=forest(n,e,k,q,ok);bad=np.zeros(len(e),bool);conflicts=0
    for i in np.flatnonzero(~t):
        u,v=e[i]
        if np.any(p[v]-p[u]!=k[i]):
            conflicts+=1;bad[i]=True;mark_path(u,v,par,pe,dep,bad)
    ok&=~bad;p,t,par,pe,dep=forest(n,e,k,q,ok);cycle=np.zeros(len(e),bool)
    for i in np.flatnonzero(ok&~t):
        u,v=e[i];require(np.array_equal(p[v]-p[u],k[i]),'inconsistent surviving cycle');cycle[i]=True;mark_path(u,v,par,pe,dep,cycle)
    bridge=ok&~cycle;ok&=cycle;p,t,*_=forest(n,e,k,q,ok)
    u,v=e[ok].T;require(np.array_equal(p[v]-p[u],k[ok]),'final integer congruence');lab,size,cnt,red=components(n,e,ok)
    require(np.all(red[size>1]>0),'nonredundant component survived')
    return dict(potential=p,keep=ok,conflict=bad,bridge=bridge,conflicting_chords=conflicts,component=lab,size=size,redundancy=red)
