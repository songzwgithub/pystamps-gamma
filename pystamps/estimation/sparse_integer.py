"""Exhaustive bounded one/two-coordinate integer alternatives in whitened closure space."""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True,slots=True)
class SparseIntegerSearch:
    indices: tuple
    cycles: tuple
    improvement: float
    gap: float
    count: int
    capped: bool


def sparse_integer_search(gradient, norms, gram_column, *, max_cycles=2, max_errors=2, max_hypotheses=1000000, pair_scan=None):
    """Maximize -2 d'g-d'Gd over 1/2 nonzero integer cycle corrections.

    gram_column(i) returns the ith column of the *projected* Gram matrix.
    No full Gram is needed. All detectable coordinates and signed cycles
    within the configured support are searched. Null included as competitor.
    """
    g=np.asarray(gradient,dtype=float); n=np.asarray(norms,dtype=float)
    if g.ndim!=1 or n.shape!=g.shape or not np.isfinite(g).all() or not np.isfinite(n).all() or np.any(n<0) or type(max_cycles) is not int or not 1<=max_cycles<=16 or max_errors not in (1,2) or type(max_hypotheses) is not int or max_hypotheses<1:
        raise ValueError('invalid sparse integer search')
    ix=np.flatnonzero(n>1e-10*max(1.,float(n.max(initial=0))))
    c=np.r_[np.arange(-max_cycles,0),np.arange(1,max_cycles+1)]; d=2*np.pi*c
    total=len(ix)*len(c)+(math.comb(len(ix),2)*len(c)**2 if max_errors==2 and len(ix)>=2 else 0)
    if total>max_hypotheses: return SparseIntegerSearch((),(),np.nan,np.nan,total,True)
    best=0.; runner=-np.inf; bi=(); bc=()
    def offer(vals,decode):
        nonlocal best,runner,bi,bc
        flat=vals.ravel()
        if not len(flat): return
        j=int(np.argmax(flat)); val=float(flat[j])
        second=float(np.max(np.delete(flat,j),initial=-np.inf))
        if val>best:
            runner=max(best,second,runner); best=val; bi,bc=decode(np.unravel_index(j,vals.shape))
        else: runner=max(runner,val)
    single=-2*g[ix,None]*d-d*d*n[ix,None]
    offer(single,lambda rc:((int(ix[rc[0]]),),(int(c[rc[1]]),)))
    if max_errors==2 and len(ix)>=2 and pair_scan is not None:
        val,second,a,b,ci,cj=pair_scan(ix,single,d)
        if val>best:
            runner=max(best,second,runner); best=val
            bi=(int(ix[a]),int(ix[b])); bc=(int(c[ci]),int(c[cj]))
        else: runner=max(runner,val)
    elif max_errors==2:
        for a,i in enumerate(ix[:-1]):
            others=ix[a+1:]; cross=np.asarray(gram_column(int(i)),dtype=float)[others]
            vals=single[a,None,:,None]+single[a+1:,:,None].transpose(0,2,1)-2*cross[:,None,None]*d[None,:,None]*d[None,None,:]
            offer(vals,lambda rc:((int(i),int(others[rc[0]])),(int(c[rc[1]]),int(c[rc[2]]))))
    return SparseIntegerSearch(bi,bc,best,best-max(0.,runner),total,False)
