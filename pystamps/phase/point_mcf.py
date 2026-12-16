"""Irregular point minimum-cost-flow residual unwrap, independent implementation.
Uniform edge costs by default. Dual transshipment solved by sparse HiGHS LP;
integer feasibility is verified after rounding. Not a replica of GAMMA weights.
"""
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix, hstack
from scipy.optimize import linprog
from scipy.sparse.csgraph import breadth_first_order

TAU=2*np.pi

def wrap(x): return (x+np.pi)%TAU-np.pi

class PointMCF:
    def __init__(self, xy):
        xy=np.asarray(xy,dtype=float)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all() or len(np.unique(xy,axis=0))!=len(xy):
            raise ValueError('need at least three finite unique noncollinear coordinates')
        self.n=len(xy); self.xy=xy
        tri=Delaunay(xy).simplices.copy(); p=xy[tri]
        cross=(p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])-(p[:,1,1]-p[:,0,1])*(p[:,2,0]-p[:,0,0]); bad=cross<0
        tri[bad]=tri[bad][:,[0,2,1]]
        if np.any(cross==0): raise ValueError('degenerate triangles')
        a=tri.ravel();b=np.roll(tri,-1,axis=1).ravel(); ee,inv=np.unique(np.sort(np.column_stack((a,b)),axis=1),axis=0,return_inverse=True)
        sign=np.where(a<b,1,-1); m=len(tri); ne=len(ee)
        rows=np.repeat(np.arange(m),3); self.B=coo_matrix((sign,(rows,inv)),shape=(m,ne)).tocsr()
        count=np.bincount(inv,minlength=ne); sums=np.asarray(self.B.sum(axis=0)).ravel()
        if np.any((count<1)|(count>2)) or np.any(sums[count==2]!=0): raise ValueError('invalid triangular mesh')
        # Dropping outside row is equivalent to including the exterior face as balance reservoir.
        self.dual=hstack((self.B,-self.B),format='csr'); self.edges=ee
        u,v=ee.T; self.length=np.linalg.norm(xy[v]-xy[u],axis=1)
        self.graph=coo_matrix((np.ones(2*ne),(np.r_[u,v],np.r_[v,u])),shape=(self.n,self.n)).tocsr()

    def unwrap(self, phase, reference=0, model=None, costs=None):
        phase=np.asarray(phase,dtype=float); reference=int(reference)
        if phase.shape!=(self.n,) or not np.isfinite(phase).all() or not 0<=reference<self.n: raise ValueError('invalid phase/reference')
        model=np.zeros(self.n) if model is None else np.asarray(model,dtype=float)
        if model.shape!=(self.n,) or not np.isfinite(model).all(): raise ValueError('invalid model')
        z=wrap(phase-model); u,v=self.edges.T; d=wrap(z[v]-z[u]); circ=self.B@d; res=np.rint(circ/TAU).astype(np.int64)
        if np.max(np.abs(circ-TAU*res),initial=0)>1e-7: raise RuntimeError('invalid triangle residue')
        ne=len(u); c=np.ones(ne) if costs is None else np.asarray(costs,dtype=float)
        if c.shape!=(ne,) or not np.isfinite(c).all() or np.any(c<=0): raise ValueError('invalid edge costs')
        k=np.zeros(ne,dtype=np.int64)
        if np.any(res):
            lp=linprog(np.r_[c,c],A_eq=self.dual,b_eq=-res,bounds=(0,None),method='highs')
            if not lp.success: raise RuntimeError('dual flow failed: '+lp.message)
            kr=lp.x[:ne]-lp.x[ne:]; k=np.rint(kr).astype(np.int64)
            if np.max(abs(kr-k),initial=0)>1e-5 or np.any(self.B@k!=-res): raise RuntimeError('dual flow not integral/feasible')
        grad=d+TAU*k
        graph=coo_matrix((np.r_[grad,-grad],(np.r_[u,v],np.r_[v,u])),shape=(self.n,self.n)).tocsr()
        order,pred=breadth_first_order(self.graph,reference,directed=False,return_predecessors=True)
        if len(order)!=self.n: raise RuntimeError('disconnected mesh')
        out=np.zeros(self.n); out[reference]=z[reference]
        for b in order[1:]: out[b]=out[pred[b]]+graph[pred[b],b]
        err=float(np.max(abs(out[v]-out[u]-grad),initial=0))
        out+=model
        # Return phase relative to reference; check modulo congruence and every mesh edge.
        out-=out[reference]
        congr=float(np.max(abs(wrap(out-(phase-phase[reference]))),initial=0))
        if err>1e-6 or congr>1e-6: raise RuntimeError(f'integration inconsistency {err} {congr}')
        return out,dict(residue_triangles=int(np.count_nonzero(res)),flow_edges=int(np.count_nonzero(k)),flow_cost=float(c@abs(k)),edge_closure_max_rad=err,congruence_max_rad=congr)
