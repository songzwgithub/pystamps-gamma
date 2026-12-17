"""Opt-in S27 double-precision geometry kernels.

Same model and units as native_orbit. No external executables, GPU dependency,
monkey patch, or workflow default changes. Use CachedOrbit.load(par) and
sim_points for the accelerated poly8 path. Diagnostics are caller-owned.
"""
import numpy as np
from . import native_orbit as o


def _record(diagnostics, solver, iterations, fallback):
    if diagnostics is not None:
        diagnostics.append(dict(solver=solver, iterations=iterations, fallback=fallback))


class CachedOrbit(o.Orbit):
    def __init__(self,*args):
        super().__init__(*args)
        self.cached=[[(c,s,np.polynomial.polynomial.polyder(co,m=d,axis=0)/s**d) for c,s,co in self.poly] for d in range(3)]
    def eval(self,t,method='hermite',der=0):
        if method!='poly8' or der not in (0,1,2):
            return super().eval(t,method,der)
        t=np.asarray(t,float)
        o.req(np.isfinite(t).all() and np.all((t>=self.t[0])&(t<=self.t[-1])),'orbit interpolation outside state vectors')
        ix=np.clip(np.searchsorted(self.t,t,side='right')-1,0,len(self.poly)-1)
        out=np.empty(t.shape+(3,),float)
        # Same polynomial coefficients, normalization and Horner evaluation as S22.
        for i in np.unique(ix):
            m=ix==i;c,s,co=self.cached[der][int(i)]
            out[m]=np.polynomial.polynomial.polyval((t[m]-c)/s,co).T
        return out

def height_normal(x):
    p=np.hypot(x[:,0],x[:,1]);z=x[:,2];lat=np.arctan2(z,p*(1-o.E2))
    for _ in range(6):
        n=o.A/np.sqrt(1-o.E2*np.sin(lat)**2);lat=np.arctan2(z+o.E2*n*np.sin(lat),p)
    sl,cl=np.sin(lat),np.cos(lat);n=o.A/np.sqrt(1-o.E2*sl**2)
    o.req(np.all(p>0),'polar geometry outside test scope')
    return p*cl+z*sl-n*(1-o.E2*sl**2),np.column_stack((cl*x[:,0]/p,cl*x[:,1]/p,sl))

def rdr2xyz(orb,t,r,h,scene,method, *, diagnostics=None):
    if method != "poly8":
        return o.rdr2xyz(orb,t,r,h,scene,method)
    s=orb.eval(t,method);v=o.unit(orb.eval(t,method,1));down=o.unit(-s+o.dot(s,v)[:,None]*v)
    side=o.unit(np.cross(v,down));sg=np.sign(o.dot(scene-s,side));o.req(np.all(sg!=0),'ambiguous look side');side*=sg[:,None]
    theta=np.full(len(r),.65)
    def point(a):return s+r[:,None]*(np.cos(a)[:,None]*down+np.sin(a)[:,None]*side)
    for k in range(12):
        x=point(theta);hh,normal=height_normal(x);err=hh-h
        if np.max(abs(err))<=1e-8:
            break
        tangent=r[:,None]*(-np.sin(theta)[:,None]*down+np.cos(theta)[:,None]*side)
        d=o.dot(normal,tangent);o.req(np.all(abs(d)>1),'singular range-Doppler intersection')
        theta-=np.clip(err/d,-.15,.15)
    x=point(theta)
    # Strict check, fallback to the original solver for the whole tile if needed.
    if not (np.all(abs(o.height(x)-h)<=1e-7) and np.all((theta>0)&(theta<np.pi/2))):
        _record(diagnostics, 'rdr', k+1, True)
        return o.rdr2xyz(orb,t,r,h,scene,method)
    _record(diagnostics, 'rdr', k+1, False)
    return x

def geo2range(orb,x,guess,method, *, diagnostics=None):
    if method != "poly8":
        return o.geo2range(orb,x,guess,method)
    t=np.clip(np.asarray(guess,float).copy(),orb.t[0]+1e-5,orb.t[-1]-1e-5)
    for k in range(12):
        s=orb.eval(t,method);v=orb.eval(t,method,1);a=orb.eval(t,method,2);d=x-s
        g=o.dot(d,v);dg=o.dot(d,a)-o.dot(v,v);o.req(np.all(abs(dg)>1),'singular geo2rdr')
        t1=t-np.clip(g/dg,-10.,10.);o.req(np.all((t1>=orb.t[0])&(t1<=orb.t[-1])),'geo2rdr extrapolation')
        step=np.max(abs(t1-t));t=t1
        if step<=1e-9:break
    d=x-orb.eval(t,method);v=orb.eval(t,method,1)
    if not np.max(abs(o.dot(d,o.unit(v))))<=1e-5:
        _record(diagnostics, 'geo', k+1, True)
        return o.geo2range(orb,x,guess,method)
    _record(diagnostics, 'geo', k+1, False)
    return np.linalg.norm(d,axis=1),t


def sim_points(pt, h, pars, orbs, g, scene, method='poly8', *, diagnostics=None):
    """Return ranges, ECEF positions and times in the S22 API convention.

    Use one CachedOrbit per epoch and reuse it between spatial blocks.
    Non-poly8 methods delegate to the reference implementation.
    """
    if method != 'poly8':
        return o.sim_points(pt,h,pars,orbs,g,scene,method)
    p=pars[g]
    t=o.scalar(p,'start_time')+pt[:,1]*o.scalar(p,'azimuth_line_time')
    r=o.scalar(p,'near_range_slc')+pt[:,0]*o.scalar(p,'range_pixel_spacing')
    x=rdr2xyz(orbs[g],t,r,h,scene,method,diagnostics=diagnostics)
    ranges=[]; times=[]
    for q, orb in zip(pars,orbs,strict=True):
        guess=o.scalar(q,'center_time')+(t-o.scalar(p,'center_time'))
        rr,tt=geo2range(orb,x,guess,method,diagnostics=diagnostics)
        ranges.append(rr); times.append(tt)
    ranges=np.asarray(ranges)
    o.req(np.max(abs(ranges[g]-r))<.003,'reference range recovery failed')
    return ranges,x,np.asarray(times)
