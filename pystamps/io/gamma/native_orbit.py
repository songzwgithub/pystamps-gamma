"""Native zero-Doppler geometry, validated by S22A-S22D (Aletsch).
Inputs: ECEF state vectors, ellipsoidal DEM, zero-based RSLC coordinates.
No GAMMA executable or archived phase required.
"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline

C=299792458.; A=6378137.; F=1/298.257223563; E2=F*(2-F); TAU=2*np.pi

def req(c,m):
    if not c: raise ValueError(m)
def scalar(p,k):return float(p[k].split()[0])
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def dot(x,y):return np.sum(x*y,axis=-1)
def xyz(lon,lat,h):
    lon,lat=np.deg2rad(lon),np.deg2rad(lat);n=A/np.sqrt(1-E2*np.sin(lat)**2)
    return np.stack(((n+h)*np.cos(lat)*np.cos(lon),(n+h)*np.cos(lat)*np.sin(lon),(n*(1-E2)+h)*np.sin(lat)),axis=-1)
def height(x):
    p=np.hypot(x[:,0],x[:,1]);z=x[:,2];lat=np.arctan2(z,p*(1-E2))
    for _ in range(6):
        n=A/np.sqrt(1-E2*np.sin(lat)**2);lat=np.arctan2(z+E2*n*np.sin(lat),p)
    n=A/np.sqrt(1-E2*np.sin(lat)**2)
    return p*np.cos(lat)+z*np.sin(lat)-n*(1-E2*np.sin(lat)**2)
class Orbit:
    def __init__(self,t,pos,vel):
        self.t=np.asarray(t,float);self.pos=np.asarray(pos,float);self.vel=np.asarray(vel,float)
        req(len(t)>=4 and self.pos.shape==self.vel.shape==(len(t),3) and np.all(np.diff(t)>0),'invalid state vector axis')
        req(np.isfinite(self.pos).all() and np.isfinite(self.vel).all(),'nonfinite state vectors')
        self.s=CubicHermiteSpline(self.t,self.pos,self.vel,axis=0,extrapolate=False)
        # Local 8-position polynomial, a second orbit interpolation method.
        # Fit in normalized time, not seconds-of-day, for numerical conditioning.
        n=min(8,len(t));self.poly=[]
        for i in range(len(t)-1):
            j=max(0,min(i-n//2+1,len(t)-n));tt=self.t[j:j+n];center=(tt[0]+tt[-1])/2;scale=(tt[-1]-tt[0])/2
            coef=np.polynomial.polynomial.polyfit((tt-center)/scale,self.pos[j:j+n],n-1)
            self.poly.append((center,scale,coef))
    def eval(self,t,method='hermite',der=0):
        t=np.asarray(t,float);req(np.isfinite(t).all() and np.all((t>=self.t[0])&(t<=self.t[-1])),'orbit interpolation outside state vectors')
        if method=='hermite':return self.s(t,nu=der)
        ix=np.clip(np.searchsorted(self.t,t,side='right')-1,0,len(self.poly)-1);out=np.empty(t.shape+(3,),float)
        for i in np.unique(ix):
            m=ix==i;center,scale,co=self.poly[int(i)];c=np.polynomial.polynomial.polyder(co,m=der,axis=0)/scale**der
            out[m]=np.polynomial.polynomial.polyval((t[m]-center)/scale,c).T
        return out
    @classmethod
    def load(cls,p):
        n=int(scalar(p,'number_of_state_vectors'));t=scalar(p,'time_of_first_state_vector')+np.arange(n)*scalar(p,'state_vector_interval')
        def v(key):return np.array([[float(a) for a in p[f'{key}_{i}'].split()[:3]] for i in range(1,n+1)])
        return cls(t,v('state_vector_position'),v('state_vector_velocity'))

def rdr2xyz(orb,t,r,h,scene,method):
    s=orb.eval(t,method);v=unit(orb.eval(t,method,1));down=unit(-s+dot(s,v)[:,None]*v);side=unit(np.cross(v,down));sg=np.sign(dot(scene-s,side));req(np.all(sg!=0),'ambiguous look side');side*=sg[:,None]
    # Reference range sphere and zero-Doppler plane intersect in a circle.
    # Solve the remaining ellipsoid height constraint along the correct side.
    theta=np.full(len(r),.65)
    def point(a):return s+r[:,None]*(np.cos(a)[:,None]*down+np.sin(a)[:,None]*side)
    for _ in range(12):
        err=height(point(theta))-h;d=(height(point(theta+1e-6))-height(point(theta-1e-6)))/2e-6
        req(np.all(abs(d)>1),'singular range-Doppler intersection');theta-=np.clip(err/d,-.15,.15)
    x=point(theta);ok=(abs(height(x)-h)<1e-3)&(theta>0)&(theta<np.pi/2)
    req(ok.all(),'reference range-Doppler height iteration failed');return x

def geo2range(orb,x,guess,method):
    t=np.asarray(guess,float).copy();t=np.clip(t,orb.t[0]+1e-5,orb.t[-1]-1e-5)
    for _ in range(12):
        s=orb.eval(t,method);v=orb.eval(t,method,1);a=orb.eval(t,method,2);d=x-s
        g=dot(d,v);dg=dot(d,a)-dot(v,v);req(np.all(abs(dg)>1),'singular geo2rdr')
        t1=t-np.clip(g/dg,-10.,10.);req(np.all((t1>=orb.t[0])&(t1<=orb.t[-1])),'geo2rdr requires extrapolation: inspect orbit metadata')
        t=t1
    d=x-orb.eval(t,method);v=orb.eval(t,method,1);req(np.max(abs(dot(d,unit(v))))<.02,'zero Doppler iteration failed')
    return np.linalg.norm(d,axis=1),t

def sim_points(pt,h,pars,orbs,g,scene,method):
    p=pars[g];t=scalar(p,'start_time')+pt[:,1]*scalar(p,'azimuth_line_time');r=scalar(p,'near_range_slc')+pt[:,0]*scalar(p,'range_pixel_spacing');x=rdr2xyz(orbs[g],t,r,h,scene,method)
    ranges=[];times=[]
    for j,o in enumerate(orbs):
        # Use relative scene center time, not a common UTC across dates.
        guess=scalar(pars[j],'center_time')+(t-scalar(p,'center_time'))
        q,tt=geo2range(o,x,guess,method);ranges.append(q);times.append(tt)
    ranges=np.asarray(ranges);req(np.max(abs(ranges[g]-r))<.003,'reference range recovery failed')
    return ranges,x,np.asarray(times)
