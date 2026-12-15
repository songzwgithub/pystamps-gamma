"""Conditional covariance propagation through residual-height subtraction.

For fixed integer/observation selection and known reference height, BLUE gives
Cov(y_i, beta_i) = A_i Cov(beta_i) even when beta_i was estimated jointly with
other points and shared reference noise. This cross term is essential when the
estimated height is subtracted from the same observation vector.
"""
import numpy as np


def propagated_phase_diagonal(P, base_variance, height, velocity, parameter_covariance):
    """Diagonal of P Cov(y-h*h_hat) P.T without materializing dense covariance.

    base_variance = diag(P Cov(y) P.T); A=[height,velocity]. The covariance of
    the two-parameter BLUE must be for the same unselected linear model and
    masks used in the solve. No APS, integer, orbit or geometry uncertainty.
    """
    P=np.asarray(P,dtype=float); base=np.asarray(base_variance,dtype=float)
    h=np.asarray(height,dtype=float); v=np.asarray(velocity,dtype=float); C=np.asarray(parameter_covariance,dtype=float)
    if P.ndim!=2 or base.shape!=(P.shape[0],) or h.shape!=(P.shape[1],) or v.shape!=h.shape or C.shape!=(2,2) or not all(np.isfinite(x).all() for x in (P,base,h,v,C)) or not np.allclose(C,C.T,rtol=1e-9,atol=1e-12) or np.any(base<0) or np.linalg.eigvalsh(C)[0]<-1e-10*max(1.,np.linalg.norm(C)):
        raise ValueError('invalid conditional covariance propagation inputs')
    ph=P@h; pv=P@v; cross=ph*C[0,0]+pv*C[1,0]
    result=base+ph*ph*C[0,0]-2*ph*cross
    tol=1e-9*max(1.,float(np.max(base+np.abs(ph*ph*C[0,0])+2*np.abs(ph*cross),initial=0)))
    if np.any(result<-tol): raise ValueError('inconsistent conditional parameter/observation covariance')
    return np.maximum(result,0.)
