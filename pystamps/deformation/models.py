"""Physical time design matrices, independent of StaMPS date numbers."""
from __future__ import annotations
import numpy as np

def time_design(dates, *, reference_date=None, linear=True, quadratic=False,
                annual=False, semiannual=False, intercept=True, steps=()):
    day=np.asarray(dates,dtype="datetime64[D]")
    if day.ndim != 1 or not len(day) or np.isnat(day).any() or np.unique(day).size!=len(day):
        raise ValueError("unique valid date axis required")
    ref=day[0] if reference_date is None else np.datetime64(reference_date,"D")
    if np.isnat(ref):
        raise ValueError("invalid reference date")
    t=(day-ref).astype(np.int64)/365.2425
    cols=[]; names=[]
    if intercept: cols.append(np.ones_like(t)); names.append("offset")
    if linear: cols.append(t); names.append("velocity_per_year")
    if quadratic: cols.append(0.5*t*t); names.append("acceleration_per_year2")
    for enabled,freq,label in [(annual,1,"annual"),(semiannual,2,"semiannual")]:
        if enabled:
            cols.extend([np.sin(2*np.pi*freq*t),np.cos(2*np.pi*freq*t)])
            names.extend([label+"_sin",label+"_cos"])
    for date in steps:
        d=np.datetime64(date,"D")
        if np.isnat(d): raise ValueError("invalid step date")
        cols.append((day>=d).astype(float)); names.append("step_"+str(d))
    if not cols: raise ValueError("empty model")
    return np.column_stack(cols),tuple(names)
