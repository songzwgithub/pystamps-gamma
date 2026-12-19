# S47: fixed-identity autonomous PS long-wave ablation

This diagnostic connects the already native S45 PS and S46 mixed-arc kernels. It
uses the S43/S46 observations and geometries, never RSLC files or an external
InSAR package. S45 and S46 are used for deterministic replay checks. An optional
S34 file is opened only for same-point evaluation after outputs are written.

Four branches share the seed quality, reference and geometry:

* `local`: original S45 trend-protected iteration and S46 mixed arcs;
* `slope`: S17-style `predict_slope` with explicitly supplied metric pixel scale;
* `ps_field_protected`: PS-only robust elevation plus triangular spatial field,
  projected off the time-linear trend; unsupported points retain `local`;
* `ps_field_full`: same PS-only field without temporal detrending, unsupported
  points retain `slope`. This is not S17 shared two-support APS.

The PS-only field is estimated on S17-style stable PS controls. It may absorb
physical deformation. No reference comparison is used to tune parameters or
select a branch. Recompute PS and DS densification with the same geometry,
quality thresholds and anchor selection, and compare the all-branch common
points per tier. Candidate masks may differ; primary mask is fixed, not a
new quality certification. No final geocoding in this diagnostic.

S38 empirical covariance requires at least max(40,2*IFGs) disjoint arcs in each
training fold. Report an upper bound on the number of disjoint arcs, not a claim
of sufficient support. Do not execute GLS or relax its requirements here.

Real-data acceptance first requires exact S45 and S46 baseline masks and LOS
parity to 1e-6 mm. Synthetic tests cover gauge and slope protection, unsupported
field fallback, propagation through the existing PS/DS kernels, and strict
all-branch comparison. They do not execute the full real-data MCF workflow.
