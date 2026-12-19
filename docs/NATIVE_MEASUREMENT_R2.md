# R2 — candidate integer and correlated component adjustment

R1 input is immutable. Every R2 arc is recomputed from its exact source occurrence,
not reverse-engineered from S74 LOS. All S74 candidate edges are considered; prior
acceptance is recorded only for comparison. Finite source eligibility still follows
R1's original inventory. No virtual endpoint links are imported.

## Observation representations

Direct branch uses raw master*conjugate(slave) complex observations. PS–PS uses
an independent adjacent-edge basis, with exact integer congruence checked on all
training edges. Mixed/direct DS uses the complete training edge axis with an
explicit epoch-plus-edge covariance proxy. Linked branch uses canonical EMI epoch
phasors on the adjacent basis, checks redundant edges for integer consistency,
and never pools linked and raw observations. The same acquisitions and potentially
correlated support pixels prevent interpreting A/B or direct/linked agreement as
independent truth. Linked EMI was estimated from the complete stack, so lag-2
comparisons are not a strictly independent holdout of phase linking.

The existing geodetic_arc.fit_geodetic_arc and MaskWhitening/ScaledWhitening are
called with shared velocity grids. This is a bounded local multi-seed search,
not globally optimal ILS. It saves selected raw integer offsets, tested-hypothesis
counts and objective gaps; the existing kernel does not export all alternatives.
Fixed local gates: at least 20 training edges with both endpoints/looks coherence
>= .35, 50 m mean-height envelope <= .3 rad, height +/-50 m step 2.5 m, velocity
+/-150 mm/yr step 7.5 mm/yr, 8 seeds, fixed-datum circular score >= .85,
proxy objective gap >= 4 when a second hypothesis exists, temporal residual RMS
<= .7 rad, A/B total LOS RMS <=3 mm, rate <=2 mm/yr, maximum split difference
below half cycle, height difference <=10 m. These are engineering candidate gates,
not calibrated integer probabilities. No lag-2 error is used to select R2 arcs
or nodes, though the R1 source inventory and full EMI already depend on the stack.

## Integer network

A deterministic maximum-quality forest integrates exact integer offsets for both
supports and all training edges. A conflicting fundamental cycle is excluded in
its entirety (tree path and chord); bridges without cycle support are excluded.
All retained arcs are rechecked against exact integer node potentials. This is
conservative consistency screening, not conflict resolution by a global integer
least-squares solver; may discard correct arcs and cannot detect common errors.
No external datum or GNSS enters the computation.

## Component GLS

One actual point is selected as datum in each cycle-supported physical component
(PS preferred). For a nonreference point i, y_i = A_i b_i + e_i - M_i e_ref.
M_i maps the reference's observation basis to the node's basis. Point covariance
is explicitly positive definite on its own independent basis. The new joint.py
eliminates per-point parameters and solves the reference-noise Schur system;
shared reference uncertainty is propagated to conditional covariance. Both a
free epoch total-phase model and exact endpoint height/linear-rate model are fit.
Rank deficient physical models abstain. Reference residual height is set to zero
as a conditional model assumption, not measured truth. Height-corrected LOS is
an alternative diagnostic, never replaces total LOS. Total LOS contains residual
height, atmosphere, orbit, scattering bias. No forced APS/DEM/track correction.

Covariance scales use an explicit 0.25 rad epoch/edge proxy and the frozen clipped
coherence weight gamma^2/(1-gamma^2) in [.02,4]; linked DS epoch scale is inverse
median training weight. These are not empirical variance estimates; spatial
correlation of overlapping support windows remains unmodeled. Stored proxy
standard deviations are not validated uncertainty. Raw triangle closure is
reported for possible bias investigation, not used to correct deformation.

## Outputs and tests

`solutions.h5` retains exact R1 occurrence indices, graph topology, local integer
candidates, sync keep/conflict/bridge flags, reference indices, raw total LOS,
conditional height/velocity, proxy uncertainty and opposite-support holdout
residuals. Independent components are never merged. Direct and linked results
are compared only within common component intersections using a common point.
No GNSS, raster reads, production deformation publication, or automatic git
changes. Server self-test calls the installed actual geodetic_arc on a synthetic
R1 archive and both representations before the large solve. New core tests
compare heterogeneous Schur GLS with explicit dense GLS and test known integers,
rank failures, conflict/bridge rejection and exact R1 source identity.
