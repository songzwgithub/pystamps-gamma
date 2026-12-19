# S46: mixed-support fixed-control pilot

The autonomous S45 primary PS network is frozen. Direct 27 x 3 DS candidates
are generated independently from registered SLCs, 9 x 1 radar DEM and orbit
parameters. This deliberately uses the previously verified direct look geometry
for Aletsch, not the Hengshui EMI model. The candidate coherence threshold .35
is a pilot setting, not a statistically calibrated quality threshold.

PS and DS observations are compared in the original interferogram edge domain.
Do not enforce exact temporal phase closure on direct multilook observations.
Two disjoint panels of three spatial PS controls provide target height and
velocity grid search, edge lift, closure test and held-out lag-2 prediction.
Only after those screens are passed are all edges inverted to epoch LOS.
The panels share the same primary PS solution; agreement is not independent
validation and does not eliminate a common long-wave PS error. The held-out
edges share SLCs; wrapped prediction alone cannot certify integer correctness.

The pilot does not modify S45, does not promote DS candidates, and does not
include S45 secondary PS candidates in its mixed product. It has one PS
reference and no fitted DS offset. This is a fixed-control cross-support
estimator, not a full simultaneous PS/DS network adjustment or S38 backend.
Optional comparison to S34/S43 happens after outputs are written.
