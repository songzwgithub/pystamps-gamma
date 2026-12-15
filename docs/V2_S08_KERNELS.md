# S08: exact computational shortcuts and native bounded integer scanning

Baseline: `5eb7e85`. The existing scientific models, observation selection,
spatial consensus objective, deformation models, and uncertainty conventions
remain unchanged. This batch accelerates selected kernels rather than changing
observation physics or claiming end-to-end DePSI precision/performance parity.

## Shared-reference physical GLS

Group points by finite observation mask within bounded row blocks. For each
point let `W = Q^-1`, `C_i=(A_i.T W A_i)^-1`, `G_i=C_i A_i.T W` and `s_i`
be the variance multiplier. Accumulate the Schur system with

```
S += (sum_i 1/s_i) W - sum_i (W A_i) (G_i/s_i)
```

as a rank-2k matrix product per mask group. No per-point full residual projector
is formed. The right-hand side, parameters, marginal covariances and objective
use the same base covariance and shared-reference terms as S07. The network
workflow bounds the block size using the working-array budget. Ill-conditioned
models remain rejected. The independent full matrix and scalar Schur tests
cover heterogeneous noise, missing masks, rank failure and nonzero reference.

## Spatial APS

Cache complete sparse differential kriging weight matrices using the exact
anchor and target finite masks. Geometry, covariance parameters and eligibility
are fixed within a projector. Missingness changes invalidate the matching cache
entry, and target/reference exclusions remain exactly as in the direct solver.
The cache counts its sparse-array bytes, includes construction headroom and
streams without caching when the pattern cannot fit. Both joint and separate
kriging modes are supported. Output attributes record cache hits, misses and
streamed epochs. `adaptive_resources.work_mib` controls the cache allocation.

## EMI

When the number of selected looks L is less than the number of acquisitions T,
compute the dominant coherence eigenvalue from the L-by-L normalized sample
Gram matrix. It has the same nonzero spectrum as the T-by-T coherence matrix.
PSD follows from the sample factorization. The actual regularized EMI matrix,
minimum-eigenvector solve and degeneracy checks are unchanged. The general
covariance-based function remains available for external covariance inputs.

## Temporal integer hypotheses

Cache the base closure Gram matrix lazily for observation patterns that need
bounded double-error searches and fit the existing byte budget. The target
height projection is still applied as an exact rank-one correction. Native
Rust scans the same candidate set and returns its top two scores with stable
first-maximum tie ordering, releasing the GIL. The original Python algorithm
remains selectable. No integer corrections are automatically applied.

```yaml
network_adjustment:
  temporal_integer_kernel: auto  # auto | python | native
geodetic_densification:
  temporal_integer_kernel: auto
```

`auto` uses native double-error scanning when the extension and the cached
Gram are available; otherwise the Python path is used. `native` requires the
extension and sufficient cache space when double-error scanning is needed.
One-error tests and hypothesis caps are unchanged.

## Reproducible benchmarks

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python tools/benchmark_geodetic_kernels.py --repeats 3
```

The local Git S07 revision provides the original GLS implementation. The APS
benchmark includes initial weight generation. All comparisons assert numerical
parity, report median elapsed times and preserve the original acceptance
criteria. These are synthetic kernel measurements, not end-to-end throughput.

Remaining work: independent data validation, measured full-project profiling,
parallel arc-search and DS tile execution, long-stack linking, full DS noise
calibration, joint iterative corrections, and complete final covariance.
