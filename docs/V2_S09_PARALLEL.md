# S09: measured outer-task parallelism and shared velocity search tables

Base: `ccb66cb` (S08). The geodetic-PSI/PSDS numerical model, integer search
bounds, status codes, observation covariance, temporal QC and HDF5 dataset axes
are unchanged. Legacy StaMPS and the native extension are unchanged.

## Controls

```yaml
geodetic:
  parallel_backend: serial
ds_support:
  parallel_backend: auto
geodetic_densification:
  parallel_backend: serial
adaptive_resources:
  cpu_threads: 32
  work_mib: 4096
```

`serial` = one outer worker; `threads` = bounded outer-task thread pool;
`auto` = same pool if optional `threadpoolctl` is available, otherwise serial.
Install the optional dependency in the active environment with
`python -m pip install 'threadpoolctl>=3.2'` (or install package `[parallel]`
extra). Explicit `threads` fails without this dependency. Supported loaded
BLAS/OpenMP runtimes are limited to one inner thread during the compute scope;
HDF5 records `parallel_workers`, `parallel_blas_threads` (0 means uncontrolled),
`parallel_backend`, and `parallel_reason`.

Concurrency is bounded by the CPU affinity, requested CPU budget, maximum
block/tile task count and conservative estimated kernel/shared workspace.
`work_mib` is not a hard RSS cap. HDF5, SAR reads, memmap creation and output
publication stay on the owner thread. Workers only read prepared NumPy/memmap
arrays, return results in original order, and share a locked whitening cache.
Densification temporal testing and covariance caches remain serial. Do not
run multiple independent `ParallelTasks` scopes concurrently in one Python
process because library thread limits are process-wide. The managed CLI runs
steps in separate processes.

Both arc workflows reuse the fixed velocity coefficient exponential table
on the full IFG axis. The table has read-only arrays, exact configuration and
coefficient identity checks, and its own reserved workspace. Missing-observation
masks select the appropriate rows. The original standalone estimator remains
available without the table. The height grid remains point-specific.

## Benchmark

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/benchmark_geodetic_parallel.py --workers 1,2,4,8,16,32 \
  --repeats 3 --work-mib 4096 --output parallel-benchmark.json
```

Checks every numerical and discrete field against the uncached single-worker
reference and reports actual worker count, time, speedup and maximum numeric
difference. Includes shared velocity table construction in timed runs. The
benchmark covers synthetic kernels, not SAR I/O, geometry, APS or full-workflow
throughput. No minimum speedup is required for correctness. Default outer
parallelism is enabled for DS support only: in the development benchmark,
EMI benefited from threads, whereas more threads did not reliably accelerate
arc/anchor search. Choose the fastest settings from real-workflow profiling,
not solely synthetic results. `tools/profile_geodetic.py` remains available.

## Scope and tests

Concurrent cache eviction, ordered outputs, exception cleanup, memory/CPU
caps, optional dependency fallback, velocity table identity, serial/threaded
arc and EMI comparisons, and full synthetic GAMMA HDF5 comparisons for both
raw-DIFF and linked-phase modes. Complete repository regression remains a
local check. No new Rust kernel is introduced; integer search and EMI use
the existing S08 implementation. Full DS covariance calibration, adaptive
large-neighborhood SHP, long-series compressed linking, joint APS/deformation
iteration and independent field validation remain separate scientific work.
