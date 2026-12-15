# V2 architecture migration: R00/R01

Baseline: f80f968c77b763f3be138c3d802e71abd7f6d799.

## R00 verification

The test interpreter is set by `PYSTAMPS_TEST_PYTHON` (default `python`).
Run `python -m pytest tests -v` and `cargo test --release --workspace -- --test-threads=1`.
The two external Stage 1 golden tests remain separate and must be run with
`PYSTAMPS_GOLDEN_ROOT=/path/to/InSAR_dataset_test cargo test --release -p pystamps-core --lib validation_stage1 -- --ignored --test-threads=1`.
Without the actual dataset their status is BLOCKED, not PASS.

The Stage 8 single-master test now runs the existing Python scientific
implementation on the same input fixture and compares G, dph_noise and
dph_space_uw at the original 1e-5 absolute tolerance. It additionally checks
the known spatial phase differences. The old hardcoded first noise value
-0.043821227 rad differed from Rust -0.05369362 rad. Independent evaluation
of the current formula gives approximately -0.05369363 rad. This changes
the parity test, not the production algorithm; it is not MATLAB certification.

## R01 contracts

`core` contains storage-independent metadata and window interfaces. The
`io.gamma` adapter uses existing GAMMA project discovery and binary readers.
Source ordering is preserved, pair indices are zero-based, and master/slave
orientation is explicit. No physical phase sign is inferred from dates.
A window is required for raster reads. Raw SLC and DIFF files are not copied
into another store. Existing StaMPS workflows are unchanged.

These first contracts are deliberately small. Next migrate the production
GAMMA preparation path through them and benchmark on a real project;
then extract reusable scientific kernels and add resource-aware execution.
Neither native full-chain parity nor production throughput is certified by
these synthetic tests alone.
