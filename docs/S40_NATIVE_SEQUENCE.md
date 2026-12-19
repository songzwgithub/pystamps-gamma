# S40 independent sequential phase linking candidate

The CPU prototype uses S39 normalized-coherence EMI on each substack. The first
real acquisition fixes the phase gauge. For each DS center with a fixed set of
sample positions, the coherent sum is `sum(z_t * conj(p_t))`, where `p_t` is the
linked unit phasor relative to the first real epoch. Subsequent substacks use
that sum divided by the number of real acquisitions as the reference channel;
the new real acquisitions extend the sum. A compressed channel is not counted
as an additional real acquisition. This is a reduced-data estimator, not a
mathematical equivalent of full-stack EMI or a calibrated stochastic model.
Missing samples are removed permanently; invalid centers cannot silently
re-enter the sequence. No replicated coarse-grid phase and no external
InSAR runtime. The state is per-center, per-sample, and is larger than a single
compressed raster; overlapping windows are deliberately not deduplicated.

The pilot reads a bounded tile once, uses the same fixed SHP mask based on all
real epochs for both methods, and compares common points to full-stack EMI.
The comparison is not independent truth. The `advance` interface accepts
substack samples and a previous state; a synthetic test verifies state
serialization and continuation. The pilot itself loads all real tile epochs
and writes a final checkpoint; it does not yet implement long-scene streaming,
CLI restart, PS substitution, multi-anchor covariance, calibrated CRLB, or GPU.
For deployment, investigate compression of per-center state and bounded tile
checkpointing before claiming storage or peak-memory advantages. Raw Sentinel-1
preprocessing is not part of this test. The supplied RSLC, parameter files and
radar DEM are input data, not executable dependencies.
