# S11: explicit complete multilook support

The existing KS+EMI/EVD workflow and defaults remain unchanged. Two opt-in
methods select every finite, nonzero complex sample of each complete look
footprint. No homogeneous-scatterer claim is made for these methods. A cell
with any incomplete or zero sample is rejected, not partially linked. The same
model-score, DIFF-agreement, integer-consensus, temporal and APS gates apply.

```yaml
ds_support:
  method: footprint_emi_full  # or footprint_evd_full
  max_ks: null
```

KS methods require `max_ks`; full methods require it to be null. Existing
`max_ks: 1` is supported for backward compatibility but is unfiltered KS,
not SHP. Existing `source_type` (0 original control, 1 target) and
`ds_accepted_count` are retained as compatibility fields. Use
`point_support_type` (0 control, 1 KS-screened, 2 complete multilook, 3 legacy
unfiltered KS) plus `point_status == 0`, and the separately named accepted
counts, for results. `support_sample_count` is the number of selected samples;
`shp_count=-1` in full mode because no SHP test was performed.

Aletsch short-stack comparison at 41e4a76: 12 acquisitions, 30 IFGs, 240 targets,
45 original controls. KS+EMI: 29 added; KS+EVD: 28; legacy unfiltered EMI: 162;
legacy unfiltered EVD: 166. S11 explicit full modes replay these outputs for
complete footprints. Common accepted raw-DIFF IFGs showed no integer changes
relative to KS+EMI (746 EMI; 720 EVD). Differing matched IFGs may change the
estimated velocity. These are internal consistency and density tests, not
independent precision or homogeneity validation. Full support does not fix
spatial phase gradients or substitute for deterministic RSLC correction.
No automatic KS threshold change; no changes to covariance or physical model.
