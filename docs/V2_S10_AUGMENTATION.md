# S10 — bounded small-control-network bridge repair

The Aletsch real-data smoke test on `700f7ed` retained 11 of 87 selected
controls. The accepted graph's reference component had 45 nodes, but a
single bridge separated its 11-node and 34-node redundant subgraphs. An
additional 329.9 m accepted arc closed the bridge and restored all 45
nodes under the original reference, phase model, quality and bridge policy.
30/30 IFGs remained accepted. This is a network recovery result, not an
independent displacement-accuracy test.

## Optional workflow configuration

```yaml
geodetic:
  augmentation_method: bridge_repair  # 'off' is the default
  augmentation_max_points: 500       # hard implementation limit <=500
  augmentation_max_attempts: 1500
```

The `arcs.estimate` task first runs the unmodified initial arc estimator,
then augments its unpublished HDF5 output before atomic publication. It
never changes selected point IDs, reference, original arc status/parameters,
variance scales, physical coefficients or any acceptance thresholds. All
added arcs use the configured maximum arc length. Search prioritizes the
reference component, then its neighbors; only untested pairs between
initial bridge-free blocks are considered. Complete candidate IFG support
and agreement with existing integer potentials are mandatory. Previously
inconsistent components are excluded, not silently repaired. The S02
solver and bridge policy still govern the final datum connection. This is
a greedy augmentation, not a global network-design optimum. The topology
report uses locally accepted arcs; downstream temporal and spatial
acceptance may be more restrictive. A capped search is reported and any
added arcs have already passed the same checks.

`augmentation_report` records before/after component sizes, bridge-free
block sizes, candidate counts, skipped/rejected reasons, added edge indices
and initial inconsistent point-IFG count. `augmentation_original_arc_count`
identifies the unmodified prefix of the arc table. `component_labels` and
`initial_components` retain the original graph provenance. An enabled repair
that exceeds the selected point cap or workspace budget fails before
publication. This small-network implementation is not intended for millions
of controls; scalable partitioned augmentation is separate work.

`pystamps.network.augment_control.augment_copy` provides a safe replay on an
existing unaugmented S01 product, without reading SAR again. It publishes
only a distinct output after successful repair. Rerunning the workflow with
the option enabled uses ordinary task receipts and output protection.

For Aletsch, 42 controls outside the reference component remain unresolved;
in particular a non-reference inconsistent component caused many candidate
arcs to be skipped. Recovering those points requires an independently
checked integer-network and model strategy, not relaxed coherence limits.
