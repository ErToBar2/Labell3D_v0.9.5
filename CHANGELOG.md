## BR-05 benchmark supplement for 0.9.5

The publication viewer and CLI can export a completed BR-05 prediction as one portable ZIP. The CPU scorer compares it against the frozen paper reference. See the [benchmark guide](docs/benchmark.md).

# Labell3d 0.9.5

Numbered publication collections can place the saved project in `5_projection`
and link to sibling `1_images`, `2_cameras`, `3_model` and `4_annotations`
folders. The explicit `numbered-bridge.v1` layout preserves relative links
when moving a bridge and keeps the existing flat publication format readable.

Fix false disconnection of painted mesh faces during source-surface completion.
Shared-edge support now uses canonical barycentric intervals from the existing
clipper, avoiding loss of contact from Cartesian roundoff. Source polygons and
surface footprints are not dilated; separate sheets, open gaps and point-only
contacts remain separate. This corrects substantial under-coverage found in
BR-01 groups 15 and 22 and other sources processed with the previous completion
path (L3D-095-001).

Completion records now include input/final face counts, retained original area,
removed area and a review flag when less than 90% of incoming mapped area is
retained. Each source stage writes source_surface_coverage.json for inspection.

The processing contract is completed-group-render.v6. Existing v5 checkpoints
must not be resumed as corrected geometry: start a new projection run and
regenerate grouping, target captures, quality decisions and dependent exports.
Old runs remain readable and retain their original provenance. The frozen
scientific engine and capture calibration are unchanged.

# Labell3d 0.9.4

Frozen physical borders can now be applied to fresh processing jobs without
reusing historical group identities or optimizing the borders again. The
checksummed border manifest binds each plane to the same mesh coordinates;
native source support, whole leakage families and context protections are rebuilt.

Clean C export can explicitly retain ignore-only test tiles. This is disabled
by default and never changes training or validation selection. Such tiles must
contain known rejected damage, retain exact class-255/mask agreement and pass
the normal geometry checks. Explicit split=test delivery is supported.

The 500-pixel quality threshold, native tiling, foreground contour policy and
bundled scientific engine are unchanged. Job fingerprints include export policy.
Exports stop before breaching a 30 GiB free-space reserve.

# Labell3d 0.9.3

Aggregated prediction image overlays now receive the same bounded P3 island
and enclosed-hole cleanup as projected labels, restricted to first-hit visible
supporting mesh faces. TP/FP/FN display partitions are rebuilt after cleanup.
Larger detached regions and open gaps are preserved. This target-image display
step does not change saved 3D support or scientific metrics; the image tooltip
and response audit record that distinction. Existing overlay caches refresh.

Cross-view containment can now recover an identity link when surface completion
discarded a painted island on the same guarded mesh sheet. Both the smaller
surface and its annotation interior must be at least 90% contained. The extra
evidence must have recorded first-hit interior support, remain outside source
quarantine, and connect to the retained surface through observed mesh edges.
This changes identity only; excluded geometry is not restored. BR-05 replay now
joins GT002/GT019 as well as GT023/GT024, producing 28 groups.

The supplement reviewer supports checksummed, explicit reference merges over
the frozen label run. Merged references use exact surface unions and regenerated
overlap/filter metrics. Surviving IDs remain stable, and retired IDs resolve to
their retained group. The original processing outputs remain available.
Overrides are bound to their label job; a fresh label run automatically uses
its own new grouping instead of reapplying old public GT numbers.

Source-mapping review warnings now affect identity association only when the
uncertainty can affect the supporting surface. A disconnected fragment already
quarantined by the source guard no longer vetoes strong overlap on an anchored,
retained surface. Missing refined evidence, absent interior support, unscoped
warnings and links involving quarantined faces remain review cases. The source
warning and per-link decision remain in the audit output; excluded faces are
never restored by this change. This scoped warning policy supplies the
GT023/GT024 link. Existing processing jobs remain immutable; automatic grouping
changes apply on reprocessing, while reviewed reference merges are recorded
separately.

Project creation, saving and processing now write explicit Labell3d and reviewer
`.bat` launchers, independently of dataset export. Launchers retain the active
Python/dependency environment, support Unicode and cross-drive paths, and route
prediction results to the bundled supplement ReviewerTool v3, including the
2026-10-29.1 overlay and filter refinements. The existing `.cmd` entry point is
retained. Fixed the top-level Windows launcher's stale 0.9.1 installation check.

The prediction browser adapter binds to each project's completed run, preserving
saved surface geometry and optional fresh label groups. Viewer caches are
independent of dataset export. Assets and service are included in source and
wheel distributions; no external supplement checkout or Qt extra is required.

Added optional native semantic prediction and an exact mask handoff into the
existing 3D prediction inspection branch. Region confidence and negative source
images retain their provenance. Prediction results remain separate from authored
training supervision.

Merged portable project handling, custom export tiling and split controls, queued
dataset delivery and quality extensions from both publication copies. Retained
the current parameter controls, contour cleanup and protected manual background.
