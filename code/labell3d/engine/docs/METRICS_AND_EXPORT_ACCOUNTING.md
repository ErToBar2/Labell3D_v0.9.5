# Metrics, canonical damage groups, and export accounting

This is the metric and provenance contract for the projection pipeline and
mixed spatial training/validation export. It distinguishes implemented fields
from summaries that still need implementation. A missing measurement is not
zero; a missing exported positive label is not necessarily missing geometry.

## Units of observation and identity

- A **source region** is an authored polygon identified by `region_id`,
  source camera, source line number and line hash.
- A **canonical 3D damage group** combines source regions through the frozen
  aliases/grouping authority. Group identity is an estimated correspondence,
  not a guarantee of complete or perfect real-world damage identity.
- A **group–image observation** is the union of that group's components in one
  original photograph. Aggregate components before counting area or views.
- A **crop** is a derived training/evaluation window. Overlapping crops are not
  independent observations and must not multiply group area or camera counts.

Use the canonical ID plus grouping-authority hash. Retain all member IDs and
component IDs so a future split/merge can be reconstructed without losing data.

## Existing projection measurements

| Quantity | Existing field / location | Unit and interpretation |
|---|---|---|
| Source raster area | `source_metrics.area_px` in implicit evidence | Number of raster pixels in the source polygon |
| Visible projected area | `geometry_metrics.visible_pixels` | Visible physical component pixels before final export |
| Image dimensions | projected long/short axes, `transverse_width_p20_px` | Pixels; transverse width helps identify thin labels even when total area is large |
| Relative image scale | `source_relative_*` fields | Ratios against the selected source/reference; identify that reference |
| Surface area | `surface_area_m2`, source `surface_area_m2_estimate` | Square metres; source estimate uses `source_gbuffer_local_jacobian_v1` |
| Visible area estimate | `visible_surface_area_m2` | Surface area multiplied by the visible raster fraction; an estimate, not an independent surface integration |
| Scalar GSD proxy | `gsd_m_per_px` | `sqrt(visible_surface_area_m2 / visible_pixels)`; metres/pixel, not calibrated directional GSD |
| Viewing geometry | incidence mean/p10/p25, low-incidence fraction, normal dispersion; camera distance where available | Incidence values follow the renderer's convention, not degrees; distance in metres |
| Visibility and clipping | `visible_fraction`, `clipped_fraction`, `border_clearance_px` | Keep visibility/occlusion separate from image-border clipping |
| Local appearance | highlight/dark fractions, luminance range, annulus/damage contrast, sharpness, gradient retention | Encoded-image proxies; not calibrated illumination, exposure, or noise |
| Geometry evidence | face IDs, barycentric/source-pixel samples, world bounds, round-trip error, boundary association | Coordinate/association diagnostics; round-trip error in pixels |
| Quality decision | status, score, reason codes, policy hash | A quality decision is not geometric nonexistence |

Primary implementations:
`src/annotation_reprojection/metrics.py`, `implicit_evidence.py`,
`effective_quality.py`, and `quality_diagnostics.py`.

Stored observations:

- `checkpoints/implicit_surface_evidence/<camera>.json`
- `checkpoints/source_learnability/<region>.json`
- `checkpoints/candidate_learnability/<camera>.json`
- `quality_metrics.csv` and `quality_diagnostics.json`
- `effective_source_references.json`

The IDs can be joined to camera/image inventories and export manifests.
`instance_quality.json/csv` currently stores quality summaries, target counts,
and best observations; it is **not** the complete canonical-group statistics
table described below. Some legacy rows are source-region records rather than
one record per canonical group.

### Geometry versus appearance

New implicit-evidence records additionally include `geometry_association`,
produced by `source_geometry_summary`:

- Geometrically supported components remain localizable when their only failed
  check is `weak_source_appearance_support`.
- Small components, boundary-only support, and deeper background fragments are
  not automatically promoted.
- `world_bounds`, face IDs and location status are saved separately from the
  existing quality-approved mask and face inventory.
- Quality decisions and projected foreground are unchanged by this metadata.
- Empty geometric support remains unresolved. Human annotation establishes a
  2D label, but does not guarantee that the current mesh contains that surface.

Legacy caches are not rewritten. The V2 candidate-plan builder derives this
metadata from legacy component/face evidence in a separate output. Projection
reruns are needed if accepted projection semantics themselves are changed.

## Required group–image and crop records

Keep original measurements and append stage-specific measurements:

| Field family | Required records / status |
|---|---|
| Provenance | Group/member/component IDs; camera ID and image path/hash; mesh/camera/group/policy/metric version hashes |
| Stage areas | Physical projected pixels; quality-approved positive pixels; ignored pixels; post-spatial positive pixels; unique crop-covered positive pixels |
| Physical group size | Union surface area in m², length/width/extents in metres, centroid, association confidence and area-estimator identity |
| Image scale | Width, foreground pixel area and image fraction; scalar GSD proxy; directional/local GSD variation where supported |
| Appearance | Existing local contrast/sharpness; **add** damage/interior and context mean/median/P5/P95 luma and capture metadata |
| Shape | **Add** component count, largest-component fraction, holes, boundary complexity and polygon/raster fidelity; distinguish genuine shape from clipping |
| Sampling | Unique photographs, components, crops, view directions/diversity, ignore/blackout fraction and foreground prevalence |
| Survival | First/last stage reached, retained status and all rejection reasons, including ignored-only and unresolved cases |

Do not claim these additional fields are all already implemented. The
projection caches contain much of the raw data; the unified group-level
distribution and complete export-survival tables are the remaining integration
work. The mixed-split review scripts provide an initial reproducible audit.

For physical area, union overlapping group members on the mesh. Do not sum
their overlaps or average repeated camera observations to estimate intrinsic
area. Bounding-box area is not damage surface area. Existing
`reviewer_confirmed_exact_surface_union` area has stronger provenance than
per-view approximations; store that distinction.

## Group aggregation contract

For each numeric per-image metric, save:

`n_observations`, `n_valid`, `n_missing`, `mean`, `std`, `min`, `max`,
`median`, `q25`, `q75` (optionally P5/P95).

Calculate separate summaries for:

1. All geometrically observed candidates.
2. Quality-accepted and quality-rejected observations.
3. Selected observations before spatial splitting.
4. Final retained train/validation/test observations.

Union components within each group/image first. Summarize unique images;
report pixel-weighted statistics separately if useful. Keep image/crop links
and raw values so summaries can be recomputed. Never silently replace missing
geometry with zeros. Include the number of represented groups beside every
bridge-level aggregate.

## Stage-by-stage export contract

The pipeline must distinguish:

1. Authored 2D label exists.
2. Registered camera exists.
3. A mesh surface can be associated with the source label.
4. A physical target projection survives occlusion and geometric capture floors.
5. A target projection passes quality/learnability thresholds.
6. A view is nominated (e.g. top three).
7. A group receives a split and clears the spatial boundary buffer.
8. Its pixels survive context/opposing-instance masking.
9. Its positive pixels occur in an exported crop.

Record counts at every stage and retain an unresolved inventory. A group with
only ignored observations is different from a group with no observed geometry
and from a group removed by a spatial export rule.

### Manual sources and quality-filtered targets

The current BR01–03 `B1-unfiltered`, `B2-filtered`, and `B2-filtered-Ex1`
exports preserve **all original class-0 manual source masks**. Target
projections are treated according to each variant's policy. A source with no
accepted target projection must not disappear solely because all targets fail
quality. See [B12_MASK_POLICY.md](B12_MASK_POLICY.md).

BR04's existing `visibility_filtered_best4_v1` policy is different: sources
compete with projections and are quality-screened. A group can therefore have
no positive selected observation, with an ignored fallback. This is an
intentional policy difference, but creates reference-selection bias and must
be explicit in the paper. Do not describe it as independent manual ground
truth or silently change it inside a running experiment.

The audit distinguishes 12 weak-source BR04 groups with ignored observations
from two quality-approved manual sources vetoed by **camera completeness**.
The latter photographs contain other unresolved projected components
(`alignment_unresolved` or `fragmentation_secondary_processing`). All 14
source cameras are registered. New selection manifests include
`excluded_incomplete_observations`, also written as a separate manifest,
with the blocked observation, stage, reason codes and blocking region IDs.
This records the actual veto without weakening the incomplete-camera guard
or pretending that unknown surrounding regions are valid background.

Do not fabricate geometry for a manual label with missing mesh support.
Preserve the label and source-image reference in an unresolved queue. For an
internal spatial split, its physical ownership must be resolved before it can
be admitted safely; for a whole held-out bridge, the manual 2D reference can
be evaluated separately without using projected geometry.

## Mixed spatial split: V1 issue and corrected policy

V1 tested the **entire forward ray segment through the scene bounding box**.
A visible point on one split could be discarded merely because an unseen part
of its ray crossed the split plane behind that point. The method then eroded
the allowed image mask by 64 pixels. This was an extra spatial exclusion rule,
not the quality/visibility filter.

`surface_split.py` instead uses the **first visible mesh intersection**:

- CPU ray casting in mesh-local coordinates; no GPU training interruption.
- Independent Brown-camera inversion per pixel: an invalid corner does not
  discard valid interior pixels.
- Same frozen split plane and 2 m buffer on either side.
- Cell corner/centre checks and a 64-pixel halo around known opposite-side or
  split-buffer surfaces. Unknown/no-hit cells remain excluded, but do not erase
  neighbouring supported surfaces. This mask uses geometry, never the shape
  of a positive label.
- Independent opposing/unknown instance-footprint protection remains required.
- Keep every positive crop. Apply the 25% usable-pixel threshold only to
  background-only crops; flag low-support positives explicitly.

This is still a sampled geometric guard. Validate known opposite footprints,
group ownership, duplicate source coverage and reconstruction alignment
before using a complete export. No algorithm here proves all real-world
damage was correctly reconstructed or annotated.

The first visible-surface regression pass recovered 166/171 previously lost
eligible groups. The remaining five had correct native mesh intersections but
were erased by blanket erosion. This motivated the known-boundary halo:
geometric holes stay excluded without enlarging them across valid labels.
Both source and target masks retain their original quality decisions.
The final affected-frame regression recovered all 171/171 previously lost
eligible groups and all four additional geometric locations, across 237
photographs. Known opposite/unknown footprint and within-image overlap checks
passed. This does not replace a full V2 export audit.

Do not edit `MixedSpatial-v1`, its cached tensors, masks or active run.
Create a versioned V2 dataset with a new manifest and rerun export verification.
The current experiment remains a baseline.

## Audit coverage and reporting

The 2026-10-20 V1 audit covered all 2,260 frame/split records and all 21,670
crop footprints for inventory/retained-label checks. Brightness used 560
sampled frames; EXIF used 140. GSD was available for 381/507 retained validation
groups. These comparisons describe selected populations and are not causal
explanations of performance.

Reproducible audit entry points are in
`analysis_outputs/mixed_spatial_training_20261019/`:

- `audit_group_attrition.py`: exact source COCO masks and target RLE trace.
- `audit_surface_split_v2.py`: all 171 previously lost eligible groups plus
  recoverable source locations, with opposing-footprint checks.
- `pipeline_review_20261020/`: camera registration inventory, source evidence,
  candidate plan, affected-frame masks and regression results.

The affected-frame V2 regression audit is **not** a complete training export.
State its scope and distinguish recovered candidate labels from labels already
materialized into a production training dataset.

## Versioned mixed-export entry point

`analysis_outputs/mixed_spatial_training_20261019/build_mixed_dataset_v2.py`
provides `plan`, `dry`, and `export` stages. It writes a separate
`UBID-3D-Exports/MixedSpatial-v2` directory and uses one frame worker with two
CPU ray-casting threads. The CPU backend requires Open3D; it is available in the
existing Python 3.11 analysis environment, not a mandatory dependency of the
Python 3.12 projection package. The lightweight policy tests need no Open3D.

The V2 plan preserves V1's split planes, incorporates independently supported
source locations, and pins implementation hashes. Regenerate the plan if code
changes. All positive crops survive, including crops with little nonignored
support; `low_valid_support` is recorded in the build cache and must be reported
when inspecting the resulting training distribution.

V2 does not silently change BR04's quality-filtered reference policy, relax
target visibility thresholds, or retrain the current model. Those are separate
experimental changes and must be versioned independently.

## Labell3d revision adapter (20 October 2026)

The local reviewer now writes `jobs/<run>/metrics/observations.jsonl`,
`group_metrics.csv`, `groups.json`, and `summary.json` after export. These cover
every registered source and retained projected component, not a frame sample.
Each observation links its calibrated photograph and exact checkpoint. Group
statistics separate original geometry, source quality, all projections, and
accepted projections. They include valid/missing counts, mean, population standard
deviation, minimum, quartiles, median and maximum. GSD=0 sentinel values count as
missing. Excluded/missing earlier-stage measurements are not invented. Statistics
are unweighted over source observations or projected components, not independent
replicates. The same photograph may contain several components.

Surface-area values are the engine's per-source/per-view estimates in square
metres. They are not summed into a physical group union area. This adapter does
not yet compute exact group-union area or full-image mean brightness; existing
contrast, luminance-range, exposure-fraction and sharpness measurements remain
separate. The earlier documentation's remaining measurement gaps still apply.

Crop representation counts use successful vectorization records from actual
exported tiles. A pre-vectorization foreground decision alone does not establish
representation. `groups.json` retains the contributing source/photo/tile IDs and
rejection reasons. Per-bridge exports do not apply the mixed spatial split.

The background ablation disables ignore specifically for rejected projections.
Independent crop-fragment/format safeguards can still produce 255; the manifest
and validator declare those pixels correctly. The shared-computer profile changes
worker/cache limits, not acceptance thresholds.
