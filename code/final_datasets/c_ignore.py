"""Instance-owned class-255 annotations shared by fresh exports and C hotfixes."""
import numpy as np
from shapely.errors import ShapelyError
from .clean_labels import rasterize
from .contract import exact_rows, fragment
from .instance_semantics import resolve, remove_contained, validate, SemanticConflict
from .refined_ignore import refine, CompactContourUnavailable, POLICY as CONTOUR_POLICY
from .contour_guard import guard_candidate
from .hole_cleanup import fill_small_holes, POLICY as HOLE_POLICY

IGNORE_ID = 255
POLICY = dict(
    revision='c-instance-owned-contours.v7', foreground_label_id=0, foreground_mask_value=1,
    ignored_label_id=255, ignored_mask_value=255, ignored_name='ignored', trainable_class_ids=[0],
    support='rejected physical instances, explicit split blackout and tiny same-class enclosed voids',
    tiny_hole_cleanup=HOLE_POLICY,
    explicit_manual_background='protected; inferred cleanup never reverses a human correction',
    accepted_instance_residuals='vector approximation; never an ignored instance or halo',
    authored_original_precedence='core surface overlap with a non-authored rejected projection',
    unresolved_mixed_identity='withhold entire crop for review', partial_instance_decision='withhold entire crop',
    no_actual_damage='omit unless explicitly enabled test-only rejected-instance coverage',
    same_class_containment='remove filled contained polygons with exact raster preservation',
    baseline_fallback='semantically corrected exact baseline only',
    rasterization='labels exactly reproduce masks; no raster or filled-vector class overlap',
    contour=CONTOUR_POLICY,
)


def known_support(observations, x, y, shape):
    known = np.zeros(shape, bool)
    for item in observations:
        part = fragment(item, x, y, shape)
        if part is not None:
            known |= part
    return known


def split_rows(rows):
    result = {0: [], IGNORE_ID: []}
    for row in rows:
        fields = row.split()
        if not fields or fields[0] not in ('0', '255'):
            raise ValueError('Expected class 0 or ignored class 255')
        result[int(fields[0])].append(row)
    return result


def rasterize_ignored(rows, shape):
    return rasterize(['0 ' + row.split(' ', 1)[1] for row in rows], shape)


def annotations(foreground_rows, instances, relations, blackout, b_foreground, group_rows=None, *, protected_background=None, allow_ignore_only=False, allow_empty=False):
    """Resolve physical identity before generating contours. Fail closed on conflict."""
    shape = blackout.shape
    manual = np.zeros(shape, bool) if protected_background is None else np.asarray(protected_background, bool)
    if manual.shape != shape:
        raise SemanticConflict('Protected background dimensions differ from crop')
    foreground = rasterize(foreground_rows, shape)
    if not foreground.any() and not (allow_ignore_only or allow_empty):
        raise SemanticConflict('No actual class-0 damage remains')
    if (foreground & blackout).any() or (foreground & ~b_foreground).any():
        raise SemanticConflict('C foreground crosses blackout or exceeds B')
    owned_foreground, required, ownership = resolve(instances, relations, blackout)
    known_ignored = np.zeros(shape, bool)
    for item in instances:
        if item.group in ownership['rejected_groups']:
            known_ignored |= item.known | item.baseline
    known_ignored &= ~blackout & ~manual & ~foreground
    if not foreground.any() and not known_ignored.any() and not allow_empty:
        raise SemanticConflict('No known ignored damage remains; empty or blackout-only crop')
    if not np.array_equal(owned_foreground, foreground):
        raise SemanticConflict('Resolved foreground disagrees with frozen accepted annotations')
    # Correct the exact baseline as well as the compact proposal. Otherwise a
    # complexity fallback could silently restore the unwanted pinholes.
    required, hole_evidence = fill_small_holes(required, foreground | manual)
    positive, positive_removed = remove_contained(list(foreground_rows), shape)
    corrected = foreground.astype(np.uint8)
    corrected[required] = IGNORE_ID
    corrected_rows, base_removed = remove_contained(positive + exact_rows(required, class_id=255), shape)
    hints = [line for gid in ownership['rejected_groups'] for line in (group_rows or {}).get(gid, [])]
    try:
        try:
            proposed, semantic, evidence = refine(positive, corrected, hints, protected_background=manual)
        except CompactContourUnavailable as error:
            # Exhaustive test exports cannot omit a tile just because an optional
            # compact outline is unavailable. The instance-resolved exact baseline
            # is already computed above. Keep every pixel and validate its vectors
            # below; never use this path to bypass ownership or overlap conflicts.
            if not allow_empty:
                raise
            rows, semantic, removed = corrected_rows, corrected.copy(), []
            evidence = dict(refinement_applied=False, retained_baseline=True,
                retained_reason=str(error), exact_test_grid_fallback=True,
                ignored_pixels_added=0, maximum_added_distance_px=0,
                maximum_contour_added_distance_px=0, affected_boundary_band_pixels=0)
        else:
            proposed, removed = remove_contained(proposed, shape)
            rows, semantic, evidence = guard_candidate(corrected_rows, corrected, proposed, semantic, evidence)
        evidence['tiny_hole_cleanup'] = hole_evidence
        checks = validate(rows, shape)
    except (ValueError, RuntimeError, ShapelyError) as error:
        raise SemanticConflict(str(error)) from error
    classes = split_rows(rows)
    if not np.array_equal(rasterize(classes[0], shape), foreground):
        raise SemanticConflict('Foreground changed during vectorization')
    if not np.array_equal(rasterize_ignored(classes[255], shape), semantic == IGNORE_ID):
        raise SemanticConflict('Ignored labels disagree with final mask')
    if (required & (semantic != IGNORE_ID)).any():
        raise SemanticConflict('Legitimate rejected-instance support was lost')
    return rows, semantic, dict(ignore_only=not bool(foreground.any()) and bool(known_ignored.any()),
        background_only=not bool(semantic.any()),
        known_ignored_damage_pixels=int(known_ignored.sum()), ignored_pixels=int((semantic == IGNORE_ID).sum()),
        ignored_polygons=len(classes[255]),
        ignored_vertices=sum((len(row.split()) - 1) // 2 for row in classes[255]),
        instance_ownership=ownership, semantic_checks=checks, ignore_vectorization=evidence,
        required_ignored_pixels=int(required.sum()),
        redundant_polygons_removed=positive_removed + base_removed + removed)
