"""Bounded completion of enclosed source-surface gaps on the original mesh.

Only existing faces are recovered. A patch must lie inside the source polygon
and be enclosed by painted manifold mesh edges. Open boundaries, detached
sheets and nonmanifold junctions are never bridged. Face normals are not a gate.
"""
from collections import defaultdict
import copy
import math

import numpy as np
import cv2
from shapely.geometry import MultiPoint, Polygon
from annotation_reprojection.camera import project_world_physical
from annotation_reprojection.surface_paint import adaptive_subtriangles

SCHEMA = 'labell3d.enclosed-source-surface.v1'
COVERAGE_REVIEW_MINIMUM_FRACTION = 0.90
DEFAULT_POLICY = {
    'maximum_patch_area_fraction': 0.10,
    'maximum_total_area_fraction': 0.20,
    'maximum_patch_faces': 10000,
    'maximum_examined_faces': 100000,
}


def record_face_support(record, label, gbuffer, roi_xyxy):
    """Retain first-hit support per face before components can mix mesh sheets."""
    mask = np.zeros(gbuffer.primitive_id.shape, np.uint8)
    vertices = np.asarray(label.pixel_vertices) - np.asarray(roi_xyxy[:2])
    cv2.fillPoly(mask, [np.rint(vertices).astype(np.int32)], 1)
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    visible = (mask != 0) & (gbuffer.primitive_id > 0)
    ids, inverse, counts = np.unique(gbuffer.primitive_id[visible] - 1, return_inverse=True, return_counts=True)
    weights = np.bincount(inverse, weights=np.square(distance[visible].astype(float)))
    record['face_support'] = {str(int(face)): dict(pixels=int(count), interior_weight=float(weight))
                              for face, count, weight in zip(ids, counts, weights)}
    return record


def face_inside_region(triangle, camera, region, clip_options):
    """Forward containment with the same distortion subdivision as clipping."""
    for part in adaptive_subtriangles(triangle, camera,
            tolerance_px=clip_options['tolerance_px'], maximum_depth=clip_options['maximum_depth']):
        pixels, depth = project_world_physical(part.barycentric @ triangle, camera)
        if not np.isfinite(pixels).all() or np.any(depth <= 0) or not region.covers(MultiPoint(pixels).convex_hull):
            return False
    return True


def completion_policy(value=None):
    value = value or {}
    if set(value) - set(DEFAULT_POLICY):
        raise ValueError('Unknown source surface completion setting.')
    result = {**DEFAULT_POLICY, **value}
    for key in ('maximum_patch_area_fraction', 'maximum_total_area_fraction'):
        v = result[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError('Surface completion fractions must be finite and between zero and one.')
        result[key] = float(v)
    for key in ('maximum_patch_faces', 'maximum_examined_faces'):
        v = result[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError('Surface completion work limits must be positive integers.')
    return result


class MeshTopology:
    """One compact vertex/face index per processing run, shared by all labels."""
    def __init__(self, mesh):
        self.mesh = mesh
        vertices = np.asarray(mesh.faces).reshape(-1)
        order = np.argsort(vertices, kind='stable')
        self.faces = (order // 3).astype(np.uint32)
        counts = np.bincount(vertices, minlength=len(mesh.positions))
        self.offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]

    def edges(self, face):
        a, b, c = map(int, self.mesh.faces[face])
        return (tuple(sorted((a, b))), tuple(sorted((b, c))), tuple(sorted((c, a))))

    def owners(self, edge):
        a, b = edge
        left = self.faces[self.offsets[a]:self.offsets[a + 1]]
        right = self.faces[self.offsets[b]:self.offsets[b + 1]]
        return tuple(map(int, np.intersect1d(left, right)))


def _painted_components(rid, selected, fp, topology):
    adjacency = defaultdict(set)
    for face in sorted(selected):
        for edge in topology.edges(face):
            for other in topology.owners(edge):
                if other <= face or other not in selected:
                    continue
                if fp.contact(rid, face, rid, other, edge) > 1e-10:
                    adjacency[face].add(other)
                    adjacency[other].add(face)
    remaining = set(selected)
    groups = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        stack, group = [start], {start}
        while stack:
            face = stack.pop()
            for other in adjacency[face] & remaining:
                remaining.remove(other)
                group.add(other)
                stack.append(other)
        groups.append(group)
    return groups


def complete_source(record, mesh, fp, topology=None, policy=None):
    """Retain the principal painted sheet and recover small enclosed face patches.

    Observed masks and appearance samples remain evidence, not inferred pixels.
    Completed faces are recorded separately so review and grouping can represent
    even faces exactly edge-on to the source camera without an inverse ray solve.
    """
    rules = completion_policy(policy)
    result = copy.deepcopy(record)
    rid = record['label']['region_id']
    original = set(map(int, record.get('accepted_face_ids', [])))
    report = dict(schema=SCHEMA, policy=rules, added_face_ids=[], removed_face_ids=[],
                  patches=[], retained_area_m2=0., added_area_m2=0., examined_faces=0,
                  normal_angle_used_as_rejection=False, polygon_modified=False,
                  observed_mask_unchanged=True,
                  connectivity_policy='canonical-barycentric-edge-intervals.v1',
                  input_face_count=len(original), final_face_count=len(original),
                  input_area_m2=0., retained_input_area_fraction=1., removed_area_m2=0.,
                  final_area_m2=0., painted_component_count=0, requires_review=False,
                  review_minimum_retained_fraction=COVERAGE_REVIEW_MINIMUM_FRACTION,
                  review_reason_codes=[])
    result['surface_completion'] = report
    if not original:
        return result
    topology = topology or MeshTopology(mesh)
    camera = fp.camera(rid)
    label = Polygon(record['label']['pixel_vertices'])
    # The margin also covers the adaptive forward-projection chord tolerance.
    interior = label.buffer(-fp.clip_options['tolerance_px'])
    face_support = record.get('face_support', {})

    def strength(group):
        if face_support:
            return (sum(face_support.get(str(f), {}).get('interior_weight', 0.) for f in group),
                    sum(face_support.get(str(f), {}).get('pixels', 0) for f in group), -min(group))
        # Compatibility with hand-built evidence. Normal processing supplies
        # first-hit pixel support, avoiding a preference for large distant faces.
        weights = []
        for face in group:
            _, tri, _ = fp.frame(face)
            pixels, depth = project_world_physical(tri, camera)
            weights.append(MultiPoint(pixels).convex_hull.intersection(interior).area
                           if np.isfinite(pixels).all() and np.all(depth > 0) else 0.)
        return (sum(weights), len(group), -min(group))

    components = _painted_components(rid, original, fp, topology)
    selected = max(components, key=strength)
    input_areas = {face: float(fp.footprint(rid, face).area) for face in original}
    input_area = sum(input_areas.values())
    report.update(input_area_m2=input_area, painted_component_count=len(components))
    base_area = sum(input_areas[face] for face in selected)
    report['retained_area_m2'] = float(base_area)
    patch_limit = rules['maximum_patch_area_fraction'] * base_area
    total_limit = rules['maximum_total_area_fraction'] * base_area
    seeds = set()
    for face in selected:
        for edge in topology.edges(face):
            owners = topology.owners(edge)
            if len(owners) == 2:
                seeds.update(set(owners) - selected)

    checked = set()
    blocked = set()
    proposals = []
    for seed in sorted(seeds):
        if seed in checked or report['examined_faces'] >= rules['maximum_examined_faces']:
            continue
        stack, patch, boundary = [seed], set(), set()
        area, reason = 0., None
        while stack and reason is None:
            face = stack.pop()
            if face in patch:
                continue
            if face in blocked:
                reason = 'connected_to_rejected_patch'
                break
            if report['examined_faces'] >= rules['maximum_examined_faces']:
                reason = 'work_limit'
                break
            patch.add(face)
            report['examined_faces'] += 1
            if len(patch) > rules['maximum_patch_faces']:
                reason = 'patch_face_limit'
                break
            try:
                _, tri, xy = fp.frame(face)
            except ValueError:
                reason = 'degenerate_mesh_face'
                break
            area += float(Polygon(xy).area)
            if area > min(patch_limit, total_limit) + 1e-12:
                reason = 'patch_area_limit'
                break
            # Forward projection remains well-defined for grazing and exactly
            # edge-on facets. No unobserved appearance samples are manufactured.
            if not face_inside_region(tri, camera, interior, fp.clip_options):
                reason = 'reaches_source_polygon_boundary'
            if reason:
                break
            for edge in topology.edges(face):
                owners = topology.owners(edge)
                if len(owners) != 2:
                    reason = 'open_or_nonmanifold_mesh_boundary'
                    break
                other = owners[0] if owners[1] == face else owners[1]
                if other in selected:
                    intervals, length = fp.edge_shape(rid, other, edge)
                    if sum(b - a for a, b in intervals) < 1. - 1e-6:
                        reason = 'boundary_not_fully_labelled'
                        break
                    boundary.add(edge)
                elif other not in patch:
                    stack.append(other)
        checked.update(patch)
        if reason is None and len(boundary) < 3:
            reason = 'not_enclosed_by_labelled_edges'
        if reason:
            blocked.update(patch)
            report['patches'].append(dict(face_ids=sorted(patch), status='excluded', reason=reason))
        else:
            proposals.append((area, min(patch), patch))
    added, used = set(), 0.
    for area, _, patch in sorted(proposals):
        if used + area > total_limit + 1e-12:
            report['patches'].append(dict(face_ids=sorted(patch), status='excluded', reason='total_area_limit'))
            continue
        added.update(patch)
        used += area
        report['patches'].append(dict(face_ids=sorted(patch), status='completed', area_m2=area,
                                      reason='small_patch_enclosed_by_labelled_mesh_edges'))
    final = selected | added
    report.update(added_face_ids=sorted(added), removed_face_ids=sorted(original - final), added_area_m2=used)
    removed_area = sum(input_areas[face] for face in original - final)
    retained_fraction = max(0., min(1., 1. - removed_area/input_area)) if input_area > 0 else 1.
    report.update(final_face_count=len(final), removed_area_m2=removed_area,
                  retained_input_area_fraction=retained_fraction, final_area_m2=float(base_area+used),
                  requires_review=retained_fraction < COVERAGE_REVIEW_MINIMUM_FRACTION,
                  review_reason_codes=['substantial_source_surface_loss']
                    if retained_fraction < COVERAGE_REVIEW_MINIMUM_FRACTION else [])
    result['accepted_face_ids'] = sorted(final)
    result['accepted_face_count'] = len(final)
    result['surface_appearance_samples'] = [s for s in record.get('surface_appearance_samples', []) if int(s['face_id']) in final]
    if final != original:
        result['filtered_reason_codes'] = list(dict.fromkeys([
            *record.get('filtered_reason_codes', []), 'enclosed_source_surface_completed' if added else 'detached_source_faces_removed']))
    return result
