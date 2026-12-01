"""Surface-continuity association. Immutable observations, explainable graph edges.

This module is an adapter, not an edit of the frozen paper engine. The boundary
band is a documented provisional pixel uncertainty, NOT a fitted accuracy claim.
No surface dilation is exported. Uncertain adjacency is a review/leakage edge.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import replace
from itertools import combinations
import math
import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely import union_all, make_valid, constrained_delaunay_triangles
from annotation_reprojection.surface_paint import clip_face_to_label

# Sampling and execution defaults.
SURFACE_ASSOCIATION_PARAM_UNCERTAINTY_H = 1e-06
SURFACE_ASSOCIATION_PARAM_UNCERTAINTY_H_2 = 0.0001


# Module parameters. Explicit configuration overrides take precedence.
MINIMUM_PREDICTION_SUPPORT_VIEWS = 3
EDGE_SHAPE_DEFAULT_EXPANSION_M = 0.0
SURFACE_ASSOCIATION_DEFAULT_TOLERANCE_PX = 0.25
SURFACE_ASSOCIATION_DEFAULT_MAXIMUM_DEPTH = 8
SURFACE_ASSOCIATION_DEFAULT_EDGE_PRECISION = 12
SURFACE_ASSOCIATION_DEFAULT_CORE = False
SURFACE_ASSOCIATION_DEFAULT_EXPANDED = False
SURFACE_ASSOCIATION_ASSOCIATE_OVERLAP_THRESHOLD = 1e-12
SURFACE_ASSOCIATION_ASSOCIATE_CONTACT_THRESHOLD = 1e-12
SURFACE_ASSOCIATION_ASSOCIATE_UNCERTAIN_CONTACT_THRESHOLD = 1e-12
SURFACE_ASSOCIATION_FRAME_LENGTH_THRESHOLD = 1e-15
SURFACE_ASSOCIATION_FRAME_AREA2_THRESHOLD = 1e-18
SURFACE_ASSOCIATION_ASSOCIATE_ACTUAL_THRESHOLD = 1e-12
SURFACE_ASSOCIATION_ASSOCIATE_CORE_OVERLAP_THRESHOLD = 1e-12
SURFACE_ASSOCIATION_UNCERTAINTY_SINGULAR_THRESHOLD = 1e-12


SCHEMA = 'labell3d.surface-continuity.v1'
SOURCE_REVIEW_POLICY = 'retained_link_support_and_containment_v2'
DEFAULT_POLICY = {
    'mode': 'human', 'boundary_uncertainty_px': 2.0,
    'mesh_uncertainty_m': 0.0, 'uncertainty_calibration': 'provisional_not_calibrated',
    'prediction_min_independent_views': 3,
    'containment_minimum_fraction': 0.90,
}


def policy_config(value=None):
    result = {**DEFAULT_POLICY, **(value or {})}
    if result['mode'] not in ('human', 'prediction'):
        raise ValueError('Grouping mode must be human or prediction.')
    for key in ('boundary_uncertainty_px', 'mesh_uncertainty_m'):
        v = float(result[key])
        if not math.isfinite(v) or v < 0:
            raise ValueError('Uncertainty must be finite and nonnegative.')
        result[key] = v
    if result['boundary_uncertainty_px'] <= 0:
        raise ValueError('A positive annotation boundary uncertainty is required.')
    n = result['prediction_min_independent_views']
    if isinstance(n, bool) or int(n) != n or n < MINIMUM_PREDICTION_SUPPORT_VIEWS:
        raise ValueError('Prediction merging needs at least three independent evidence views.')
    result['prediction_min_independent_views'] = int(n)
    fraction = float(result['containment_minimum_fraction'])
    if not math.isfinite(fraction) or not .5 < fraction <= 1.:
        raise ValueError('Containment fraction must be greater than one half and at most one.')
    result['containment_minimum_fraction'] = fraction
    return result


def polygons(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    return [p for part in getattr(geometry, 'geoms', []) for p in polygons(part)]


class SurfaceFootprints:
    """Exact polygon-on-triangle footprints, with original-image boundary cores.

    Cores erode the IMAGE annotation, not each mesh triangle. Thus mesh
    tessellation does not erase the core or create artificial contact gaps.
    """
    def __init__(self, records, labels, cameras, mesh, policy=None,
                 tolerance_px=SURFACE_ASSOCIATION_DEFAULT_TOLERANCE_PX, maximum_depth=SURFACE_ASSOCIATION_DEFAULT_MAXIMUM_DEPTH, edge_precision=SURFACE_ASSOCIATION_DEFAULT_EDGE_PRECISION):
        self.records = {r['label']['region_id']: r for r in records}
        self.labels, self.cameras, self.mesh = labels, cameras, mesh
        self.policy = policy_config(policy)
        self.clip_options = dict(tolerance_px=tolerance_px, maximum_depth=maximum_depth,
                                 edge_precision=edge_precision)
        self.cache, self.faces, self.core_labels, self.uncertainties = {}, {}, {}, {}
        self.edge_support = {}

    def frame(self, face):
        if face not in self.faces:
            ids = np.asarray(self.mesh.faces[face], dtype=int)
            tri = np.asarray(self.mesh.positions[ids], dtype=float) + self.mesh.origin_world
            first, second = tri[1]-tri[0], tri[2]-tri[0]
            length = np.linalg.norm(first)
            normal = np.cross(first, second)
            area2 = np.linalg.norm(normal)
            if length <= SURFACE_ASSOCIATION_FRAME_LENGTH_THRESHOLD or area2 <= SURFACE_ASSOCIATION_FRAME_AREA2_THRESHOLD:
                raise ValueError('Degenerate painted mesh triangle.')
            u, n = first/length, normal/area2
            v = np.cross(n, u)
            xy = np.array([[0., 0.], [length, 0.], [np.dot(second, u), np.dot(second, v)]])
            self.faces[face] = (ids, tri, xy)
        return self.faces[face]

    def camera(self, rid):
        return self.cameras[self.labels[rid].source_camera_id.casefold()]

    def _labels(self, rid, core):
        label = self.labels[rid]
        if not core:
            return [label]
        if rid not in self.core_labels:
            shapes = polygons(make_valid(Polygon(label.pixel_vertices)).buffer(-self.policy['boundary_uncertainty_px']))
            self.core_labels[rid] = [replace(label, pixel_vertices=tuple(p.exterior.coords)[:-1],
                normalized_vertices=tuple((x/label.image_width, y/label.image_height) for x, y in list(p.exterior.coords)[:-1])) for p in shapes]
        return self.core_labels[rid]

    def footprint(self, rid, face, core=SURFACE_ASSOCIATION_DEFAULT_CORE):
        key = (rid, int(face), core)
        if key not in self.cache:
            ids, tri, xy = self.frame(int(face))
            if int(face) in self.records[rid].get('surface_completion', {}).get('added_face_ids', []):
                # Completed patches were proved to lie wholly inside the source
                # polygon. Forward containment also works for edge-on facets.
                full = Polygon(xy)
                if not core:
                    self.cache[key] = full
                    self.edge_support[key] = {tuple(sorted((int(ids[a]), int(ids[b])))): [(0., 1.)]
                                              for a, b in ((0, 1), (1, 2), (2, 0))}
                    return full
                from source_completion import face_inside_region
                region = Polygon(self.labels[rid].pixel_vertices).buffer(-self.policy['boundary_uncertainty_px']-self.clip_options['tolerance_px'])
                if face_inside_region(tri, self.camera(rid), region, self.clip_options):
                    self.cache[key] = full
                    return full
            parts = []
            edge_parts = defaultdict(list)
            for label in self._labels(rid, core):
                for fragment in clip_face_to_label(triangle_world=tri, vertex_ids=tuple(map(int, ids)),
                        face_id=int(face), camera=self.camera(rid), label=label, **self.clip_options):
                    bary = np.asarray(fragment.barycentric_vertices, dtype=float)
                    parts.append(Polygon(bary @ xy))
                    # The clipper already canonicalizes vertices on mesh edges.
                    # Preserve that topology BEFORE bary @ xy introduces roundoff:
                    # exact Cartesian polygon/line intersection can otherwise turn
                    # a shared painted edge into empty or point-only contact.
                    following = np.roll(bary, -1, axis=0)
                    for opposite in range(3):
                        ends = sorted((i for i in range(3) if i != opposite), key=lambda i: ids[i])
                        edge = (int(ids[ends[0]]), int(ids[ends[1]]))
                        on_edge = (bary[:, opposite] == 0.) & (following[:, opposite] == 0.)
                        for a, b in zip(bary[on_edge, ends[1]], following[on_edge, ends[1]]):
                            lo, hi = max(0., min(a, b)), min(1., max(a, b))
                            if hi > lo:
                                edge_parts[edge].append((float(lo), float(hi)))
            support = {}
            for edge, intervals in edge_parts.items():
                merged = []
                for lo, hi in sorted(intervals):
                    if merged and lo <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
                    else:
                        merged.append((lo, hi))
                support[edge] = merged
            # Rebuild alongside the footprint so existing cache invalidation also
            # invalidates contact after a source/completion change. No dilation.
            self.edge_support[key] = support
            self.cache[key] = make_valid(union_all(parts)) if parts else Polygon()
        return self.cache[key]

    def uncertainty(self, rid, face):
        key = (rid, face)
        if key not in self.uncertainties:
            from annotation_reprojection.camera import project_world_physical
            ids, tri, xy = self.frame(face)
            center = tri.mean(axis=0)
            u = (tri[1]-tri[0])/np.linalg.norm(tri[1]-tri[0])
            n = np.cross(tri[1]-tri[0], tri[2]-tri[0]); n /= np.linalg.norm(n)
            v = np.cross(n, u)
            h = max(SURFACE_ASSOCIATION_PARAM_UNCERTAINTY_H, np.linalg.norm(tri[1]-tri[0])*SURFACE_ASSOCIATION_PARAM_UNCERTAINTY_H_2)
            sample = np.array([center-h*u, center+h*u, center-h*v, center+h*v])
            pixels, depth = project_world_physical(sample, self.camera(rid))
            jac = np.column_stack(((pixels[1]-pixels[0])/(2*h), (pixels[3]-pixels[2])/(2*h)))
            if not np.all(np.isfinite(jac)) or np.any(depth <= 0):
                value = math.inf
            else:
                singular = np.linalg.svd(jac, compute_uv=False)[-1]
                value = self.policy['boundary_uncertainty_px']/singular if singular > SURFACE_ASSOCIATION_UNCERTAINTY_SINGULAR_THRESHOLD else math.inf
                value += self.policy['mesh_uncertainty_m']
            self.uncertainties[key] = float(value)
        return self.uncertainties[key]

    def edge_shape(self, rid, face, edge, expand=EDGE_SHAPE_DEFAULT_EXPANSION_M):
        ids, tri, xy = self.frame(face)
        indices = [list(ids).index(v) for v in edge]
        region = self.footprint(rid, face)
        if not expand:
            canonical = tuple(sorted(map(int, edge)))
            intervals = self.edge_support[(rid, int(face), False)].get(canonical, [])
            if tuple(edge) != canonical:
                intervals = [(1. - hi, 1. - lo) for lo, hi in reversed(intervals)]
            vertices = np.asarray(self.mesh.positions[list(edge)], dtype=float)
            return list(intervals), float(np.linalg.norm(vertices[1] - vertices[0]))
        line = LineString(xy[indices])
        if expand and math.isfinite(expand):
            region = region.buffer(expand)
        contact = region.intersection(line)
        length = line.length
        def intervals(g):
            if g.is_empty: return []
            if g.geom_type in ('LineString', 'LinearRing'):
                t = [line.project(Point(c))/length for c in g.coords]
                return [(min(t), max(t))]
            return [p for part in getattr(g, 'geoms', []) for p in intervals(part)]
        return intervals(contact), length

    def contact(self, a, fa, b, fb, edge, expanded=SURFACE_ASSOCIATION_DEFAULT_EXPANDED):
        ua, ub = self.uncertainty(a, fa), self.uncertainty(b, fb)
        if expanded and not all(map(math.isfinite, (ua, ub))): return 0.
        ia, length = self.edge_shape(a, fa, edge, ua if expanded else 0.)
        ib, _ = self.edge_shape(b, fb, edge, ub if expanded else 0.)
        return sum(max(0., min(y, v)-max(x, u))*length for x, y in ia for u, v in ib)

    def union_geometry(self, members):
        by_face = defaultdict(list)
        for rid in members:
            for face in self.records[rid].get('accepted_face_ids', []):
                by_face[int(face)].append(self.footprint(rid, int(face)))
        vertices, area = [], 0.
        for face, parts in sorted(by_face.items()):
            region = make_valid(union_all(parts)); area += float(region.area)
            _, tri, xy = self.frame(face)
            # A 2-D affine map to this exact original triangle; holes survive CDT.
            inverse = np.linalg.inv(np.column_stack((xy[1], xy[2])))
            for shape in polygons(region):
                for triangle in constrained_delaunay_triangles(shape).geoms:
                    points = np.asarray(triangle.exterior.coords)[:3]
                    coefficients = points @ inverse.T
                    world = tri[0] + coefficients[:, :1]*(tri[1]-tri[0]) + coefficients[:, 1:]*(tri[2]-tri[0])
                    vertices.extend(world.reshape(-1).tolist())
        return {'vertices': vertices, 'surfaceAreaM2': area}


def _components(ids, edges, cannot=()):
    parent = {x:x for x in sorted(ids)}; members = {x:{x} for x in parent}
    blocks = {frozenset(p) for p in cannot}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    blocked = []
    for a, b in edges:
        ga, gb = find(a), find(b)
        if ga == gb: continue
        if any(frozenset((x,y)) in blocks for x in members[ga] for y in members[gb]):
            blocked.append([a,b]); continue
        low, high = sorted((ga,gb)); parent[high] = low
        members[low] |= members.pop(high)
    return {x:find(x) for x in parent}, blocked


def _source_review_for_link(record, support_faces):
    """Scope a source warning to the retained evidence for this identity link.

    A quarantined, disconnected fragment still needs source review. It cannot
    invalidate strong overlap on the retained sheet when the guard has complete
    refined evidence and a positive interior anchor. Unknown or incomplete
    guard reports stay conservative; no excluded surface is restored here.
    """
    guard = record.get('source_guard', {})
    if not guard.get('requires_review'):
        return None
    support = set(map(int, support_faces))
    quarantined = set(map(int, guard.get('quarantined_face_ids', [])))
    components = guard.get('components', [])
    retained = [c for c in components if c.get('action') == 'retained']
    anchored = any(math.isfinite(float(c.get('interior_weight', 0.))) and
                   float(c.get('interior_weight', 0.)) > 0. for c in retained)
    if guard.get('schema') != 'labell3d.source-boundary-guard.v1':
        reason = 'unscoped_source_review'
    elif guard.get('historical_refined_components_missing') is not False:
        reason = 'historical_refined_evidence_missing'
    elif not anchored:
        reason = 'retained_surface_has_no_interior_anchor'
    elif not any(c.get('action') == 'quarantined_for_review' for c in components) or not quarantined:
        reason = 'source_review_not_explained_by_quarantined_fragments'
    elif not support:
        reason = 'no_strong_retained_link_support'
    elif support & quarantined:
        reason = 'link_uses_quarantined_surface'
    else:
        reason = 'review_confined_to_quarantined_surface'
    return {'region_id': record['label']['region_id'], 'requires_source_review': True,
            'blocks_identity': reason != 'review_confined_to_quarantined_surface',
            'reason': reason, 'link_support_face_ids': sorted(support)}


def _completion_identity_faces(record, mesh):
    """Previously observed faces usable for identity, never restored for rendering.

    Completion can discard painted islands on the same guarded mesh sheet. A
    second authored view may identify such an island. Detached sheets, guard
    quarantine and faces without measured first-hit interior support are excluded.
    """
    completion = record.get('surface_completion', {})
    guard = record.get('source_guard', {})
    if (completion.get('schema') != 'labell3d.enclosed-source-surface.v1' or
            guard.get('schema') != 'labell3d.source-boundary-guard.v1' or
            guard.get('historical_refined_components_missing') is not False):
        return set()
    removed = set(map(int, completion.get('removed_face_ids', [])))
    if not removed:
        return set()
    kept = set(map(int, record.get('accepted_face_ids', [])))
    added = set(map(int, completion.get('added_face_ids', [])))
    quarantine = set(map(int, guard.get('quarantined_face_ids', [])))
    observed = ((kept - added) | removed) - quarantine
    edges = defaultdict(set)
    for face in observed:
        a,b,c = map(int, mesh.faces[face])
        for edge in ((a,b),(b,c),(c,a)):
            edges[tuple(sorted(edge))].add(face)
    adjacency = defaultdict(set)
    for owners in edges.values():
        if len(owners) == 2:
            a,b = owners; adjacency[a].add(b); adjacency[b].add(a)
    reached = observed & kept; stack = list(reached)
    while stack:
        for other in adjacency[stack.pop()] - reached:
            reached.add(other); stack.append(other)
    support = record.get('face_support', {})
    return {face for face in removed & reached
            if support.get(str(face), {}).get('pixels', 0) > 0
            and support.get(str(face), {}).get('interior_weight', 0.) > 0.}


def _containment_links(fp, labels, mesh, policy, by_face, relations):
    """Recover cross-view, near-complete containment lost only during completion."""
    if policy['mode'] != 'human':
        return
    existing = {frozenset((r['first_region_id'],r['second_region_id'])):r for r in relations}
    fraction = policy['containment_minimum_fraction']
    for container in sorted(fp.records):
        extra = _completion_identity_faces(fp.records[container], mesh)
        if not extra:
            continue
        container_faces = set(fp.records[container].get('accepted_face_ids', [])) | extra
        candidates = set().union(*(by_face.get(f, set()) for f in extra)) - {container}
        for contained in sorted(candidates):
            pair = frozenset((container,contained));previous = existing.get(pair)
            if previous and previous['status'] == 'strong':
                continue
            if (labels[container].class_id != labels[contained].class_id or
                    labels[container].source_camera_id.casefold() == labels[contained].source_camera_id.casefold()):
                continue
            smaller = set(fp.records[contained].get('accepted_face_ids', []))
            area = sum(fp.footprint(contained,f).area for f in smaller)
            core_area = sum(fp.footprint(contained,f,True).area for f in smaller)
            if min(area,core_area) <= SURFACE_ASSOCIATION_ASSOCIATE_CORE_OVERLAP_THRESHOLD:
                continue
            if area > sum(fp.footprint(container,f).area for f in container_faces):
                continue
            overlap = core_overlap = 0.;support = set()
            for face in smaller & container_faces:
                overlap += fp.footprint(container,face).intersection(fp.footprint(contained,face)).area
                core = fp.footprint(container,face,True).intersection(fp.footprint(contained,face,True)).area
                core_overlap += core
                if core > SURFACE_ASSOCIATION_ASSOCIATE_CORE_OVERLAP_THRESHOLD:
                    support.add(face)
            if min(overlap/area,core_overlap/core_area) < fraction or not support & extra:
                continue
            reviews = [value for rid in (container,contained)
                       if (value := _source_review_for_link(fp.records[rid],support)) is not None]
            if any(value['blocks_identity'] for value in reviews):
                continue
            a,b = sorted(pair)
            row = dict(first_region_id=a,second_region_id=b,overlap_area_m2=float(overlap),
                core_overlap_area_m2=float(core_overlap),contact_length_m=0.,contact_uncertainty_m=0.,
                status='strong',accepted_alias=True,reason_codes=['cross_view_containment_on_guarded_surface'],
                source_mapping_reviews=reviews,support_basis='observed_guarded_surface_before_completion',
                containment=dict(container_region_id=container,contained_region_id=contained,
                    surface_fraction=float(overlap/area),core_fraction=float(core_overlap/core_area),
                    minimum_fraction=fraction,identity_only_face_ids=sorted(support & extra),
                    rendered_geometry_modified=False))
            if previous:
                row['accepted_surface_overlap_area_m2'] = previous['overlap_area_m2']
                relations.remove(previous)
            relations.append(row);existing[pair]=row


def associate(records, labels, cameras, mesh, policy=None, cannot_link=(), footprints=None):
    policy = policy_config(policy); fp = footprints or SurfaceFootprints(records, labels, cameras, mesh, policy)
    ids = sorted(fp.records); by_face, by_edge = defaultdict(set), defaultdict(list)
    for rid in ids:
        for face in fp.records[rid].get('accepted_face_ids', []):
            face = int(face)
            if fp.footprint(rid, face).is_empty: continue
            by_face[face].add(rid)
            vertices = list(map(int, mesh.faces[face]))
            for k in range(3): by_edge[tuple(sorted((vertices[k], vertices[(k+1)%3])))].append((rid,face))
    candidates = defaultdict(lambda: {'faces':set(), 'edges':set()})
    for face, owners in by_face.items():
        for pair in combinations(sorted(owners),2): candidates[pair]['faces'].add(face)
    for edge, owners in by_edge.items():
        for (a, fa), (b, fb) in combinations(sorted(set(owners)),2):
            if a == b or fa == fb: continue
            if a > b: a,b,fa,fb=b,a,fb,fa
            candidates[(a,b)]['edges'].add((fa,fb,edge))
    relations = []
    for (a,b), data in sorted(candidates.items()):
        overlap = core_overlap = contact = uncertain_contact = 0.; required_contact = 0.; near = False
        support_faces = {a:set(), b:set()}
        for face in data['faces']:
            pa,pb = fp.footprint(a,face),fp.footprint(b,face)
            overlap += pa.intersection(pb).area
            core = fp.footprint(a,face,True).intersection(fp.footprint(b,face,True)).area
            core_overlap += core
            if core > SURFACE_ASSOCIATION_ASSOCIATE_CORE_OVERLAP_THRESHOLD:
                support_faces[a].add(face); support_faces[b].add(face)
            u = fp.uncertainty(a,face)+fp.uncertainty(b,face)
            near |= math.isfinite(u) and pa.distance(pb) <= u
        strong_contact = False
        for fa,fb,edge in data['edges']:
            actual = fp.contact(a,fa,b,fb,edge)
            allowance = fp.uncertainty(a,fa)+fp.uncertainty(b,fb)
            contact += actual
            expanded = fp.contact(a,fa,b,fb,edge,True); uncertain_contact += expanded
            if actual > max(allowance,SURFACE_ASSOCIATION_ASSOCIATE_ACTUAL_THRESHOLD):
                supported = not fp.footprint(a,fa,True).is_empty and not fp.footprint(b,fb,True).is_empty
                strong_contact |= supported
                if supported:
                    support_faces[a].add(fa); support_faces[b].add(fb)
            if actual: required_contact = max(required_contact, allowance)
        plausible = overlap > SURFACE_ASSOCIATION_ASSOCIATE_OVERLAP_THRESHOLD or contact > SURFACE_ASSOCIATION_ASSOCIATE_CONTACT_THRESHOLD or uncertain_contact > SURFACE_ASSOCIATION_ASSOCIATE_UNCERTAIN_CONTACT_THRESHOLD or near
        if not plausible: continue
        reasons=[]; same_class=labels[a].class_id==labels[b].class_id
        reviews = [value for r in (a,b)
                   if (value := _source_review_for_link(fp.records[r],support_faces[r])) is not None]
        risk=any(value['blocks_identity'] for value in reviews)
        strong = same_class and not risk and (core_overlap > SURFACE_ASSOCIATION_ASSOCIATE_CORE_OVERLAP_THRESHOLD or strong_contact)
        if not same_class: reasons.append('different_class')
        elif risk: reasons.append('source_mapping_needs_review')
        elif core_overlap>SURFACE_ASSOCIATION_ASSOCIATE_CORE_OVERLAP_THRESHOLD: reasons.append('overlap_of_annotation_interiors')
        elif strong_contact: reasons.append('supported_continuation_across_mesh_edge')
        else: reasons.append('boundary_contact_or_gap_within_uncertainty')
        if reviews and not risk: reasons.append('source_review_isolated_from_link_support')
        relations.append({'first_region_id':a,'second_region_id':b,'overlap_area_m2':float(overlap),
            'core_overlap_area_m2':float(core_overlap),'contact_length_m':float(contact),
            'contact_uncertainty_m':float(required_contact) if math.isfinite(required_contact) else None,
            'status':'strong' if strong else 'conflict' if not same_class else 'review',
            'reason_codes':reasons,'accepted_alias':strong,'source_mapping_reviews':reviews})
    _containment_links(fp,labels,mesh,policy,by_face,relations)
    if policy['mode']=='prediction':
        geometric={frozenset((r['first_region_id'],r['second_region_id'])) for r in relations if r['status']=='strong'}
        def independent(rid):
            provenance=fp.records[rid].get('association_provenance',{})
            # A camera ID alone does not establish independence; copied/reprojected
            # masks and adjacent frames must not invent extra supporting views.
            if provenance.get('derived_from'): return None
            return provenance.get('independent_view_id') if isinstance(provenance.get('independent_view_id'),str) else None
        for row in relations:
            if row['status']!='strong': continue
            a,b=row['first_region_id'],row['second_region_id']
            support_ids=[r for r in ids if independent(r) and (r in (a,b) or (frozenset((a,r)) in geometric and frozenset((b,r)) in geometric))]
            support={independent(r) for r in support_ids}
            cameras_supported={labels[r].source_camera_id.casefold() for r in support_ids}
            row['independent_support_views']=sorted(support)
            if min(len(support),len(cameras_supported))<policy['prediction_min_independent_views']:
                row.update(status='review',accepted_alias=False)
                row['reason_codes'].append('insufficient_independent_prediction_consensus')
    strong=sorted((r for r in relations if r['status']=='strong'),key=lambda r:(-r['core_overlap_area_m2'],-r['contact_length_m'],r['first_region_id'],r['second_region_id']))
    aliases,blocked=_components(ids,[(r['first_region_id'],r['second_region_id']) for r in strong],cannot_link)
    for row in relations:
        if [row['first_region_id'],row['second_region_id']] in blocked:
            row.update(status='conflict',accepted_alias=False);row['reason_codes'].append('human_cannot_link_constraint')
    safety,_=_components(ids,[(r['first_region_id'],r['second_region_id']) for r in relations])
    def grouped(mapping):
        out=defaultdict(list)
        for source,gid in mapping.items():out[gid].append(source)
        return dict(out)
    return {'schema_version':SCHEMA,'rule':'surface continuity with uncertainty; constrained transitive strong links',
            'source_review_policy':SOURCE_REVIEW_POLICY,
            'source_review_region_ids':[rid for rid in ids if fp.records[rid].get('source_guard',{}).get('requires_review')],
            'policy':policy,'aliases':aliases,'groups':grouped(aliases),'relations':relations,
            'leakage_families':grouped(safety),'requires_review':sum(r['status']=='review' for r in relations),
            'limitations':['Uncertainty defaults require calibration on development bridges.',
                           'No automatic link across disconnected mesh sheets.',
                           'Missing or unlabelled views are not negative evidence.']}
