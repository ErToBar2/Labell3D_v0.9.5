from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np
from shapely import intersection, make_valid, union_all
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from .mesh_cache import MeshCache
from .models import Camera, PolygonLabel
from .surface_paint import clip_face_to_label

# Module parameters. Explicit configuration overrides take precedence.
MINIMUM_POSITIVE_OVERLAP_AREA = 1e-12
IMPLICIT_UNION_DEFAULT_TOLERANCE_PX = 0.25
IMPLICIT_UNION_DEFAULT_MAXIMUM_DEPTH = 8
IMPLICIT_UNION_DEFAULT_EDGE_PRECISION = 12
IMPLICIT_UNION_DEFAULT_MINIMUM_SMALLER_COVERAGE = 0.95
IMPLICIT_UNION_DEFAULT_MINIMUM_LARGER_COVERAGE = 0.7



_BARYCENTRIC_PRECISION_GRID = 1e-12


def _polygon_parts(geometry: object) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [geometry] if not geometry.is_empty and geometry.area > 0.0 else []
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        result: list[Polygon] = []
        for item in geometry.geoms:
            result.extend(_polygon_parts(item))
        return result
    return []


def _valid_polygonal_coverage(polygons: list[Polygon]) -> object:
    """Return deterministic polygonal coverage from numerically fragile clips.

    Fragment coordinates are barycentric and already rounded to 12 decimals.
    Validity repair therefore operates on that same grid and cannot expand paint
    beyond the numeric precision used by the exact clipper.
    """
    parts: list[Polygon] = []
    for polygon in polygons:
        repaired = polygon if polygon.is_valid else make_valid(polygon)
        parts.extend(_polygon_parts(repaired))
    if not parts:
        return Polygon()
    try:
        return union_all(parts, grid_size=_BARYCENTRIC_PRECISION_GRID)
    except GEOSException:
        # A second make-valid after grid noding handles rare side-location
        # conflicts at shared triangle edges without accepting mere contact.
        repaired_parts: list[Polygon] = []
        for part in parts:
            repaired_parts.extend(_polygon_parts(make_valid(part)))
        return union_all(repaired_parts, grid_size=_BARYCENTRIC_PRECISION_GRID)


def _positive_overlap(first: object, second: object) -> bool:
    try:
        overlap = intersection(
            first, second, grid_size=_BARYCENTRIC_PRECISION_GRID  # type: ignore[arg-type]
        )
    except GEOSException:
        first = _valid_polygonal_coverage(_polygon_parts(make_valid(first)))
        second = _valid_polygonal_coverage(_polygon_parts(make_valid(second)))
        overlap = intersection(
            first, second, grid_size=_BARYCENTRIC_PRECISION_GRID  # type: ignore[arg-type]
        )
    return bool(overlap.area > MINIMUM_POSITIVE_OVERLAP_AREA)


def _overlap_area(first: object, second: object) -> float:
    try:
        overlap = intersection(
            first, second, grid_size=_BARYCENTRIC_PRECISION_GRID  # type: ignore[arg-type]
        )
    except GEOSException:
        first = _valid_polygonal_coverage(_polygon_parts(make_valid(first)))
        second = _valid_polygonal_coverage(_polygon_parts(make_valid(second)))
        overlap = intersection(
            first, second, grid_size=_BARYCENTRIC_PRECISION_GRID  # type: ignore[arg-type]
        )
    return float(max(0.0, overlap.area))


def exact_implicit_overlap_aliases(
    records: list[dict[str, Any]],
    labels: dict[str, PolygonLabel],
    cameras: dict[str, Camera],
    mesh: MeshCache,
    *,
    tolerance_px: float = IMPLICIT_UNION_DEFAULT_TOLERANCE_PX,
    maximum_depth: int = IMPLICIT_UNION_DEFAULT_MAXIMUM_DEPTH,
    edge_precision: int = IMPLICIT_UNION_DEFAULT_EDGE_PRECISION,
) -> dict[str, str]:
    """Merge only positive triangle-local paint intersections.

    Coverage is materialized transiently only for faces shared by at least two
    observations; ordinary implicit evidence never creates surface fragments.
    """
    region_ids = sorted(record["label"]["region_id"] for record in records)
    parent = {region_id: region_id for region_id in region_ids}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(first: str, second: str) -> None:
        a, b = find(first), find(second)
        if a == b:
            return
        low, high = sorted((a, b))
        parent[high] = low

    by_face: dict[int, list[str]] = defaultdict(list)
    for record in records:
        region_id = record["label"]["region_id"]
        for face_id in record.get("accepted_face_ids", []):
            by_face[int(face_id)].append(region_id)
    coverage_cache: dict[tuple[str, int], object] = {}

    def coverage(region_id: str, face_id: int) -> object:
        key = (region_id, face_id)
        existing = coverage_cache.get(key)
        if existing is not None:
            return existing
        label = labels[region_id]
        camera = cameras[label.source_camera_id.casefold()]
        vertex_ids = tuple(int(value) for value in mesh.faces[face_id])
        triangle = np.asarray(mesh.positions[list(vertex_ids)], dtype=np.float64) + mesh.origin_world
        fragments = clip_face_to_label(
            triangle_world=triangle,
            vertex_ids=vertex_ids,
            face_id=face_id,
            camera=camera,
            label=label,
            tolerance_px=tolerance_px,
            maximum_depth=maximum_depth,
            edge_precision=edge_precision,
        )
        polygons = [
            Polygon([(vertex[0], vertex[1]) for vertex in fragment.barycentric_vertices])
            for fragment in fragments
        ]
        value = _valid_polygonal_coverage(polygons)
        coverage_cache[key] = value
        return value

    for face_id, values in sorted(by_face.items()):
        unique = sorted(set(values))
        for first, second in combinations(unique, 2):
            first_geometry = coverage(first, face_id)
            second_geometry = coverage(second, face_id)
            if _positive_overlap(first_geometry, second_geometry):
                union(first, second)
    groups: dict[str, list[str]] = defaultdict(list)
    for region_id in region_ids:
        groups[find(region_id)].append(region_id)
    aliases: dict[str, str] = {}
    for members in groups.values():
        canonical = min(members)
        for member in members:
            aliases[member] = canonical
    return aliases


def hardened_exact_implicit_overlap_aliases(
    records: list[dict[str, Any]],
    labels: dict[str, PolygonLabel],
    cameras: dict[str, Camera],
    mesh: MeshCache,
    *,
    minimum_smaller_coverage: float = IMPLICIT_UNION_DEFAULT_MINIMUM_SMALLER_COVERAGE,
    minimum_larger_coverage: float = IMPLICIT_UNION_DEFAULT_MINIMUM_LARGER_COVERAGE,
    tolerance_px: float = IMPLICIT_UNION_DEFAULT_TOLERANCE_PX,
    maximum_depth: int = IMPLICIT_UNION_DEFAULT_MAXIMUM_DEPTH,
    edge_precision: int = IMPLICIT_UNION_DEFAULT_EDGE_PRECISION,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Return non-transitive aliases backed by material exact surface overlap.

    The former alias contract joined observations after any positive overlap on
    one source triangle.  A small contaminated extension could consequently be
    propagated through a whole transitive group.  This variant measures the
    physical overlap over all painted faces and forms complete-link groups: a
    new member must satisfy the coverage gate against every existing member.
    """
    if not 0.0 <= minimum_larger_coverage <= minimum_smaller_coverage <= 1.0:
        raise ValueError("invalid exact-overlap coverage thresholds")
    record_map = {record["label"]["region_id"]: record for record in records}
    region_ids = sorted(record_map)
    by_face: dict[int, list[str]] = defaultdict(list)
    for region_id, record in record_map.items():
        for face_id in record.get("accepted_face_ids", []):
            by_face[int(face_id)].append(region_id)

    coverage_cache: dict[tuple[str, int], object] = {}
    face_scale_cache: dict[int, float] = {}

    def face_scale(face_id: int) -> float:
        existing = face_scale_cache.get(face_id)
        if existing is not None:
            return existing
        vertex_ids = tuple(int(value) for value in mesh.faces[face_id])
        triangle = np.asarray(mesh.positions[list(vertex_ids)], dtype=np.float64)
        physical_area = 0.5 * float(
            np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]))
        )
        # The (b0,b1) barycentric reference triangle has area 0.5.
        value = 2.0 * physical_area
        face_scale_cache[face_id] = value
        return value

    def coverage(region_id: str, face_id: int) -> object:
        key = (region_id, face_id)
        existing = coverage_cache.get(key)
        if existing is not None:
            return existing
        label = labels[region_id]
        camera = cameras[label.source_camera_id.casefold()]
        vertex_ids = tuple(int(value) for value in mesh.faces[face_id])
        triangle = np.asarray(mesh.positions[list(vertex_ids)], dtype=np.float64) + mesh.origin_world
        fragments = clip_face_to_label(
            triangle_world=triangle,
            vertex_ids=vertex_ids,
            face_id=face_id,
            camera=camera,
            label=label,
            tolerance_px=tolerance_px,
            maximum_depth=maximum_depth,
            edge_precision=edge_precision,
        )
        polygons = [
            Polygon([(vertex[0], vertex[1]) for vertex in fragment.barycentric_vertices])
            for fragment in fragments
        ]
        value = _valid_polygonal_coverage(polygons)
        coverage_cache[key] = value
        return value

    candidate_pairs = sorted(
        {
            pair
            for values in by_face.values()
            for pair in combinations(sorted(set(values)), 2)
        }
    )
    involved = {value for pair in candidate_pairs for value in pair}
    total_area: dict[str, float] = {}
    for region_id in sorted(involved):
        total_area[region_id] = sum(
            float(coverage(region_id, int(face_id)).area) * face_scale(int(face_id))
            for face_id in record_map[region_id].get("accepted_face_ids", [])
        )

    qualified: set[tuple[str, str]] = set()
    diagnostics: list[dict[str, Any]] = []
    for first, second in candidate_pairs:
        shared_faces = sorted(
            set(map(int, record_map[first].get("accepted_face_ids", [])))
            & set(map(int, record_map[second].get("accepted_face_ids", [])))
        )
        overlap_area = sum(
            _overlap_area(coverage(first, face_id), coverage(second, face_id))
            * face_scale(face_id)
            for face_id in shared_faces
        )
        smaller = min(total_area[first], total_area[second])
        larger = max(total_area[first], total_area[second])
        smaller_coverage = overlap_area / smaller if smaller > 0.0 else 0.0
        larger_coverage = overlap_area / larger if larger > 0.0 else 0.0
        accepted = bool(
            overlap_area > MINIMUM_POSITIVE_OVERLAP_AREA
            and smaller_coverage >= minimum_smaller_coverage
            and larger_coverage >= minimum_larger_coverage
        )
        if accepted:
            qualified.add((first, second))
        diagnostics.append(
            {
                "first_region_id": first,
                "second_region_id": second,
                "overlap_area_m2": overlap_area,
                "first_area_m2": total_area[first],
                "second_area_m2": total_area[second],
                "smaller_coverage": smaller_coverage,
                "larger_coverage": larger_coverage,
                "accepted_alias": accepted,
            }
        )

    groups: list[list[str]] = []
    for region_id in region_ids:
        destination = next(
            (
                group
                for group in groups
                if all(tuple(sorted((region_id, member))) in qualified for member in group)
            ),
            None,
        )
        if destination is None:
            groups.append([region_id])
        else:
            destination.append(region_id)
    aliases: dict[str, str] = {}
    for members in groups:
        canonical = min(members)
        for member in members:
            aliases[member] = canonical
    return aliases, diagnostics
