from __future__ import annotations

from collections import defaultdict

from shapely.geometry import Polygon

from .models import SurfacePaintFragment

# Module parameters. Explicit configuration overrides take precedence.
SURFACE_UNION_DEFAULT_AREA_TOLERANCE = 1e-12



class _UnionFind:
    def __init__(self, values: set[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def join(self, first: str, second: str) -> None:
        a, b = self.find(first), self.find(second)
        if a == b:
            return
        canonical, other = sorted((a, b))
        self.parent[other] = canonical


def exact_surface_overlap_aliases(
    fragments: tuple[SurfacePaintFragment, ...], *, area_tolerance: float = SURFACE_UNION_DEFAULT_AREA_TOLERANCE
) -> dict[str, str]:
    """Groups same-class regions only when triangle-local painted areas overlap.

    Shared proxy faces, edges, proximity, and geodesic distance have no effect.
    """

    region_ids = {fragment.region_id for fragment in fragments}
    union = _UnionFind(region_ids)
    by_face: dict[int, list[SurfacePaintFragment]] = defaultdict(list)
    for fragment in fragments:
        by_face[fragment.face_id].append(fragment)
    for face_fragments in by_face.values():
        polygons = [
            Polygon([(vertex[0], vertex[1]) for vertex in fragment.barycentric_vertices])
            for fragment in face_fragments
        ]
        for first in range(len(face_fragments)):
            for second in range(first + 1, len(face_fragments)):
                a, b = face_fragments[first], face_fragments[second]
                if a.class_id != b.class_id or a.region_id == b.region_id:
                    continue
                if not polygons[first].bounds or not polygons[second].bounds:
                    continue
                overlap = polygons[first].intersection(polygons[second]).area
                if overlap > area_tolerance:
                    union.join(a.region_id, b.region_id)
    return {region_id: union.find(region_id) for region_id in sorted(region_ids)}

