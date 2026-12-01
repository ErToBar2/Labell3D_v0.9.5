from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from .camera import (
    camera_ray_directions,
    maximum_valid_normalized_radius,
    project_world,
    world_to_camera,
)
from .models import Camera, PolygonLabel, SurfacePaintFragment

# Sampling and execution defaults.
SURFACE_PAINT_PARAM_NEEDS_SUBDIVISION_SAMPLING_SCHEDULE = (0.25, 0.5, 0.75)


# Module parameters. Explicit configuration overrides take precedence.
SURFACE_PAINT_DEFAULT_TOLERANCE_PX = 0.25
SURFACE_PAINT_DEFAULT_MAXIMUM_DEPTH = 6
SURFACE_PAINT_DEFAULT_PRECISION = 12
SURFACE_PAINT_DEFAULT_EPSILON = 1e-09
SURFACE_PAINT_DEFAULT_EDGE_PRECISION = 12
SURFACE_PAINT_POINT_LINE_DISTANCE_LENGTH_THRESHOLD = 1e-12
SURFACE_PAINT_PERSPECTIVE_BARYCENTRIC_ABS_DENOMINATOR_THRESHOLD = 1e-12
SURFACE_PAINT_RAY_TRIANGLE_PLANE_BARYCENTRIC_ABS_DENOMINATOR_THRESHOLD = 1e-12
SURFACE_PAINT_RAY_TRIANGLE_PLANE_BARYCENTRIC_ABS_DETERMINANT_THRESHOLD = 1e-20
SURFACE_PAINT_CANONICALIZE_ON_EDGES_LEN_ZERO_THRESHOLD = 2
SURFACE_PAINT_TRIANGULATE_FRAGMENT_COUNT_THRESHOLD = 3
SURFACE_PAINT_CLIP_FACE_TO_LABEL_CAMERA_TRIANGLE_2_THRESHOLD = 1e-09
SURFACE_PAINT_NEEDS_SUBDIVISION_FLOAT_NP_LINALG_NORM_ACTUAL_0_APPROXIMATION_THRESHOLD = 0.5
SURFACE_PAINT_POLYGON_PARTS_GEOMETRY_AREA_THRESHOLD = 1e-09
SURFACE_PAINT_CLIP_FACE_TO_LABEL_PROJECTED_POLYGON_AREA_THRESHOLD = 1e-09
SURFACE_PAINT_CLIP_FACE_TO_LABEL_LEN_SCREEN_VERTICES_THRESHOLD = 3
SURFACE_PAINT_ORIGIN_INSIDE_TRIANGLE_VALUE_THRESHOLD = 1e-12
SURFACE_PAINT_EDGE_REACHES_DOMAIN_DENOMINATOR_THRESHOLD = 1e-20
SURFACE_PAINT_CLIP_FACE_TO_LABEL_FRAGMENT_CAMERA_2_THRESHOLD = 1e-09
SURFACE_PAINT_CLIP_FACE_TO_LABEL_MAXIMUM_ERROR_THRESHOLD = 1e-06
SURFACE_PAINT_CLIP_FACE_TO_LABEL_NP_ABS_APPROXIMATE_ORIGINAL_THRESHOLD = 1e-09
SURFACE_PAINT_DEFAULT_KEY = 12



class SurfacePaintError(RuntimeError):
    pass


@dataclass(frozen=True)
class _SubTriangle:
    barycentric: np.ndarray


def _origin_inside_triangle(points: np.ndarray) -> bool:
    """Whether the normalized-image origin lies in a 2D triangle."""

    triangle = np.asarray(points, dtype=np.float64).reshape(3, 2)
    signs = []
    for index in range(3):
        first = triangle[index]
        second = triangle[(index+1) % 3]
        edge = second-first
        signs.append(float(edge[0]*(-first[1])-edge[1]*(-first[0])))
    return all(value >= -SURFACE_PAINT_ORIGIN_INSIDE_TRIANGLE_VALUE_THRESHOLD for value in signs) or all(value <= SURFACE_PAINT_ORIGIN_INSIDE_TRIANGLE_VALUE_THRESHOLD for value in signs)


def _point_line_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < SURFACE_PAINT_POINT_LINE_DISTANCE_LENGTH_THRESHOLD:
        return float(np.linalg.norm(point - start))
    offset = point - start
    cross_2d = direction[0] * offset[1] - direction[1] * offset[0]
    return abs(float(cross_2d)) / length


def _needs_subdivision(
    triangle_world: np.ndarray,
    barycentric: np.ndarray,
    camera: Camera,
    tolerance_px: float,
) -> bool:
    world = barycentric @ triangle_world
    projected, depth = project_world(world, camera)
    if np.any(depth <= 0) or not np.all(np.isfinite(projected)):
        return False
    samples = [np.asarray((1.0 / 3, 1.0 / 3, 1.0 / 3))]
    for first, second in ((0, 1), (1, 2), (2, 0)):
        for fraction in SURFACE_PAINT_PARAM_NEEDS_SUBDIVISION_SAMPLING_SCHEDULE:
            sample = np.zeros(3, dtype=np.float64)
            sample[first] = 1.0 - fraction
            sample[second] = fraction
            samples.append(sample)
    for local_barycentric in samples:
        sample_barycentric = local_barycentric @ barycentric
        sample_world = sample_barycentric @ triangle_world
        actual, sample_depth = project_world(sample_world[None, :], camera)
        if sample_depth[0] <= 0:
            continue
        # A planar pinhole projection is projective rather than affine. These
        # are the screen-space weights implied by the exact 3D barycentrics.
        screen_weights = local_barycentric * depth
        screen_weights /= screen_weights.sum()
        approximation = screen_weights @ projected
        if float(np.linalg.norm(actual[0] - approximation)) > tolerance_px * SURFACE_PAINT_NEEDS_SUBDIVISION_FLOAT_NP_LINALG_NORM_ACTUAL_0_APPROXIMATION_THRESHOLD:
            return True
    return False


def _subdivide(barycentric: np.ndarray) -> tuple[np.ndarray, ...]:
    a, b, c = barycentric
    ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
    return (
        np.asarray((a, ab, ca)),
        np.asarray((ab, b, bc)),
        np.asarray((ca, bc, c)),
        np.asarray((ab, bc, ca)),
    )


def adaptive_subtriangles(
    triangle_world: np.ndarray,
    camera: Camera,
    *,
    tolerance_px: float = SURFACE_PAINT_DEFAULT_TOLERANCE_PX,
    maximum_depth: int = SURFACE_PAINT_DEFAULT_MAXIMUM_DEPTH,
) -> tuple[_SubTriangle, ...]:
    pending: list[tuple[np.ndarray, int]] = [(np.eye(3, dtype=np.float64), 0)]
    output: list[_SubTriangle] = []
    while pending:
        barycentric, depth = pending.pop()
        if depth < maximum_depth and _needs_subdivision(
            triangle_world, barycentric, camera, tolerance_px
        ):
            pending.extend((child, depth + 1) for child in reversed(_subdivide(barycentric)))
        else:
            output.append(_SubTriangle(barycentric=barycentric))
    return tuple(output)


def _screen_barycentric(point: np.ndarray, projected_triangle: np.ndarray) -> np.ndarray:
    matrix = np.vstack((projected_triangle.T, np.ones(3)))
    rhs = np.asarray((point[0], point[1], 1.0))
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as exc:
        raise SurfacePaintError("projected triangle is degenerate") from exc


def _perspective_barycentric(
    screen_weights: np.ndarray, camera_depths: np.ndarray
) -> np.ndarray:
    weighted = screen_weights / camera_depths
    denominator = float(weighted.sum())
    if abs(denominator) < SURFACE_PAINT_PERSPECTIVE_BARYCENTRIC_ABS_DENOMINATOR_THRESHOLD:
        raise SurfacePaintError("invalid perspective barycentric denominator")
    return weighted / denominator


def _ray_triangle_plane_barycentric(
    screen_point: np.ndarray,
    triangle_world: np.ndarray,
    camera: Camera,
    approximate_barycentric: np.ndarray,
) -> np.ndarray:
    approximate_world = approximate_barycentric @ triangle_world
    approximate_camera = world_to_camera(approximate_world[None, :], camera)[0]
    if approximate_camera[2] <= 0:
        raise SurfacePaintError("approximate painted point is behind the source camera")
    initial = approximate_camera[:2] / approximate_camera[2]
    ray = camera_ray_directions(
        screen_point[None, :], camera, initial_undistorted=initial[None, :]
    )[0]
    first, second, third = triangle_world
    normal = np.cross(second - first, third - first)
    denominator = float(np.dot(normal, ray))
    if abs(denominator) < SURFACE_PAINT_RAY_TRIANGLE_PLANE_BARYCENTRIC_ABS_DENOMINATOR_THRESHOLD:
        raise SurfacePaintError("screen ray is parallel to painted triangle")
    distance = float(np.dot(normal, first - camera.center_world) / denominator)
    world = camera.center_world + distance * ray
    edge_first = second - first
    edge_second = third - first
    relative = world - first
    d00 = float(np.dot(edge_first, edge_first))
    d01 = float(np.dot(edge_first, edge_second))
    d11 = float(np.dot(edge_second, edge_second))
    d20 = float(np.dot(relative, edge_first))
    d21 = float(np.dot(relative, edge_second))
    determinant = d00*d11 - d01*d01
    if abs(determinant) < SURFACE_PAINT_RAY_TRIANGLE_PLANE_BARYCENTRIC_ABS_DETERMINANT_THRESHOLD:
        raise SurfacePaintError("world triangle is degenerate")
    second_weight = (d11*d20 - d01*d21) / determinant
    third_weight = (d00*d21 - d01*d20) / determinant
    return np.asarray((1.0-second_weight-third_weight, second_weight, third_weight))


def _polygon_parts(geometry: object) -> Iterable[Polygon]:
    if isinstance(geometry, Polygon):
        if not geometry.is_empty and geometry.area > SURFACE_PAINT_POLYGON_PARTS_GEOMETRY_AREA_THRESHOLD:
            yield geometry
    elif isinstance(geometry, (MultiPolygon, GeometryCollection)):
        for child in geometry.geoms:
            yield from _polygon_parts(child)


def _canonicalize_on_edges(
    barycentric: np.ndarray,
    vertex_ids: tuple[int, int, int],
    *,
    precision: int = SURFACE_PAINT_DEFAULT_PRECISION,
    epsilon: float = SURFACE_PAINT_DEFAULT_EPSILON,
) -> tuple[np.ndarray, str | None]:
    value = np.asarray(barycentric, dtype=np.float64).copy()
    value[np.abs(value) < epsilon] = 0.0
    value[np.abs(value - 1.0) < epsilon] = 1.0
    zero = np.flatnonzero(value == 0.0)
    if len(zero) >= SURFACE_PAINT_CANONICALIZE_ON_EDGES_LEN_ZERO_THRESHOLD:
        vertex_index = int(np.argmax(value))
        canonical = np.zeros(3)
        canonical[vertex_index] = 1.0
        return canonical, f"v:{vertex_ids[vertex_index]}"
    if len(zero) == 1:
        opposite = int(zero[0])
        edge_indices = [index for index in range(3) if index != opposite]
        first, second = edge_indices
        first_id, second_id = vertex_ids[first], vertex_ids[second]
        total = value[first] + value[second]
        if total <= 0:
            return value, None
        weight_second = float(value[second] / total)
        if first_id > second_id:
            first, second = second, first
            first_id, second_id = second_id, first_id
            weight_second = 1.0 - weight_second
        t = round(weight_second, precision)
        canonical = np.zeros(3)
        canonical[first] = 1.0 - t
        canonical[second] = t
        return canonical, f"e:{first_id}:{second_id}:{t:.{precision}f}"
    value /= value.sum()
    return value, None


def clip_face_to_label(
    *,
    triangle_world: np.ndarray,
    vertex_ids: tuple[int, int, int],
    face_id: int,
    camera: Camera,
    label: PolygonLabel,
    tolerance_px: float = SURFACE_PAINT_DEFAULT_TOLERANCE_PX,
    maximum_depth: int = SURFACE_PAINT_DEFAULT_MAXIMUM_DEPTH,
    edge_precision: int = SURFACE_PAINT_DEFAULT_EDGE_PRECISION,
) -> tuple[SurfacePaintFragment, ...]:
    triangle = np.asarray(triangle_world, dtype=np.float64).reshape(3, 3)
    camera_triangle = world_to_camera(triangle, camera)
    if np.all(camera_triangle[:, 2] > SURFACE_PAINT_CLIP_FACE_TO_LABEL_CAMERA_TRIANGLE_2_THRESHOLD):
        normalized_triangle = camera_triangle[:, :2]/camera_triangle[:, 2, None]
        radius = maximum_valid_normalized_radius(camera)
        vertex_inside = np.any(np.linalg.norm(normalized_triangle, axis=1) <= radius)

        def edge_reaches_domain(first: np.ndarray, second: np.ndarray) -> bool:
            delta = second-first
            denominator = float(np.dot(delta, delta))
            parameter = 0.0 if denominator <= SURFACE_PAINT_EDGE_REACHES_DOMAIN_DENOMINATOR_THRESHOLD else float(
                np.clip(-np.dot(first, delta)/denominator, 0.0, 1.0)
            )
            return float(np.linalg.norm(first+parameter*delta)) <= radius

        crosses_domain = vertex_inside or _origin_inside_triangle(normalized_triangle) or any(
            edge_reaches_domain(normalized_triangle[first], normalized_triangle[second])
            for first, second in ((0, 1), (1, 2), (2, 0))
        )
        if not crosses_domain:
            # This triangle exists only on a folded outer root of the Brown
            # polynomial and cannot be reached by a physical source-image ray.
            return ()
    source_polygon = Polygon(label.pixel_vertices)
    fragments: list[SurfacePaintFragment] = []
    for subtriangle in adaptive_subtriangles(
        triangle, camera, tolerance_px=tolerance_px, maximum_depth=maximum_depth
    ):
        world = subtriangle.barycentric @ triangle
        projected, depths = project_world(world, camera)
        if np.any(depths <= 0) or not np.all(np.isfinite(projected)):
            continue
        projected_polygon = Polygon(projected)
        if projected_polygon.is_empty or projected_polygon.area <= SURFACE_PAINT_CLIP_FACE_TO_LABEL_PROJECTED_POLYGON_AREA_THRESHOLD:
            continue
        intersection = projected_polygon.intersection(source_polygon)
        for part in _polygon_parts(intersection):
            screen_vertices = np.asarray(part.exterior.coords[:-1], dtype=np.float64)
            if len(screen_vertices) < SURFACE_PAINT_CLIP_FACE_TO_LABEL_LEN_SCREEN_VERTICES_THRESHOLD:
                continue
            original_barycentric: list[tuple[float, float, float]] = []
            edge_keys: list[str | None] = []
            roundtrip_errors: list[float] = []
            maximum_error_diagnostics: tuple[list[float], list[float], list[float], list[float]] | None = None
            for screen_vertex in screen_vertices:
                screen_weights = _screen_barycentric(screen_vertex, projected)
                local_bary = _perspective_barycentric(screen_weights, depths)
                approximate_original = local_bary @ subtriangle.barycentric
                original = _ray_triangle_plane_barycentric(
                    screen_vertex, triangle, camera, approximate_original
                )
                ray_original = original.copy()
                # A point created on an adaptively linearized original mesh
                # edge must remain on that exact shared edge. The subdivision
                # error bounds the small screen displacement introduced here.
                face_edge_coordinates = np.flatnonzero(np.abs(approximate_original) < SURFACE_PAINT_CLIP_FACE_TO_LABEL_NP_ABS_APPROXIMATE_ORIGINAL_THRESHOLD)
                if len(face_edge_coordinates):
                    # A chord on a distortion-curved *mesh edge* has no exact
                    # ray/edge intersection. Preserve the adaptively bounded
                    # edge parameter instead of intersecting the chord ray at
                    # a different location on a nearly grazing plane.
                    original = approximate_original.copy()
                else:
                    original /= original.sum()
                original, edge_key = _canonicalize_on_edges(
                    original, vertex_ids, precision=edge_precision
                )
                world_vertex = original @ triangle
                roundtrip, _ = project_world(world_vertex[None, :], camera)
                roundtrip_error = float(np.linalg.norm(roundtrip[0] - screen_vertex))
                roundtrip_errors.append(roundtrip_error)
                if roundtrip_error >= max(roundtrip_errors):
                    maximum_error_diagnostics = (
                        screen_vertex.tolist(), ray_original.tolist(),
                        approximate_original.tolist(), original.tolist(),
                    )
                original_barycentric.append(tuple(float(value) for value in original))
                edge_keys.append(edge_key)
            fragment_world = np.asarray(original_barycentric, dtype=np.float64) @ triangle
            fragment_camera = world_to_camera(fragment_world, camera)
            if np.any(fragment_camera[:, 2] <= SURFACE_PAINT_CLIP_FACE_TO_LABEL_FRAGMENT_CAMERA_2_THRESHOLD):
                continue
            fragment_normalized = fragment_camera[:, :2]/fragment_camera[:, 2, None]
            if np.any(
                np.linalg.norm(fragment_normalized, axis=1)
                > maximum_valid_normalized_radius(camera)
            ):
                # The seeded Brown inverse can converge to an outer polynomial
                # root with excellent pixel round-trip error.  Such a root is
                # not a physical sensor ray and must never become source paint.
                continue
            maximum_error = max(roundtrip_errors, default=0.0)
            if maximum_error > tolerance_px + SURFACE_PAINT_CLIP_FACE_TO_LABEL_MAXIMUM_ERROR_THRESHOLD:
                diagnostics = maximum_error_diagnostics or ([], [], [], [])
                raise SurfacePaintError(
                    f"face {face_id} source round-trip error {maximum_error:.6f}px "
                    f"exceeds {tolerance_px}px; screen={diagnostics[0]}; "
                    f"ray_barycentric={diagnostics[1]}; "
                    f"approximate_barycentric={diagnostics[2]}; "
                    f"stored_barycentric={diagnostics[3]}"
                )
            fragments.append(
                SurfacePaintFragment(
                    region_id=label.region_id,
                    class_id=label.class_id,
                    face_id=face_id,
                    vertex_ids=vertex_ids,
                    barycentric_vertices=tuple(original_barycentric),
                    roundtrip_max_error_px=maximum_error,
                    source_line_sha256=label.source_line_sha256,
                    edge_keys=tuple(edge_keys),
                )
            )
    fragments.sort(
        key=lambda item: (
            item.face_id,
            tuple(round(value, SURFACE_PAINT_DEFAULT_KEY) for vertex in item.barycentric_vertices for value in vertex),
        )
    )
    return tuple(fragments)


def fragment_world_vertices(fragment: SurfacePaintFragment, triangle_world: np.ndarray) -> np.ndarray:
    barycentric = np.asarray(fragment.barycentric_vertices, dtype=np.float64)
    return barycentric @ np.asarray(triangle_world, dtype=np.float64)


def triangulate_fragment(fragment: SurfacePaintFragment) -> tuple[tuple[int, int, int], ...]:
    count = len(fragment.barycentric_vertices)
    if count < SURFACE_PAINT_TRIANGULATE_FRAGMENT_COUNT_THRESHOLD:
        return ()
    return tuple((0, index, index + 1) for index in range(1, count - 1))
