from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import box as shapely_box
from shapely import contains_xy, union_all
from shapely.geometry import MultiPolygon, Polygon

# Sampling and execution defaults.
VECTORIZATION_PARAM_VECTORIZE_MASK_P3_INTEGER_LIMIT = 64


# Sampling and execution defaults.
VECTORIZATION_PARAM_VECTORIZE_MASK_SAMPLING_SCHEDULE = (3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25, 0.0)
VECTORIZATION_PARAM_VECTORIZE_MASK_P3_P3_COMPARISON_MODE = 'binary_occupancy'
VECTORIZATION_PARAM_VECTORIZE_MASK_P3_SAMPLING_SCHEDULE = (8.0, 6.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5)
VECTORIZATION_PARAM_SOFT_IOU_NUMERICAL_CONTROL = 1e-12


# Module parameters. Explicit configuration overrides take precedence.
VECTORIZATION_DEFAULT_MINIMUM_IOU = 0.95
VECTORIZATION_DEFAULT_MAXIMUM_REPAIR_HOLE_PIXELS = 0
VECTORIZATION_DEFAULT_MAXIMUM_REPAIR_HOLE_FRACTION = 0.0
VECTORIZATION_DEFAULT_MAXIMUM_REMOVE_ISLAND_PIXELS = 4
VECTORIZATION_DEFAULT_MAXIMUM_REMOVE_ISLAND_FRACTION = 0.01
VECTORIZATION_DEFAULT_MAXIMUM_VERTICES = 512
VECTORIZATION_DEFAULT_ALLOW_EXACT_CELL_FALLBACK = True
VECTORIZATION_VECTORIZE_MASK_PADDING_SETTING = 3
VECTORIZATION_DEFAULT_SOFT_P3_COVERAGE = False
VECTORIZATION_DEFAULT_STRIDE_PX = 8
VECTORIZATION_DEFAULT_PREFER_QUADRILATERAL = False
VECTORIZATION_DEFAULT_MINIMUM_P3_IOU = 0.995
VECTORIZATION_DEFAULT_MINIMUM_NATIVE_IOU = 0.95
VECTORIZATION_DEFAULT_MAXIMUM_BOUNDARY_P95_PX = 8.0
VECTORIZATION_DEFAULT_MAXIMUM_VERTICES_2 = 64
VECTORIZATION_DEFAULT_QUADRILATERAL_MINIMUM_P3_IOU = 0.98
VECTORIZATION_DEFAULT_QUADRILATERAL_MINIMUM_NATIVE_PRECISION = 0.9
VECTORIZATION_DEFAULT_QUADRILATERAL_MINIMUM_NATIVE_RECALL = 0.9
VECTORIZATION_DEFAULT_MAXIMUM_REPAIR_HOLE_FRACTION_2 = 0.02
VECTORIZATION_DEFAULT_MAXIMUM_REMOVE_ISLAND_PIXELS_2 = 64
VECTORIZATION_DEFAULT_ALLOW_HOLE_REPAIR = True
VECTORIZATION_REMOVE_BOUNDED_ISLANDS_COUNT_THRESHOLD = 2
VECTORIZATION_P3_OCCUPANCY_POOLED_THRESHOLD = 0.25
VECTORIZATION_DEFAULT_CONNECTIVITY = 4
VECTORIZATION_BOUNDARY_P95_TO_SECOND_SETTING = 5
VECTORIZATION_BOUNDARY_P95_TO_FIRST_SETTING = 5
VECTORIZATION_BOUNDARY_P95_QUANTILE_SETTING = 0.95
VECTORIZATION_GREEDY_P3_VERTEX_PRUNE_LEN_SELECTED_THRESHOLD = 512
VECTORIZATION_PIXEL_CELL_POLYGON_GEOMETRY_SETTING = 1e-06
VECTORIZATION_DEFAULT_JOIN_STYLE = 2
VECTORIZATION_GREEDY_P3_VERTEX_PRUNE_LEN_SELECTED_THRESHOLD_2 = 4
VECTORIZATION_VECTORIZE_MASK_P3_LEN_ITEM_0_THRESHOLD = 4
VECTORIZATION_VECTORIZE_MASK_P3_VERTICES_SETTING = 2
VECTORIZATION_VECTORIZE_MASK_SIMPLIFIED_SETTING = 2



@dataclass(frozen=True)
class VectorizedComponent:
    pixel_vertices: tuple[tuple[float, float], ...]
    normalized_vertices: tuple[tuple[float, float], ...]
    raster_iou: float
    tolerance_px: float
    has_holes: bool
    source_island_pixels: int
    removed_island_pixels: int
    source_hole_pixels: int
    repaired_hole_pixels: int
    p3_raster_iou: float = 0.0
    native_precision: float = 0.0
    native_recall: float = 0.0
    boundary_p95_px: float = 0.0
    vectorization_method: str = "native_raster_rdp"


def _raster_iou(mask: np.ndarray, vertices: np.ndarray) -> float:
    candidate = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(candidate, [np.rint(vertices).astype(np.int32)], 1)
    candidate_mask = candidate.astype(bool)
    intersection = int(np.count_nonzero(candidate_mask & mask))
    union = int(np.count_nonzero(candidate_mask | mask))
    return intersection / max(1, union)


def _valid_vertices(vertices: np.ndarray) -> bool:
    if len(vertices) < 3 or not np.all(np.isfinite(vertices)):
        return False
    polygon = Polygon(vertices)
    return bool(polygon.is_valid and not polygon.is_empty and polygon.area > 0)


def _repair_bounded_holes(
    mask: np.ndarray,
    *,
    maximum_pixels: int,
    maximum_fraction: float,
) -> tuple[np.ndarray, int, int]:
    values = np.asarray(mask, dtype=np.bool_)
    inverse = (~values).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=VECTORIZATION_DEFAULT_CONNECTIVITY)
    holes: list[tuple[int, int]] = []
    height, width = values.shape
    for component_id in range(1, count):
        x = int(stats[component_id, cv2.CC_STAT_LEFT])
        y = int(stats[component_id, cv2.CC_STAT_TOP])
        component_width = int(stats[component_id, cv2.CC_STAT_WIDTH])
        component_height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        if x == 0 or y == 0 or x + component_width == width or y + component_height == height:
            continue
        holes.append((component_id, int(stats[component_id, cv2.CC_STAT_AREA])))
    source_hole_pixels = sum(area for _, area in holes)
    if not holes or maximum_pixels <= 0 or maximum_fraction <= 0.0:
        return values.copy(), source_hole_pixels, 0
    repairable = [(component_id, area) for component_id, area in holes if area <= maximum_pixels]
    repair_pixels = sum(area for _, area in repairable)
    if (
        repair_pixels > maximum_pixels
        or repair_pixels / max(1, int(np.count_nonzero(values))) > maximum_fraction
    ):
        return values.copy(), source_hole_pixels, 0
    repaired = values.copy()
    for component_id, _ in repairable:
        repaired[labels == component_id] = True
    return repaired, source_hole_pixels, repair_pixels


def _remove_bounded_islands(
    mask: np.ndarray,
    *,
    maximum_island_pixels: int,
    maximum_removed_fraction: float,
) -> tuple[np.ndarray, int, int]:
    values = np.asarray(mask, dtype=np.bool_)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        values.astype(np.uint8), connectivity=VECTORIZATION_DEFAULT_CONNECTIVITY
    )
    if count <= VECTORIZATION_REMOVE_BOUNDED_ISLANDS_COUNT_THRESHOLD:
        return values.copy(), 0, 0
    areas = {
        component_id: int(stats[component_id, cv2.CC_STAT_AREA])
        for component_id in range(1, count)
    }
    largest = max(areas, key=lambda component_id: (areas[component_id], -component_id))
    islands = [
        (component_id, area)
        for component_id, area in areas.items()
        if component_id != largest
    ]
    source_island_pixels = sum(area for _, area in islands)
    removable = [
        (component_id, area)
        for component_id, area in islands
        if area <= maximum_island_pixels
    ]
    removed_pixels = sum(area for _, area in removable)
    if removed_pixels / max(1, int(np.count_nonzero(values))) > maximum_removed_fraction:
        return values.copy(), source_island_pixels, 0
    repaired = values.copy()
    for component_id, _ in removable:
        repaired[labels == component_id] = False
    return repaired, source_island_pixels, removed_pixels


def _polygon_raster_iou(mask: np.ndarray, polygon: Polygon) -> float:
    minimum_x, minimum_y, maximum_x, maximum_y = polygon.bounds
    x0 = max(0, int(np.floor(minimum_x)))
    y0 = max(0, int(np.floor(minimum_y)))
    x1 = min(mask.shape[1], int(np.ceil(maximum_x)))
    y1 = min(mask.shape[0], int(np.ceil(maximum_y)))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    x_values = np.arange(x0, x1, dtype=np.float64) + 0.5
    y_values = np.arange(y0, y1, dtype=np.float64) + 0.5
    xx, yy = np.meshgrid(x_values, y_values)
    candidate = contains_xy(polygon, xx, yy)
    source = np.asarray(mask[y0:y1, x0:x1], dtype=np.bool_)
    intersection = int(np.count_nonzero(candidate & source))
    candidate_pixels = int(np.count_nonzero(candidate))
    source_pixels = int(np.count_nonzero(mask))
    union = source_pixels + candidate_pixels - intersection
    return intersection / max(1, union)


def _pixel_cell_polygon(mask: np.ndarray) -> Polygon | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    cells = [
        shapely_box(float(x), float(y), float(x + 1), float(y + 1))
        for y, x in zip(ys, xs, strict=True)
    ]
    geometry = union_all(cells)
    if isinstance(geometry, MultiPolygon):
        # Eight-connected diagonal pinches are not one representable YOLO
        # polygon. A microscopic deterministic bridge is safe only if it
        # actually resolves the point contact into one valid polygon.
        geometry = geometry.buffer(VECTORIZATION_PIXEL_CELL_POLYGON_GEOMETRY_SETTING, join_style=VECTORIZATION_DEFAULT_JOIN_STYLE).buffer(-VECTORIZATION_PIXEL_CELL_POLYGON_GEOMETRY_SETTING, join_style=VECTORIZATION_DEFAULT_JOIN_STYLE)
    return geometry if isinstance(geometry, Polygon) and geometry.is_valid else None


def vectorize_mask(
    mask: np.ndarray,
    *,
    minimum_iou: float = VECTORIZATION_DEFAULT_MINIMUM_IOU,
    maximum_repair_hole_pixels: int = VECTORIZATION_DEFAULT_MAXIMUM_REPAIR_HOLE_PIXELS,
    maximum_repair_hole_fraction: float = VECTORIZATION_DEFAULT_MAXIMUM_REPAIR_HOLE_FRACTION,
    maximum_remove_island_pixels: int = VECTORIZATION_DEFAULT_MAXIMUM_REMOVE_ISLAND_PIXELS,
    maximum_remove_island_fraction: float = VECTORIZATION_DEFAULT_MAXIMUM_REMOVE_ISLAND_FRACTION,
    maximum_vertices: int = VECTORIZATION_DEFAULT_MAXIMUM_VERTICES,
    allow_exact_cell_fallback: bool = VECTORIZATION_DEFAULT_ALLOW_EXACT_CELL_FALLBACK,
) -> VectorizedComponent:
    """Return a deterministic smoothed exterior for one visible mask component.

    The lossless RLE remains authoritative. This representation removes pixel
    stair-steps for portable polygon-label inspection and export.
    """
    values = np.asarray(mask, dtype=np.bool_)
    if values.ndim != 2 or not np.any(values):
        raise ValueError("cannot vectorize an empty or non-2D mask")
    height, width = values.shape
    islands_repaired, source_island_pixels, removed_island_pixels = _remove_bounded_islands(
        values,
        maximum_island_pixels=maximum_remove_island_pixels,
        maximum_removed_fraction=maximum_remove_island_fraction,
    )
    repaired, source_hole_pixels, repaired_hole_pixels = _repair_bounded_holes(
        islands_repaired,
        maximum_pixels=maximum_repair_hole_pixels,
        maximum_fraction=maximum_repair_hole_fraction,
    )
    ys, xs = np.nonzero(repaired)
    padding = VECTORIZATION_VECTORIZE_MASK_PADDING_SETTING
    x0, x1 = max(0, int(xs.min()) - padding), min(width, int(xs.max()) + padding + 1)
    y0, y1 = max(0, int(ys.min()) - padding), min(height, int(ys.max()) + padding + 1)
    roi = repaired[y0:y1, x0:x1].astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("subpixel contour extraction failed")
    hierarchy_values = hierarchy[0] if hierarchy is not None else np.empty((0, 4), dtype=int)
    exterior_indices = [
        index for index in range(len(contours))
        if not len(hierarchy_values) or int(hierarchy_values[index][3]) < 0
    ]
    exterior_index = max(exterior_indices, key=lambda index: abs(cv2.contourArea(contours[index])))
    has_holes = bool(
        len(hierarchy_values) and int(hierarchy_values[exterior_index][2]) >= 0
    )
    contour = contours[exterior_index].reshape(-1, 2).astype(np.float64)
    contour[:, 0] += x0
    contour[:, 1] += y0

    best: tuple[np.ndarray, float, float] | None = None
    best_fidelity: tuple[np.ndarray, float, float] | None = None
    for tolerance in VECTORIZATION_PARAM_VECTORIZE_MASK_SAMPLING_SCHEDULE:
        if tolerance:
            simplified = cv2.approxPolyDP(
                contour.reshape(-1, 1, VECTORIZATION_VECTORIZE_MASK_SIMPLIFIED_SETTING).astype(np.float32),
                epsilon=tolerance,
                closed=True,
            ).reshape(-1, 2).astype(np.float64)
        else:
            simplified = contour
        if len(simplified) > maximum_vertices or not _valid_vertices(simplified):
            continue
        iou = _raster_iou(values, simplified)
        if best_fidelity is None or iou > best_fidelity[1]:
            best_fidelity = (simplified, iou, tolerance)
        if iou >= minimum_iou:
            best = (simplified, iou, tolerance)
            break
    if best is None and allow_exact_cell_fallback:
        exact_polygon = _pixel_cell_polygon(repaired)
        if exact_polygon is not None:
            has_holes = bool(exact_polygon.interiors)
            for tolerance in VECTORIZATION_PARAM_VECTORIZE_MASK_SAMPLING_SCHEDULE:
                polygon = (
                    exact_polygon.simplify(tolerance, preserve_topology=True)
                    if tolerance
                    else exact_polygon
                )
                if not isinstance(polygon, Polygon) or not polygon.is_valid:
                    continue
                simplified = np.asarray(polygon.exterior.coords[:-1], dtype=np.float64)
                if len(simplified) > maximum_vertices or not _valid_vertices(simplified):
                    continue
                iou = _polygon_raster_iou(values, Polygon(simplified))
                if best_fidelity is None or iou > best_fidelity[1]:
                    best_fidelity = (simplified, iou, tolerance)
                if iou >= minimum_iou:
                    best = (simplified, iou, tolerance)
                    break
    if best is None:
        achieved = best_fidelity[1] if best_fidelity is not None else 0.0
        raise ValueError(
            f"no simple polygon met raster fidelity {minimum_iou:.3f}; achieved {achieved:.3f}"
        )

    vertices, iou, tolerance = best
    signed_area = 0.5 * float(
        np.sum(
            vertices[:, 0] * np.roll(vertices[:, 1], -1)
            - np.roll(vertices[:, 0], -1) * vertices[:, 1]
        )
    )
    if signed_area < 0:
        vertices = vertices[::-1]
    start = min(range(len(vertices)), key=lambda index: (vertices[index, 1], vertices[index, 0]))
    vertices = np.roll(vertices, -start, axis=0)
    vertices[:, 0] = np.clip(vertices[:, 0], 0.0, float(width))
    vertices[:, 1] = np.clip(vertices[:, 1], 0.0, float(height))
    normalized = np.column_stack((vertices[:, 0] / width, vertices[:, 1] / height))
    return VectorizedComponent(
        pixel_vertices=tuple((float(x), float(y)) for x, y in vertices),
        normalized_vertices=tuple((float(x), float(y)) for x, y in normalized),
        raster_iou=float(iou),
        tolerance_px=float(tolerance),
        has_holes=has_holes,
        source_island_pixels=source_island_pixels,
        removed_island_pixels=removed_island_pixels,
        source_hole_pixels=source_hole_pixels,
        repaired_hole_pixels=repaired_hole_pixels,
    )


def _p3_occupancy(mask: np.ndarray, stride: int) -> np.ndarray:
    values = np.asarray(mask, dtype=np.float32)
    height = int(np.ceil(values.shape[0] / stride)) * stride
    width = int(np.ceil(values.shape[1] / stride)) * stride
    padded = np.pad(values, ((0, height-values.shape[0]), (0, width-values.shape[1])))
    pooled = padded.reshape(height//stride, stride, width//stride, stride).mean(axis=(1, 3))
    return pooled >= VECTORIZATION_P3_OCCUPANCY_POOLED_THRESHOLD


def _raster_fidelity(mask: np.ndarray, vertices: np.ndarray) -> tuple[float, float, float]:
    candidate = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(candidate, [np.rint(vertices).astype(np.int32)], 1)
    candidate_mask = candidate.astype(bool)
    intersection = int(np.count_nonzero(candidate_mask & mask))
    candidate_pixels = int(np.count_nonzero(candidate_mask))
    source_pixels = int(np.count_nonzero(mask))
    union = candidate_pixels + source_pixels - intersection
    return (
        intersection / max(1, union),
        intersection / max(1, candidate_pixels),
        intersection / max(1, source_pixels),
    )


def _binary_iou(first: np.ndarray, second: np.ndarray) -> float:
    first_mask = np.asarray(first, dtype=bool)
    second_mask = np.asarray(second, dtype=bool)
    intersection = int(np.count_nonzero(first_mask & second_mask))
    union = int(np.count_nonzero(first_mask | second_mask))
    return intersection / max(1, union)


def _p3_coverage(mask: np.ndarray, stride_px: int) -> np.ndarray:
    """Return fractional foreground coverage for every feature-map cell.

    Binary "any pixel" occupancy makes one raster stair at a cell boundary as
    important as a fully covered feature cell.  Fractional coverage matches
    antialiased stride pooling and permits smooth polygons while the native
    mask fidelity gate still protects the physical annotation.
    """
    values = np.asarray(mask, dtype=np.float64)
    height, width = values.shape
    rows = (height + stride_px - 1) // stride_px
    columns = (width + stride_px - 1) // stride_px
    padded = np.pad(
        values,
        ((0, rows * stride_px - height), (0, columns * stride_px - width)),
        mode="constant",
    )
    return padded.reshape(rows, stride_px, columns, stride_px).mean(axis=(1, 3))


def _soft_iou(first: np.ndarray, second: np.ndarray) -> float:
    first_values = np.asarray(first, dtype=np.float64)
    second_values = np.asarray(second, dtype=np.float64)
    intersection = float(np.minimum(first_values, second_values).sum())
    union = float(np.maximum(first_values, second_values).sum())
    return intersection / max(union, VECTORIZATION_PARAM_SOFT_IOU_NUMERICAL_CONTROL)


def _boundary_p95(mask: np.ndarray, vertices: np.ndarray) -> float:
    candidate = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(candidate, [np.rint(vertices).astype(np.int32)], 1)
    kernel = np.ones((3, 3), np.uint8)
    first = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
    second = cv2.morphologyEx(candidate, cv2.MORPH_GRADIENT, kernel).astype(bool)
    if not first.any() or not second.any():
        return float("inf")
    to_second = cv2.distanceTransform((~second).astype(np.uint8), cv2.DIST_L2, VECTORIZATION_BOUNDARY_P95_TO_SECOND_SETTING)[first]
    to_first = cv2.distanceTransform((~first).astype(np.uint8), cv2.DIST_L2, VECTORIZATION_BOUNDARY_P95_TO_FIRST_SETTING)[second]
    distances = np.concatenate((to_second, to_first)).astype(np.float64)
    return float(np.quantile(distances, VECTORIZATION_BOUNDARY_P95_QUANTILE_SETTING))


def _greedy_p3_vertex_prune(
    mask: np.ndarray,
    source_p3: np.ndarray,
    vertices: np.ndarray,
    *,
    stride_px: int,
    maximum_vertices: int,
    soft_p3_coverage: bool = VECTORIZATION_DEFAULT_SOFT_P3_COVERAGE,
) -> np.ndarray | None:
    """Remove raster-stair vertices while preserving feature-grid coverage.

    A fixed RDP epsilon can jump directly from too many vertices to a polygon
    that loses several P3 boundary cells.  Starting from the first
    high-fidelity contour, remove the locally least-important vertices and
    choose each removal by its resulting P3/native overlap.  The bounded
    shortlist keeps this deterministic fallback inexpensive while avoiding a
    relaxation of any fidelity gate.
    """
    selected = np.asarray(vertices, dtype=np.float64).copy()
    if len(selected) <= maximum_vertices:
        return selected if _valid_vertices(selected) else None
    if len(selected) > max(VECTORIZATION_GREEDY_P3_VERTEX_PRUNE_LEN_SELECTED_THRESHOLD_2 * maximum_vertices, VECTORIZATION_GREEDY_P3_VERTEX_PRUNE_LEN_SELECTED_THRESHOLD):
        return None
    while len(selected) > maximum_vertices:
        local_importance: list[tuple[float, int]] = []
        for index in range(len(selected)):
            previous = selected[index - 1]
            current = selected[index]
            following = selected[(index + 1) % len(selected)]
            first = current - previous
            second = following - current
            cross = abs(float(first[0] * second[1] - first[1] * second[0]))
            local_importance.append((cross, index))
        best: tuple[tuple[float, float, int], int, np.ndarray] | None = None
        for _, index in sorted(local_importance)[: min(32, len(selected))]:
            candidate_vertices = np.delete(selected, index, axis=0)
            if not _valid_vertices(candidate_vertices):
                continue
            candidate = np.zeros(mask.shape, dtype=np.uint8)
            cv2.fillPoly(candidate, [np.rint(candidate_vertices).astype(np.int32)], 1)
            candidate_mask = candidate.astype(bool)
            candidate_p3 = (
                _p3_coverage(candidate_mask, stride_px)
                if soft_p3_coverage
                else _p3_occupancy(candidate_mask, stride_px)
            )
            p3_iou = (
                _soft_iou(source_p3, candidate_p3)
                if soft_p3_coverage
                else _binary_iou(source_p3, candidate_p3)
            )
            native_iou = _binary_iou(mask, candidate_mask)
            score = (p3_iou, native_iou, -index)
            if best is None or score > best[0]:
                best = (score, index, candidate_vertices)
        if best is None:
            return None
        selected = best[2]
    return selected


def vectorize_mask_p3(
    mask: np.ndarray,
    *,
    stride_px: int = VECTORIZATION_DEFAULT_STRIDE_PX,
    prefer_quadrilateral: bool = VECTORIZATION_DEFAULT_PREFER_QUADRILATERAL,
    minimum_p3_iou: float = VECTORIZATION_DEFAULT_MINIMUM_P3_IOU,
    minimum_native_iou: float = VECTORIZATION_DEFAULT_MINIMUM_NATIVE_IOU,
    maximum_boundary_p95_px: float = VECTORIZATION_DEFAULT_MAXIMUM_BOUNDARY_P95_PX,
    maximum_vertices: int = VECTORIZATION_DEFAULT_MAXIMUM_VERTICES_2,
    quadrilateral_minimum_p3_iou: float = VECTORIZATION_DEFAULT_QUADRILATERAL_MINIMUM_P3_IOU,
    quadrilateral_minimum_native_precision: float = VECTORIZATION_DEFAULT_QUADRILATERAL_MINIMUM_NATIVE_PRECISION,
    quadrilateral_minimum_native_recall: float = VECTORIZATION_DEFAULT_QUADRILATERAL_MINIMUM_NATIVE_RECALL,
    maximum_repair_hole_fraction: float = VECTORIZATION_DEFAULT_MAXIMUM_REPAIR_HOLE_FRACTION_2,
    maximum_remove_island_pixels: int = VECTORIZATION_DEFAULT_MAXIMUM_REMOVE_ISLAND_PIXELS_2,
    maximum_remove_island_fraction: float = VECTORIZATION_DEFAULT_MAXIMUM_REMOVE_ISLAND_FRACTION,
    allow_hole_repair: bool = VECTORIZATION_DEFAULT_ALLOW_HOLE_REPAIR,
    p3_comparison_mode: str = VECTORIZATION_PARAM_VECTORIZE_MASK_P3_P3_COMPARISON_MODE,
) -> VectorizedComponent:
    """Simplify a lossless mask against the feature map seen by a P3 head.

    Native RLE remains authoritative.  The exported polygon is the simplest
    representation that is equivalent at stride resolution while retaining a
    conservative native-image fidelity floor.
    """
    values = np.asarray(mask, dtype=np.bool_)
    if values.ndim != 2 or not values.any():
        raise ValueError("cannot vectorize an empty or non-2D mask")
    islands_repaired, source_island_pixels, removed_island_pixels = _remove_bounded_islands(
        values,
        maximum_island_pixels=maximum_remove_island_pixels,
        maximum_removed_fraction=maximum_remove_island_fraction,
    )
    maximum_hole_pixels = max(
        VECTORIZATION_PARAM_VECTORIZE_MASK_P3_INTEGER_LIMIT, int(np.count_nonzero(islands_repaired) * maximum_repair_hole_fraction)
    )
    repaired, source_hole_pixels, repaired_hole_pixels = _repair_bounded_holes(
        islands_repaired,
        maximum_pixels=maximum_hole_pixels if allow_hole_repair else 0,
        maximum_fraction=maximum_repair_hole_fraction if allow_hole_repair else 0.0,
    )
    contours, hierarchy = cv2.findContours(
        repaired.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("P3 contour extraction failed")
    hierarchy_values = hierarchy[0] if hierarchy is not None else np.empty((0, 4), dtype=int)
    exterior_indices = [
        index for index in range(len(contours))
        if not len(hierarchy_values) or int(hierarchy_values[index][3]) < 0
    ]
    exterior_index = max(exterior_indices, key=lambda index: abs(cv2.contourArea(contours[index])))
    has_holes = bool(len(hierarchy_values) and int(hierarchy_values[exterior_index][2]) >= 0)
    if has_holes:
        raise ValueError("P3 annotation retains a material nested ring")
    contour = contours[exterior_index].reshape(-1, 2).astype(np.float64)
    if p3_comparison_mode not in {"binary_occupancy", "fractional_coverage"}:
        raise ValueError(f"unsupported P3 comparison mode: {p3_comparison_mode}")
    soft_p3_coverage = p3_comparison_mode == "fractional_coverage"
    source_p3 = (
        _p3_coverage(repaired, stride_px)
        if soft_p3_coverage
        else _p3_occupancy(repaired, stride_px)
    )

    def p3_iou_for(candidate_mask: np.ndarray) -> float:
        candidate_p3 = (
            _p3_coverage(candidate_mask, stride_px)
            if soft_p3_coverage
            else _p3_occupancy(candidate_mask, stride_px)
        )
        return (
            _soft_iou(source_p3, candidate_p3)
            if soft_p3_coverage
            else _binary_iou(source_p3, candidate_p3)
        )

    candidates: list[tuple[np.ndarray, float, str]] = []
    over_limit_candidates: list[tuple[np.ndarray, float]] = []
    for tolerance in VECTORIZATION_PARAM_VECTORIZE_MASK_P3_SAMPLING_SCHEDULE:
        vertices = cv2.approxPolyDP(
            contour.reshape(-1, 1, VECTORIZATION_VECTORIZE_MASK_P3_VERTICES_SETTING).astype(np.float32), tolerance, True
        ).reshape(-1, 2).astype(np.float64)
        if 3 <= len(vertices) <= maximum_vertices and _valid_vertices(vertices):
            candidates.append((vertices, tolerance, "p3_rdp"))
        elif len(vertices) > maximum_vertices and _valid_vertices(vertices):
            over_limit_candidates.append((vertices, tolerance))
    if prefer_quadrilateral:
        quadrilaterals = [item for item in candidates if len(item[0]) == VECTORIZATION_VECTORIZE_MASK_P3_LEN_ITEM_0_THRESHOLD]
        box = cv2.boxPoints(cv2.minAreaRect(contour.astype(np.float32))).astype(np.float64)
        if _valid_vertices(box):
            quadrilaterals.append((box, -1.0, "p3_quadrilateral"))
        for vertices, tolerance, method in quadrilaterals:
            native_iou, precision, recall = _raster_fidelity(repaired, vertices)
            candidate = np.zeros(repaired.shape, dtype=np.uint8)
            cv2.fillPoly(candidate, [np.rint(vertices).astype(np.int32)], 1)
            p3_iou = p3_iou_for(candidate.astype(bool))
            boundary = _boundary_p95(repaired, vertices)
            if (
                p3_iou >= quadrilateral_minimum_p3_iou
                and precision >= quadrilateral_minimum_native_precision
                and recall >= quadrilateral_minimum_native_recall
                and boundary <= maximum_boundary_p95_px
            ):
                selected = (vertices, tolerance, method, native_iou, precision, recall, p3_iou, boundary)
                break
        else:
            selected = None
    else:
        selected = None
    if selected is None:
        for vertices, tolerance, method in candidates:
            native_iou, precision, recall = _raster_fidelity(repaired, vertices)
            candidate = np.zeros(repaired.shape, dtype=np.uint8)
            cv2.fillPoly(candidate, [np.rint(vertices).astype(np.int32)], 1)
            p3_iou = p3_iou_for(candidate.astype(bool))
            boundary = _boundary_p95(repaired, vertices)
            if (
                p3_iou >= minimum_p3_iou
                and native_iou >= minimum_native_iou
                and boundary <= maximum_boundary_p95_px
            ):
                selected = (vertices, tolerance, method, native_iou, precision, recall, p3_iou, boundary)
                break
    if selected is None and over_limit_candidates:
        seed, seed_tolerance = min(over_limit_candidates, key=lambda item: len(item[0]))
        vertices = _greedy_p3_vertex_prune(
            repaired,
            source_p3,
            seed,
            stride_px=stride_px,
            maximum_vertices=maximum_vertices,
            soft_p3_coverage=soft_p3_coverage,
        )
        if vertices is not None:
            native_iou, precision, recall = _raster_fidelity(repaired, vertices)
            candidate = np.zeros(repaired.shape, dtype=np.uint8)
            cv2.fillPoly(candidate, [np.rint(vertices).astype(np.int32)], 1)
            p3_iou = p3_iou_for(candidate.astype(bool))
            boundary = _boundary_p95(repaired, vertices)
            if (
                p3_iou >= minimum_p3_iou
                and native_iou >= minimum_native_iou
                and boundary <= maximum_boundary_p95_px
            ):
                selected = (
                    vertices,
                    seed_tolerance,
                    "p3_greedy_vertex_prune",
                    native_iou,
                    precision,
                    recall,
                    p3_iou,
                    boundary,
                )
    if selected is None:
        raise ValueError(
            f"no <={maximum_vertices}-vertex polygon met P3/native fidelity and "
            "boundary displacement gates"
        )
    vertices, tolerance, method, native_iou, precision, recall, p3_iou, boundary = selected
    signed_area = 0.5 * float(
        np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1) - np.roll(vertices[:, 0], -1) * vertices[:, 1])
    )
    if signed_area < 0:
        vertices = vertices[::-1]
    start = min(range(len(vertices)), key=lambda index: (vertices[index, 1], vertices[index, 0]))
    vertices = np.roll(vertices, -start, axis=0)
    height, width = repaired.shape
    vertices[:, 0] = np.clip(vertices[:, 0], 0.0, float(width))
    vertices[:, 1] = np.clip(vertices[:, 1], 0.0, float(height))
    normalized = np.column_stack((vertices[:, 0] / width, vertices[:, 1] / height))
    return VectorizedComponent(
        pixel_vertices=tuple((float(x), float(y)) for x, y in vertices),
        normalized_vertices=tuple((float(x), float(y)) for x, y in normalized),
        raster_iou=float(native_iou),
        tolerance_px=float(tolerance),
        has_holes=False,
        source_island_pixels=source_island_pixels,
        removed_island_pixels=removed_island_pixels,
        source_hole_pixels=source_hole_pixels,
        repaired_hole_pixels=repaired_hole_pixels,
        p3_raster_iou=float(p3_iou),
        native_precision=float(precision),
        native_recall=float(recall),
        boundary_p95_px=float(boundary),
        vectorization_method=method,
    )
