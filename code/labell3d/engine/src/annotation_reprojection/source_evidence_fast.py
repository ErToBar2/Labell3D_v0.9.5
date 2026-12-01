from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Module parameters. Explicit configuration overrides take precedence.
SOURCE_EVIDENCE_FAST_DEFAULT_DEPTH_ABSOLUTE_M = 0.08
SOURCE_EVIDENCE_FAST_DEFAULT_DEPTH_RELATIVE = 0.015
SOURCE_EVIDENCE_FAST_DEFAULT_NORMAL_DEGREES = 55.0
SOURCE_EVIDENCE_FAST_DEFAULT_MINIMUM_COMPONENT_PIXELS = 4
SOURCE_EVIDENCE_FAST_DEFAULT_MINIMUM_CORE_PIXELS = 2
SOURCE_EVIDENCE_FAST_DEFAULT_MINIMUM_APPEARANCE_SUPPORT = 0.2
SOURCE_EVIDENCE_FAST_SPLIT_SOURCE_EVIDENCE_FAST_DISTANCE_SETTING = 5
SOURCE_EVIDENCE_FAST_SPLIT_SOURCE_EVIDENCE_FAST_FLOAT_ITEM_BOUNDARY_FRACTION_THRESHOLD = 0.75
SOURCE_EVIDENCE_FAST_CONDITIONAL_ROOTS_DENOMINATOR_THRESHOLD = 1e-12
SOURCE_EVIDENCE_FAST_DEFAULT_SUPPORT = 0.75
SOURCE_EVIDENCE_FAST_DEFAULT_CORE_COUNT = 1.5
SOURCE_EVIDENCE_FAST_DEFAULT_BOUNDARY_FRACTION = 1.5



try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised only in an incomplete runtime
    def njit(*_args: object, **_kwargs: object):  # type: ignore[misc]
        def decorate(function: object) -> object:
            return function
        return decorate


@dataclass(frozen=True)
class FastEvidenceComponent:
    component_id: int
    status: str
    reason_codes: tuple[str, ...]
    mask: np.ndarray
    primitive_ids: tuple[int, ...]
    pixel_count: int
    core_pixel_count: int
    median_depth_m: float
    appearance_support_p75: float
    boundary_fraction: float


@njit(cache=True)  # type: ignore[misc]
def _conditional_roots(
    valid: np.ndarray,
    depth: np.ndarray,
    normal: np.ndarray,
    depth_absolute_m: float,
    depth_relative: float,
    cosine_limit: float,
) -> np.ndarray:
    height, width = valid.shape
    count = height * width
    parent = np.full(count, -1, dtype=np.int64)
    rank = np.zeros(count, dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            if valid[y, x]:
                parent[y * width + x] = y * width + x

    def find(value: int) -> int:
        root = value
        while parent[root] != root:
            root = parent[root]
        while parent[value] != value:
            following = parent[value]
            parent[value] = root
            value = following
        return root

    preceding_y = (-1, -1, -1, 0)
    preceding_x = (-1, 0, 1, -1)
    for y in range(height):
        for x in range(width):
            if not valid[y, x]:
                continue
            current = y * width + x
            for index in range(4):
                ny = y + preceding_y[index]
                nx = x + preceding_x[index]
                if ny < 0 or nx < 0 or ny >= height or nx >= width or not valid[ny, nx]:
                    continue
                threshold = depth_absolute_m + depth_relative * min(depth[y, x], depth[ny, nx])
                if abs(depth[y, x] - depth[ny, nx]) > threshold:
                    continue
                dot = 0.0
                first_length = 0.0
                second_length = 0.0
                for axis in range(3):
                    first = normal[y, x, axis]
                    second = normal[ny, nx, axis]
                    dot += first * second
                    first_length += first * first
                    second_length += second * second
                denominator = np.sqrt(first_length * second_length)
                if denominator <= SOURCE_EVIDENCE_FAST_CONDITIONAL_ROOTS_DENOMINATOR_THRESHOLD or dot / denominator < cosine_limit:
                    continue
                first_root = find(current)
                second_value = ny * width + nx
                second_root = find(second_value)
                if first_root == second_root:
                    continue
                if rank[first_root] < rank[second_root]:
                    parent[first_root] = second_root
                elif rank[first_root] > rank[second_root]:
                    parent[second_root] = first_root
                else:
                    parent[second_root] = first_root
                    rank[first_root] += 1

    roots = np.full((height, width), -1, dtype=np.int64)
    for y in range(height):
        for x in range(width):
            if valid[y, x]:
                roots[y, x] = find(y * width + x)
    return roots


def split_source_evidence_fast(
    *,
    label_mask: np.ndarray,
    primitive_id: np.ndarray,
    linear_depth: np.ndarray,
    world_normal: np.ndarray,
    appearance_support: np.ndarray,
    depth_absolute_m: float = SOURCE_EVIDENCE_FAST_DEFAULT_DEPTH_ABSOLUTE_M,
    depth_relative: float = SOURCE_EVIDENCE_FAST_DEFAULT_DEPTH_RELATIVE,
    normal_degrees: float = SOURCE_EVIDENCE_FAST_DEFAULT_NORMAL_DEGREES,
    minimum_component_pixels: int = SOURCE_EVIDENCE_FAST_DEFAULT_MINIMUM_COMPONENT_PIXELS,
    minimum_core_pixels: int = SOURCE_EVIDENCE_FAST_DEFAULT_MINIMUM_CORE_PIXELS,
    minimum_appearance_support: float = SOURCE_EVIDENCE_FAST_DEFAULT_MINIMUM_APPEARANCE_SUPPORT,
) -> tuple[FastEvidenceComponent, ...]:
    mask = np.asarray(label_mask, dtype=np.bool_)
    primitive = np.asarray(primitive_id, dtype=np.uint32)
    depth = np.asarray(linear_depth, dtype=np.float64)
    normal = np.asarray(world_normal, dtype=np.float64)
    support = np.asarray(appearance_support, dtype=np.float64)
    if primitive.shape != mask.shape or depth.shape != mask.shape or support.shape != mask.shape:
        raise ValueError("source evidence rasters must have the same dimensions")
    if normal.shape != mask.shape + (3,):
        raise ValueError("world_normal must be HxWx3")
    valid = mask & (primitive > 0) & np.isfinite(depth) & (depth > 0)
    roots = _conditional_roots(
        valid,
        depth,
        normal,
        float(depth_absolute_m),
        float(depth_relative),
        float(np.cos(np.deg2rad(normal_degrees))),
    )
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, SOURCE_EVIDENCE_FAST_SPLIT_SOURCE_EVIDENCE_FAST_DISTANCE_SETTING)
    unique_roots = np.unique(roots[roots >= 0])
    raw: list[dict[str, object]] = []
    for root in unique_roots:
        component = roots == root
        ys, xs = np.nonzero(component)
        raw.append(
            {
                "mask": component,
                "first": int(np.flatnonzero(component)[0]),
                "pixel_count": int(len(xs)),
                "core_count": int(np.count_nonzero(distance[ys, xs] >= SOURCE_EVIDENCE_FAST_DEFAULT_CORE_COUNT)),
                "depth": float(np.median(depth[ys, xs])),
                "support": float(np.quantile(support[ys, xs], SOURCE_EVIDENCE_FAST_DEFAULT_SUPPORT)),
                "boundary_fraction": float(np.count_nonzero(distance[ys, xs] < SOURCE_EVIDENCE_FAST_DEFAULT_BOUNDARY_FRACTION) / len(xs)),
                "primitive_ids": tuple(sorted({int(value) - 1 for value in primitive[ys, xs]})),
            }
        )
    raw.sort(key=lambda item: int(item["first"]))
    strong_depths = [
        float(item["depth"])
        for item in raw
        if int(item["pixel_count"]) >= minimum_component_pixels
        and int(item["core_count"]) >= minimum_core_pixels
        and float(item["support"]) >= minimum_appearance_support
    ]
    nearest_strong_depth = min(strong_depths, default=None)
    output: list[FastEvidenceComponent] = []
    for component_id, item in enumerate(raw):
        reasons: list[str] = []
        if int(item["pixel_count"]) < minimum_component_pixels:
            reasons.append("component_too_small")
        if int(item["core_count"]) < minimum_core_pixels:
            reasons.append("boundary_only_support")
        if float(item["support"]) < minimum_appearance_support:
            reasons.append("weak_source_appearance_support")
        if nearest_strong_depth is not None:
            separation = float(item["depth"]) - nearest_strong_depth
            threshold = 2.0 * (depth_absolute_m + depth_relative * nearest_strong_depth)
            if separation > threshold and float(item["boundary_fraction"]) > SOURCE_EVIDENCE_FAST_SPLIT_SOURCE_EVIDENCE_FAST_FLOAT_ITEM_BOUNDARY_FRACTION_THRESHOLD:
                reasons.append("deeper_background_edge_fragment")
        status = (
            "accepted"
            if not reasons
            else "rejected"
            if "deeper_background_edge_fragment" in reasons or "boundary_only_support" in reasons
            else "uncertain"
        )
        output.append(
            FastEvidenceComponent(
                component_id=component_id,
                status=status,
                reason_codes=tuple(reasons),
                mask=np.asarray(item["mask"], dtype=np.bool_),
                primitive_ids=item["primitive_ids"],  # type: ignore[arg-type]
                pixel_count=int(item["pixel_count"]),
                core_pixel_count=int(item["core_count"]),
                median_depth_m=float(item["depth"]),
                appearance_support_p75=float(item["support"]),
                boundary_fraction=float(item["boundary_fraction"]),
            )
        )
    return tuple(output)

