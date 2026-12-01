from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

# Sampling and execution defaults.
SOURCE_EVIDENCE_PARAM_SOURCE_APPEARANCE_SUPPORT_KSIZE = 3


# Sampling and execution defaults.
SOURCE_EVIDENCE_PARAM_SPLIT_SOURCE_EVIDENCE_SAMPLING_SCHEDULE = (-1, 0, 1)


# Module parameters. Explicit configuration overrides take precedence.
SOURCE_EVIDENCE_DEFAULT_DEPTH_ABSOLUTE_M = 0.08
SOURCE_EVIDENCE_DEFAULT_DEPTH_RELATIVE = 0.015
SOURCE_EVIDENCE_DEFAULT_NORMAL_DEGREES = 55.0
SOURCE_EVIDENCE_DEFAULT_MINIMUM_COMPONENT_PIXELS = 4
SOURCE_EVIDENCE_DEFAULT_MINIMUM_CORE_PIXELS = 2
SOURCE_EVIDENCE_DEFAULT_MINIMUM_APPEARANCE_SUPPORT = 0.2
SOURCE_EVIDENCE_SOURCE_APPEARANCE_SUPPORT_SCALE_THRESHOLD = 1e-08
SOURCE_EVIDENCE_SPLIT_SOURCE_EVIDENCE_DISTANCE_SETTING = 5
SOURCE_EVIDENCE_SOURCE_APPEARANCE_SUPPORT_SCALE_SETTING = 0.95
SOURCE_EVIDENCE_CONNECTED_DENOMINATOR_THRESHOLD = 1e-12
SOURCE_EVIDENCE_SPLIT_SOURCE_EVIDENCE_DISTANCE_YS_XS_THRESHOLD = 1.5
SOURCE_EVIDENCE_SPLIT_SOURCE_EVIDENCE_FLOAT_ITEM_BOUNDARY_FRACTION_THRESHOLD = 0.75
SOURCE_EVIDENCE_DEFAULT_SUPPORT = 0.75



@dataclass(frozen=True)
class EvidenceComponent:
    component_id: int
    status: str
    reason_codes: tuple[str, ...]
    pixels: tuple[tuple[int, int], ...]
    primitive_ids: tuple[int, ...]
    pixel_count: int
    core_pixel_count: int
    median_depth_m: float
    appearance_support_p75: float
    boundary_fraction: float


def source_appearance_support(image_rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(image_rgb)
    if image.ndim == 3:
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = image.astype(np.uint8)
    values = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=SOURCE_EVIDENCE_PARAM_SOURCE_APPEARANCE_SUPPORT_KSIZE)
    gy = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=SOURCE_EVIDENCE_PARAM_SOURCE_APPEARANCE_SUPPORT_KSIZE)
    magnitude = np.sqrt(gx * gx + gy * gy)
    scale = float(np.quantile(magnitude, SOURCE_EVIDENCE_SOURCE_APPEARANCE_SUPPORT_SCALE_SETTING))
    if scale <= SOURCE_EVIDENCE_SOURCE_APPEARANCE_SUPPORT_SCALE_THRESHOLD:
        return np.zeros_like(magnitude)
    return np.clip(magnitude / scale, 0.0, 1.0)


def split_source_evidence(
    *,
    label_mask: np.ndarray,
    primitive_id: np.ndarray,
    linear_depth: np.ndarray,
    world_normal: np.ndarray,
    appearance_support: np.ndarray,
    depth_absolute_m: float = SOURCE_EVIDENCE_DEFAULT_DEPTH_ABSOLUTE_M,
    depth_relative: float = SOURCE_EVIDENCE_DEFAULT_DEPTH_RELATIVE,
    normal_degrees: float = SOURCE_EVIDENCE_DEFAULT_NORMAL_DEGREES,
    minimum_component_pixels: int = SOURCE_EVIDENCE_DEFAULT_MINIMUM_COMPONENT_PIXELS,
    minimum_core_pixels: int = SOURCE_EVIDENCE_DEFAULT_MINIMUM_CORE_PIXELS,
    minimum_appearance_support: float = SOURCE_EVIDENCE_DEFAULT_MINIMUM_APPEARANCE_SUPPORT,
) -> tuple[EvidenceComponent, ...]:
    mask = np.asarray(label_mask, dtype=np.bool_)
    primitive = np.asarray(primitive_id)
    depth = np.asarray(linear_depth, dtype=np.float64)
    normal = np.asarray(world_normal, dtype=np.float64)
    support = np.asarray(appearance_support, dtype=np.float64)
    if primitive.shape != mask.shape or depth.shape != mask.shape or support.shape != mask.shape:
        raise ValueError("source evidence rasters must have the same dimensions")
    if normal.shape != mask.shape + (3,):
        raise ValueError("world_normal must be HxWx3")

    valid = mask & (primitive > 0) & np.isfinite(depth) & (depth > 0)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, SOURCE_EVIDENCE_SPLIT_SOURCE_EVIDENCE_DISTANCE_SETTING)
    visited = np.zeros(mask.shape, dtype=np.bool_)
    cosine_limit = float(np.cos(np.deg2rad(normal_degrees)))
    height, width = mask.shape
    groups: list[list[tuple[int, int]]] = []

    def connected(first: tuple[int, int], second: tuple[int, int]) -> bool:
        ay, ax = first
        by, bx = second
        threshold = depth_absolute_m + depth_relative * min(depth[ay, ax], depth[by, bx])
        if abs(depth[ay, ax] - depth[by, bx]) > threshold:
            return False
        na, nb = normal[ay, ax], normal[by, bx]
        denominator = np.linalg.norm(na) * np.linalg.norm(nb)
        return denominator > SOURCE_EVIDENCE_CONNECTED_DENOMINATOR_THRESHOLD and float(np.dot(na, nb) / denominator) >= cosine_limit

    for y, x in zip(*np.nonzero(valid)):
        if visited[y, x]:
            continue
        queue = deque([(int(y), int(x))])
        visited[y, x] = True
        pixels: list[tuple[int, int]] = []
        while queue:
            current = queue.popleft()
            pixels.append(current)
            cy, cx = current
            for dy in SOURCE_EVIDENCE_PARAM_SPLIT_SOURCE_EVIDENCE_SAMPLING_SCHEDULE:
                for dx in SOURCE_EVIDENCE_PARAM_SPLIT_SOURCE_EVIDENCE_SAMPLING_SCHEDULE:
                    if not (dx or dy):
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and valid[ny, nx] and not visited[ny, nx]:
                        if connected(current, (ny, nx)):
                            visited[ny, nx] = True
                            queue.append((ny, nx))
        groups.append(pixels)

    raw_metrics: list[dict[str, object]] = []
    for pixels in groups:
        ys = np.asarray([item[0] for item in pixels])
        xs = np.asarray([item[1] for item in pixels])
        core_count = int(np.count_nonzero(distance[ys, xs] >= SOURCE_EVIDENCE_SPLIT_SOURCE_EVIDENCE_DISTANCE_YS_XS_THRESHOLD))
        boundary_fraction = float(np.count_nonzero(distance[ys, xs] < SOURCE_EVIDENCE_SPLIT_SOURCE_EVIDENCE_DISTANCE_YS_XS_THRESHOLD) / len(pixels))
        raw_metrics.append(
            {
                "pixels": pixels,
                "pixel_count": len(pixels),
                "core_count": core_count,
                "depth": float(np.median(depth[ys, xs])),
                "support": float(np.quantile(support[ys, xs], SOURCE_EVIDENCE_DEFAULT_SUPPORT)),
                "boundary_fraction": boundary_fraction,
                "primitive_ids": tuple(sorted({int(value) - 1 for value in primitive[ys, xs]})),
            }
        )

    strong_depths = [
        float(item["depth"])
        for item in raw_metrics
        if int(item["pixel_count"]) >= minimum_component_pixels
        and int(item["core_count"]) >= minimum_core_pixels
        and float(item["support"]) >= minimum_appearance_support
    ]
    nearest_strong_depth = min(strong_depths, default=None)
    output: list[EvidenceComponent] = []
    for component_id, item in enumerate(raw_metrics):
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
            if separation > threshold and float(item["boundary_fraction"]) > SOURCE_EVIDENCE_SPLIT_SOURCE_EVIDENCE_FLOAT_ITEM_BOUNDARY_FRACTION_THRESHOLD:
                reasons.append("deeper_background_edge_fragment")
        if not reasons:
            status = "accepted"
        elif "deeper_background_edge_fragment" in reasons or "boundary_only_support" in reasons:
            status = "rejected"
        else:
            status = "uncertain"
        output.append(
            EvidenceComponent(
                component_id=component_id,
                status=status,
                reason_codes=tuple(reasons),
                pixels=tuple(item["pixels"]),  # type: ignore[arg-type]
                primitive_ids=item["primitive_ids"],  # type: ignore[arg-type]
                pixel_count=int(item["pixel_count"]),
                core_pixel_count=int(item["core_count"]),
                median_depth_m=float(item["depth"]),
                appearance_support_p75=float(item["support"]),
                boundary_fraction=float(item["boundary_fraction"]),
            )
        )
    return tuple(output)
